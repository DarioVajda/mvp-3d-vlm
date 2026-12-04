"""Activation patching between the clean run and the donor runs of one model (contrast C: the VGGT donor
intervention). VSI-Bench relative-direction questions, 32 frames, the evaluation protocol. No training.

Runs of one question, all with the same frames, prompt and weights; only the VGGT input differs:
  clean      C    the geometry (VGGT features and 3D points) of the video itself
  donor k    D_k  the geometry of the k-th donor video of the source video (k = 1, 2, 3; donors.json of construct_vsi_pairs_standing_facing_objects.py)
  off             no geometry is added (secondary contrast; pilot only)
The geometry of every run is computed once per question and kept (FusionVL._geo, _pts, _pos); a forward pass selects one
of the kept states. Every forward pass is a whole pass over the prompt with use_cache=False, so no attention or
recurrent state is carried from one pass to the next. The values of the source runs are stored once and only read.

A patched pass is one recipient run in which the output of one component, at a set of positions, is overwritten with the
value it had in a source run of the same question; everything after it is computed. Two directions per donor:
  D<-C   recipient D_k, source C      R = m(D<-C) - m(D)   positive: the clean component helps the donor run
  C<-D   recipient C, source D_k      L = m(C) - m(C<-D)   positive: the donor component hurts the clean run
with m = z_y - logsumexp(z_a, a != y) over the option letters at the last prompt position t (float32 logits, y the
benchmark answer). Every pass stores the logit of every option letter; R and L are formed afterwards.

Sites (component_sites of patch_modules.py, plus two on the decoder layer itself)
  mix@l     output of the token mixer of decoder layer l, before the residual addition (softmax attention in layers
            3, 7, 11, 15, 19, 23, Gated DeltaNet in the other 18)
  mlp@l     output of the MLP of decoder layer l, before the residual addition
  mixh@l    input of the mixer's output projection; a head is a slice of its feature axis
  fuse@l    the update that the fusion adds to the residual stream at the visual tokens V after decoder layer l,
            replaced at the residual addition itself: the layer output at V becomes (layer output before the fusion) +
            (update of the source run). The update is the output of AlignedXAttn (xattn_aligned) or the merged geometry
            tokens (additive); source "off" is the zero update. This works in a recipient with the fusion switched off.
  fusion@l  the output of AlignedXAttn after layer l, and xah@l the input of its output projection (xattn_aligned only);
            used in the pilot to check fuse@l
  res@l     the output of decoder layer l, after the fusion if there is one (the residual state)
Position sets are those of patch_modules.position_masks; the broad masks are V (visual tokens), T_wo_last (the text
after the video without t) and last (t).

Batches: a forward pass has --batch rows of the same prompt and the same recipient geometry; every row carries its own
patch. A batch is always full: rows that are left over stay unpatched and are compared with the recipient's baseline,
which is itself computed with --batch rows, so R and L compare passes of one shape.

Stages (--stage)
  pilot   the three pilot questions and one further discovery scene per dataset (split.json): integrity checks of the
          donor implementation, the eight clean/donor subsets of the three fusion updates, injections into the off run,
          and timing (seconds per patched pass and peak memory per batch size, cost of the kept values).
          Output <out>/<run>/pilot.jsonl and pilot_summary.json; exit code 1 if a check fails.
  broad   the 55 broad-scan questions (one per discovery video): mix@l and mlp@l of all 24 layers at the three broad
          masks, fuse@l at V, and res@l at the landmark layers 3, 7, 9, 11, 13, 15, 19 at the three broad masks; three
          donors, both directions (1,008 patched passes per question).
          Output <out>/<run>/broad_shard{k}of{n}.jsonl, one line per question; a rerun skips finished questions.

Pilot checks. "hard" checks are properties of the hooks and must hold exactly; "logit" checks are the largest absolute
difference of an option logit between two passes that must agree (tolerance TOL_LOGIT); "tensor" checks are the largest
absolute difference of two activations that must agree, divided by the largest absolute value (tolerance TOL_TENSOR).
  repeat           every run repeated; the clean and donor geometry recomputed; the stored forward-only records
  self             a run patched with its own values: all layers of a site family at once, and single sites
  joint_fuse       all fusion updates replaced at once: D<-C gives C, C<-D gives D, off<-C gives C, off<-D gives D,
                   C<-off gives off; xattn_aligned also through fusion@l and through all heads xah@l
  heads_parent     all heads of a mixer (mixh@l, every position) against the mixer output (mix@l, every position), per
                   layer, donor and direction; xah@l and fusion@l against fuse@l
  hook             inside the hook: the selected entries equal the source, all other entries are untouched; and the
                   untouched entries equal the recipient's stored values when nothing upstream was patched
  prefix           stored activations at the positions before the video, and of layer 0 at every position, are equal in
                   all runs; patching them changes nothing
  batch            rows of one batch do not affect each other; unpatched rows equal the baseline
  batch_size       a pass with --batch rows against a pass with one row: reported, never a failure (a patched pass is
                   only ever compared with a baseline of its own shape)
  sources          the stored source values are unchanged at the end

  python -m mvp.mechanistic_interpretability.activation_patching.patch_donor --run 2B_v10_xa3_qknu_s0 --stage pilot --rev $(git rev-parse HEAD)
"""
import argparse, glob, hashlib, json, os, sys, time
sys.path.insert(0, "src")
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.explain import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample
from mvp.mechanistic_interpretability.activation_patching.patch_modules import component_sites, position_masks

FRAMES = 32
LANDMARKS = [3, 7, 9, 11, 13, 15, 19]
BROAD_MASKS = ["V", "T_wo_last", "last"]
CHECK_LAYERS = [10, 11]                 # one DeltaNet and one softmax layer
TOL_LOGIT, TOL_TENSOR = 0.05, 0.02
TOL = {"hard": 0.0, "logit": TOL_LOGIT, "tensor": TOL_TENSOR, "info": float("inf")}   # "info" is reported and never fails
ALL = slice(None)
CODE = ["src/mvp/mechanistic_interpretability/activation_patching/patch_donor.py", "src/mvp/mechanistic_interpretability/activation_patching/patch_modules.py", "src/mvp/mechanistic_interpretability/activation_patching/patch_tokens.py",
        "src/mvp/mechanistic_interpretability/activation_patching/split_prep.py", "src/mvp/fusion/model.py", "src/mvp/fusion/inputs.py", "src/mvp/benchmarks/vsibench.py"]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class Hooks:
    """Hooks on the components of one forward pass of B rows.
    record: names of the sites whose value is kept (batch of 1 only).
    patch:  [(row, site, positions, slice of the feature axis, values [len(positions), width])]; for fuse@l the values
            are the update of the source run at the visual tokens.
    keep:   also keep every patched site before and after the edit (the at-hook check)."""

    def __init__(self, m, sites, record=(), patch=(), keep=False):
        self.rec, self.before, self.after, self.pre, self.used, self.handles, self.keep = {}, {}, {}, {}, 0, [], keep
        todo = {}
        for row, name, pos, sl, val in patch:
            todo.setdefault(name, []).append((row, pos, sl, val))
        layers = m.qwen.model.language_model.layers
        names = set(record) | set(todo)
        on_layer = {n for n in names if n.split("@")[0] in ("res", "fuse")}
        assert names - on_layer <= set(sites), names - on_layer - set(sites)
        for name in sorted(names - on_layer):
            module, side = sites[name]
            edit = self._edit(name, todo.get(name, []), name in record)
            if side == "in":
                hook = lambda module, args, edit=edit: (edit(args[0]), *args[1:])
                self.handles.append(module.register_forward_pre_hook(hook))
            else:
                hook = lambda module, args, out, edit=edit: (edit(out[0]), *out[1:]) if isinstance(out, tuple) else edit(out)
                self.handles.append(module.register_forward_hook(hook))
        for l in sorted({int(n.split("@")[1]) for n in on_layer}):
            fuse, res = todo.get(f"fuse@{l}", []), todo.get(f"res@{l}", [])
            pre = {}
            if fuse:  # before the model's own fusion hook: the layer output to which the update is added
                grab = lambda module, args, out, pre=pre: pre.__setitem__("h", out[0] if isinstance(out, tuple) else out)
                self.handles.append(layers[l].register_forward_hook(grab, prepend=True))
            self.handles.append(layers[l].register_forward_hook(self._layer(l, pre, fuse, res, f"res@{l}" in record)))

    def _edit(self, name, patches, record):
        def edit(x):
            assert x.dim() == 3, (name, x.shape)
            if record:
                assert x.shape[0] == 1 and name not in self.rec, (name, x.shape)
                self.rec[name] = x[0].detach().clone()
            if patches:
                if self.keep:
                    self.before[name] = x.detach().clone()
                x = x.clone()
                for row, pos, sl, val in patches:
                    x[row, pos, sl] = val.to(x.dtype)
                    self.used += 1
                if self.keep:
                    self.after[name] = x.detach().clone()
            return x
        return edit

    def _layer(self, l, pre, fuse, res, record):
        def hook(module, args, out):
            x = out[0] if isinstance(out, tuple) else out
            assert x.dim() == 3, (l, x.shape)
            if fuse:
                if self.keep:
                    self.before[f"fuse@{l}"], self.pre[f"fuse@{l}"] = x.detach().clone(), pre["h"].detach().clone()
                x = x.clone()
                for row, pos, sl, val in fuse:
                    assert sl == ALL
                    x[row, pos] = pre["h"][row, pos] + val.to(x.dtype)
                    self.used += 1
                if self.keep:
                    self.after[f"fuse@{l}"] = x.detach().clone()
            if record:
                assert x.shape[0] == 1 and f"res@{l}" not in self.rec, (l, x.shape)
                self.rec[f"res@{l}"] = x[0].detach().clone()
            if res:
                if self.keep:
                    self.before[f"res@{l}"] = x.detach().clone()
                x = x.clone()
                for row, pos, sl, val in res:
                    x[row, pos, sl] = val.to(x.dtype)
                    self.used += 1
                if self.keep:
                    self.after[f"res@{l}"] = x.detach().clone()
            return (x, *out[1:]) if isinstance(out, tuple) else x
        return hook

    def __enter__(self): return self

    def __exit__(self, *a):
        for h in self.handles: h.remove()


class Question:
    """One question on one video: its inputs, the kept geometry of every run, the stored source values, and the
    forward passes over them."""

    def __init__(self, m, sites, heads, doc, vis_in, donor_images, record, off):
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        from mvp.fusion.model import ALIGNED
        self.m, self.sites, self.heads, self.doc, self.pooled = m, sites, heads, doc, BaseModelOutputWithPooling
        self.aligned, self.fusion = m.arm in ALIGNED, sorted(m.pairs)
        tok = m.processor.tokenizer
        self.prompt = build_prompt(doc)
        text = m.inputs.text([self.prompt], vis_in["image_grid_thw"], padding_side="left")
        self.batch = {key: v.cuda() for key, v in {**vis_in, **text}.items()}
        self.ids = self.batch["input_ids"][0].tolist()
        self.S = position_masks(tok, self.ids, doc, m.inputs.image_token_id)
        self.IX = {s: torch.tensor(v, dtype=torch.long, device="cuda") for s, v in self.S.items()}
        self.NV = torch.arange(len(self.S["V"]), device="cuda")          # the fusion sites see the visual tokens only
        self.letters = [o.strip()[0] for o in doc["options"]]
        self.gt = str(doc["ground_truth"]).strip()[0]
        assert len(set(self.letters)) == len(self.letters) and self.gt in self.letters
        self.W = m.qwen.lm_head.weight[[tok(a, add_special_tokens=False).input_ids[0] for a in self.letters]].float()
        self.t = {}
        t0 = time.time()
        self.base = m.llm_inputs(self.batch)                             # the Qwen vision tower, once
        torch.cuda.synchronize(); self.t["vision_tower"] = time.time() - t0
        self._inputs = {}
        # the geometry of every run, computed once
        t0 = time.time()
        self.G = {"clean": self.geometry(None), **{c: self.geometry(im) for c, im in donor_images.items()}}
        torch.cuda.synchronize(); self.t["geometry"] = time.time() - t0
        self.donors = sorted(donor_images)
        self.states = ["clean", *self.donors] + (["off"] if off else [])
        # the source values of every run, stored once
        t0 = time.time()
        self.Z, self.REC = {}, {}
        for s in self.states:
            z, hk = self.forward(s, record=record)
            want = {r for r in record if not (s == "off" and r.split("@")[0] in ("fusion", "xah"))}  # off: AlignedXAttn does not run
            assert set(hk.rec) == want, want ^ set(hk.rec)
            self.Z[s], self.REC[s] = z[0], hk.rec
        torch.cuda.synchronize(); self.t["record_runs"] = time.time() - t0
        self.cached_bytes = sum(v.numel() * v.element_size() for r in self.REC.values() for v in r.values()) + \
            sum(v.numel() * v.element_size() for g in self.G.values() for v in g[0].values())

    def geometry(self, images):
        m = self.m
        m._geo = None
        m.set_geometry(self.batch if images is None else {**self.batch, "vggt_images": images})
        state = (m._geo, m._pts, m._pos)
        m._geo = None
        return state

    def inputs(self, B):
        if B not in self._inputs:
            b = self.base
            pooled = tuple(b["mm_encoder_outputs"]["image"].pooler_output)
            self._inputs = {B: dict(input_ids=b["input_ids"].repeat(B, 1), attention_mask=b["attention_mask"].repeat(B, 1),
                                    mm_token_type_ids=b["mm_token_type_ids"].repeat(B, 1), image_grid_thw=b["image_grid_thw"].repeat(B, 1),
                                    mm_encoder_outputs={"image": self.pooled(pooler_output=pooled * B)})}
        return self._inputs[B]

    def forward(self, state, patch=(), rows=1, record=(), keep=False):
        """One forward pass of `rows` rows in the run `state`. Returns the option logits [rows, options] (float32, cpu)
        and the hooks."""
        m = self.m
        m._geo, m._pts, m._pos = (None, None, None) if state == "off" else self.G[state]
        try:
            with Hooks(m, self.sites, record, patch, keep) as hk, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(**self.inputs(rows), use_cache=False).last_hidden_state
        finally:
            m._geo = None
        assert hk.used == len(patch), (hk.used, len(patch))
        assert hs.shape[0] == rows and hs.shape[1] == len(self.ids)
        # logits in float32: bf16 logits near 20-24 are spaced 0.125 apart, coarser than many of the effects measured
        return (hs[:, -1].float() @ self.W.T).cpu(), hk

    def update(self, src, l):
        """The update of the run `src` at the visual tokens after decoder layer l [n visual tokens, D]."""
        clean = self.REC["clean"][f"fusion@{l}"] if self.aligned else self.G["clean"][0][str(l)]
        if src == "off":
            return torch.zeros_like(clean)
        return self.REC[src][f"fusion@{l}"] if self.aligned else self.G[src][0][str(l)]

    def piece(self, site, mask, src, head=None):
        """(site, positions, feature slice, values of the run `src`): one patch without its row."""
        kind, l = site.split("@")
        if kind == "fuse":
            assert mask == "V" and head is None
            return (site, self.IX["V"], ALL, self.update(src, int(l)))
        pos = self.IX[mask]
        if kind in ("fusion", "xah"):
            assert mask == "V"
            pos = self.NV
        sl = ALL
        if head is not None:
            w = self.heads[site][1]
            sl = slice(head * w, (head + 1) * w)
        return (site, pos, sl, self.REC[src][site][pos][:, sl])

    def margin(self, z):
        y = self.letters.index(self.gt)
        return (z[y] - torch.logsumexp(torch.cat([z[:y], z[y + 1:]]), 0)).item()

    def read(self, z):
        return {"z": [round(v, 5) for v in z.tolist()], "m": self.margin(z), "pick": self.letters[int(z.argmax())]}

    def baselines(self, B):
        """Every run unpatched with B rows: (logits of row 0, largest difference between rows)."""
        out = {}
        for s in self.states:
            z = self.forward(s, rows=B)[0]
            out[s] = (z[0], (z - z[0]).abs().max().item())
        return out

    def scan(self, jobs, B, base=None):
        """jobs: [(recipient run, [(site, mask, source run, head)])]. Runs them in full batches of B rows per recipient.
        Returns the option logits per job and, if `base` is given, the largest difference of an unpatched filler row
        from the recipient's baseline."""
        out, pad = [None] * len(jobs), 0.0
        for s in self.states:
            mine = [i for i, (r, _) in enumerate(jobs) if r == s]
            for a in range(0, len(mine), B):
                chunk = mine[a:a + B]
                patch = [(row, *self.piece(*p)) for row, i in enumerate(chunk) for p in jobs[i][1]]
                z = self.forward(s, patch, rows=B)[0]
                for row, i in enumerate(chunk):
                    out[i] = z[row]
                if base is not None and len(chunk) < B:
                    pad = max(pad, (z[len(chunk):] - base[s][0]).abs().max().item())
        return out, pad


def broad_jobs(q):
    """The broad scan of one question: [(key, (recipient, [piece]))], key = (donor, direction, site, mask)."""
    jobs = []
    for d in q.donors:
        for direction, rcp, src in (("D<-C", d, "clean"), ("C<-D", "clean", d)):
            for l in range(len(q.m.qwen.model.language_model.layers)):
                for c in ("mix", "mlp"):
                    jobs += [((d, direction, f"{c}@{l}", mk), (rcp, [(f"{c}@{l}", mk, src, None)])) for mk in BROAD_MASKS]
            jobs += [((d, direction, f"fuse@{l}", "V"), (rcp, [(f"fuse@{l}", "V", src, None)])) for l in q.fusion]
            for l in LANDMARKS:
                jobs += [((d, direction, f"res@{l}", mk), (rcp, [(f"res@{l}", mk, src, None)])) for mk in BROAD_MASKS]
    return jobs


def rows_of(q, jobs, zs):
    return [{"donor": k[0], "dir": k[1], "site": k[2], "mask": k[3], **q.read(z)} for (k, _), z in zip(jobs, zs)]


class Checks:
    """Named checks: per name the kind, every measured value and what was compared."""

    def __init__(self):
        self.items = {}

    def add(self, name, kind, value, what=""):
        it = self.items.setdefault(name, {"kind": kind, "n": 0, "max": 0.0, "nonzero": 0, "nan": 0, "worst": ""})
        assert it["kind"] == kind, name
        it["n"] += 1
        if value != value:
            it["nan"] += 1
            it["worst"] = what
            return
        it["nonzero"] += value != 0
        if value >= it["max"] and not it["nan"]:
            it["max"], it["worst"] = float(value), what

    def failed(self):
        return sorted(n for n, it in self.items.items() if it["nan"] or not it["max"] <= TOL[it["kind"]])


def tdiff(a, b):
    """Largest absolute difference of two activations over the largest absolute value."""
    assert a.shape == b.shape, (a.shape, b.shape)
    return ((a.float() - b.float()).abs().max() / a.float().abs().max().clamp(min=1e-6)).item()


def pilot_checks(q, ck, B, stored):
    m, donors, fusion = q.m, q.donors, q.fusion
    n_layers = len(m.qwen.model.language_model.layers)
    zd = lambda a, b: (a - b).abs().max().item()
    out = {}

    # repeat: every run again; the geometry recomputed; the stored forward-only records of the same question
    for s in q.states:
        for _ in range(2):
            ck.add("repeat/run", "logit", zd(q.forward(s)[0][0], q.Z[s]), s)
    kept = dict(q.G)
    for s in ["clean", *donors]:
        fresh = q.geometry(None if s == "clean" else q.donor_images[s])
        for key in kept[s][0]:
            ck.add("repeat/geometry_tensor", "tensor", tdiff(fresh[0][key], kept[s][0][key]), f"{s} layer {key}")
        q.G[s] = fresh
        ck.add("repeat/geometry_recomputed", "logit", zd(q.forward(s)[0][0], q.Z[s]), s)
        q.G[s] = kept[s]
    if stored:
        for s in q.states:
            old = torch.tensor([stored["runs"][s]["logits"][a] for a in q.letters])
            ck.add("repeat/forward_only_record", "logit", zd(old, q.Z[s]), s)
            out.setdefault("forward_only_record", {})[s] = zd(old, q.Z[s])

    # self: a run patched with its own values
    families = {"mix": [f"mix@{l}" for l in range(n_layers)], "mlp": [f"mlp@{l}" for l in range(n_layers)],
                "mixh": [f"mixh@{l}" for l in range(n_layers)], "res": [f"res@{l}" for l in LANDMARKS],
                "fuse": [f"fuse@{l}" for l in fusion]}
    if q.aligned:
        families.update(fusion=[f"fusion@{l}" for l in fusion], xah=[f"xah@{l}" for l in fusion])
    for s in q.states:
        for fam, names in families.items():
            if s == "off" and fam in ("fuse", "fusion", "xah"):
                if fam != "fuse":
                    continue                                             # off has no AlignedXAttn pass
            mask = "V" if fam in ("fuse", "fusion", "xah") else "all"
            z = q.forward(s, [(0, *q.piece(nm, mask, s)) for nm in names])[0][0]
            ck.add(f"self/{fam}_all_layers", "logit", zd(z, q.Z[s]), s)
    for s in ["clean", donors[0]]:
        for l in CHECK_LAYERS:
            for site in (f"mix@{l}", f"mlp@{l}", f"mixh@{l}", f"res@{l if l in LANDMARKS else LANDMARKS[3]}"):
                for mk in BROAD_MASKS:
                    ck.add("self/single_site", "logit", zd(q.forward(s, [(0, *q.piece(site, mk, s))])[0][0], q.Z[s]), f"{s} {site} {mk}")

    # joint_fuse: all fusion updates at once reproduce the source run, at the logits and at the residual state
    res_names = [f"res@{l}" for l in sorted(set(fusion) | set(LANDMARKS))]
    pairs = [(d, "clean") for d in donors] + [("clean", d) for d in donors]
    if "off" in q.states:
        pairs += [("off", "clean"), ("clean", "off")] + [("off", d) for d in donors]
    for rcp, src in pairs:
        impl = {"fuse": [f"fuse@{l}" for l in fusion]}
        if q.aligned and "off" not in (rcp, src):
            impl.update(fusion=[f"fusion@{l}" for l in fusion], xah=[f"xah@{l}" for l in fusion])
        for name, names in impl.items():
            z, hk = q.forward(rcp, [(0, *q.piece(nm, "V", src)) for nm in names], record=res_names)
            ck.add(f"joint_fuse/{name}", "logit", zd(z[0], q.Z[src]), f"{rcp}<-{src}")
            for r in res_names:
                ck.add(f"joint_fuse/{name}_residual_state", "tensor", tdiff(hk.rec[r], q.REC[src][r]), f"{rcp}<-{src} {r}")

    # heads_parent: stored values, then passes
    for s in q.states:
        for l in range(n_layers):
            proj = q.sites[f"mixh@{l}"][0]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ck.add("heads_parent/projection_of_stored_heads", "tensor", tdiff(proj(q.REC[s][f"mixh@{l}"][None])[0], q.REC[s][f"mix@{l}"]), f"{s} layer {l}")
        if q.aligned and s != "off":
            for l in fusion:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ck.add("heads_parent/projection_of_stored_xa_heads", "tensor",
                           tdiff(m.aligned[str(l)].o(q.REC[s][f"xah@{l}"][None])[0], q.REC[s][f"fusion@{l}"]), f"{s} layer {l}")
    base = q.baselines(B)
    for s, (z, spread) in base.items():
        ck.add("batch/rows_of_a_baseline_agree", "logit", spread, s)
        ck.add("batch_size/baseline_against_one_row", "info", zd(z, q.Z[s]), s)
    jobs, tags = [], []
    for d in donors:
        for rcp, src in ((d, "clean"), ("clean", d)):
            for l in range(n_layers):
                jobs += [(rcp, [(f"mixh@{l}", "all", src, None)]), (rcp, [(f"mix@{l}", "all", src, None)])]
                tags.append(f"{rcp}<-{src} layer {l}")
    zs, pad = q.scan(jobs, B, base)
    for i, tag in enumerate(tags):
        ck.add("heads_parent/all_heads_against_mixer", "logit", zd(zs[2 * i], zs[2 * i + 1]), tag)
    ck.add("batch/unpatched_rows_equal_baseline", "logit", pad, "heads_parent")
    single = {}
    for d in donors:
        for direction, rcp, src in (("D<-C", d, "clean"), ("C<-D", "clean", d)):
            for l in fusion:
                z = {"fuse": q.forward(rcp, [(0, *q.piece(f"fuse@{l}", "V", src))])[0][0]}
                if q.aligned:
                    z["fusion"] = q.forward(rcp, [(0, *q.piece(f"fusion@{l}", "V", src))])[0][0]
                    z["xah"] = q.forward(rcp, [(0, *q.piece(f"xah@{l}", "V", src))])[0][0]
                    ck.add("heads_parent/fusion_module_against_fuse", "logit", zd(z["fusion"], z["fuse"]), f"{rcp}<-{src} layer {l}")
                    ck.add("heads_parent/all_xa_heads_against_fuse", "logit", zd(z["xah"], z["fuse"]), f"{rcp}<-{src} layer {l}")
                single[f"{d}|{direction}|fuse@{l}"] = q.read(z["fuse"])
    out["single_fusion_update"] = single

    # hook: inside the hook the selected entries equal the source and the others are untouched (batch of 1, then of B)
    def at_hook(rcp, pieces, tag, rows=1):
        patch = [(row, *p) for row, p in pieces]
        _, hk = q.forward(rcp, patch, rows=rows, keep=True)
        for name, after in hk.after.items():
            before, sel = hk.before[name], torch.zeros_like(hk.after[name], dtype=torch.bool)
            for row, site, pos, sl, val in patch:
                if site != name:
                    continue
                if name.startswith("fuse@"):
                    want = hk.pre[name][row, pos] + val.to(after.dtype)
                    sel[row, pos] = True
                    ck.add("hook/selected_equal_source", "hard", float(not torch.equal(after[row, pos], want)), f"{tag} {name}")
                else:
                    sel[row, pos, sl] = True
                    ck.add("hook/selected_equal_source", "hard", float(not torch.equal(after[row, pos, sl], val.to(after.dtype))), f"{tag} {name}")
            ck.add("hook/others_untouched", "hard", float(not torch.equal(after[~sel], before[~sel])), f"{tag} {name}")
            stored_name = name.replace("fuse@", "res@")
            if len({s for _, s, *_ in patch}) == 1 and rcp != "off" and stored_name in q.REC[rcp] and name.split("@")[0] not in ("fusion", "xah"):
                # nothing upstream was patched: what the hook received is the recipient's stored value, in every row
                for row in range(rows):
                    ck.add("hook/received_equals_stored_recipient", "tensor", tdiff(before[row], q.REC[rcp][stored_name]), f"{tag} {name} row {row}")
        return hk

    for rcp, src in ((donors[0], "clean"), ("clean", donors[0])):
        for l in CHECK_LAYERS:
            for site, head in ((f"mix@{l}", None), (f"mlp@{l}", None), (f"mixh@{l}", 1), (f"res@{LANDMARKS[3]}", None)):
                for mk in BROAD_MASKS:
                    at_hook(rcp, [(0, q.piece(site, mk, src, head))], f"{rcp}<-{src} {mk}")
        for l in fusion:
            hk = at_hook(rcp, [(0, q.piece(f"fuse@{l}", "V", src))], f"{rcp}<-{src}")
            if l == fusion[0]:  # before the first fusion the two runs are equal, so the layer output becomes the source's
                ck.add("hook/first_fuse_gives_source_state", "tensor", tdiff(hk.after[f"fuse@{l}"][0], q.REC[src][f"res@{l}"]), f"{rcp}<-{src}")
            if q.aligned:
                at_hook(rcp, [(0, q.piece(f"fusion@{l}", "V", src))], f"{rcp}<-{src}")
                at_hook(rcp, [(0, q.piece(f"xah@{l}", "V", src, 3))], f"{rcp}<-{src}")
        mixed = [(0, q.piece("mix@10", "V", src)), (1, q.piece("mlp@11", "last", src)), (2, q.piece("mixh@11", "T_wo_last", src, 2)),
                 (3, q.piece(f"fuse@{fusion[0]}", "V", src)), (5, q.piece("mix@10", "last", src))]
        hk = at_hook(rcp, mixed, f"{rcp}<-{src} batch", rows=8)
        # the same patches one row at a time
        z8 = q.forward(rcp, [(row, *p) for row, p in mixed], rows=8)[0]
        z0 = q.forward(rcp, rows=8)[0]
        for row, p in mixed:  # the same patch alone in the same row of a batch of 8, then in a pass of one row
            ck.add("batch/row_alone_in_the_batch", "logit", zd(z8[row], q.forward(rcp, [(row, *p)], rows=8)[0][row]), f"{rcp}<-{src} row {row} {p[0]}")
            ck.add("batch_size/row_against_pass_of_one_row", "info", zd(z8[row], q.forward(rcp, [(0, *p)])[0][0]), f"{rcp}<-{src} row {row} {p[0]}")
        for row in (4, 6, 7):
            ck.add("batch/unpatched_rows_equal_baseline", "logit", zd(z8[row], z0[row]), f"{rcp}<-{src} row {row}")

    # prefix: the positions before the video (every layer) and layer 0 (every position) do not depend on the geometry
    sysx = q.IX["system"]
    for s in q.states[1:]:
        for name in q.REC["clean"]:
            kind, l = name.split("@")
            if kind in ("fusion", "xah"):
                continue
            ck.add("prefix/stored_system_positions", "tensor", tdiff(q.REC[s][name][sysx], q.REC["clean"][name][sysx]), f"{s} {name}")
            if l == "0" and kind in ("mix", "mlp", "mixh"):
                ck.add("prefix/stored_layer0_all_positions", "tensor", tdiff(q.REC[s][name], q.REC["clean"][name]), f"{s} {name}")
    jobs = []
    for d in donors:
        for rcp, src in ((d, "clean"), ("clean", d)):
            jobs += [(rcp, [(f"{c}@{l}", "system", src, None) for c in ("mix", "mlp") for l in range(n_layers)])]
    zs, _ = q.scan(jobs, 1)
    for (rcp, _), z in zip(jobs, zs):
        ck.add("prefix/system_patch_changes_nothing", "logit", zd(z, q.Z[rcp]), rcp)

    # the eight clean/donor subsets of the fusion updates, in both recipients; off: single injected updates
    subsets = [[l for j, l in enumerate(fusion) if b >> j & 1] for b in range(2 ** len(fusion))]
    jobs, keys = [], []
    for d in donors:
        for direction, rcp, src in (("D<-C", d, "clean"), ("C<-D", "clean", d)):
            for sub in subsets:
                jobs.append((rcp, [(f"fuse@{l}", "V", src, None) for l in sub]))
                keys.append((d, direction, sub))
    zs, pad = q.scan(jobs, B, base)
    ck.add("batch/unpatched_rows_equal_baseline", "logit", pad, "subsets")
    out["fusion_subsets"] = [{"donor": d, "dir": direction, "from_source": sub, **q.read(z)} for (d, direction, sub), z in zip(keys, zs)]
    for (d, direction, sub), z in zip(keys, zs):
        rcp, src = (d, "clean") if direction == "D<-C" else ("clean", d)
        if not sub:
            ck.add("joint_fuse/empty_subset_is_recipient", "logit", zd(z, base[rcp][0]), f"{rcp}<-{src}")
        if sub == fusion:
            ck.add("joint_fuse/full_subset_is_source", "logit", zd(z, base[src][0]), f"{rcp}<-{src}")
    if "off" in q.states:
        inj = {}
        for src in ["clean", *donors]:
            for l in fusion:
                inj[f"off<-{src}|fuse@{l}"] = q.read(q.forward("off", [(0, *q.piece(f"fuse@{l}", "V", src))])[0][0])
                inj[f"{src}<-off|fuse@{l}"] = q.read(q.forward(src, [(0, *q.piece(f"fuse@{l}", "V", "off"))])[0][0])
        out["off_single_update"] = inj
    return out


def timing(q, batches):
    """Seconds per patched pass and peak memory per batch size, on the broad patches of the first donor (D<-C)."""
    jobs = [j for k, j in broad_jobs(q) if k[0] == q.donors[0] and k[1] == "D<-C"]
    out, ref = [], None
    for B in batches:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            q.forward(q.donors[0], rows=B)                               # warm-up of this shape
            torch.cuda.synchronize(); t0 = time.time()
            zs, _ = q.scan(jobs, B)
            torch.cuda.synchronize(); dt = time.time() - t0
        except torch.OutOfMemoryError:
            out.append({"batch": B, "error": "out of memory"})
            torch.cuda.empty_cache()
            break
        zs = torch.stack(zs)
        ref = zs if ref is None else ref
        out.append({"batch": B, "patched_passes": len(jobs), "seconds": dt, "seconds_per_patched_pass": dt / len(jobs),
                    "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "max_logit_difference_from_batch_1": (zs - ref).abs().max().item(),
                    "mean_logit_difference_from_batch_1": (zs - ref).abs().mean().item()})
        print("   timing", json.dumps(out[-1]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--stage", choices=["pilot", "broad"], required=True)
    ap.add_argument("--batch", type=int, default=8, help="rows per forward pass of a scan")
    ap.add_argument("--time-batches", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32], help="pilot: batch sizes timed on the first question")
    ap.add_argument("--split", default="results/explainability/patch_donor/split.json")
    ap.add_argument("--prep", default="results/explainability/forward_conditions", help="folder of donors.json and of the forward-only records")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th video starting at k")
    ap.add_argument("--limit", type=int, help="stop after this many questions (smoke test)")
    ap.add_argument("--rev", default="", help="commit of the code that runs")
    ap.add_argument("--out", default="results/explainability/patch_donor")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    from mvp.fusion.model import ALIGNED, FusionVL
    import transformers

    split = json.load(open(f"{ROOT}/{args.split}"))
    if args.stage == "pilot":
        ids = split["pilot"]["questions"] + [e["question"] for e in split["pilot"]["extra_scenes"].values()]
    else:
        ids = split["broad_scan"]["ids"]
    docs = sample(load_vsibench("full"), 0, [], ids)
    assert len(docs) == len(ids) and all(split["videos"][d["scene_name"]]["partition"] == "discovery" for d in docs)
    videos = sorted({d["video_path"] for d in docs})
    docs = [d for d in docs if videos.index(d["video_path"]) % n == k]
    rel = lambda v: os.path.relpath(v, ROOT)
    donors = json.load(open(f"{ROOT}/{args.prep}/donors.json"))["donors"]
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/pilot.jsonl" if args.stage == "pilot" else f"{out}/broad_shard{k}of{n}.jsonl"
    if args.stage == "pilot" and os.path.exists(path):  # a pilot is one whole run: an earlier one is kept aside
        os.rename(path, f"{path[:-6]}_before_{time.strftime('%Y%m%dT%H%M%S')}.jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    print(f"{args.run}: stage {args.stage}, {len(docs)} questions on {len({d['video_path'] for d in docs})} videos in shard {k}/{n}, "
          f"{len(done)} done, batch {args.batch}", flush=True)

    t0 = time.time()
    ckpt = f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt"
    m = FusionVL.load(ckpt, grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    assert m.vggt is not None and m.arm in ("additive", "xattn_aligned") and not m.text_queries, m.arm
    sites, heads = component_sites(m)
    n_layers = len(m.qwen.model.language_model.layers)
    fusion = sorted(m.pairs)
    config = {"run": args.run, "step": args.step, "checkpoint": rel(os.path.realpath(ckpt)), "checkpoint_sha256": file_sha(ckpt),
              "arm": m.arm, "fusion_after": fusion, "model_config": m.config, "frames": FRAMES, "batch": args.batch,
              "precision": "bfloat16 autocast, option logits in float32", "use_cache": False,
              "attn_implementation": getattr(m.qwen.config, "_attn_implementation", None), "tokenizer": m.processor.tokenizer.name_or_path,
              "gpu": torch.cuda.get_device_name(0), "host": os.uname().nodename, "torch": torch.__version__, "cuda": torch.version.cuda,
              "transformers": transformers.__version__, "code_rev": args.rev, "code_sha256": {f: file_sha(f"{ROOT}/{f}") for f in CODE},
              "split_sha256": file_sha(f"{ROOT}/{args.split}"), "donors_sha256": file_sha(f"{ROOT}/{args.prep}/donors.json"),
              "landmarks": LANDMARKS, "broad_masks": BROAD_MASKS}
    print(f"arm {m.arm}, fusion after layers {fusion}, {config['gpu']} on {config['host']}, attention {config['attn_implementation']}, "
          f"loaded in {time.time() - t0:.0f}s", flush=True)
    json.dump(config, open(f"{out}/{args.stage}_config_shard{k}of{n}.json", "w"), indent=1, default=str)

    if args.stage == "pilot":
        record = sorted(sites) + [f"res@{l}" for l in sorted(set(fusion) | set(LANDMARKS))]
    else:
        record = [f"{c}@{l}" for c in ("mix", "mlp") for l in range(n_layers)] + [f"res@{l}" for l in LANDMARKS] + \
            ([f"fusion@{l}" for l in fusion] if m.arm in ALIGNED else [])
    stored = {}
    if args.stage == "pilot":
        for f in glob.glob(f"{ROOT}/{args.prep}/{args.run}/sample_shard*.jsonl"):
            stored.update({r["id"]: r for r in map(json.loads, open(f)) if r["id"] in ids})

    written, failed = 0, []
    for qi, doc in enumerate(docs):
        if int(doc["id"]) in done or (args.limit and written >= args.limit):
            continue
        t1 = time.time()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        video = doc["video_path"]
        frames, frame_idx = uniform_frames(video, FRAMES)
        vis_in = m.inputs.visual(frames)
        donor_images, donor_frames = {}, {}
        for j, dv in enumerate(donors[rel(video)]):
            fr, donor_frames[f"donor{j + 1}"] = uniform_frames(f"{ROOT}/{dv}", FRAMES)
            d = m.inputs.visual(fr)
            assert torch.equal(d["image_grid_thw"], vis_in["image_grid_thw"]), (video, dv, "token grid differs")
            assert d["vggt_images"].shape == vis_in["vggt_images"].shape, (video, dv, "VGGT input shape differs")
            donor_images[f"donor{j + 1}"] = d["vggt_images"].cuda()
        t_load = time.time() - t1
        q = Question(m, sites, heads, doc, vis_in, donor_images, record, off=args.stage == "pilot")
        q.donor_images = donor_images
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "dataset": doc["dataset"], "video": rel(video), "gt": q.gt,
               "options": list(doc["options"]), "letters": q.letters, "prompt_sha256": hashlib.sha256(q.prompt.encode("utf-8")).hexdigest(),
               "input_ids_sha256": hashlib.sha256(json.dumps(q.ids).encode()).hexdigest(), "n_input_tokens": len(q.ids),
               "grid_thw": vis_in["image_grid_thw"].tolist(), "frame_indices": [int(i) for i in frame_idx],
               "donors": {c: donors[rel(video)][int(c[5:]) - 1] for c in q.donors},
               "donor_frame_indices": {c: [int(i) for i in v] for c, v in donor_frames.items()},
               "n": {s: len(q.S[s]) for s in ("system", "V", "M", "T", "T_wo_last", "last")}, "stage": args.stage, "config": config,
               "one_row": {s: q.read(z) for s, z in q.Z.items()},
               "cache": {"seconds_load_and_preprocess_videos": t_load, "seconds_vision_tower": q.t["vision_tower"],
                         "seconds_geometry_clean_and_donors": q.t["geometry"], "seconds_record_runs": q.t["record_runs"],
                         "record_runs": len(q.states), "stored_sites_per_run": len(record), "stored_gb": q.cached_bytes / 2**30}}
        if args.stage == "pilot":
            mark = lambda v: (v.double().sum().item(), v.double().square().sum().item())
            fp = {(s, nm): mark(v) for s, r in q.REC.items() for nm, v in r.items()}
            ck = Checks()
            rec.update(pilot_checks(q, ck, args.batch, stored.get(int(doc["id"]))))
            for (s, nm), v in fp.items():
                ck.add("sources/unchanged", "hard", float(mark(q.REC[s][nm]) != v), f"{s} {nm}")
            rec["peak_gb_checks"] = torch.cuda.max_memory_allocated() / 2**30
            if written == 0 and args.time_batches:
                rec["timing"] = timing(q, args.time_batches)
            rec["checks"], rec["failed"] = ck.items, ck.failed()
            failed += [(rec["id"], f) for f in rec["failed"]]
            show = f"checks {len(ck.items)}, failed {rec['failed']}, largest logit difference {max(i['max'] for i in ck.items.values() if i['kind'] == 'logit'):.3g}"
        else:
            base = q.baselines(args.batch)
            jobs = broad_jobs(q)
            # all fusion updates at once reproduce the source run, in every batch-size-B scan of every question
            joint = [(("check", f"{rcp}<-{src}", "fuse_all", "V"), (rcp, [(f"fuse@{l}", "V", src, None) for l in fusion]))
                     for d in q.donors for rcp, src in ((d, "clean"), ("clean", d))]
            torch.cuda.synchronize(); t2 = time.time()
            zs, pad = q.scan([j for _, j in jobs + joint], args.batch, base)
            torch.cuda.synchronize(); dt = time.time() - t2
            rec["baseline"] = {s: q.read(z) for s, (z, _) in base.items()}
            rec["rows"] = rows_of(q, jobs, zs[:len(jobs)])
            rec["checks"] = {"rows_of_a_baseline_agree": max(sp for _, sp in base.values()),
                             "baseline_against_one_row": max((z - q.Z[s]).abs().max().item() for s, (z, _) in base.items()),
                             "unpatched_rows_equal_baseline": pad,
                             "joint_fuse": max((z - base[k[1].split("<-")[1]][0]).abs().max().item() for (k, _), z in zip(joint, zs[len(jobs):]))}
            rec["failed"] = sorted(c for c, v in rec["checks"].items() if c != "baseline_against_one_row" and not v <= TOL_LOGIT)
            failed += [(rec["id"], f) for f in rec["failed"]]
            rec["patched_passes"], rec["seconds_scan"], rec["seconds_per_patched_pass"] = len(jobs), dt, dt / (len(jobs) + len(joint))
            show = (f"m clean {rec['baseline']['clean']['m']:+.2f} donors {[round(rec['baseline'][d]['m'], 2) for d in q.donors]} "
                    f"{len(jobs)} patched passes {dt / len(jobs):.3f}s each, checks { {c: f'{v:.2g}' for c, v in rec['checks'].items()} }")
        rec["seconds"], rec["peak_gb"] = time.time() - t1, torch.cuda.max_memory_allocated() / 2**30
        fh.write(json.dumps(rec, default=str) + "\n"); fh.flush()
        written += 1
        print(f"  [{qi + 1}/{len(docs)}] {doc['id']} {doc['question_type'][21:]} gt {q.gt} {show} "
              f"{rec['seconds']:.0f}s (total {time.time() - t0:.0f}s) peak {rec['peak_gb']:.0f} GB, stored {q.cached_bytes / 2**30:.1f} GB", flush=True)
        del q
    fh.close()

    if args.stage == "pilot":
        R = [json.loads(l) for l in open(path)]
        merged = {}
        for r in R:
            for name, it in r["checks"].items():
                mg = merged.setdefault(name, {"kind": it["kind"], "n": 0, "nonzero": 0, "nan": 0, "max": 0.0, "worst": ""})
                mg["n"] += it["n"]; mg["nonzero"] += it["nonzero"]; mg["nan"] += it["nan"]
                if it["max"] >= mg["max"]:
                    mg["max"], mg["worst"] = it["max"], f"{r['id']}: {it['worst']}"
        bad = sorted({(r["id"], f) for r in R for f in r["failed"]})
        summary = {"run": args.run, "questions": [r["id"] for r in R], "tolerance": {"hard": 0, "logit": TOL_LOGIT, "tensor": TOL_TENSOR},
                   "passed": not bad and len(R) == len(ids), "failed": bad, "checks": merged, "timing": next((r["timing"] for r in R if "timing" in r), None),
                   "cache": {r["id"]: r["cache"] for r in R}, "seconds_per_question": {r["id"]: r["seconds"] for r in R},
                   "peak_gb_checks": max(r["peak_gb_checks"] for r in R), "gpu": config["gpu"], "host": config["host"], "code_rev": args.rev}
        json.dump(summary, open(f"{out}/pilot_summary.json", "w"), indent=1)
        for name, it in sorted(merged.items()):
            print(f"  {name:48s} {it['kind']:6s} n {it['n']:5d} nonzero {it['nonzero']:5d} nan {it['nan']} max {it['max']:.3g}  {it['worst'] if it['max'] or it['nan'] else ''}", flush=True)
        print("PILOT", "PASSED" if summary["passed"] else f"FAILED: {bad} ({len(R)} of {len(ids)} questions)", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
