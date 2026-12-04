"""Module-by-token-by-layer activation patching for the three contrasts of the donor-patching study (the figure of
Golovanevsky et al., What Do VLMs NOTICE?, for one model with VGGT fusion). VSI-Bench relative-direction questions,
32 frames, the evaluation protocol. No training. The hooks are those of patch_donor.py, whose pilot checks them.

A case is two or more runs of one model that differ in one input only (--contrast):
  C             the VGGT donor intervention. One question; run "clean" has the geometry of the video itself, run
                "donor k" the geometry of the k-th donor video (donors.json). Frames, prompt and weights are equal.
                Directions donor k <- clean and clean <- donor k, k = 1, 2, 3.
  A             the semantic text intervention. One video with its own geometry; run "a" asks question 1 of a reviewed
                swap pair, run "b" its partner (anchor and facing exchanged), presented with the option list of
                question 1 (contrasts.json of contrast_prep.py). The Qwen vision features and the geometry of run "a"
                are reused in run "b", so nothing before the first changed word can differ.
  B_reflection  the semantic video intervention on whole-video reflections. One question; run "a" sees the video, run
                "b" the same frames mirrored left-right, with the Qwen vision features and VGGT recomputed on the
                mirrored frames. The answer of run "b" is the one the geometry gives (contrasts.json).
  B_natural     the semantic video intervention on two benchmark videos with one question text and different answers
                (contrasts.json); only the pairs whose review column in the review sheet says "ok".
Directions are written recipient <- source.

A patched pass is the recipient run with the output of one module, at one row of prompt positions, overwritten with the
values of the source run at the corresponding positions; everything after it is computed. Every pass stores the logit
of every option letter at the last prompt position t (float32); scores are formed afterwards (forward passes of one
shape: the baselines are computed with --batch rows as well).

Modules (columns)
  mix@l    output of the token mixer of decoder layer l before the residual addition (softmax attention in layers
           3, 7, 11, 15, 19, 23, Gated DeltaNet in the other 18)
  mlp@l    output of the MLP of decoder layer l before the residual addition
  fuse@l   the update that the fusion adds at the visual tokens after decoder layer l (visual rows only: V, V_mirror
           and the object rows)

Rows. Disjoint, and together every position after the system prompt:
  V                the visual tokens, matched by index in the token grid (a location in the grid, not an object)
  M                the frame markers between the frames
  video_boundary   the <|vision_end|> after the last visual token
  anchor, facing, target
                   the three object mentions of the question ("standing by the <anchor> and facing the <facing>, is the
                   <target> to ..."); role slots: in contrast A the anchor slot of the recipient receives the anchor slot
                   of the source, which names the other object
  question_rest    the question without the three mentions
  options_header   "Options:" and its line break
  option_<name>    the line of a named answer: "ref" (C: the benchmark answer), "a" and "b" (A and B: the correct answer
                   of run a and of run b, in the one option list of the case)
  option_other     the other option lines
  tail_wo_last     the instruction without t
  last             t
Overlapping aggregates, kept apart from the partition: question (the whole question), options (all option lines).
B_reflection only: V_mirror, the visual tokens matched by mirrored index: the cell (frame, row, column) of the recipient
receives the cell (frame, row, width - 1 - column) of the source, which shows the same part of the room.
Object rows (--object-rows; C and B_reflection). c_i is the fraction of visual token i covered by the SAM 3 mask of
the question's target object (the <target> of the question), area-pooled to the token grid of the unmirrored video
(--masks, the file object_attention uses; the masks depend only on the frames). Indices are those of the unmirrored
video; in the mirrored run of B_reflection each set is mirrored left-right, so it covers the same part of the room.
  V_target   the visual tokens with c_i > 0 (every token the mask touches)
  V_random   in every frame with a target token, as many tokens as V_target has in that frame, drawn without
             replacement from the frame's tokens with c_i = 0 (numpy default_rng seeded with the first 16 hex digits
             of sha256("<split date>|V_random|<case>")); fewer when the frame has too few, recorded as "shortfall"
  V_rest     the visual tokens with c_i = 0 (V without V_target)
A recipient token receives the source token at the same index (C) or at the mirrored index (B_reflection), as in
V_mirror.

A row is patched when recipient and source have the same number of positions in it and, outside the role slots and the
visual tokens, the same tokens there; V needs equal token grids. Otherwise it is listed under "skipped" with the reason
(e.g. the two objects of a swap pair have different numbers of tokens: the role slots and the whole question are
skipped, the other rows are matched in order).

Cells that are not run
  no-op    the stored values of source and recipient at the cell are exactly equal, so the patched pass is the
           recipient's own pass; or the row lies before the first position at which the inputs of the two runs differ
           and the stored values agree within TOL_TENSOR (contrast A: the video and the words before the first changed
           one; checked on the stored activations of every case). Listed under "noop" with the measured difference.
  n/a      fuse@l outside the visual tokens; a skipped row.

Checks of every case (logit differences; a failure is printed, kept in the record and gives exit code 1):
  rows_of_a_baseline_agree, unpatched_rows_equal_baseline   as in patch_donor.py
  whole_state      the residual state after layer 11 replaced at every position gives the source's logits (cases whose
                   prompts have equal length)
  joint_fuse       C: all fusion updates replaced at once give the source's logits
  prefix           a row before the first differing input whose stored values disagree by more than TOL_TENSOR

  python -m mvp.mechanistic_interpretability.activation_patching.patch_contrast --run 2B_v10_xa3_qknu_s0 --contrast C --shard 0/3 --rev $(git rev-parse HEAD)
"""
import argparse, csv, hashlib, json, os, re, sys, time, types
sys.path.insert(0, "src")
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.explain import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample
from mvp.mechanistic_interpretability.activation_patching.patch_donor import ALL, FRAMES, TOL_LOGIT, TOL_TENSOR, Hooks, file_sha, tdiff
from mvp.mechanistic_interpretability.activation_patching.patch_modules import component_sites, position_masks

BEFORE = ["V", "M", "video_boundary", "anchor", "facing", "target", "question_rest", "options_header"]
AFTER = ["option_other", "tail_wo_last", "last"]
AGGREGATE = ["question", "options"]
SLOTS = ["anchor", "facing"]                # rows whose tokens differ between the runs of contrast A by design
STATE = 11                                  # the layer of the whole-state check
OBJECT_ROWS = ["V_target", "V_random", "V_rest"]
VISUAL = ["V", "V_mirror"] + OBJECT_ROWS
CODE = ["src/mvp/mechanistic_interpretability/activation_patching/patch_contrast.py", "src/mvp/mechanistic_interpretability/activation_patching/patch_donor.py", "src/mvp/mechanistic_interpretability/activation_patching/patch_modules.py",
        "src/mvp/mechanistic_interpretability/activation_patching/patch_tokens.py", "src/mvp/mechanistic_interpretability/activation_patching/contrast_prep.py", "src/mvp/mechanistic_interpretability/activation_patching/split_prep.py",
        "src/mvp/fusion/model.py", "src/mvp/fusion/inputs.py", "src/mvp/benchmarks/vsibench.py"]
sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()


def repeats(tok, ids, S):
    """Later mentions of the anchor and facing objects in the question, after the target (the easy questions end in
    "... to the left or the right of the <facing>?"): {role: positions}, the tokens checked to spell the object."""
    q = S["question"]
    after = [i for i in q if i > max(S["target"])]
    pieces = [tok.decode([ids[i]]) for i in after]
    text = "".join(pieces)
    off = [0]
    for p in pieces:
        off.append(off[-1] + len(p))
    out = {}
    for role in ("anchor", "facing"):
        word = tok.decode([ids[i] for i in S[role]]).strip()
        for mt in re.finditer(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", text):
            a, b = mt.span()
            pos = [after[k] for k in range(len(after)) if off[k] < b and off[k + 1] > a]
            assert "".join(tok.decode([ids[i]]) for i in pos).strip() == word, (role, word, [tok.decode([ids[i]]) for i in pos])
            out.setdefault(role, []).extend(pos)
    assert not set(out.get("anchor", [])) & set(out.get("facing", [])), "a token mentions both objects"
    return out


def prompt_rows(tok, ids, doc, image_token_id, answers):
    """{row: positions} of one prompt. answers: {name: letter}, the named option lines."""
    S = position_masks(tok, ids, doc, image_token_id)
    letters = [o.strip()[0] for o in doc["options"]]
    lines = [list(range(a, b + 1)) for a, b in zip(S["letters"], S["opt_end"])]
    assert sorted(sum(lines, [])) == sorted(S["options"]) and len(lines) == len(letters)
    R = {k: list(S[k]) for k in ["system", "V", "M", "video_boundary", "anchor", "facing", "target", "options_header",
                                 "tail_wo_last", "last", "question", "options"]}
    for role, more in repeats(tok, ids, S).items():                      # later mentions of a role belong to its row
        R[role] = sorted(R[role] + more)
    objects = set(R["anchor"]) | set(R["facing"]) | set(R["target"])
    R["question_rest"] = [i for i in S["question"] if i not in objects]
    assert len(set(answers.values())) == len(answers) and set(answers.values()) <= set(letters), (answers, letters)
    for name, a in answers.items():
        R[f"option_{name}"] = lines[letters.index(a)]
    R["option_other"] = sorted(i for a, line in zip(letters, lines) if a not in answers.values() for i in line)
    disjoint = BEFORE + [f"option_{name}" for name in answers] + AFTER
    assert sorted(sum((R[r] for r in disjoint), R["system"])) == list(range(len(ids))), "the rows must cover the prompt exactly once"
    return R, disjoint


def mirror_index(grid, merge, n_visual):
    """For every visual token (frame by frame, cells in row-major order) the index of the cell mirrored left-right."""
    out, start = [], 0
    for _, h, w in grid.tolist():
        hh, ww = h // merge, w // merge
        cell = torch.arange(hh * ww).reshape(hh, ww)
        out.append(start + cell.flip(1).reshape(-1))
        start += hh * ww
    assert start == n_visual, (start, n_visual)
    return torch.cat(out)


class Case:
    """The runs of one case: their inputs, kept geometry, rows and stored values, and the forward passes over them."""

    def __init__(self, m, sites, record, answers, rows_extra=()):
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        from mvp.fusion.model import ALIGNED
        self.m, self.sites, self.record, self.answers, self.pooled = m, sites, list(record), answers, BaseModelOutputWithPooling
        self.aligned, self.fusion = m.arm in ALIGNED, sorted(m.pairs)
        self.runs, self.Z, self.REC, self._inputs, self.t = {}, {}, {}, {}, {"vision_tower": 0.0, "geometry": 0.0, "record_runs": 0.0}
        self.rows_extra = list(rows_extra)
        self.mirror, self.objinfo = False, None

    def add(self, name, doc, vis_in=None, like=None, vggt_images=None):
        """A run. vis_in: the video (inputs.visual of its frames). like: a run whose Qwen vision features are reused;
        its geometry is reused too unless vggt_images gives another VGGT input."""
        m, tok = self.m, self.m.processor.tokenizer
        r = types.SimpleNamespace(name=name, doc=doc, prompt=build_prompt(doc))
        src = self.runs[like] if like else None
        r.grid = src.grid if src else vis_in["image_grid_thw"]
        text = {k: v.cuda() for k, v in m.inputs.text([r.prompt], r.grid, padding_side="left").items()}
        if src is None:
            r.batch = {**{k: v.cuda() for k, v in vis_in.items()}, **text}
            t0 = time.time()
            r.base = m.llm_inputs(r.batch)                               # the Qwen vision tower, once per video
            torch.cuda.synchronize(); self.t["vision_tower"] += time.time() - t0
        else:
            r.batch = {**src.batch, **text}
            r.base = {**src.base, **{k: text[k] for k in ("input_ids", "attention_mask", "mm_token_type_ids")}}
        r.ids = r.batch["input_ids"][0].tolist()
        if src is not None and vggt_images is None:
            r.G = src.G
        else:
            t0 = time.time()
            m._geo = None
            m.set_geometry(r.batch if vggt_images is None else {**r.batch, "vggt_images": vggt_images})
            r.G = (m._geo, m._pts, m._pos)
            m._geo = None
            torch.cuda.synchronize(); self.t["geometry"] += time.time() - t0
        r.S, r.disjoint = prompt_rows(tok, r.ids, doc, m.inputs.image_token_id, self.answers)
        r.IX = {s: torch.tensor(v, dtype=torch.long, device="cuda") for s, v in r.S.items()}
        r.letters = [o.strip()[0] for o in doc["options"]]
        if not self.runs:
            self.letters = r.letters
            self.W = m.qwen.lm_head.weight[[tok(a, add_special_tokens=False).input_ids[0] for a in self.letters]].float()
            self.disjoint = r.disjoint
        assert r.letters == self.letters and r.disjoint == self.disjoint, "the runs of a case share one option list"
        self.runs[name] = r
        t0 = time.time()
        z, hk = self.forward(name, record=self.record)
        assert set(hk.rec) == set(self.record), set(hk.rec) ^ set(self.record)
        self.Z[name], self.REC[name] = z[0], hk.rec
        torch.cuda.synchronize(); self.t["record_runs"] += time.time() - t0
        return r

    def object_rows(self, cov, frame_of_cell, seed, flipped, mirror):
        """Add V_target, V_random and V_rest to every run (module docstring). cov, frame_of_cell: per visual token of the
        unmirrored video; flipped: the runs that see the mirrored frames; mirror: source tokens at the mirrored index."""
        import numpy as np
        r0 = next(iter(self.runs.values()))
        n, mg = len(r0.S["V"]), self.m.inputs.merge
        cells = [(h // mg) * (w // mg) for _, h, w in r0.grid.tolist()]
        assert len(cov) == len(frame_of_cell) == n == sum(cells), (len(cov), len(frame_of_cell), n, sum(cells))
        assert np.array_equal(np.bincount(frame_of_cell, minlength=len(cells)), cells), "the masks were pooled on another grid"
        tgt, rest = np.flatnonzero(cov > 0), np.flatnonzero(cov == 0)
        assert len(tgt) > 0, "the target is not detected in any frame"
        rng, rnd, short = np.random.default_rng(int(seed[:16], 16)), [], {}
        for f in np.unique(frame_of_cell[tgt]):
            k, cand = int((frame_of_cell[tgt] == f).sum()), rest[frame_of_cell[rest] == f]
            take = min(k, len(cand))
            if take < k:
                short[int(f)] = k - take
            rnd += rng.choice(cand, take, replace=False).tolist()
        loc = {"V_target": tgt.tolist(), "V_random": sorted(rnd), "V_rest": rest.tolist()}
        assert sorted(loc["V_target"] + loc["V_rest"]) == list(range(n)), "V_target and V_rest must partition V"
        assert set(loc["V_random"]) <= set(loc["V_rest"]) and len(set(rnd)) == len(rnd)
        assert all(int((frame_of_cell[rnd] == f).sum()) + short.get(int(f), 0) == int((frame_of_cell[tgt] == f).sum())
                   for f in np.unique(frame_of_cell[tgt])), "V_random must match V_target frame by frame"
        mi = mirror_index(r0.grid, mg, n).tolist()
        for name, r in self.runs.items():
            assert torch.equal(r.grid, r0.grid), "token grids differ"
            r.VL = {row: sorted(mi[i] for i in v) if name in flipped else list(v) for row, v in loc.items()}
            for row, v in r.VL.items():
                r.S[row] = [r.S["V"][i] for i in v]
                r.IX[row] = torch.tensor(r.S[row], dtype=torch.long, device="cuda")
        self.mirror = mirror
        self.objinfo = {"threshold": "c > 0", "n": {row: len(v) for row, v in loc.items()}, "seed_sha256": seed,
                        "frames": sorted(int(f) for f in np.unique(frame_of_cell[tgt])), "shortfall": short,
                        "coverage_sum": float(cov.sum()), "flipped": sorted(flipped), "mirror": mirror}

    @property
    def cached_bytes(self):
        seen, total = set(), 0
        for vs in [r.values() for r in self.REC.values()] + [run.G[0].values() for run in self.runs.values()]:
            for v in vs:
                if id(v) not in seen:
                    seen.add(id(v)); total += v.numel() * v.element_size()
        return total

    def inputs(self, name, B):
        if (name, B) not in self._inputs:
            b = self.runs[name].base
            pooled = tuple(b["mm_encoder_outputs"]["image"].pooler_output)
            self._inputs = {(name, B): dict(input_ids=b["input_ids"].repeat(B, 1), attention_mask=b["attention_mask"].repeat(B, 1),
                                            mm_token_type_ids=b["mm_token_type_ids"].repeat(B, 1), image_grid_thw=b["image_grid_thw"].repeat(B, 1),
                                            mm_encoder_outputs={"image": self.pooled(pooler_output=pooled * B)})}
        return self._inputs[(name, B)]

    def forward(self, name, patch=(), rows=1, record=()):
        """One forward pass of `rows` rows of the run `name`: the option logits [rows, options] (float32, cpu), the hooks."""
        m, r = self.m, self.runs[name]
        m._geo, m._pts, m._pos = r.G
        try:
            with Hooks(m, self.sites, record, patch) as hk, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(**self.inputs(name, rows), use_cache=False).last_hidden_state
        finally:
            m._geo = None
        assert hk.used == len(patch), (hk.used, len(patch))
        assert hs.shape[0] == rows and hs.shape[1] == len(r.ids)
        return (hs[:, -1].float() @ self.W.T).cpu(), hk

    def baselines(self, B):
        out = {}
        for s in self.runs:
            z = self.forward(s, rows=B)[0]
            out[s] = (z[0], (z - z[0]).abs().max().item())
        return out

    def first_difference(self, rcp, src):
        """The first prompt position at which the inputs of two runs differ, or None when only the geometry differs."""
        a, b = self.runs[rcp], self.runs[src]
        if a.base["mm_encoder_outputs"] is not b.base["mm_encoder_outputs"]:
            return min(a.S["V"][0], b.S["V"][0])                         # another video
        if a.ids != b.ids:
            return next((i for i, (x, y) in enumerate(zip(a.ids, b.ids)) if x != y), min(len(a.ids), len(b.ids)))
        return None

    def align(self, row, rcp, src):
        """(recipient positions, source positions) of a row, or (None, reason)."""
        a, b = self.runs[rcp], self.runs[src]
        if row in OBJECT_ROWS:                                           # recipient token i <- source token i (C) or mirror(i)
            if not torch.equal(a.grid, b.grid):
                return None, "token grids differ"
            mi = mirror_index(b.grid, self.m.inputs.merge, len(b.S["V"])).tolist() if self.mirror else None
            la = a.VL[row]
            if not la:
                return None, "no position"
            return ([a.S["V"][i] for i in la], [b.S["V"][mi[i] if mi else i] for i in la]), ""
        base = "V" if row == "V_mirror" else row
        pa, pb = a.S[base], b.S[base]
        if not pa or not pb:
            return None, "no position"
        if base == "V":
            if not torch.equal(a.grid, b.grid):
                return None, "token grids differ"
            if row == "V_mirror":
                pb = [pb[i] for i in mirror_index(b.grid, self.m.inputs.merge, len(pb)).tolist()]
            return (pa, pb), ""
        if len(pa) != len(pb):
            return None, f"{len(pa)} and {len(pb)} positions"
        if row in AGGREGATE or row == "question_rest":                   # rows around the role slots: the slots themselves must match
            for s in SLOTS:
                if len(a.S[s]) != len(b.S[s]):
                    if row == "question":
                        return None, f"{s} has {len(a.S[s])} and {len(b.S[s])} positions"
        slots_a = {i for s in SLOTS for i in a.S[s]}
        if row not in SLOTS and any(a.ids[i] != b.ids[j] for i, j in zip(pa, pb) if i not in slots_a):
            return None, "tokens differ"
        return (pa, pb), ""

    def update(self, src, l):
        """The update of the run `src` at its visual tokens after decoder layer l [visual tokens, D]."""
        return self.REC[src][f"fusion@{l}"] if self.aligned else self.runs[src].G[0][str(l)]

    def cell(self, site, row, rcp, src, pos):
        """One patch without its batch row, and the largest absolute difference of source and recipient values there."""
        pa, pb = (torch.tensor(p, dtype=torch.long, device="cuda") for p in pos)
        kind, l = site.split("@")
        if kind == "fuse":
            va = self.update(rcp, int(l))[torch.searchsorted(self.runs[rcp].IX["V"], pa)]
            vb = self.update(src, int(l))[torch.searchsorted(self.runs[src].IX["V"], pb)]
        else:
            va, vb = self.REC[rcp][site][pa], self.REC[src][site][pb]
        return (site, pa, ALL, vb), (va.float() - vb.float()).abs().max().item(), tdiff(va, vb)

    def plan(self, directions, rows):
        """Every cell of the case: jobs to run, cells that are no-ops, rows that are skipped."""
        n_layers = len(self.m.qwen.model.language_model.layers)
        jobs, noop, skipped, bad = [], [], {}, []
        for rcp, src in directions:
            tag, first = f"{rcp}<-{src}", self.first_difference(rcp, src)
            for row in rows:
                pos, why = self.align(row, rcp, src)
                if pos is None:
                    skipped.setdefault(tag, {})[row] = why
                    continue
                prefix = first is not None and max(pos[0]) < first and pos[0] == pos[1]
                sites = [f"{c}@{l}" for l in range(n_layers) for c in ("mix", "mlp")]
                if row in VISUAL:
                    sites += [f"fuse@{l}" for l in self.fusion]
                for site in sites:
                    piece, d, dn = self.cell(site, row, rcp, src, pos)
                    if d == 0 or (prefix and dn <= TOL_TENSOR):
                        noop.append({"dir": tag, "site": site, "row": row, "why": "equal" if d == 0 else "prefix", "difference": dn})
                        continue
                    if prefix:
                        bad.append({"dir": tag, "site": site, "row": row, "difference": dn})
                    jobs.append(((tag, site, row), (rcp, [piece])))
        return jobs, noop, skipped, bad

    def scan(self, jobs, B, base=None):
        """jobs: [(recipient run, [patch without its row])], run in full batches of B rows per recipient. Returns the
        option logits per job and the largest difference of an unpatched filler row from the recipient's baseline."""
        out, pad = [None] * len(jobs), 0.0
        for s in self.runs:
            mine = [i for i, (r, _) in enumerate(jobs) if r == s]
            for a in range(0, len(mine), B):
                chunk = mine[a:a + B]
                patch = [(row, *p) for row, i in enumerate(chunk) for p in jobs[i][1]]
                z = self.forward(s, patch, rows=B)[0]
                for row, i in enumerate(chunk):
                    out[i] = z[row]
                if base is not None and len(chunk) < B:
                    pad = max(pad, (z[len(chunk):] - base[s][0]).abs().max().item())
        return out, pad

    def read(self, z):
        return {"z": [round(v, 5) for v in z.tolist()], "pick": self.letters[int(z.argmax())]}


def cases_of(args, split, by_id, donors, rel):
    """The cases of one contrast in the discovery partition: [(key, video path of run a, spec)]."""
    out_dir = f"{ROOT}/{args.out}"
    part = {v: r["partition"] for v, r in split["videos"].items()}
    path = lambda d: d["video_path"]
    if args.contrast == "C":
        return [(str(i), path(by_id[i]), {"doc": by_id[i]}) for i in split["broad_scan"]["ids"]]
    con = json.load(open(f"{out_dir}/contrasts.json"))
    assert con["inputs"]["split_sha256"] == file_sha(f"{ROOT}/{args.split}"), "contrasts.json was written for another split"
    if args.contrast == "A":
        chosen, cases = set(con["A"]["discovery"]["pairs"]), []
        for c in con["A"]["cases"]:
            if c["pair"] not in chosen:
                continue
            d1 = by_id[c["id_1"]]
            d2 = {**by_id[c["id_2"]], "options": c["options"], "ground_truth": c["gt_2"]}
            assert sha(build_prompt(d1)) == c["prompt_sha256_1"] and sha(build_prompt(d2)) == c["prompt_sha256_2"], c["pair"]
            assert part[d1["scene_name"]] == "discovery" and path(d1) == path(d2)
            cases.append((f"pair{c['pair']}", path(d1), {"a": d1, "b": d2, "manifest": c}))
        return cases
    if args.contrast == "B_reflection":
        chosen, cases = set(con["B_reflection"]["discovery"]["ids"]), []
        for c in con["B_reflection"]["cases"]:
            if c["id"] not in chosen:
                continue
            d = by_id[c["id"]]
            assert sha(build_prompt(d)) == c["prompt_sha256"] and str(d["ground_truth"]).strip()[0] == c["gt"] and part[d["scene_name"]] == "discovery"
            cases.append((str(c["id"]), path(d), {"a": d, "b": {**d, "ground_truth": c["gt_mirrored"]}, "manifest": c}))
        return cases
    ok = {(int(r["id_1"]), int(r["id_2"])) for r in csv.DictReader(open(f"{out_dir}/{args.review}")) if r["review"].strip().lower() == "ok"}
    cases = []
    for c in con["B_natural"]["cases"]:
        if c["partition"] != "discovery" or not c["selected"] or (c["id_1"], c["id_2"]) not in ok:
            continue
        d1 = by_id[c["id_1"]]
        d2 = {**by_id[c["id_2"]], "options": c["options"], "ground_truth": c["gt_2"]}
        assert sha(build_prompt(d1)) == c["prompt_sha256_1"] and sha(build_prompt(d2)) == c["prompt_sha256_2"]
        cases.append((f"{c['id_1']}_{c['id_2']}", path(d1), {"a": d1, "b": d2, "manifest": c}))
    return cases


def add_object_rows(args, q, doc, key, flipped, mirror):
    """The object rows of a case when --object-rows is given (module docstring); returns the row names."""
    if not args.object_rows:
        return []
    import numpy as np
    from mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects import OBJECTS
    target = OBJECTS.search(doc["question"]).group(3)
    f = f"{ROOT}/{args.masks}/{doc['id']}_masks.npz"
    z = np.load(f)
    assert target in z, (doc["id"], target, list(z.keys()))
    q.object_rows(z[target].astype(np.float64), z["frame_of_cell"], sha(f"{args.date}|V_random|{key}"), flipped, mirror)
    q.objinfo.update(target=target, masks=os.path.relpath(f, ROOT), masks_sha256=file_sha(f))
    return list(OBJECT_ROWS)


def build(args, m, sites, record, spec, donors, rel):
    """The runs of one case: (case, directions, rows, description of the runs)."""
    from PIL import Image
    letter = lambda d: str(d["ground_truth"]).strip()[0]
    visual = lambda video, flip=False: m.inputs.visual([f.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else f
                                                        for f in uniform_frames(video, FRAMES)[0]])
    if args.contrast == "C":
        doc = spec["doc"]
        q = Case(m, sites, record, {"ref": letter(doc)})
        vis_in = visual(doc["video_path"])
        q.add("clean", doc, vis_in)
        names = donors[rel(doc["video_path"])]
        for j, dv in enumerate(names):
            d = visual(f"{ROOT}/{dv}")
            assert torch.equal(d["image_grid_thw"], vis_in["image_grid_thw"]) and d["vggt_images"].shape == vis_in["vggt_images"].shape, (dv, "grid differs")
            q.add(f"donor{j + 1}", doc, like="clean", vggt_images=d["vggt_images"].cuda())
        directions = [x for j in range(len(names)) for x in ((f"donor{j + 1}", "clean"), ("clean", f"donor{j + 1}"))]
        extra = add_object_rows(args, q, doc, str(doc["id"]), flipped=set(), mirror=False)
        info = {"clean": {"id": int(doc["id"]), "video": rel(doc["video_path"]), "gt": letter(doc)},
                **{f"donor{j + 1}": {"id": int(doc["id"]), "video": rel(doc["video_path"]), "gt": letter(doc), "vggt_video": dv} for j, dv in enumerate(names)}}
        return q, directions, q.disjoint + extra + AGGREGATE, info
    a, b = spec["a"], spec["b"]
    answers = {"a": letter(a), "b": letter(b)} if letter(a) != letter(b) else {"a": letter(a)}
    extra = ["V_mirror"] if args.contrast == "B_reflection" else []
    q = Case(m, sites, record, answers)
    q.add("a", a, visual(a["video_path"]))
    if args.contrast == "A":
        q.add("b", b, like="a")
    else:
        q.add("b", b, visual(b["video_path"], flip=args.contrast == "B_reflection"))
    info = {n: {"id": int(d["id"]), "video": rel(d["video_path"]), "gt": letter(d), "options": list(d["options"]),
                "mirrored": args.contrast == "B_reflection" and n == "b"} for n, d in (("a", a), ("b", b))}
    if args.object_rows:
        assert args.contrast == "B_reflection", "object rows are defined for C and B_reflection"
        extra += add_object_rows(args, q, a, str(a["id"]), flipped={"b"}, mirror=True)
    return q, [("b", "a"), ("a", "b")], q.disjoint + extra + AGGREGATE, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--contrast", choices=["C", "A", "B_reflection", "B_natural"], required=True)
    ap.add_argument("--batch", type=int, default=8, help="rows per forward pass")
    ap.add_argument("--split", default="results/explainability/patch_donor/split.json")
    ap.add_argument("--prep", default="results/explainability/forward_conditions", help="folder of donors.json")
    ap.add_argument("--review", default="contrast_b_natural_review.csv", help="B_natural: the review sheet, in --out")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th video starting at k")
    ap.add_argument("--limit", type=int, help="stop after this many cases (smoke test)")
    ap.add_argument("--rows", nargs="*", help="only these rows (a smoke test, or the object rows with V_mirror)")
    ap.add_argument("--suffix", default="", help="added to the output file names (smoke tests)")
    ap.add_argument("--rev", default="", help="commit of the code that runs")
    ap.add_argument("--out", default="results/explainability/patch_donor")
    ap.add_argument("--object-rows", action="store_true", help="add V_target, V_random, V_rest (C and B_reflection)")
    ap.add_argument("--masks", default="results/explainability/detail_v10/2B_v10_xa3_qknu_s0", help="folder of <id>_masks.npz")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    from mvp.fusion.model import ALIGNED, FusionVL
    import transformers

    split = json.load(open(f"{ROOT}/{args.split}"))
    args.date = split["date"]
    rel = lambda v: os.path.relpath(v, ROOT)
    donors = json.load(open(f"{ROOT}/{args.prep}/donors.json"))["donors"]
    df = load_vsibench("full")
    by_id = {int(d["id"]): d for d in df[df["question_type"].str.startswith("object_rel_direction")].to_dict("records")}
    cases = cases_of(args, split, by_id, donors, rel)
    videos = sorted({v for _, v, _ in cases})
    cases = [c for c in sorted(cases, key=lambda c: (c[1], c[0])) if videos.index(c[1]) % n == k]
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/fine_{args.contrast}{args.suffix}_shard{k}of{n}.jsonl"
    done = {json.loads(l)["case"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    print(f"{args.run}: contrast {args.contrast}, {len(cases)} cases on {len({v for _, v, _ in cases})} videos in shard {k}/{n}, "
          f"{len(done)} done, batch {args.batch}", flush=True)

    t0 = time.time()
    ckpt = f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt"
    m = FusionVL.load(ckpt, grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    assert m.vggt is not None and m.arm in ("additive", "xattn_aligned") and not m.text_queries, m.arm
    sites, _ = component_sites(m)
    n_layers, fusion = len(m.qwen.model.language_model.layers), sorted(m.pairs)
    record = [f"{c}@{l}" for c in ("mix", "mlp") for l in range(n_layers)] + [f"res@{STATE}"] + \
        ([f"fusion@{l}" for l in fusion] if m.arm in ALIGNED else [])
    config = {"run": args.run, "step": args.step, "checkpoint": rel(os.path.realpath(ckpt)), "checkpoint_sha256": file_sha(ckpt),
              "contrast": args.contrast, "arm": m.arm, "fusion_after": fusion, "model_config": m.config, "frames": FRAMES, "batch": args.batch,
              "precision": "bfloat16 autocast, option logits in float32", "use_cache": False,
              "attn_implementation": getattr(m.qwen.config, "_attn_implementation", None), "tokenizer": m.processor.tokenizer.name_or_path,
              "gpu": torch.cuda.get_device_name(0), "host": os.uname().nodename, "torch": torch.__version__, "cuda": torch.version.cuda,
              "transformers": transformers.__version__, "code_rev": args.rev, "code_sha256": {f: file_sha(f"{ROOT}/{f}") for f in CODE},
              "split_sha256": file_sha(f"{ROOT}/{args.split}"), "donors_sha256": file_sha(f"{ROOT}/{args.prep}/donors.json"),
              "contrasts_sha256": file_sha(f"{ROOT}/{args.out}/contrasts.json") if args.contrast != "C" else None,
              "tolerance": {"logit": TOL_LOGIT, "tensor": TOL_TENSOR}, "whole_state_layer": STATE,
              "object_rows": args.object_rows, "masks": args.masks if args.object_rows else None}
    print(f"arm {m.arm}, fusion after layers {fusion}, {config['gpu']} on {config['host']}, loaded in {time.time() - t0:.0f}s", flush=True)
    json.dump(config, open(f"{out}/fine_{args.contrast}{args.suffix}_config_shard{k}of{n}.json", "w"), indent=1, default=str)

    written, failed = 0, []
    for ci, (key, video, spec) in enumerate(cases):
        if key in done or (args.limit and written >= args.limit):
            continue
        t1 = time.time()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        q, directions, rows, info = build(args, m, sites, record, spec, donors, rel)
        if args.rows:
            rows = [r for r in rows if r in args.rows]
        for name, r in q.runs.items():
            info[name].update(prompt_sha256=sha(r.prompt), input_ids_sha256=sha(json.dumps(r.ids)), n_input_tokens=len(r.ids),
                              grid_thw=r.grid.tolist(), n={row: len(r.S[row]) for row in ["system", *rows] if row in r.S})
        base = q.baselines(args.batch)
        jobs, noop, skipped, bad = q.plan(directions, rows)
        checks = [(rcp, [(f"res@{STATE}", torch.arange(len(q.runs[rcp].ids), device="cuda"), ALL, q.REC[src][f"res@{STATE}"])])
                  for rcp, src in directions if len(q.runs[rcp].ids) == len(q.runs[src].ids)]
        whole = [f"{rcp}<-{src}" for rcp, src in directions if len(q.runs[rcp].ids) == len(q.runs[src].ids)]
        joint = [(rcp, [(f"fuse@{l}", q.runs[rcp].IX["V"], ALL, q.update(src, l)) for l in fusion]) for rcp, src in directions] if args.contrast == "C" else []
        torch.cuda.synchronize(); t2 = time.time()
        zs, pad = q.scan([j for _, j in jobs] + checks + joint, args.batch, base)
        torch.cuda.synchronize(); dt = time.time() - t2
        z_whole, z_joint = zs[len(jobs):len(jobs) + len(checks)], zs[len(jobs) + len(checks):]
        src_of = lambda tag: tag.split("<-")[1]
        ck = {"rows_of_a_baseline_agree": max(sp for _, sp in base.values()),
              "baseline_against_one_row": max((z - q.Z[s]).abs().max().item() for s, (z, _) in base.items()),
              "unpatched_rows_equal_baseline": pad,
              "whole_state": max([(z - base[src_of(tag)][0]).abs().max().item() for tag, z in zip(whole, z_whole)], default=0.0),
              "joint_fuse": max([(z - base[src][0]).abs().max().item() for (_, src), z in zip(directions, z_joint)], default=0.0),
              "prefix": max([b["difference"] for b in bad], default=0.0)}
        tol = {"prefix": TOL_TENSOR}
        bad_checks = sorted(c for c, v in ck.items() if c != "baseline_against_one_row" and not v <= tol.get(c, TOL_LOGIT))
        failed += [(key, c) for c in bad_checks]
        rec = {"case": key, "contrast": args.contrast, "video": rel(video), "runs": info, "letters": q.letters, "answers": q.answers,
               "directions": [f"{r}<-{s}" for r, s in directions], "rows": rows, "disjoint": q.disjoint,
               "manifest": spec.get("manifest"), "config": config, "object_rows": q.objinfo,
               "one_row": {s: q.read(z) for s, z in q.Z.items()}, "baseline": {s: q.read(z) for s, (z, _) in base.items()},
               "cells": [{"dir": tag, "site": site, "row": row, "z": [round(v, 5) for v in z.tolist()]} for ((tag, site, row), _), z in zip(jobs, zs)],
               "noop": noop, "skipped": skipped, "prefix_failures": bad, "checks": ck, "failed": bad_checks,
               "whole_state_directions": whole, "patched_passes": len(jobs), "seconds_scan": dt,
               "seconds_per_patched_pass": dt / max(len(jobs) + len(checks) + len(joint), 1),
               "cache": {"seconds_vision_tower": q.t["vision_tower"], "seconds_geometry": q.t["geometry"], "seconds_record_runs": q.t["record_runs"],
                         "stored_gb": q.cached_bytes / 2**30},
               "seconds": time.time() - t1, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        fh.write(json.dumps(rec, default=str) + "\n"); fh.flush()
        written += 1
        picks = " ".join(f"{s} {v['pick']}" for s, v in rec["baseline"].items())
        print(f"  [{ci + 1}/{len(cases)}] {key} {picks} (answers {q.answers}) "
              f"{len(jobs)} patched passes {dt / max(len(jobs), 1):.3f}s each, no-op {len(noop)}, skipped {skipped or '-'}, "
              f"checks { {c: f'{v:.2g}' for c, v in ck.items()} }{' FAILED ' + str(bad_checks) if bad_checks else ''} "
              f"{rec['seconds']:.0f}s (total {time.time() - t0:.0f}s) peak {rec['peak_gb']:.0f} GB", flush=True)
        del q
    fh.close()
    print(f"done {time.time() - t0:.0f}s -> {path}" + (f"; FAILED CHECKS {failed}" if failed else ""), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
