"""Module-wise and head-wise activation patching from the clean run into the corrupt run of one model, after NOTICE
(Golovanevsky et al., 2025, arXiv 2406.16320: Fig. 3 module-wise, Fig. 5 per head). VSI-Bench relative-direction
questions, 32 frames, the evaluation protocol. No training.

Two runs per question, both with the fusion on, as the model was trained:
  clean     the geometry of the video
  corrupt   wrong geometry for the same video and prompt (--corrupt, as in patch_tokens.py): "mirror", the geometry of
            the left-right mirrored video, or "other", the geometry of another video of the sample
The clean run keeps the output of every component. The corrupt run is then repeated once per (component, positions):
the component's output at those positions is overwritten with the clean run's and everything else is computed. Every
patched run is a whole forward pass. Each run reads, at the last prompt position t (float32 logits),
  m = z_gt - logsumexp(z_alt)   over the option letters (the margin of patch_tokens.py)
  p = softmax(z)[gt]            over the vocabulary (NOTICE's restoration probability is p_patched - p_corrupt)
Values only ever move between two runs of the same weights on the same prompt.

Components (--parts)
  modules  mix@l     the output of the token mixer of decoder layer l, before it is added to the residual stream.
                     Qwen3.5 has softmax attention in layers 3, 7, 11, 15, 19, 23 and Gated DeltaNet (linear
                     attention) in the other 18; both move information between positions.
           mlp@l     the output of the MLP of decoder layer l
           each at every row of ROWS (sets of prompt positions; the first eight are disjoint, and with `system` they
           cover the prompt exactly once (position_masks); anchor / facing / target are the three object mentions inside the question)
           fusion@k  the update the fusion adds to the visual tokens after decoder layer k: the output of AlignedXAttn
                     (xattn_aligned) or the merged geometry tokens (additive). Patched at all visual tokens.
  heads    mixh@l.h  head h of the token mixer of layer l: its slice of the input of the mixer's output projection
                     (8 heads of 256 in a softmax layer, 16 of 128 in a DeltaNet layer; the projection is linear, so
                     the heads' contributions add up to mix@l). Patched at --head-rows (default: t).
           xah@k.h   head h of AlignedXAttn after layer k (16 of 128): its slice of the input of W_o, at all visual
                     tokens. xattn_aligned only.

Checks, stored per question under "checks" as differences that must be about zero:
  fusion_all   all fusion updates patched at once, minus m_clean: the clean run is reproduced (before the first fusion
               point the two runs are the same)
  system       mix and mlp of --check-layers patched at the positions before the video, minus m_corrupt: those
               positions precede every visual token, so their values are the same in both runs
  heads_sum    all heads of a layer patched at t, minus the mix@l patch at t (needs both parts)
Every hook must fire exactly once per patched run (asserted).

  python -m mvp.mechanistic_interpretability.activation_patching.patch_modules --run 2B_v10_xa3_qknu_s0 --corrupt mirror --out results/patch_modules_mirror
"""
import argparse, json, os, re, sys, time
sys.path.insert(0, "src")
import numpy as np
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.explain import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import find_donor, position_sets, sample, set_corrupt_geometry

FINE = ["system", "V", "M", "video_boundary", "question", "options_header", "options", "tail_wo_last", "last"]
ROWS = FINE[1:] + ["anchor", "facing", "target"]                         # system is patched in a check only
OBJECTS = re.compile(r"standing by the (.+?) and facing the (.+?), is the (.+?) to ")


def object_spans(tok, ids, start):
    """Positions of the three object mentions of a relative-direction question ("standing by the <anchor> and facing
    the <facing>, is the <target> to ..."), from the token ids; `start`: the first position after the video."""
    pieces = [tok.decode([x]) for x in ids[start:]]
    off = np.cumsum([0] + [len(p) for p in pieces])
    mt = OBJECTS.search("".join(pieces))
    assert mt, "not a relative-direction question"
    out = {}
    for name, g in zip(("anchor", "facing", "target"), (1, 2, 3)):
        a, b = mt.span(g)
        out[name] = [start + k for k in range(len(pieces)) if off[k] < b and off[k + 1] > a]   # tokens overlapping [a, b)
        assert out[name] and "".join(pieces[k - start] for k in out[name]).strip() == mt.group(g), (name, mt.group(g))
    return out


def position_masks(tok, ids, doc, image_token_id):
    """Index lists of every position set patched here, in three families that are checked separately:
      fine       FINE: disjoint, and together every prompt position exactly once.
                 video_boundary: the <|vision_end|> after the last visual token (not a frame marker, not the question);
                 options_header: "Options:" and its line break, between the question and the first option line;
                 tail_wo_last: the instruction without the answer position t; last: t.
      aggregate  system, V, M, T: every position once; T is the fine sets after the video, t included.
      objects    anchor, facing, target: disjoint parts of the question."""
    S = position_sets(tok, ids, doc, image_token_id)
    start, t = S["T"][0], len(ids) - 1
    S["video_boundary"] = [start]
    assert tok.decode([ids[start]]) == "<|vision_end|>", tok.decode([ids[start]])
    assert S["question"][0] == start + 1 and S["question"] == list(range(start + 1, S["question"][-1] + 1))
    S["options_header"] = list(range(S["question"][-1] + 1, min(S["options"])))
    head = tok.decode([ids[i] for i in S["options_header"]])
    assert S["options_header"] and head.strip() == "Options:", repr(head)
    S["tail_wo_last"] = S["tail"][:-1]
    assert S["last"] == [t] and S["tail"][-1] == t and t not in S["tail_wo_last"]
    S.update(object_spans(tok, ids, start))
    flat = lambda names: sorted(sum((S[g] for g in names), []))
    assert all(S[g] for g in FINE), [g for g in FINE if not S[g]]
    assert flat(FINE) == S["all"], "the fine sets must cover the prompt exactly once"
    assert flat(["system", "V", "M", "T"]) == S["all"], "system, V, M and T must cover the prompt exactly once"
    assert flat(FINE[3:]) == S["T"], "T is the fine sets after the video"
    objects = flat(["anchor", "facing", "target"])
    assert len(objects) == len(set(objects)) and set(objects) <= set(S["question"]), "object spans: disjoint, inside the question"
    return S


class Sites:
    """Hooks on the components of one forward pass (batch of 1): keep their values (record), or overwrite parts of
    them (patch: [(site, positions, slice of the feature axis, values [len(positions), width])]).
    sites: name -> (module, "out": its output | "in": its first argument)."""

    def __init__(self, sites, record=False, patch=()):
        self.rec, self.after, self.handles, self.used = {}, {}, [], 0      # after: the patched sites as the model saw them (record)
        todo = {}
        for name, pos, sl, val in patch:
            todo.setdefault(name, []).append((pos, sl, val))
        assert set(todo) <= set(sites), set(todo) - set(sites)
        for name, (module, side) in sites.items():
            if record or name in todo:
                edit = self._edit(name, todo.get(name, []), record)
                if side == "in":
                    hook = lambda module, args, edit=edit: (edit(args[0]), *args[1:])
                    self.handles.append(module.register_forward_pre_hook(hook))
                else:
                    hook = lambda module, args, out, edit=edit: (edit(out[0]), *out[1:]) if isinstance(out, tuple) else edit(out)
                    self.handles.append(module.register_forward_hook(hook))

    def _edit(self, name, patches, record):
        def edit(x):
            assert x.dim() == 3 and x.shape[0] == 1, (name, x.shape)
            if record:
                assert name not in self.rec, f"{name} ran twice"
                self.rec[name] = x[0].detach().clone()
            if patches:
                x = x.clone()
                for pos, sl, val in patches:
                    x[0, pos, sl] = val.to(x.dtype)
                    self.used += 1
                if record:
                    self.after[name] = x[0].detach().clone()
            return x
        return edit

    def __enter__(self): return self

    def __exit__(self, *a):
        for h in self.handles: h.remove()


def component_sites(m):
    """The sites of a model for Sites, and the heads of the sites that are split by head.
    sites: name -> (module, side); heads: site of an output projection -> (number of heads, head width)."""
    from mvp.fusion.model import ALIGNED
    sites, heads = {}, {}
    for l, layer in enumerate(m.qwen.model.language_model.layers):
        soft = layer.block_type == "full_attention"
        mixer = layer.self_attn if soft else layer.linear_attn
        proj = mixer.o_proj if soft else mixer.out_proj
        nh = proj.in_features // mixer.head_dim if soft else mixer.num_v_heads
        sites[f"mix@{l}"], sites[f"mlp@{l}"], sites[f"mixh@{l}"] = (mixer, "out"), (layer.mlp, "out"), (proj, "in")
        heads[f"mixh@{l}"] = (nh, proj.in_features // nh)
    if m.arm in ALIGNED:
        for l in sorted(m.pairs):
            sites[f"fusion@{l}"], sites[f"xah@{l}"] = (m.aligned[str(l)], "out"), (m.aligned[str(l)].o, "in")
            heads[f"xah@{l}"] = (m.aligned[str(l)].heads, m.aligned[str(l)].head_dim)
    return sites, heads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--corrupt", choices=["mirror", "other"], default="mirror")
    ap.add_argument("--parts", nargs="+", choices=["modules", "heads"], default=["modules", "heads"])
    ap.add_argument("--rows", nargs="+", default=ROWS, help="position sets for mix and mlp")
    ap.add_argument("--head-rows", nargs="+", default=["last"], help="position sets for the heads of the token mixers")
    ap.add_argument("--check-layers", type=int, nargs="+", default=[10, 11], help="one DeltaNet and one softmax layer")
    ap.add_argument("--per-type", type=int, default=70, help="questions per difficulty (easy / medium / hard), seed 0")
    ap.add_argument("--ids", type=int, nargs="*", help="explicit question ids instead of the sample")
    ap.add_argument("--add", type=int, nargs="*", default=[3584], help="ids always included")
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th question starting at k")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    from mvp.fusion.model import ALIGNED, FusionVL
    from mvp.explain.objwords.objwords import targets

    docs = sample(load_vsibench("full"), args.per_type, args.add, args.ids)
    videos = sorted({d["video_path"] for d in docs})                     # of the whole sample: the donors do not depend on the shard
    docs = docs[k::n]
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/modules_shard{k}of{n}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    print(f"{args.run}: {len(docs)} questions in shard {k}/{n}, {len(done)} done, corrupt {args.corrupt}, parts {args.parts}", flush=True)

    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    tok = m.processor.tokenizer
    layers = m.qwen.model.language_model.layers
    assert m.vggt is not None and m.arm in ("additive", "xattn_aligned") and not m.text_queries, m.arm
    aligned = m.arm in ALIGNED
    fusion = sorted(m.pairs)                      # the decoder layers the geometry is added after
    sites, heads = component_sites(m)
    print("heads:", {s: v for s, v in heads.items() if s.split("@")[1] in ("0", "3")}, "fusion after layers", fusion, flush=True)
    ALL = slice(None)
    video, vis_in, donor, donor_images = None, None, None, None
    for qi, doc in enumerate(docs):
        if int(doc["id"]) in done:
            continue
        t1 = time.time()
        if doc["video_path"] != video:
            video = doc["video_path"]
            vis_in = m.inputs.visual(uniform_frames(video, 32)[0])
            if args.corrupt == "other":
                donor, donor_images = find_donor(m, videos, video, vis_in["image_grid_thw"])
        text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
        batch = {key: v.cuda() for key, v in {**vis_in, **text}.items()}
        ids = batch["input_ids"][0].tolist()
        S = position_masks(tok, ids, doc, m.inputs.image_token_id)
        IX = {s: torch.tensor(v, device="cuda") for s, v in S.items()}
        NV = torch.arange(len(S["V"]), device="cuda")                    # the fusion sites see the visual tokens only
        gt, alts = targets(tok, doc)
        letters_tok = [tok(o.strip()[0], add_special_tokens=False).input_ids[0] for o in doc["options"]]
        inp = m.llm_inputs(batch)

        def run(clean, record=False, patch=(), geo=None):
            """One forward pass. patch: see Sites. geo (additive): {fusion layer: clean geometry tokens to add there}."""
            m._geo = None
            if clean:
                m.set_geometry(batch)
            else:
                set_corrupt_geometry(m, batch, args.corrupt, donor_images)
            kept = dict(m._geo)
            for key, g in (geo or {}).items():
                m._geo[key] = g
            with Sites(sites, record, patch) as hk, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
            assert hk.used == len(patch), (hk.used, len(patch))
            assert not record or set(hk.rec) == set(sites), set(sites) - set(hk.rec)
            # logits in float32: bf16 logits near 20-24 are spaced 0.125 apart, coarser than many of the effects measured
            lg = hs[0, -1].float() @ m.qwen.lm_head.weight.float().T
            m._geo = None
            margin = (lg[gt] - torch.logsumexp(lg[alts], 0)).item()
            pick = doc["options"][int(torch.stack([lg[x] for x in letters_tok]).argmax())].strip()[0]
            return [margin, lg.softmax(0)[gt].item(), pick], hk.rec, kept

        def patched(site, row, h=None, pos=None):
            """The corrupt run with `site` (its head h, or all of it) set to the clean values at the positions `row`."""
            pos = IX[row] if pos is None else pos
            sl = ALL if h is None else slice(h * heads[site][1], (h + 1) * heads[site][1])
            return run(False, patch=[(site, pos, sl, C[site][pos][:, sl])])[0]

        def fusion_patched(ls):
            if aligned:
                return run(False, patch=[(f"fusion@{l}", NV, ALL, C[f"fusion@{l}"]) for l in ls])[0]
            return run(False, geo={str(l): geo_clean[str(l)] for l in ls})[0]

        torch.cuda.reset_peak_memory_stats()
        clean, C, geo_clean = run(True, record=True)
        corrupt, K, _ = run(False, record=True)
        # numerical floor: each run repeated untouched, and the corrupt run patched with its own values at every position
        floor = {"clean_repeat": abs(run(True)[0][0] - clean[0]), "corrupt_repeat": abs(run(False)[0][0] - corrupt[0]),
                 "self_patch": max(abs(run(False, patch=[(f"mix@{l}", IX["all"], ALL, K[f"mix@{l}"])])[0][0] - corrupt[0])
                                   for l in args.check_layers)}
        del K
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "gt": str(doc["ground_truth"]).strip()[0],
               "corrupt": args.corrupt, **({"donor": donor} if args.corrupt == "other" else {}),
               "clean": clean, "corrupt_run": corrupt, "n": {s: len(S[s]) for s in ROWS + ["system"]},
               "fusion": {}, "modules": {}, "heads": {}, "checks": {}, "floor": floor}
        for l in fusion:
            rec["fusion"][f"fusion@{l}"] = fusion_patched([l])
        rec["checks"]["fusion_all"] = fusion_patched(fusion)[0] - clean[0]
        rec["checks"]["system"] = max(abs(patched(f"{c}@{l}", "system")[0] - corrupt[0]) for c in ("mix", "mlp") for l in args.check_layers)
        if "modules" in args.parts:
            for l in range(len(layers)):
                for c in ("mix", "mlp"):
                    for row in args.rows:
                        rec["modules"][f"{c}@{l}|{row}"] = patched(f"{c}@{l}", row)
        if "heads" in args.parts:
            for l in range(len(layers)):
                for row in args.head_rows:
                    for h in range(heads[f"mixh@{l}"][0]):
                        rec["heads"][f"mixh@{l}.{h}|{row}"] = patched(f"mixh@{l}", row, h)
            if aligned:
                for l in fusion:
                    for h in range(heads[f"xah@{l}"][0]):
                        rec["heads"][f"xah@{l}.{h}|V"] = patched(f"xah@{l}", "V", h, pos=NV)
            rec["checks"]["heads_sum"] = max(abs(patched(f"mixh@{l}", "last")[0] - patched(f"mix@{l}", "last")[0]) for l in args.check_layers)
        rec["seconds"], rec["peak_gb"] = time.time() - t1, torch.cuda.max_memory_allocated() / 2**30
        rec["runs"] = len(rec["fusion"]) + len(rec["modules"]) + len(rec["heads"])
        del C, geo_clean
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if qi < 3 or qi % 10 == 0:
            gap = clean[0] - corrupt[0]
            share = lambda v: round((v[0] - corrupt[0]) / gap, 2) if abs(gap) > 1e-6 else None
            top = sorted(rec["heads"], key=lambda x: -rec["heads"][x][0])[:3]
            print(f"  [{qi + 1}/{len(docs)}] {doc['id']} {doc['question_type'][21:]} m_clean {clean[0]:+.2f} m_corrupt {corrupt[0]:+.2f} "
                  f"picks {clean[2]}/{corrupt[2]}/gt {rec['gt']} fusion {[share(v) for v in rec['fusion'].values()]} "
                  f"top heads {[(x, share(rec['heads'][x])) for x in top]} checks { {c: f'{v:.3g}' for c, v in {**rec['checks'], **floor}.items()} } "
                  f"runs {len(rec['modules']) + len(rec['heads'])} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s) "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
