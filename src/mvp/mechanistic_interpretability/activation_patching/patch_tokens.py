"""Activation patching between the geometry-on and geometry-off runs of one model, in both directions, at the same
layers and positions. VSI-Bench relative-direction questions, 32 frames, the evaluation protocol. No training.

For each question the model runs with its geometry on and off, and the hidden state after every tested decoder layer is
kept for the whole sequence in both runs. Then, for a layer l and a set of positions S:
  on2off   run with geometry off and overwrite h_l at S with the geometry-on values: does S recover the on behaviour?
  off2on   run with geometry on and overwrite h_l at S with the geometry-off values: does S disrupt it?
Each run reads m = z_gt - logsumexp(z_alt) at the last prompt position t (option letters; float32 logits).
Hidden states are only ever moved between two runs of the same weights, never between separately trained models.

A patch after layer l cannot change anything up to layer l, and the geometry enters before every tested layer. So a
patched run does not repeat layers 0..l (nor VGGT): it takes the stored output of layer l of the destination run,
overwrites S with the source run's values, and runs the layers above. This gives the same margins as running the whole
model with the patch (--full-forward, the first implementation; compared on three questions before use), about four
times faster. Each record names the method it was computed with.

The prompt is split into four groups that are disjoint and cover every position (asserted for every question):
  system   every position before the first visual token (system prompt, user header, the first <|vision_start|>)
  V        the visual token positions
  M        the non-visual positions between the first and the last visual token (frame markers)
  T        every position after the last visual token (question, options, instruction, chat template; t included)
Sets tested at every layer of --layers: V, M, T, their unions VM, VT, MT, VMT, and last (t alone) and T_wo_last (T
without t). With m_S for all seven, the difference m_on - m_off splits exactly into three single terms and four
interaction terms (aggregate_patch_both.py), e.g. I_VT = m_VT - m_V - m_T + m_off.
Sets tested at --fine-layers (parts of T, from patch_text.spans): question, options, opt_end, letters, tail, rand4.
At one layer only: system (the system positions come before every image, so in a causal decoder their hidden states
must be the same with geometry on and off, and patching them must change nothing) and all (every position: must
reproduce the other run exactly). The largest and the relative difference between the two runs' hidden states is
recorded per group and layer; for system it must be zero.

--corrupt chooses the second run. The model was trained with its geometry always on, so the geometry-off run (the
default, "off") gives it an input it never saw. The two others keep the fusion on and give it wrong geometry instead:
  other    the geometry (VGGT features and 3D points) of another video of the sample: the next one, in the order of the
           video paths, of a different scene with the same frame grid
  mirror   the geometry of the left-right mirrored video, flipped back so that every cell keeps the geometry of its own
           content, in a mirrored scene
The records keep the names of the default: "off", m_off, on2off and off2on then stand for this second run ("corrupt"
names it, "donor" the other video).

  python -m mvp.mechanistic_interpretability.activation_patching.patch_tokens --run 2B_v10_xa3_nu_s0 --out results/explainability/patch_both_v10
"""
import argparse, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_text import TYPES, spans

COARSE = ["V", "M", "T", "VM", "VT", "MT", "VMT", "last", "T_wo_last"]
FINE = ["question", "options", "opt_end", "letters", "tail", "rand4"]
ONCE = ["system", "all"]
GROUPS = ["system", "V", "M", "T"]


def partition(ids, image_token_id):
    """The four groups of prompt positions; disjoint, and together every position."""
    ids = np.asarray(ids)
    vis, pos = ids == image_token_id, np.arange(len(ids))
    first, last = pos[vis][0], pos[vis][-1]
    P = {"system": pos[~vis & (pos < first)], "V": pos[vis], "M": pos[~vis & (pos > first) & (pos < last)], "T": pos[pos > last]}
    assert np.array_equal(np.sort(np.concatenate([P[g] for g in GROUPS])), pos), "the groups must cover every position once"
    return {g: v.tolist() for g, v in P.items()}


def position_sets(tok, ids, doc, image_token_id):
    """Index lists of every set tested, with the checks that they are the positions intended."""
    P = partition(ids, image_token_id)
    S = spans(tok, ids, doc, image_token_id)
    t = len(ids) - 1
    assert S["visual"] == P["V"] and S["text_after"] == P["T"] and P["T"][-1] == t and len(P["system"]) > 0 and len(P["M"]) > 0
    assert all(set(S[s]) <= set(P["T"]) for s in FINE), "the fine sets are parts of the text after the video"
    union = lambda *g: sorted(sum((P[x] for x in g), []))
    out = {**P, "VM": union("V", "M"), "VT": union("V", "T"), "MT": union("M", "T"), "VMT": union("V", "M", "T"),
           "last": [t], "T_wo_last": P["T"][:-1], "all": list(range(len(ids))), **{s: S[s] for s in FINE}}
    assert len(out["VMT"]) + len(P["system"]) == len(ids) and len(out["VT"]) == len(P["V"]) + len(P["T"])
    return out


def scene(video_path):
    """ScanNet names its videos scene<room>_<visit>: two visits of one room are the same scene."""
    return os.path.basename(video_path).split(".")[0].split("_")[0]


def set_mirrored_geometry(m, batch):
    """m.set_geometry for the left-right mirrored video, flipped back onto the cells of the video itself."""
    grid, images = batch["image_grid_thw"], batch["vggt_images"]
    assert bool((grid[:, 1:] == grid[0, 1:]).all()) and images.shape[-1] == int(grid[0, 2]) * 14, "frames must not be padded"
    frames, head = m.vggt_frames, m.point_head

    def flipped_back(images, grid):
        res, pts = frames(images, grid)
        return {L: [(s, p.flip(1)) for s, p in v] for L, v in res.items()}, pts           # patch grids [h, w, D]

    m.vggt_frames = flipped_back
    if head is not None:                          # points [1, T, H, W, 3] and confidence [1, T, H, W], before the cells are pooled
        head.forward = lambda *a, **kw: tuple(x.flip(3) for x in type(head).forward(head, *a, **kw))
    try:
        m.set_geometry({**batch, "vggt_images": images.flip(-1)})
    finally:
        del m.vggt_frames
        if head is not None:
            del head.forward


def sample(df, per_type, add, ids=None):
    """The questions of patch_text.py (per_type of each difficulty, seed 0, plus `add`), or `ids`; by video, then id."""
    if ids:
        docs = df[df["id"].isin(ids)]
    else:
        pick = [df[df["question_type"] == t].sample(frac=1, random_state=0).head(per_type) for t in TYPES]
        docs = __import__("pandas").concat(pick + [df[df["id"].isin(add)]]).drop_duplicates("id")
    return docs.sort_values(["video_path", "id"]).to_dict("records")


def find_donor(m, videos, video, grid):
    """--corrupt other: the next video after `video` in `videos` (cyclic) of another scene with the same frame grid,
    and its VGGT frames."""
    i = videos.index(video)
    for donor in videos[i + 1:] + videos[:i]:
        if scene(donor) == scene(video):
            continue
        d = m.inputs.visual(uniform_frames(donor, 32)[0])
        if torch.equal(d["image_grid_thw"], grid):
            return donor, d["vggt_images"].cuda()
    raise RuntimeError(f"no video of another scene with the frame grid of {video}")


def set_corrupt_geometry(m, batch, corrupt, donor_images=None):
    """The geometry of the second run; "off" leaves the fusion off (m._geo must be None)."""
    if corrupt == "other":
        m.set_geometry({**batch, "vggt_images": donor_images})
    elif corrupt == "mirror":
        set_mirrored_geometry(m, batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--per-type", type=int, default=70, help="questions per difficulty (easy / medium / hard), seed 0")
    ap.add_argument("--ids", type=int, nargs="*", help="explicit question ids instead of the sample")
    ap.add_argument("--add", type=int, nargs="*", default=[3584], help="ids always included")
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19])
    ap.add_argument("--fine-layers", type=int, nargs="+", default=[3, 7, 11, 15, 19])
    ap.add_argument("--once-layer", type=int, default=11)
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th question starting at k")
    ap.add_argument("--full-forward", action=argparse.BooleanOptionalAction, default=True,
                    help="run the whole model (and VGGT) in every patched run instead of continuing from the stored state")
    ap.add_argument("--corrupt", choices=["off", "other", "mirror"], default="off", help="the second run (see above)")
    ap.add_argument("--out", default="results/explainability/patch_both_v10")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    assert set(args.fine_layers) <= set(args.layers) and args.once_layer in args.layers
    from mvp.fusion.model import FusionVL
    from mvp.explain.objwords.objwords import Hooks, targets

    df = load_vsibench("full")
    docs = sample(df, args.per_type, args.add, args.ids)
    videos = sorted({d["video_path"] for d in docs})                     # of the whole sample: the donors do not depend on the shard
    docs = docs[k::n]
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/patch_shard{k}of{n}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    print(f"{args.run}: {len(docs)} questions in shard {k}/{n}, {len(done)} done, layers {args.layers}", flush=True)

    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    tok = m.processor.tokenizer
    layers = m.qwen.model.language_model.layers
    assert m.vggt is not None, "needs a model with geometry"
    assert max(m.pairs) < min(args.layers), "patch after the last injection point: both runs must be free of injection there"
    video, vis_in, donor, donor_images = None, None, None, None
    for qi, doc in enumerate(docs):
        if int(doc["id"]) in done:
            continue
        t1 = time.time()
        if doc["video_path"] != video:
            video = doc["video_path"]
            frames, _ = uniform_frames(video, 32)
            vis_in = m.inputs.visual(frames)
            if args.corrupt == "other":
                donor, donor_images = find_donor(m, videos, video, vis_in["image_grid_thw"])
        text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
        batch = {key: v.cuda() for key, v in {**vis_in, **text}.items()}
        ids = batch["input_ids"][0].tolist()
        S = position_sets(tok, ids, doc, m.inputs.image_token_id)
        IX = {s: torch.tensor(v, device="cuda") for s, v in S.items()}
        gt, alts = targets(tok, doc)
        letters_tok = [tok(o.strip()[0], add_special_tokens=False).input_ids[0] for o in doc["options"]]
        inp = m.llm_inputs(batch)

        def run(geo_on, full=(), patch=None, skip=-1):
            """One forward pass; geo_on False: the second run (--corrupt). skip: layers 0..skip pass their input through (their output is not used: the patch
            overwrites every position of layer skip)."""
            m._geo = None
            if geo_on:
                m.set_geometry(batch)
            else:
                set_corrupt_geometry(m, batch, args.corrupt, donor_images)
            for layer in layers[:skip + 1]:
                assert "forward" not in vars(layer)
                layer.forward = lambda hidden_states, *a, **kw: hidden_states
            try:
                with Hooks(layers, full=full, patch=patch) as hk, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
            finally:
                for layer in layers[:skip + 1]:
                    del layer.forward
            # logits in float32: bf16 logits near 20-24 are spaced 0.125 apart, coarser than many of the effects measured
            lg = hs[0, -1].float() @ m.qwen.lm_head.weight.float().T
            m._geo = None
            margin = (lg[gt] - torch.logsumexp(lg[alts], 0)).item()
            pick = doc["options"][int(torch.stack([lg[x] for x in letters_tok]).argmax())].strip()[0]
            return margin, pick, hk

        m_on, a_on, hk_on = run(True, full=set(args.layers))
        m_off, a_off, hk_off = run(False, full=set(args.layers))
        H = {"on": hk_on.fullrec, "off": hk_off.fullrec}
        delta = {}                                # [largest absolute, relative Frobenius] difference of the two runs' states
        for g in GROUPS + ["last"]:
            delta[g] = {}
            for l in args.layers:
                a, b = H["on"][l][IX[g]].float(), H["off"][l][IX[g]].float()
                delta[g][l] = [(a - b).abs().max().item(), ((a - b).norm() / b.norm()).item()]
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "gt": str(doc["ground_truth"]).strip()[0],
               "corrupt": args.corrupt, **({"donor": donor} if args.corrupt == "other" else {}), "m_on": m_on, "m_off": m_off, "pick_on": a_on, "pick_off": a_off,
               "n": {s: len(v) for s, v in S.items()}, "delta": delta, "on2off": {}, "off2on": {},
               "method": "full forward" if args.full_forward else "from the stored state"}
        if not args.full_forward:                 # continuing from the stored state of layer l, unpatched, must give the
            rec["resume"] = {l: [run(False, patch=(l, IX["all"], H[x][l]), skip=l)[0] - mx   # margin of the run it is from
                                 for x, mx in (("on", m_on), ("off", m_off))] for l in args.layers}
        for direction, source, dest, dest_on in (("on2off", "on", "off", False), ("off2on", "off", "on", True)):
            for l in args.layers:
                sets = COARSE + (FINE if l in args.fine_layers else []) + (ONCE if l == args.once_layer else [])
                for s in sets:
                    if args.full_forward:
                        mg, pk, _ = run(dest_on, patch=(l, IX[s], H[source][l][IX[s]]))
                    else:
                        h = H[dest][l].clone()
                        h[IX[s]] = H[source][l][IX[s]]
                        mg, pk, _ = run(False, patch=(l, IX["all"], h), skip=l)
                    rec[direction][f"{s}@{l}"] = [mg, pk]
        del H, hk_on, hk_off
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if qi < 3 or qi % 10 == 0:
            gap, l = m_on - m_off, args.once_layer
            show = {s: [round((rec["on2off"][f"{s}@{l}"][0] - m_off) / gap, 2), round((m_on - rec["off2on"][f"{s}@{l}"][0]) / gap, 2)]
                    if abs(gap) > 1e-6 else None for s in ["V", "M", "T", "VMT", "system", "all"]}
            print(f"  [{qi + 1}/{len(docs)}] {doc['id']} {doc['question_type'][21:]} m_on {m_on:+.2f} m_off {m_off:+.2f} "
                  f"[recovered, disrupted]@{l} {show} system delta {max(v[0] for v in delta['system'].values()):.3g} "
                  + (f"resume {max(abs(x) for v in rec['resume'].values() for x in v):.3g} " if "resume" in rec else "") +
                  f"sizes {[len(S[g]) for g in GROUPS]} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s) "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
