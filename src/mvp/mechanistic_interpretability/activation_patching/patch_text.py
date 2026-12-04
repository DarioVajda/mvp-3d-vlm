"""Where does the geometry's effect sit after the early layers? Activation patching from geometry-on into geometry-off
runs, at sets of positions in the prompt, on VSI-Bench relative-direction questions (32 frames, the evaluation protocol).
No training.

For each question: run with geometry on and off, recording the hidden state after decoder layer l (whole sequence) in the
geometry-on run. Then, for each layer l and position set S, run with geometry off, overwrite the hidden state after layer
l at the positions in S with the geometry-on values, and read the logit difference at the last prompt position t:
    m = z_gt - logsumexp(z_alt)         (option letters; logits computed in float32 from the bf16 final hidden state)
The share of the geometry's effect a set carries at layer l is (m_patched - m_off) / (m_on - m_off). Aggregated over
questions it is sum_i sign(g_i) (m_patched,i - m_off,i) / sum_i |g_i| with g_i = m_on,i - m_off,i, so a question
whose geometry effect points the other way counts with its sign flipped (share() of
task-results/2026-11-15-lm-attention-weights-3584/aggregate_patch.py). This script records the margins; the
shares are computed by the aggregation.

Position sets (the text after the video is the question, the options, the instruction and the chat template):
  all          every position (sanity check: must reproduce m_on exactly)
  visual       the 9,600 visual token positions
  text_after   every text position after the video, t included
  question     the question sentence(s) ("These are frames ...", the question, the quadrant explanation)
  options      every token of the four option lines, with their line breaks
  opt_end      the line break that ends each option line (4 positions)
  letters      the option letters A-D at the start of each option line (4 positions)
  tail         the instruction "Answer with ..." and the chat-template tokens up to and including t
  last         t only
  rand4        4 random positions from question + tail (size control for opt_end / letters), seeded by question id

  python -m mvp.mechanistic_interpretability.activation_patching.patch_text --run 2B_v10_xa3_qknu_s0 --per-type 70 --layers 3 7 11 15 19 --out results/explainability/patch_text_v10
"""
import argparse, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.fusion.model import FusionVL
from mvp.mechanistic_interpretability import ROOT
from mvp.explain.objwords.objwords import Hooks, targets

AC = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
TYPES = ["object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"]
SETS = ["all", "visual", "text_after", "question", "options", "opt_end", "letters", "tail", "last", "rand4"]


def spans(tok, ids, doc, image_token_id):
    """Index lists for each position set, from the token ids of one prompt."""
    vis = [i for i, x in enumerate(ids) if x == image_token_id]
    start = vis[-1] + 1                          # first text position after the video (its <|vision_end|>)
    pieces = [tok.decode([x]) for x in ids[start:]]
    off = np.cumsum([0] + [len(p) for p in pieces])
    text = "".join(pieces)
    tok_in = lambda a, b: [start + k for k in range(len(pieces)) if off[k] < b and off[k + 1] > a]  # tokens overlapping [a, b)

    opt_lines, opt_end, letters = [], [], []
    pos = text.index("Options:")
    for o in doc["options"]:
        a = text.index(o.strip(), pos); b = a + len(o.strip()); pos = b
        line = tok_in(a, b)
        nl = line[-1] + 1                        # the line break after the option line
        assert "\n" in tok.decode([ids[nl]]), (doc["id"], o, tok.decode([ids[nl]]))
        opt_lines += line + [nl]; opt_end.append(nl); letters.append(line[0])
        assert tok.decode([ids[line[0]]]).strip() == o.strip()[0], (doc["id"], o)
    q0 = start + 1                                # after <|vision_end|>
    q1 = tok_in(text.index("Options:"), text.index("Options:") + 1)[0]
    question = list(range(q0, q1))
    a = text.index("Answer with")
    tail = list(range(tok_in(a, a + 1)[0], len(ids)))
    t = len(ids) - 1
    rng = np.random.default_rng(int(doc["id"]))
    rand4 = sorted(rng.choice(question + tail[:-1], 4, replace=False).tolist())
    return {"all": list(range(len(ids))), "visual": vis, "text_after": list(range(start, len(ids))), "question": question,
            "options": opt_lines, "opt_end": opt_end, "letters": letters, "tail": tail, "last": [t], "rand4": rand4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--per-type", type=int, default=70, help="questions per difficulty (easy / medium / hard), seed 0")
    ap.add_argument("--ids", type=int, nargs="*", help="explicit question ids instead of the sample")
    ap.add_argument("--add", type=int, nargs="*", default=[3584], help="ids always included")
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 7, 11, 15, 19])
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th question starting at k")
    ap.add_argument("--out", default="results/explainability/patch_text_v10")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))

    df = load_vsibench("full")
    if args.ids:
        docs = df[df["id"].isin(args.ids)]
    else:
        pick = [df[df["question_type"] == t].sample(frac=1, random_state=0).head(args.per_type) for t in TYPES]
        docs = __import__("pandas").concat(pick + [df[df["id"].isin(args.add)]]).drop_duplicates("id")
    docs = docs.sort_values(["video_path", "id"]).to_dict("records")[k::n]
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
    assert m.vggt is not None, "needs a geometry arm"
    video, vis_in = None, None
    for qi, doc in enumerate(docs):
        if int(doc["id"]) in done:
            continue
        t1 = time.time()
        if doc["video_path"] != video:
            video = doc["video_path"]
            frames, _ = uniform_frames(video, 32)
            vis_in = m.inputs.visual(frames)
        text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
        batch = {key: v.cuda() for key, v in {**vis_in, **text}.items()}
        ids = batch["input_ids"][0].tolist()
        S = spans(tok, ids, doc, m.inputs.image_token_id)
        gt, alts = targets(tok, doc)
        letters_tok = [tok(o.strip()[0], add_special_tokens=False).input_ids[0] for o in doc["options"]]
        inp = m.llm_inputs(batch)

        def run(geo_on, full=(), patch=None):
            m._geo = None
            if geo_on:
                m.set_geometry(batch)
            with Hooks(layers, full=full, patch=patch) as hk, torch.no_grad(), AC():
                hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
            # logits in float32: bf16 logits near 20-24 are spaced 0.125 apart, coarser than many of the effects measured
            lg = hs[0, -1].float() @ m.qwen.lm_head.weight.float().T
            m._geo = None
            margin = (lg[gt] - torch.logsumexp(lg[alts], 0)).item()
            pick = doc["options"][int(torch.stack([lg[x] for x in letters_tok]).argmax())].strip()[0]
            return margin, pick, hk

        m_on, a_on, h_on = run(True, full=set(args.layers))
        m_off, a_off, _ = run(False)
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "gt": str(doc["ground_truth"]).strip()[0],
               "m_on": m_on, "m_off": m_off, "pick_on": a_on, "pick_off": a_off,
               "n": {s: len(v) for s, v in S.items()}, "patch": {}}
        for l in args.layers:
            H = h_on.fullrec[l]
            for s in SETS:
                if s == "all" and l != args.layers[len(args.layers) // 2]:
                    continue                      # the exactness check only needs one layer
                ix = torch.tensor(S[s], device="cuda")
                mg, pk, _ = run(False, patch=(l, ix, H[ix]))
                rec["patch"][f"{s}@{l}"] = {"m": mg, "pick": pk}
        del h_on
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if qi < 3 or qi % 10 == 0:
            gap = m_on - m_off
            show = {s: round((rec["patch"][f"{s}@{args.layers[-2]}"]["m"] - m_off) / gap, 2) if abs(gap) > 1e-6 else None
                    for s in ["visual", "options", "opt_end", "question", "tail", "last"]}
            print(f"  [{qi + 1}/{len(docs)}] {doc['id']} {doc['question_type'][21:]} m_on {m_on:+.2f} m_off {m_off:+.2f} "
                  f"share@{args.layers[-2]} {show} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s) "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
