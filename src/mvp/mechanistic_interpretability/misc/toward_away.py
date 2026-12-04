"""The toward/away diagnostic on ReVSI-32: one model's answer to both questions of every toward/away pair
(results/explainability/revsi/pairs.json of revsi_labels.py). Forward passes only; no patching, no training.

Inputs, as in the ReVSI evaluation: the question's own 32-frame video (all 32 frames of 32_frame/<scene>.mp4, which are
the benchmark's released frames: the indices are recorded) and the prompt of mvp.benchmarks.revsi (revsi_labels.prompt).
Prompts per pair:
  toward          the toward question as printed
  away            the away question as printed
  away_aligned    the away question presented with the toward question's option list (only the option lines differ
                  from the printed away question), so that a letter means the same quadrant in both prompts
Conditions: "on", the model as evaluated (for an arm with geometry: the geometry of the video itself), and "off", the
fusion switched off (arms with geometry only; the LoRA-only arm has the condition "on" alone).
Every pass stores the float32 logit z of every option letter at the last prompt position, the pick (largest letter
logit) and the largest token over the vocabulary.

Report (--report, no GPU). Quadrants: q_T the correct toward quadrant, q_A = 180-degree rotation of q_T the correct away
quadrant; each pick is mapped back to a quadrant through the letters of its own prompt. Per pair, with t and a the
quadrants picked in the toward and away prompt:
  both correct      t = q_T and a = q_A
  keeps toward      a = t (the away answer repeats the toward answer; split by whether t = q_T)
  other wrong       a != t and a != q_A
  away only         a = q_A and t != q_T
The logit difference in a prompt P is d_P = z_P[letter of q_A] - z_P[letter of q_T]; the shift that the away instruction
causes is S = d_away - d_toward (positive: towards the correct away answer). S_aligned uses the away_aligned prompt and
is the primary measure (identical option order, so a letter-position preference cancels); S_printed uses the printed away
prompt. Means with 95% intervals from 10,000 bootstrap resamples of scenes (seed 0), and the share of pairs with S > 0.

  python -m mvp.mechanistic_interpretability.misc.toward_away --run 2B_v10_xa3_qknu_s0
  python -m mvp.mechanistic_interpretability.misc.toward_away --run 2B_v10_xa3_qknu_s0 --report
"""
import argparse, collections, hashlib, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import ROT180, letters, prompt

FRAMES = 32
PROMPTS = ["toward", "away", "away_aligned"]


def questions(pairs_path):
    """[(pair index, prompt name, question dict)] with the presented options and correct letter."""
    from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import load
    docs = {d["id"]: d for d in load()[0]}
    pairs = json.load(open(pairs_path))["pairs"]
    out = []
    for k, p in enumerate(pairs):
        t, a = docs[p["toward"]], docs[p["away"]]
        assert sorted(letters(t["options"]).values()) == sorted(letters(a["options"]).values())
        inv = {v: l for l, v in letters(t["options"]).items()}
        aligned = {**a, "options": t["options"], "gt": inv[letters(a["options"])[a["gt"]]]}
        for name, d in (("toward", t), ("away", a), ("away_aligned", aligned)):
            out.append((k, name, d))
    return pairs, out


def run(args):
    import torch
    from mvp.fusion.inputs import uniform_frames
    from mvp.fusion.model import FusionVL
    pairs, qs = questions(f"{ROOT}/{args.prep}/pairs.json")
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/away_pairs.jsonl"
    done = {(json.loads(l)["pair"], json.loads(l)["prompt"]) for l in open(path)} if os.path.exists(path) else set()
    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    tok = m.processor.tokenizer
    conds = ("on", "off") if m.vggt is not None else ("on",)
    ids = {a: tok(a, add_special_tokens=False).input_ids for a in "ABCD"}
    assert all(len(v) == 1 for v in ids.values()), ids
    print(f"{args.run}: arm {m.arm}, conditions {conds}, {torch.cuda.get_device_name(0)}, "
          f"{len(pairs)} pairs, {len(done)} prompts done, loaded in {time.time() - t0:.0f}s", flush=True)
    fh = open(path, "a")
    video, vis_in, frame_idx = None, None, None
    for k, name, d in sorted(qs, key=lambda q: (q[2]["video"], q[0], PROMPTS.index(q[1]))):
        if (k, name) in done:
            continue
        if d["video"] != video:
            video = d["video"]
            frames, frame_idx = uniform_frames(video, FRAMES)
            assert len(frames) == FRAMES, (video, len(frames))
            vis_in = m.inputs.visual(frames)
        text = prompt(d["question"], d["options"])
        batch = {key: v.cuda() for key, v in {**vis_in, **m.inputs.text([text], vis_in["image_grid_thw"], padding_side="left")}.items()}
        inp = m.llm_inputs(batch)
        rec = {"pair": k, "prompt": name, "id": d["id"], "scene": d["scene"], "options": d["options"], "gt": d["gt"],
               "frame_indices": [int(i) for i in frame_idx], "n_input_tokens": int(batch["input_ids"].shape[1]),
               "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "runs": {}}
        for cond in conds:
            m._geo = None
            if cond == "on" and m.vggt is not None:
                m.set_geometry(batch)
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
            finally:
                m._geo = None
            lg = hs[0, -1].float() @ m.qwen.lm_head.weight.float().T      # float32 logits
            z = {a: lg[ids[a][0]].item() for a in letters(d["options"])}
            top = int(lg.argmax())
            rec["runs"][cond] = {"logits": z, "pick": max(z, key=z.get), "top": [tok.decode([top]), lg[top].item()]}
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(f"  pair {k:2d} {name:12s} gt {d['gt']} " + " ".join(f"{c} {x['pick']}" for c, x in rec['runs'].items()) + f" "
              f"top {rec['runs']['on']['top'][0]!r} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)


def boot(values, scenes, n=10000, seed=0):
    """Mean and 95% interval, resampling scenes with replacement."""
    by = collections.defaultdict(list)
    for v, s in zip(values, scenes):
        by[s].append(v)
    groups = list(by.values())
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        means.append(np.mean([v for g in pick for v in g]))
    return float(np.mean(values)), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def report(args):
    pairs = json.load(open(f"{ROOT}/{args.prep}/pairs.json"))["pairs"]
    recs = {}
    for l in open(f"{ROOT}/{args.out}/{args.run}/away_pairs.jsonl"):
        r = json.loads(l)
        recs[(r["pair"], r["prompt"])] = r
    assert len(recs) == 3 * len(pairs), f"{len(recs)} of {3 * len(pairs)} prompts"
    res = {"run": args.run, "pairs": len(pairs), "scenes": len({p["scene"] for p in pairs})}
    rows = []
    for cond in [c for c in ("on", "off") if c in recs[(0, "toward")]["runs"]]:
        cat, S_al, S_pr, d_t, d_a, sc, keep_mask = collections.Counter(), [], [], [], [], [], []
        for k, p in enumerate(pairs):
            qT, qA = p["toward_quadrant"], p["away_quadrant"]
            assert ROT180[qT] == qA
            quad = lambda name: letters(recs[(k, name)]["options"])[recs[(k, name)]["runs"][cond]["pick"]]
            z = lambda name, q: recs[(k, name)]["runs"][cond]["logits"][{v: l for l, v in letters(recs[(k, name)]["options"]).items()}[q]]
            d = lambda name: z(name, qA) - z(name, qT)
            t, a = quad("toward"), quad("away")
            if t == qT and a == qA:
                c = "both correct"
            elif a == t:
                c = "keeps toward (toward correct)" if t == qT else "keeps toward (toward wrong)"
            elif a != qA:
                c = "other wrong quadrant"
            else:
                c = "away correct, toward wrong"
            cat[c] += 1
            d_t.append(d("toward")); d_a.append(d("away_aligned"))
            S_al.append(d("away_aligned") - d("toward")); S_pr.append(d("away") - d("toward")); sc.append(p["scene"])
            keep_mask.append(a == t)
            rows.append({"cond": cond, "pair": k, "toward": p["toward"], "away": p["away"], "q_T": qT, "pick_toward": t,
                         "pick_away": a, "pick_away_aligned": quad("away_aligned"), "category": c,
                         "d_toward": d("toward"), "d_away": d("away"), "d_away_aligned": d("away_aligned")})
        kept = [i for i, x in enumerate(keep_mask) if x]
        res[cond] = {
            "categories": dict(cat),
            "toward_correct": sum(r["pick_toward"] == r["q_T"] for r in rows if r["cond"] == cond),
            "away_correct": sum(r["pick_away"] == ROT180[r["q_T"]] for r in rows if r["cond"] == cond),
            "away_aligned_correct": sum(r["pick_away_aligned"] == ROT180[r["q_T"]] for r in rows if r["cond"] == cond),
            "d_toward": boot(d_t, sc), "d_away_aligned": boot(d_a, sc),
            "shift_aligned": {"mean_ci": boot(S_al, sc), "median": float(np.median(S_al)), "share_positive": float(np.mean(np.array(S_al) > 0))},
            "shift_printed": {"mean_ci": boot(S_pr, sc), "median": float(np.median(S_pr)), "share_positive": float(np.mean(np.array(S_pr) > 0))},
            "shift_aligned_when_away_repeats_toward": {"n": len(kept), "mean_ci": boot([S_al[i] for i in kept], [sc[i] for i in kept]) if kept else None,
                                                       "share_positive": float(np.mean([S_al[i] > 0 for i in kept])) if kept else None},
        }
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/misc/toward_away.py", **res, "rows": rows},
              open(f"{ROOT}/{args.out}/{args.run}/away_report.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--out", default="results/explainability/revsi")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    report(args) if args.report else run(args)


if __name__ == "__main__":
    main()
