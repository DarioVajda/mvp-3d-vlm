"""SAM 3 object masks for VSI-Bench questions, pooled to visual token positions, in the format detail.py writes
(<id>_masks.npz: one array per object phrase with the mask coverage of each of the N visual token positions, plus
frame_of_cell), so that lm_attention.py can compute object enrichment without running the full detail analysis.
Masks depend only on the question's frames, not on the checkpoint; the same file is written for every run in --runs.
Existing mask files (e.g. from detail.py) are left as they are. No model other than SAM 3 is loaded.

  python -m mvp.mechanistic_interpretability.attention_tests.object_masks --ids 3581 2480 --runs 2B_v10_xa3_qknu_s0 2B_v9_fmix_additive_s0 --out results/explainability/detail_v10
"""
import argparse, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.benchmarks.vsibench import load_vsibench
from mvp.fusion.inputs import EVAL_PIXELS, InputBuilder, uniform_frames
from mvp.mechanistic_interpretability import ROOT
from mvp.explain import one_question as OQ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5, help="SAM 3 score threshold (detail.py uses 0.5)")
    ap.add_argument("--out", default="results/explainability/detail_v10")
    ap.add_argument("--info", default=None, help="detection summary to write (default <out>/masks_sam3.json); parallel "
                                                 "shards must each write their own file")
    args = ap.parse_args()
    from transformers import AutoProcessor
    builder = InputBuilder(AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B", **EVAL_PIXELS))
    by_id = load_vsibench("full").set_index("id", drop=False)
    info_p = f"{ROOT}/{args.info}" if args.info else f"{ROOT}/{args.out}/masks_sam3.json"
    info = json.load(open(info_p)) if os.path.exists(info_p) else {}
    t0 = time.time()
    for qid in args.ids:
        paths = [f"{ROOT}/{args.out}/{r}/{qid}_masks.npz" for r in args.runs]
        if all(os.path.exists(p) for p in paths) and str(qid) in info:
            continue
        doc = dict(by_id.loc[qid])
        phrases = OQ.phrases_of(doc)
        frames, idx = uniform_frames(doc["video_path"], 32)
        grids = builder.visual(frames)["image_grid_thw"].tolist()
        cells, pix, det = OQ.object_masks_sam3(frames, phrases, grids, args.thr, 3, "cuda")
        n_per = [(g[1] // 2) * (g[2] // 2) for g in grids]
        fr = np.concatenate([np.full(n, t) for t, n in enumerate(n_per)])
        for p in paths:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if not os.path.exists(p):
                np.savez_compressed(p, **cells, frame_of_cell=fr)
        info[str(qid)] = {"type": doc["question_type"], "frame_idx": [int(i) for i in idx],
                          "objects": {p: {"role": phrases[p], "frames_detected": int(sum(m.any() for m in pix[p])),
                                          "area": float(np.asarray(cells[p]).sum()),
                                          # instances united per frame (at most 3) and their scores: a frame with
                                          # more than one may include an instance the question does not mean
                                          "instances": [len(d) for d in det[p]],
                                          "scores": [[s for s, _ in d] for d in det[p]],
                                          "boxes": [[b for _, b in d] for d in det[p]]} for p in phrases}}
        json.dump(info, open(info_p, "w"), indent=1)
        print(f"{qid} {doc['question_type'][21:]} {[(p, v['role'], v['frames_detected']) for p, v in info[str(qid)]['objects'].items()]} "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {info_p}", flush=True)


if __name__ == "__main__":
    main()
