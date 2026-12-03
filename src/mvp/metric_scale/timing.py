"""Time per video of the metric depth models of mvp.metric_scale.predict, all on one GPU, measured the same way.

  python -m mvp.metric_scale.timing --model da3_nested [--scenes 10]     # GPU job, the model's venv (see predict)
  python -m mvp.metric_scale.timing --model da3_nested --all-frames     # also: all 128 VGGT frames in one pass

For each variant the model is warmed up on one video, then timed on the next --scenes videos (32 frames each):
  model_s  the model's own time (backend run, CUDA synchronised)
  total_s  reading the frames, the model and resampling to the LiDAR grid
--all-frames (da3_nested only) gives the model all 128 frames VGGT used, read from the video, instead of the 32; the
depth at the 32 LiDAR-matched frames is saved as results/metric_scale/pred/da3_nested_128f/noK/<scene>.npz, so that
mvp.metric_scale.analyse scores it like the other runs.
Output: results/metric_scale/timing/<model>[_128f].json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from mvp.metric_scale.predict import BACKENDS, DATA, OUT, THIRD, to_grid

VGGT = Path("data/vggt/arkitscenes")
VIDEOS = Path("data/raw/VSI-Bench/arkitscenes")
TIMING = Path("results/metric_scale/timing")


def video_frames(scene, idx):
    """Frames idx (sorted) of the scene's video, RGB uint8, read sequentially."""
    cap, want, out, i = cv2.VideoCapture(str(VIDEOS / f"{scene}.mp4")), set(int(j) for j in idx), {}, 0
    while len(out) < len(want):
        ok, f = cap.read()
        assert ok, (scene, i)
        if i in want:
            out[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    return np.stack([out[int(j)] for j in idx])


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenes", type=int, default=10)
    ap.add_argument("--all-frames", action="store_true")
    args = ap.parse_args()
    assert not args.all_frames or args.model == "da3_nested"
    be = BACKENDS[args.model]()
    scenes = sorted(p.stem for p in DATA.glob("*.npz"))[: args.scenes + 1]
    t = time.perf_counter()
    model = be.load()
    res = {"model": args.model, "gpu": torch.cuda.get_device_name(), "load_s": time.perf_counter() - t,
           "frames": 128 if args.all_frames else 32, "variants": {}}
    for v in ("noK",) if args.all_frames else be.variants:
        rows = []
        for i, s in enumerate(scenes):
            t0 = time.perf_counter()
            z = np.load(DATA / f"{s}.npz")
            Ks = None if v == "noK" else z["K_vggt" if v == "Kvggt" else "K_gt"]
            if args.all_frames:
                vidx = np.load(VGGT / s / "frame_indices.npy")
                frames = video_frames(s, vidx)
                pos = np.searchsorted(vidx, z["frame_idx"])
                # the frames read here must be the ones paired with LiDAR in prep
                assert np.abs(frames[pos].astype(int) - z["frames"]).mean() < 3, s
            else:
                frames = z["frames"]
            with torch.no_grad():
                (depths, focals), t_model = timed(lambda: be.run(model, frames, Ks))
            if args.all_frames:
                depths, focals = [depths[j] for j in pos], [focals[j] for j in pos]
                out = OUT / "da3_nested_128f" / v
                out.mkdir(parents=True, exist_ok=True)
                np.savez(out / f"{s}.npz", depth=np.stack([to_grid(d, z["gt_depth"].shape[1:]) for d in depths]),
                         focal=np.array(focals, np.float32))
            else:
                [to_grid(d, z["gt_depth"].shape[1:]) for d in depths]
            if i:  # the first video is the warm-up
                rows.append({"scene": s, "model_s": t_model, "total_s": time.perf_counter() - t0})
        res["variants"][v] = {"model_s": float(np.median([r["model_s"] for r in rows])),
                              "total_s": float(np.median([r["total_s"] for r in rows])), "videos": rows}
        print(f"[{args.model}/{v}] model {res['variants'][v]['model_s']:.2f} s, total "
              f"{res['variants'][v]['total_s']:.2f} s per video ({res['gpu']})", flush=True)
    TIMING.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(TIMING / f"{args.model}{'_128f' if args.all_frames else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    sys.path.insert(0, str(THIRD))
    main()
