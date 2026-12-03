"""Pair VSI-Bench ARKitScenes video frames with ARKitScenes LiDAR depth, for the metric-scale comparison.

  python -m mvp.metric_scale.prep [--frames 32]            # CPU job; needs mvp.metric_scale.fetch and data/vggt

For each scene, every 4th of the 128 VGGT frames (32) is used. VSI-Bench videos are the ARKit wide camera at 640x480
and 30 fps, rotated upright; the LiDAR depth (lowres_depth, 256x192, ~10 fps) is in the sensor orientation. The
rotation and the time offset between video and depth are found by image matching on 8 probe frames; each frame is
then paired with the nearest depth frame and kept if it is within 60 ms and its image correlation is >= 0.8.
Depth maps are rotated upright, so everything below is in the video's orientation.

Output data/metric_scale/<scene>.npz:
  frames     uint8   [F,H,W,3]   video frames (H,W = video size)
  gt_depth   float32 [F,h,w]     LiDAR z-depth in metres (h,w = 192x256 or 256x192), 0 = invalid
  vggt_depth float32 [F,h,w]     VGGT depth resampled to the LiDAR grid (bilinear), VGGT units
  vggt_conf  float32 [F,h,w]     VGGT depth confidence, same grid
  K_gt       float32 [F,3,3]     ARKit intrinsics, in pixels of the video frame
  K_vggt     float32 [F,3,3]     VGGT intrinsics, in pixels of the video frame
  frame_idx, dt, corr            video frame index, video-to-depth time gap (s), image correlation
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from decord import VideoReader, cpu

from mvp.paths import VGGT_DIR

RAW = Path("data/raw/ARKitScenes-3dod")
VIDEOS = Path("data/raw/VSI-Bench/arkitscenes")
OUT = Path("data/metric_scale")


def gray(img, size):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def corr(a, b):
    return float((a * b).mean())


def load_scene(vid):
    d = RAW / vid
    names = sorted((d / "lowres_wide").glob("*.png"), key=lambda p: float(p.stem.split("_")[1]))
    ts = np.array([float(p.stem.split("_")[1]) for p in names])
    return d, names, ts


def match(frames_probe, t_probe, names, ts, landscape):
    """Rotation k (np.rot90 of the sensor image) and time offset of the depth clock relative to video time."""
    cache = {}

    def lowres(i, k, size):
        key = (i, k, size)
        if key not in cache:
            img = cv2.cvtColor(cv2.imread(str(names[i])), cv2.COLOR_BGR2RGB)
            cache[key] = gray(np.rot90(img, k), size)
        return cache[key]

    ks = (0, 2) if landscape else (1, 3)
    size = (64, 48) if landscape else (48, 64)
    votes = []
    for f, t in zip(frames_probe, t_probe):
        g = gray(f, size)
        near = np.where(np.abs(ts - ts[0] - t) < 4.0)[0]
        best = max(((corr(g, lowres(i, k, size)), k, ts[i] - ts[0] - t) for i in near for k in ks))
        votes.append(best)
    k = max(ks, key=lambda kk: sum(v[1] == kk for v in votes))
    offset = float(np.median([v[2] for v in votes if v[1] == k]))
    return k, offset, votes


def resample(a, shape):
    """Bilinear resample of a [F,H,W] map onto a grid of the same field of view."""
    return np.stack([cv2.resize(x.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) for x in a])


def prep(vid, n_frames):
    d, names, ts = load_scene(vid)
    vg = VGGT_DIR / "arkitscenes" / vid
    meta = json.load(open(vg / "meta.json"))
    vidx = np.load(vg / "frame_indices.npy")
    sel = np.arange(len(vidx))[:: max(1, len(vidx) // n_frames)][:n_frames]
    vr = VideoReader(str(VIDEOS / f"{vid}.mp4"), ctx=cpu(0))
    fps = vr.get_avg_fps()
    frames = vr.get_batch(vidx[sel].tolist()).asnumpy()
    H, W = frames.shape[1:3]
    landscape = W > H
    probe = np.linspace(0, len(sel) - 1, 8).astype(int)
    k, offset, votes = match(frames[probe], vidx[sel][probe] / fps, names, ts, landscape)

    pin = [np.loadtxt(d / "lowres_wide_intrinsics" / (p.stem + ".pincam")) for p in names]
    keep, gt, K_gt, dts, cors = [], [], [], [], []
    for j, s in enumerate(sel):
        t = vidx[s] / fps + offset + ts[0]
        i = int(np.argmin(np.abs(ts - t)))
        img = cv2.cvtColor(cv2.imread(str(names[i])), cv2.COLOR_BGR2RGB)
        img = np.ascontiguousarray(np.rot90(img, k))
        size = (img.shape[1], img.shape[0])
        c = corr(gray(frames[j], size), gray(img, size))
        dt = float(ts[i] - t)
        if abs(dt) > 0.06 or c < 0.8:
            continue
        dep = cv2.imread(str(d / "lowres_depth" / names[i].name), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        dep = np.ascontiguousarray(np.rot90(dep, k))
        w0, h0, fx, fy, cx, cy = pin[i]
        # rotate the pinhole by k*90 degrees counter-clockwise (np.rot90), then scale to the video frame
        for _ in range(k):
            w0, h0, fx, fy, cx, cy = h0, w0, fy, fx, cy, w0 - cx
        sx, sy = W / w0, H / h0
        K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]], np.float32)
        keep.append(j), gt.append(dep), K_gt.append(K), dts.append(dt), cors.append(c)
    if len(keep) < 8:
        return {"scene": vid, "status": "too few matched frames", "matched": len(keep), "k": k, "offset": offset,
                "probe_corr": [round(v[0], 3) for v in votes]}
    keep = np.array(keep)
    gt = np.stack(gt)
    depth = np.load(vg / "depth.npy", mmap_mode="r")[sel[keep]].astype(np.float32)
    conf = np.load(vg / "depth_conf.npy", mmap_mode="r")[sel[keep]].astype(np.float32)
    h_in, w_in = meta["input_hw"]
    assert abs(w_in / h_in - W / H) < 0.02, (meta["input_hw"], W, H)
    Kv = np.load(vg / "intrinsic.npy")[sel[keep]].astype(np.float32).copy()
    Kv[:, 0] *= W / w_in
    Kv[:, 1] *= H / h_in
    np.savez(OUT / f"{vid}.npz", frames=frames[keep], gt_depth=gt, vggt_depth=resample(depth, gt.shape[1:]),
             vggt_conf=resample(conf, gt.shape[1:]), K_gt=np.stack(K_gt), K_vggt=Kv, frame_idx=vidx[sel[keep]],
             dt=np.array(dts, np.float32), corr=np.array(cors, np.float32))
    return {"scene": vid, "status": "ok", "matched": len(keep), "k": k, "offset": round(offset, 3),
            "median_corr": round(float(np.median(cors)), 3), "fx_gt": float(np.median(np.stack(K_gt)[:, 0, 0])),
            "fx_vggt": float(np.median(Kv[:, 0, 0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ids = args.only or sorted(p.name for p in RAW.iterdir() if (p / ".complete").exists())
    log = []
    for vid in ids:
        try:
            r = prep(vid, args.frames)
        except Exception as e:  # noqa: BLE001 - report and keep going
            r = {"scene": vid, "status": f"error: {type(e).__name__}: {e}"}
        print(json.dumps(r), flush=True)
        log.append(r)
    json.dump(log, open(OUT / "prep_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
