"""Download the ARKitScenes 3DOD scenes of VSI-Bench (low-res RGB, LiDAR depth, intrinsics, poses), the ground truth
for the metric-scale comparison (mvp.metric_scale).

  python -m mvp.metric_scale.fetch [--workers 8]          # in a Slurm job, never on the login node

Source: https://github.com/apple/ARKitScenes (threedod, CC BY-NC-SA 4.0). Each scene is tried in the Validation and
the Training split. Only <id>_frames/{lowres_wide,lowres_depth,lowres_wide_intrinsics,lowres_wide.traj} are kept.
Output: data/raw/ARKitScenes-3dod/<id>/
"""
import argparse
import io
import json
import shutil
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod"
OUT = Path("data/raw/ARKitScenes-3dod")
META = Path("data/raw/VSI-Bench/meta_info/arkitscenes_meta_info_val.json")
KEEP = ("lowres_wide/", "lowres_depth/", "lowres_wide_intrinsics/", "lowres_wide.traj")


def fetch(vid):
    done = OUT / vid / ".complete"
    if done.exists():
        return vid, "cached"
    for split in ("Validation", "Training"):
        try:
            with urllib.request.urlopen(f"{BASE}/{split}/{vid}.zip", timeout=120) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code != 404 and e.code != 403:
                raise
    else:
        return vid, "missing"
    tmp = OUT / f".{vid}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.namelist():
            rel = m.split(f"{vid}_frames/", 1)[-1] if f"{vid}_frames/" in m else None
            if rel and rel.startswith(KEEP) and not m.endswith("/"):
                p = tmp / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(m))
    shutil.rmtree(OUT / vid, ignore_errors=True)
    tmp.rename(OUT / vid)
    (OUT / vid / ".complete").write_text(split)
    return vid, f"{split} {len(data) / 1e6:.0f} MB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ids = sorted(json.load(open(META)))
    with ThreadPoolExecutor(args.workers) as ex:
        for vid, status in ex.map(fetch, ids):
            print(vid, status, flush=True)


if __name__ == "__main__":
    main()
