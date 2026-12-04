"""Rebuild pipeline sheets with split tracks merged at the point level."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PATCH = '''

# ---- added by merge_points.py: tracks merged at the point level when MERGE_POINTS_THRESHOLD is set ----
import os as _os
_collect_objects_unmerged = collect_objects


def collect_objects(scene, prompts, *args, **kwargs):
    objects = _collect_objects_unmerged(scene, prompts, *args, **kwargs)
    import merge_points
    if "MERGE_POINTS_MIN_SCORE" in _os.environ:
        objects = merge_points.drop_low_single_frame(objects, scene, prompts)
    if "MERGE_POINTS_THRESHOLD" not in _os.environ:
        return objects
    return merge_points.merge_tracks(objects, scene, prompts)
'''


def box(obj):
    pts = np.concatenate(obj["sample"])
    lo, hi = np.percentile(pts, [2, 98], axis=0)
    return np.median(pts, axis=0), lo, hi


def scene_scale_k(scene_dir):
    """Metres per unit for the scene of a rebuild's scene/ folder: the priors scale on MERGE_POINTS_K_ROOT's sheets."""
    from mvp.benchmarks import scene_scale
    name = Path(scene_dir).parents[1].name.replace("__", "/", 1)
    ratio, classes = scene_scale.prior_ratio(scene_scale.scene_longest(os.environ["MERGE_POINTS_K_ROOT"], name))
    return scene_scale.CALIBRATION * ratio if classes else scene_scale.FALLBACK


def drop_low_single_frame(objects, scene_dir, prompts):
    """collect_objects' output without the tracks seen in one frame whose best score is below MERGE_POINTS_MIN_SCORE."""
    cutoff = float(os.environ["MERGE_POINTS_MIN_SCORE"])
    scores = {}
    for pi in {pi for pi, _ in objects}:
        path = Path(scene_dir) / "tracks" / f"{prompts[pi].replace(' ', '_')}.scores.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: no track scores (tracked without rerun_detection's tracker copy)")
        scores[pi] = {int(t): s for t, s in json.loads(path.read_text()).items()}
    return {(pi, tid): obj for (pi, tid), obj in objects.items()
            if len(obj["frames"]) > 1 or scores[pi][tid] >= cutoff}


def merge_tracks(objects, scene_dir, prompts):
    """collect_objects' output with same-prompt tracks joined as the module docstring says."""
    from mvp.benchmarks import scene_scale
    threshold = float(os.environ["MERGE_POINTS_THRESHOLD"])
    cap = float(os.environ["MERGE_POINTS_CAP"]) if os.environ.get("MERGE_POINTS_CAP") else None
    k = scene_scale_k(scene_dir)
    out = {}
    size_aware = os.environ.get("MERGE_POINTS_SIZE") == "1"
    for pi in sorted({pi for pi, _ in objects}):
        items = {key: obj for key, obj in objects.items() if key[0] == pi}
        # --size-threshold: centres within the prompt's typical size merge (scene_scale.PRIORS), else --threshold
        thr = scene_scale.PRIORS[prompts[pi]] if size_aware and prompts[pi] in scene_scale.PRIORS else threshold
        limit = cap * scene_scale.PRIORS[prompts[pi]] if cap and prompts[pi] in scene_scale.PRIORS else None
        if cap and limit is None:
            out.update(items)
            continue
        while True:
            boxes = {key: box(obj) for key, obj in items.items()}
            best = None
            keys = sorted(items)
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    if set(items[a]["frames"]) & set(items[b]["frames"]):
                        continue
                    (ca, la, ha), (cb, lb, hb) = boxes[a], boxes[b]
                    d = k * float(np.linalg.norm(ca - cb))
                    if not (d <= thr or (np.all(la <= hb) and np.all(lb <= ha))):
                        continue
                    if limit is not None:
                        pts = np.concatenate(items[a]["sample"] + items[b]["sample"])
                        lo, hi = np.percentile(pts, [2, 98], axis=0)
                        if k * float((hi - lo).max()) > limit:
                            continue
                    if best is None or d < best[0]:
                        best = (d, a, b)
            if best is None:
                break
            _, a, b = best
            joined = {"frames": {**items[a]["frames"], **items[b]["frames"]},
                      "sample": items[a]["sample"] + items[b]["sample"]}
            if "lo" in items[a]:  # the old code also keeps each track's full min / max
                joined["lo"] = np.minimum(items[a]["lo"], items[b]["lo"])
                joined["hi"] = np.maximum(items[a]["hi"], items[b]["hi"])
            del items[a], items[b]
            items[min(a, b)] = joined
        out.update(items)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets", required=True, help="the sheets folder to copy (and to take the priors scale from)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", required=True, help="a file with one <dataset>/<scene> per line")
    ap.add_argument("--code", required=True, help="the src/ tree whose scene_sheet_creator.py computes the rows")
    ap.add_argument("--dense-root", default=str(Path(__file__).resolve().parents[2] / "data" / "vggt"))
    ap.add_argument("--threshold", type=float, default=0.5, help="metres between centres")
    ap.add_argument("--size-threshold", action="store_true",
                    help="a prompt with a typical size (scene_scale.PRIORS) merges within that size instead of --threshold")
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--no-merge", action="store_true", help="rebuild only, as rebuild_scene_sheets.py does")
    ap.add_argument("--min-single-frame-score", type=float, default=None,
                    help="drop tracks seen in one frame whose best detection score is below this")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    code = out.parent / (out.name + ".code")
    for p in (out, code):
        if p.exists():
            shutil.rmtree(p)
    shutil.copytree(args.code, code / "src")
    with open(code / "src/mvp/openvocab_adapter/scene_sheet_creator.py", "a") as f:
        f.write(PATCH)
    shutil.copy(Path(__file__), code / "merge_points.py")
    scenes = [s.replace("/", "__") for s in Path(args.scenes).read_text().split() if s.strip()]
    out.mkdir(parents=True)
    shutil.copy(Path(args.sheets) / "index.csv", out / "index.csv")
    for s in scenes:
        shutil.copytree(Path(args.sheets) / s, out / s)
    env = {**os.environ, "PYTHONPATH": f"{code / 'src'}{os.pathsep}{code}", "MERGE_POINTS_K_ROOT": str(args.sheets)}
    if not args.no_merge:
        env["MERGE_POINTS_THRESHOLD"] = str(args.threshold)
        if args.size_threshold:
            env["MERGE_POINTS_SIZE"] = "1"
        if args.cap:
            env["MERGE_POINTS_CAP"] = str(args.cap)
    if args.min_single_frame_score is not None:
        env["MERGE_POINTS_MIN_SCORE"] = str(args.min_single_frame_score)
    cmd = [sys.executable, str(code / "src/mvp/openvocab_adapter/rebuild_scene_sheets.py"), "--root", str(out),
           "--source", "pipeline", "--dense-root", args.dense_root, "--workers", str(args.workers), "--scenes", *scenes]
    status = subprocess.run(cmd, env=env).returncode
    if not args.no_merge:  # the scale of the unmerged rows (module docstring)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from mvp.benchmarks import scene_scale
        for s in scenes:
            longest = scene_scale.scene_longest(str(args.sheets), s.replace("__", "/", 1))
            (out / s / "subset-uniform16" / scene_scale.SCALE_ROWS).write_text(json.dumps(
                {"longest": longest, "from": "the unmerged rows of merge_points.py --sheets"}, indent=1))
    sys.exit(status)


if __name__ == "__main__":
    main()
