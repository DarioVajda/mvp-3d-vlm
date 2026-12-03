"""Compare the per-video metric scale each depth model gives VGGT with the scale from LiDAR.

  python -m mvp.metric_scale.analyse          # small numpy work; reads data/metric_scale and results/metric_scale/pred

For a video, the scale s converts VGGT units to metres. Pixels used: VGGT depth confidence at or above the video's
median (as for the fused cloud in mvp.reconstruction.extract), over the 28-32 frames of mvp.metric_scale.prep.
  true scale   s_gt = median(LiDAR depth / VGGT depth)   over those pixels with valid LiDAR
  model scale  s_m  = median(model depth / VGGT depth)   over those pixels with a model prediction (all of them,
                                                          as in the scene-sheet pipeline, which has no LiDAR)
  error        s_m / s_gt - 1, so +10 % means distances and sizes come out 10 % too large.
Also reported: the model's own depth error against LiDAR (mean |d - d_gt| / d_gt per pixel), and a "no model"
baseline that uses one fixed scale for every video (the median s_gt of the other videos).

Time per video (model only, 32 frames, one B200) comes from mvp.metric_scale.timing, if it has been run.

Output: results/metric_scale/per_scene.csv, summary.json, summary.md
"""
import json
from pathlib import Path

import numpy as np

DATA = Path("data/metric_scale")
PRED = Path("results/metric_scale/pred")
OUT = Path("results/metric_scale")
TIMING = OUT / "timing"


def masks(z):
    conf, vd = z["vggt_conf"], z["vggt_depth"]
    m = (conf >= np.median(conf)) & (vd > 0) & np.isfinite(vd)
    return m, m & (z["gt_depth"] > 0)


def stats(err):
    a = np.abs(err)
    return {"n": int(len(err)), "median_abs": float(np.median(a)), "mean_abs": float(a.mean()),
            "within_5": float((a < 0.05).mean()), "within_10": float((a < 0.10).mean()),
            "within_20": float((a < 0.20).mean()), "median_signed": float(np.median(err)),
            "worst": float(a.max())}


def main():
    scenes = sorted(p.stem for p in DATA.glob("*.npz"))
    truth, rows = {}, []
    for s in scenes:
        z = np.load(DATA / f"{s}.npz")
        m, mg = masks(z)
        truth[s] = {"s_gt": float(np.median(z["gt_depth"][mg] / z["vggt_depth"][mg])),
                    "portrait": bool(z["gt_depth"].shape[1] > z["gt_depth"].shape[2]), "frames": int(len(m))}
    s_all = np.array([truth[s]["s_gt"] for s in scenes])
    loo = np.array([np.median(np.delete(s_all, i)) for i in range(len(scenes))])
    results = {"no_model/fixed_scale": {s: {"err": float(loo[i] / s_all[i] - 1)} for i, s in enumerate(scenes)}}

    for run in sorted(p for p in PRED.glob("*/*") if p.is_dir()):
        name = f"{run.parent.name}/{run.name}"
        res = {}
        for s in scenes:
            f = run / f"{s}.npz"
            if not f.exists():
                continue
            z, p = np.load(DATA / f"{s}.npz"), np.load(f)["depth"]
            m, mg = masks(z)
            mm = m & np.isfinite(p)
            mgp = mg & np.isfinite(p)
            if mm.sum() < 100:
                continue
            s_m = float(np.median(p[mm] / z["vggt_depth"][mm]))
            g = z["gt_depth"][mgp]
            res[s] = {"err": s_m / truth[s]["s_gt"] - 1, "depth_absrel": float(np.mean(np.abs(p[mgp] - g) / g)),
                      "coverage": float(mm.sum() / m.sum())}
        results[name] = res

    summary = {}
    for name, res in results.items():
        if not res:
            continue
        err = np.array([r["err"] for r in res.values()])
        row = stats(err)
        row["missing"] = len(scenes) - len(res)
        if "depth_absrel" in next(iter(res.values())):
            row["depth_absrel"] = float(np.median([r["depth_absrel"] for r in res.values()]))
        for orient, flag in (("landscape", False), ("portrait", True)):
            e = [r["err"] for s, r in res.items() if truth[s]["portrait"] == flag]
            row[f"median_abs_{orient}"] = float(np.median(np.abs(e))) if e else None
        # one global correction factor for the model's bias, fitted on the other videos (leave-one-out)
        logr = np.log1p(err)
        corr = np.array([np.exp(np.median(np.delete(logr, i))) for i in range(len(err))])
        row["median_abs_after_global_correction"] = float(np.median(np.abs((1 + err) / corr - 1)))
        model, variant = name.split("/")
        tf = TIMING / f"{model}.json"
        if tf.exists():
            row["seconds_per_video"] = json.load(open(tf))["variants"].get(variant, {}).get("model_s")
        summary[name] = row
        for s, r in res.items():
            rows.append({"run": name, "scene": s, **truth[s], **r})

    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["run", "scene", "s_gt", "portrait", "frames", "err", "depth_absrel", "coverage"]
    with open(OUT / "per_scene.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    order = sorted(summary, key=lambda k: summary[k]["median_abs"])
    json.dump({"scenes": len(scenes), "runs": {k: summary[k] for k in order}}, open(OUT / "summary.json", "w"), indent=1)

    pct = lambda x: "" if x is None else f"{100 * x:.1f}"  # noqa: E731
    sec = lambda x: "" if x is None else f"{x:.2f}"  # noqa: E731
    lines = [f"Per-video scale error against LiDAR, {len(scenes)} ARKitScenes videos of VSI-Bench "
             "(median over videos; +x % = too large).", "",
             "| Model / camera | Median error % | Within 5 % | Within 10 % | Within 20 % | Bias % | Worst % "
             "| After global correction % | Landscape % | Portrait % | Depth error % | Seconds per video | Videos |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in order:
        r = summary[k]
        lines.append(f"| {k} | {pct(r['median_abs'])} | {pct(r['within_5'])} | {pct(r['within_10'])} | "
                     f"{pct(r['within_20'])} | {pct(r['median_signed'])} | {pct(r['worst'])} | "
                     f"{pct(r['median_abs_after_global_correction'])} | {pct(r['median_abs_landscape'])} | "
                     f"{pct(r['median_abs_portrait'])} | {pct(r.get('depth_absrel'))} | "
                     f"{sec(r.get('seconds_per_video'))} | {r['n']} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
