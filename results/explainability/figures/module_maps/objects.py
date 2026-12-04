"""Target-object rows of the mirrored-video contrast (patch_contrast.py --object-rows, suffix _objects). Login node.

Scores as aggregate.py for contrast B (d = z_ans(a) - z_ans(b); b<-a: d(b <- a_S) - d(b); a<-b: d(a) - d(a <- b_S);
> 0 means the patched component carries the source run's answer). Changed-label cases only. Per (direction, site, row):
mean over questions and 95% bootstrap interval over videos (aggregate.boot). Paired contrasts per question:
  target - random   V_target minus the size-matched V_random at the same site
  share             mean over questions of V_target (or V_rest) divided by the mean of V_mirror at the same site
Writes objects.json; with --figure, the per-layer figure of each checkpoint (no title, no source line: report style).
"""
import json, sys
import numpy as np
sys.path.insert(0, "/shared/workspace/povejmo/math/projects/mvp/.worktrees/interpretability/results/figures/module_maps")
from aggregate import ROOT, RUNS, boot, records

ROWS = ["V_mirror", "V_target", "V_random", "V_rest"]


def per_case(run):
    """{(dir, site, row): [(video, effect)]}, number of cases, invariant cases left out, failed checks."""
    R = records(run, "fine_B_reflection_objects_shard*of*.jsonl")
    invariant = [c["case"] for c in R if "b" not in c["answers"]]
    R = [c for c in R if c["case"] not in invariant]
    out = {}
    for c in R:
        L = c["letters"]
        ia, ib = L.index(c["answers"]["a"]), L.index(c["answers"]["b"])
        d = lambda z: z[ia] - z[ib]
        base = {s: v["z"] for s, v in c["baseline"].items()}
        for cell in c["cells"]:
            z = cell["z"]
            e = d(z) - d(base["b"]) if cell["dir"] == "b<-a" else d(base["a"]) - d(z)
            out.setdefault((cell["dir"], cell["site"], cell["row"]), []).append((c["video"], e))
        for nz in c["noop"]:                                     # verified zero: effect 0, not run
            out.setdefault((nz["dir"], nz["site"], nz["row"]), []).append((c["video"], 0.0))
    return out, len(R), invariant, [c["case"] for c in R if c["failed"]], R


def summarise(run):
    P, n, invariant, failed, R = per_case(run)
    cells = {}
    for (dr, site, row), v in P.items():
        vids, vals = zip(*v)
        mean, ci = boot(vals, vids)
        cells[f"{dr}|{site}|{row}"] = {"mean": mean, "ci": ci, "n": len(vals)}
    paired, share = {}, {}
    for (dr, site, row), v in P.items():
        if row != "V_target":
            continue
        t, r = dict(v), dict(P[(dr, site, "V_random")])
        vids = sorted(t)
        diff = [t[k] - r[k] for k in vids]
        mean, ci = boot(diff, vids)
        paired[f"{dr}|{site}"] = {"mean": mean, "ci": ci, "n": len(vids)}
        mir = np.mean([x for _, x in P[(dr, site, "V_mirror")]])
        share[f"{dr}|{site}"] = {row2: float(np.mean([x for _, x in P[(dr, site, row2)]]) / mir) if abs(mir) > 0.25 else None
                                 for row2 in ("V_target", "V_rest")}
    sizes = [c["object_rows"]["n"] for c in R]
    return {"n_cases": n, "invariant_excluded": invariant, "failed": failed, "cells": cells, "target_minus_random": paired,
            "share_of_V_mirror": share, "patches_per_question": {k: [int(np.median([s[k] for s in sizes])), min(s[k] for s in sizes), max(s[k] for s in sizes)]
                                                                 for k in ("V_target", "V_random", "V_rest")},
            "shortfall_questions": sum(bool(c["object_rows"]["shortfall"]) for c in R)}


def figure(run, S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import glob
    for f in glob.glob("/shared/workspace/povejmo/fonts/open-sans/**/*.ttf", recursive=True):
        font_manager.fontManager.addfont(f)
    INK, GREY, RULE, GRID, ACC = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844"
    plt.rcParams.update({"font.family": "Open Sans", "font.size": 7.5, "axes.edgecolor": RULE, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.labelsize": 7.5})
    style = {"V_target": dict(color=ACC, lw=1.8, ls="-", marker="o", ms=2.5, label="Target patches ($V_{target}$)"),
             "V_random": dict(color="#9aa1ab", lw=1.2, ls="-", marker="s", ms=2, label="Size-matched random ($V_{random}$)"),
             "V_rest": dict(color=GREY, lw=1.2, ls="--", label="All but the target ($V_{rest}$)"),
             "V_mirror": dict(color=INK, lw=1.0, ls=":", label="All patches ($V$, mirror-matched)")}
    CM = 1 / 2.54
    fig, axes = plt.subplots(2, 2, figsize=(16 * CM, 9.5 * CM), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.25, hspace=0.3, wspace=0.2)
    from matplotlib.transforms import blended_transform_factory
    dirs = [("b<-a", "Original into mirrored run"), ("a<-b", "Mirrored into original run")]   # recipient <- source
    for i, (dr, dname) in enumerate(dirs):
        for j, kind in enumerate(["mix", "mlp"]):
            ax = axes[i, j]
            ax.axhline(0, color=RULE, lw=0.8, zorder=0)
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            for row in ["V_mirror", "V_rest", "V_random", "V_target"]:
                ys = [S["cells"][f"{dr}|{kind}@{l}|{row}"]["mean"] for l in range(24)]
                lo = [S["cells"][f"{dr}|{kind}@{l}|{row}"]["ci"][0] for l in range(24)]
                hi = [S["cells"][f"{dr}|{kind}@{l}|{row}"]["ci"][1] for l in range(24)]
                ax.plot(range(24), ys, **style[row], zorder=3)
                if row == "V_target":
                    ax.fill_between(range(24), lo, hi, color=ACC, alpha=0.15, lw=0, zorder=2)
            tr = blended_transform_factory(ax.transData, ax.transAxes)
            for l in (3, 7, 11, 15, 19, 23):                     # softmax-attention layers
                ax.plot(l, 0.0, marker="v", color=GREY, ms=3.5, clip_on=False, zorder=4, transform=tr)
            ax.set_title(dname + (", mixer" if kind == "mix" else ", MLP"), loc="left", color=GREY, fontsize=7, pad=3)
            ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
            if j == 0:
                ax.set_ylabel("Effect on $d$ (logits)")
            if i == 1:
                ax.set_xlabel(f"Decoder layer ({'mixer' if kind == 'mix' else 'MLP'} output)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    order = [lab.index(s["label"]) for s in style.values()]
    from matplotlib.lines import Line2D
    hs = [h[k] for k in order] + [Line2D([], [], color=GREY, marker="v", ls="none", ms=3.5)]
    ls = [lab[k] for k in order] + ["Softmax-attention layer"]
    fig.legend(hs, ls, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.54, 0.0), columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    res = {}
    for run, name in RUNS.items():
        S = summarise(run)
        res[run] = S
        print(f"{name}: {S['n_cases']} changed-label questions, invariant left out {S['invariant_excluded']}, failed {S['failed'] or 'none'}, "
              f"patches per question (median, min, max) {S['patches_per_question']}, shortfall in {S['shortfall_questions']} questions")
        for dr in ("b<-a", "a<-b"):
            top = sorted(((k, v) for k, v in S["cells"].items() if k.startswith(dr) and k.endswith("|V_mirror")), key=lambda kv: -abs(kv[1]["mean"]))[:6]
            for k, v in top:
                site = k.split("|")[1]
                g = lambda row: S["cells"][f"{dr}|{site}|{row}"]
                t = S["target_minus_random"][f"{dr}|{site}"]
                print(f"  {dr} {site:7s} V {v['mean']:+.2f}  target {g('V_target')['mean']:+.2f} [{g('V_target')['ci'][0]:+.2f}, {g('V_target')['ci'][1]:+.2f}]"
                      f"  random {g('V_random')['mean']:+.2f}  rest {g('V_rest')['mean']:+.2f}  target-random {t['mean']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}]")
        if "--figure" in sys.argv:
            figure(run, S, f"{ROOT}/results/figures/module_maps/objects_B_reflection_{run}")
    json.dump(res, open(f"{ROOT}/results/figures/module_maps/objects.json", "w"))
