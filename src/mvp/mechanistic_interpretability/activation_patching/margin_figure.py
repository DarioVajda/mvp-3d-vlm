"""Figure 3.1(b) of the report: share of the log-odds margin recovered when one group of positions of the fusion-off
run receives the geometry-on states after decoder layer l (SpaceTime-VLM seed 0, 211 VSI-Bench relative-direction
questions; visual tokens V, text tokens T including the answer position t, t alone, and V and T together). Band:
95% bootstrap interval over videos. Data: task-results/.../page/v10_all/patch_both.json (aggregate_patch_both.py).
Output results/explainability/paper_figs/mech_where.{png,pdf}.
  PYTHONPATH=src python3 -m mvp.mechanistic_interpretability.activation_patching.margin_figure   (matplotlib, no model)
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from mvp.mechanistic_interpretability.shared.figure_style import ACC, GREY, ROOT, SIZE, TXT, VIS, legend, save, style

PATCH = f"{ROOT}/task-results/2026-11-15-lm-attention-weights-3584/page/v10_all/patch_both.json"


def where():
    P = json.load(open(PATCH))["2B_v10_xa3_qknu_s0"]
    assert P["n"] == 211
    L = [int(l) for l in P["layers"]]
    rec, terms = P["recovered"], P["terms"]["on2off"]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.84, bottom=0.18)
    # (label, values [layer] -> (mean, lo, hi) or a point estimate, colour, line style, marker)
    S = [("Visual tokens $V$", [rec["V"][str(l)] for l in L], VIS, "-", "o"),
         ("Text tokens $T$ (incl. $t$)", [rec["T"][str(l)] for l in L], TXT, "-", "s"),
         ("Answer token $t$", [rec["last"][str(l)] for l in L], ACC, "-", "D"),
         ("$V$ and $T$ together", [rec["VT"][str(l)] for l in L], GREY, "--", None)]
    for lab, v, col, ls, mk in S:
        v = np.array([x if isinstance(x, (list, tuple)) else (x, x, x) for x in v], dtype=float)
        if mk:                                                           # no band on the dashed line, to keep it light
            ax.fill_between(L, v[:, 1], v[:, 2], color=col, alpha=0.2, lw=0, zorder=1)
        ax.plot(L, v[:, 0], color=col, ls=ls, lw=1.4, marker=mk, ms=2.8, label=lab, zorder=3)
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    ax.set_xticks([3, 5, 7, 9, 11, 13, 15, 19])
    ax.set_xlim(2.3, 19.7)
    ax.set_ylim(-0.08, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel(r"Layer $\ell$")
    ax.set_ylabel("Log-odds margin recovered")
    style(ax)
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2)   # above: no empty corner
    save(fig, "mech_where")


if __name__ == "__main__":
    where()
