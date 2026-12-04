"""Causal-trace figure of the geometry's effect, laid out after Meng et al. (2022, Fig. 1): a schematic of the two runs
and the patch on top, heatmaps of the patching results below. Paper-figure exceptions of docs/chart_style.md as in
shared/figure_style.py (no chart title, no source line; the LaTeX caption says what is shown). Nothing is fitted or
selected here; every number is read from stored results.

  (a)-(d)  schematic: the geometry-on run, the geometry-off run, the copy of one group's hidden states after layer l
           from the first into the second, and the margin read at the answer position t.
  (e)      recovered(S, l): geometry-on states at S copied into the geometry-off run, the rest left off.
  (f)      disrupted(S, l): geometry-off states at S copied into the geometry-on run, the rest left on.
           Rows of (e) and (f): the visual tokens V, the frame markers M, the text after the video without t, and t;
           together with the system positions they cover the prompt once.
  (g)      recovered(S, l) for the parts of the text after the video, at the five layers where they were patched.
  Every cell: sum_i sign(g_i) (patched margin change)_i / sum_i |g_i|, g_i = m_on - m_off, SpaceTime-VLM seed 0,
  211 VSI-Bench relative-direction questions (aggregate_patch_both.py). Colour clipped to [0, 1]; the printed
  values are not clipped.

  Data: task-results/2026-11-15-lm-attention-weights-3584/page/v10_all/patch_both.json

Needs matplotlib, which the project venv does not have; run with the login node's python3 (light, no model):
  python3 src/mvp/mechanistic_interpretability/misc/causal_trace_figure.py
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
PATCH = f"{ROOT}/task-results/2026-11-15-lm-attention-weights-3584/page/v10_all/patch_both.json"
OUT = f"{ROOT}/results/explainability/paper_figs"
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, RULE, ACC = "#232830", "#5f6670", "#c9ced6", "#133844"
VIS, TXT, ACC_LIGHT, OFF, FLOW = "#4b8a45", "#7a5ba8", "#7fa3ae", "#e4e7eb", "#b9cfe0"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 7.5, "text.color": INK, "axes.labelcolor": INK,
                     "axes.labelsize": 8, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE,
                     "axes.linewidth": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 0,
                     "mathtext.fontset": "custom", "mathtext.it": "Open Sans:italic", "mathtext.rm": "Open Sans"})
CMAP = LinearSegmentedColormap.from_list("accent", ["#ffffff", ACC])

ROWS = [("system prompt", RULE), (r"video tokens $V$", VIS), (r"frame markers $M$", GREY),
        (r"text after the video $T$", TXT), (r"answer token $t$", ACC)]
COLS = ["0", "", r"$\ell$", "", "23"]                           # layer columns of the schematic; "" = more layers


def run_panel(ax, x0, on, title, patched=False):
    """One run as a grid of hidden states: rows are position groups, columns layers (Meng et al.'s Fig. 1a/b)."""
    xs, ys = [x0 + 0.75 * i for i in range(len(COLS))], [0.62 * (4 - r) for r in range(len(ROWS))]
    for r, (lab, col) in enumerate(ROWS):
        y = ys[r]
        if x0 < 1:                                                       # row labels once, left of the first grid
            ax.text(x0 - 0.32, y, lab, ha="right", va="center", fontsize=7.2, color=INK)
        for i, c in enumerate(COLS):
            if c == "":
                ax.text(xs[i], y, "···", ha="center", va="center", fontsize=8, color=GREY)
                continue
            after = patched and i > 2 and r > 0                           # downstream of the patch: mixed states
            face = col if (on or (patched and i == 2 and r == 1)) else (ACC_LIGHT if after else OFF)
            if r == 0:
                face = RULE                                              # before every image: the same in both runs
            ax.add_patch(Circle((xs[i], y), 0.12, facecolor=face, edgecolor=INK if (patched and i == 2 and r == 1) else "white",
                                lw=1.1, zorder=3))
        for i in range(len(COLS) - 1):
            ax.annotate("", (xs[i + 1] - 0.16, y), (xs[i] + 0.16, y),
                        arrowprops=dict(arrowstyle="-|>", color=RULE, lw=0.7, mutation_scale=6), zorder=2)
    ax.text(xs[0] - 0.15, ys[0] + 0.42, title, ha="left", va="bottom", fontsize=8, fontweight="bold")
    for i, c in enumerate(COLS):
        if c:
            ax.text(xs[i], -0.25, c, ha="center", va="top", fontsize=7.2, color=GREY)
    ax.text((xs[0] + xs[-1]) / 2, -0.55, "layer", ha="center", va="top", fontsize=7.2, color=GREY)
    return xs, ys


def schematic(ax):
    ax.set_xlim(-2.0, 9.6)
    ax.set_ylim(-0.85, 3.25)
    ax.set_aspect("equal")
    ax.axis("off")
    xa, ya = run_panel(ax, 0.0, True, "(a) Geometry on")
    xb, yb = run_panel(ax, 4.9, False, "(b) Geometry off, one group patched", patched=True)
    # (c) the copy of V after layer l from (a) into (b)
    ax.add_patch(FancyArrowPatch((xa[2] + 0.1, ya[1] + 0.1), (xb[2] - 0.1, yb[1] + 0.1), connectionstyle="arc3,rad=-0.28",
                                 arrowstyle="-|>", mutation_scale=9, color=TXT, lw=1.6, alpha=0.85, zorder=4))
    ax.text((xa[4] + xb[0]) / 2, ya[2] + 0.05, "(c) copy the\nstates of one\ngroup after\nlayer $\\ell$", ha="center",
            va="center", fontsize=7, color=TXT)
    # an example route of the effect in (b): video -> text -> answer token -> output (the finding of panel e)
    path = [(xb[2], yb[1]), (xb[3] - 0.1, yb[1]), (xb[3] - 0.1, yb[3]), (xb[4] - 0.1, yb[3]), (xb[4] - 0.1, yb[4]),
            (xb[4] + 0.4, yb[4])]
    ax.plot(*zip(*path), color=FLOW, lw=5, alpha=0.8, solid_capstyle="butt", zorder=1)
    ax.annotate("", (xb[4] + 0.6, yb[4]), (xb[4] + 0.38, yb[4]),
                arrowprops=dict(arrowstyle="-|>", color=FLOW, lw=3, mutation_scale=12), zorder=1)
    ax.text(xb[4] + 0.68, yb[4], "(d) margin $m$\nat $t$", ha="left", va="center", fontsize=7.2)
    ax.text(xa[4] + 0.25, ya[4], "$m_{\\mathrm{on}}$", ha="left", va="center", fontsize=7.2)


def heat(ax, R, d, sets, labels, layers, title, numbers=False):
    V = np.array([[R[d][s][str(l)][0] for l in layers] for s in sets])
    im = ax.imshow(np.clip(V, 0, 1), cmap=CMAP, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for (r, c), v in np.ndenumerate(V if numbers else np.zeros((0, 0))):
        ax.text(c, r, f"{v:.2f}".replace("-0.00", "0.00").replace("0.", "."), ha="center", va="center", fontsize=5.2,
                color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([l if l % 2 else "" for l in layers])            # every patched layer has a column; odd ones labelled
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels(labels)
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold", pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if 15 in layers and 19 in layers:                                    # layers 16-18 were not patched
        i = layers.index(19)
        ax.axvline(i - 0.5, color="white", lw=2.5)
    return im


def main():
    R = json.load(open(PATCH))["2B_v10_xa3_qknu_s0"]
    assert R["n"] == 211
    L = [int(l) for l in R["layers"]]
    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], width_ratios=[1, 1, 0.72], hspace=0.22, wspace=0.62,
                          left=0.11, right=0.92, top=0.99, bottom=0.1)
    schematic(fig.add_subplot(gs[0, :]))
    groups = ["V", "M", "T_wo_last", "last"]
    glabels = [r"video $V$", r"markers $M$", r"rest of $T$", r"answer $t$"]
    heat(fig.add_subplot(gs[1, 0]), R, "recovered", groups, glabels, L, "(e) Recovered: on states\ninto the off run")
    heat(fig.add_subplot(gs[1, 1]), R, "disrupted", groups, glabels, L, "(f) Disrupted: off states\ninto the on run")
    parts = ["question", "options", "opt_end", "letters", "tail", "rand4"]
    plabels = ["question", "option lines", "line breaks", "option letters", "instruction + $t$", "4 random"]
    im = heat(fig.add_subplot(gs[1, 2]), R, "recovered", parts, plabels, [3, 7, 11, 15, 19], "(g) Recovered:\nparts of $T$", numbers=True)
    fig.text(0.5, 0.015, r"layer $\ell$ after which the states are copied", ha="center", va="bottom", fontsize=8)
    cax = fig.add_axes([0.94, 0.1, 0.012, 0.33])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("share of the geometry's effect", fontsize=7)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/causal_trace.{ext}", dpi=300)
    print("written:", f"{OUT}/causal_trace.png")


if __name__ == "__main__":
    main()
