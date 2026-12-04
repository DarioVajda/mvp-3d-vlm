"""Why the log-odds shift says more than the switch rate: the heading swap of Q at the facing object's name, every
left/right pair and recipient (SpaceTime-VLM, both seeds pooled, fusion on, original video).
  (a) the shift of the left/right log-odds towards the other question's side, for Q and the two controls
  (b) each answer's starting confidence in its own side against the shift Q gives it; it switches when the shift is
      larger than the starting confidence (above the diagonal)
Data: results/explainability/revsi/heading_v1/heading/<run>/logits.npy via heading_report.Heading (no model is run).
Output results/explainability/paper_figs/logodds_vs_accuracy.{png,pdf}; the per-answer values in results/explainability/paper_figs/logodds_vs_accuracy.npz.
  PYTHONPATH=src .venv/bin/python src/mvp/mechanistic_interpretability/misc/logodds_vs_accuracy_figure.py data   (torch)
  PYTHONPATH=src python3 src/mvp/mechanistic_interpretability/misc/logodds_vs_accuracy_figure.py        (matplotlib)
"""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, f"{ROOT}/src")
import numpy as np
OUT = f"{ROOT}/results/explainability/paper_figs"
DATA = f"{OUT}/logodds_vs_accuracy.npz"
if sys.argv[1:] == ["data"]:                    # step 1, project venv (torch, no matplotlib): dump the per-answer values
    from mvp.mechanistic_interpretability.heading_pairs_swaps import heading_report as R
    I = json.load(open(f"{ROOT}/{R.OUT}/select/items.json"))

    shift, start, switched, ctrl_rand, ctrl_tgt = [], [], [], [], []
    for run in ("2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1"):
        H = R.Heading(run, I, f"{ROOT}/{R.OUT}")
        f, b = H.cj["fusion"].index("on"), 0
        m = H.ptype == "side-only"
        qs = H.quad[:, b][:, ::-1]
        own = -R.SGN(R.RIGHT[qs]) * R.side(H.base(f, b))                     # log-odds of the side opposite the source's
        U = H.units(f, b, "q/das/facing")
        shift += list(U["eff_S"][m].ravel()); start += list(own[m].ravel()); switched += list(U["side_to_src"][m].ravel())
        ctrl_rand += list(H.units(f, b, "q/rand/facing")["eff_S"][m].ravel())
        ctrl_tgt += list(H.units(f, b, "q/das/target")["eff_S"][m].ravel())
    np.savez(DATA, shift=shift, start=start, switched=switched, ctrl_rand=ctrl_rand, ctrl_tgt=ctrl_tgt)
    sys.exit(0)
# step 2, login python3 (matplotlib): plot
from mvp.mechanistic_interpretability.shared import figure_style as F
from matplotlib.lines import Line2D
plt = F.plt
D = np.load(DATA)
shift, start, switched, ctrl_rand, ctrl_tgt = (D[k] for k in ("shift", "start", "switched", "ctrl_rand", "ctrl_tgt"))
print(f"n {len(shift)}; Q shift mean {shift.mean():.2f}, positive {np.mean(shift > 0):.2f}, switched {switched.mean():.2f}; "
      f"random {np.mean(ctrl_rand):.3f}, target {np.mean(ctrl_tgt):.3f}; start median {np.median(start):.2f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.42})
fig.subplots_adjust(left=0.17, right=0.98, top=0.74, bottom=0.28)
XMAX = 8.0
# (a) shift per answer: Q against the controls, jittered strips
rng = np.random.default_rng(0)
rows = [("Random directions,\nfacing name", ctrl_rand, F.GREY), ("$Q$ at the\ntarget's name", ctrl_tgt, F.GREY),
        ("$Q$ at the\nfacing name", shift, F.ACC)]
for y, (lab, v, col) in enumerate(rows):
    v = np.asarray(v)
    a1.scatter(np.minimum(v, XMAX - 0.15), y + rng.uniform(-0.18, 0.18, len(v)), s=7, color=col, alpha=0.75, lw=0, zorder=3)
    for o in v[v > XMAX]:
        a1.annotate(f"{o:.1f}", (XMAX - 0.15, y), xytext=(-2, 7), textcoords="offset points", fontsize=5.8, color=F.GREY, ha="right")
    a1.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=F.INK, lw=1.4, zorder=4)
a1.axvline(0, color=F.GREY, lw=0.8, zorder=1)
a1.set_xlim(-1.2, XMAX)
a1.set_yticks(range(3), [r[0] for r in rows], fontsize=6.8)
a1.set_xlabel("Shift toward the other side (log-odds)")
a1.set_title(f"(a) Log-odds: {100 * np.mean(shift > 0):.0f}% move toward the other side", fontsize=8, fontweight="bold", loc="left")
a1.text(shift.mean() + 0.15, 2.33, f"mean +{shift.mean():.2f}", fontsize=6.5, color=F.INK, va="bottom")
F.style(a1, grid="x")
# (b) why only some switch: starting confidence against the shift
lim = XMAX
a2.fill_between([0, lim], [0, lim], [lim, lim], color=F.GRID, lw=0, zorder=0)
a2.plot([0, lim], [0, lim], color=F.GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
a2.text(0.15, 5.7, "answer switches\n(shift > starting\nconfidence)", fontsize=6.3, color=F.GREY, va="top")
sw = switched > 0.5
cl = lambda v: np.minimum(v, XMAX - 0.15)
a2.scatter(cl(start[~sw]), cl(shift[~sw]), s=10, facecolor="white", edgecolor=F.ACC, lw=0.9, zorder=3)
a2.scatter(cl(start[sw]), cl(shift[sw]), s=10, color=F.ACC, lw=0, zorder=3)
for x, y in zip(start, shift):
    if max(x, y) > XMAX:
        a2.annotate(f"({x:.1f}, {y:.1f})", (cl(x), cl(y)), xytext=(-4, -2), textcoords="offset points", fontsize=5.8, color=F.GREY, ha="right", va="top")
a2.set_xlim(0, lim); a2.set_ylim(min(0, shift.min()) - 0.3, lim)
a2.set_xticks([0, 2, 4, 6, 8])
a2.set_xlabel("Starting confidence in own side (log-odds)")
a2.set_ylabel("Shift from swapping $Q$ (log-odds)")
a2.set_title(f"(b) Accuracy: only {100 * sw.mean():.0f}% switch side", fontsize=8, fontweight="bold", loc="left")
F.style(a2, grid="y")
fig.legend([Line2D([], [], marker="o", ls="", ms=3.5, color=F.ACC), Line2D([], [], marker="o", ls="", ms=3.5, mfc="white", mec=F.ACC)],
          ["(b) switched to the other side", "(b) kept its side"], loc="upper right", bbox_to_anchor=(0.98, 0.935), ncol=2,
           frameon=False, fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
fig.suptitle("Swapping $Q$ moves almost every answer, but accuracy only counts the few that cross over", x=0.01, ha="left",
             fontsize=8.5, fontweight="bold")
fig.text(0.01, 0.015, f"SpaceTimeVLM, 2 seeds pooled · {len(shift)} answers (20 left/right heading pairs × 2 questions × 2 seeds) · "
         "layer-9 swap · fusion on, original video · bar = mean\nPooled over answers; the paper weights rooms equally "
         "(+2.36 and 20%)", fontsize=5.6, color=F.GREY)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/logodds_vs_accuracy.{ext}", dpi=300)
print("written", f"{OUT}/logodds_vs_accuracy.png")
