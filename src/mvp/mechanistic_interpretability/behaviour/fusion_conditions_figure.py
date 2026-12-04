"""Signed change of the answer margin under changed geometry (forward-only study), in the L344 data-chart style
(docs/chart_style.md: title, axis labels, legend inside, source line).
Data: <results>/<run>/sample_shard*.jsonl from src/mvp/mechanistic_interpretability/behaviour/fusion_conditions.py.

One panel per geometry model, one row per condition. Every dot is a question: m_condition - m_clean, signed and not
normalised, so 0 is "the condition changed nothing". The diamond is the mean over the questions, its bar the 95%
percentile interval when the videos are resampled (10,000 draws, seed 0).

  python3 src/mvp/mechanistic_interpretability/behaviour/fusion_conditions_figure.py <results dir> <out dir>
"""
import glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

RES, OUT = sys.argv[1], sys.argv[2]
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, RULE, GRID, ACC, WARM, PALE = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#9c5a24", "#9aa1ab"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0, "mathtext.fontset": "custom", "mathtext.it": "Open Sans:italic", "mathtext.rm": "Open Sans"})
MODELS = [("2B_v10_xa3_qknu_s0", "SpaceTime-VLM"), ("2B_v9_fmix_additive_s0", "Additive")]
CONDS = [("off", "Fusion off"), ("mirror", "Mirrored geometry"), ("donor1", "Donor video 1"), ("donor2", "Donor video 2"), ("donor3", "Donor video 3")]


def load(run):
    return [json.loads(l) for f in sorted(glob.glob(f"{RES}/{run}/sample_shard*.jsonl")) for l in open(f)]


def interval(d, videos, draws=10000):
    by = {}
    for i, v in enumerate(videos):
        by.setdefault(v, []).append(i)
    groups = [np.array(g) for g in by.values()]
    rng = np.random.default_rng(0)
    vals = [d[np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])].mean() for _ in range(draws)]
    return np.percentile(vals, [2.5, 97.5])


data = {run: load(run) for run, _ in MODELS}
data = {run: R for run, R in data.items() if R}
lim = max(abs(r["runs"][c]["margin"] - r["runs"]["clean"]["margin"]) for R in data.values() for r in R for c, _ in CONDS)
lim = float(np.ceil(lim / 2) * 2)
fig, axs = plt.subplots(1, len(data), figsize=(11, 5.2), sharex=True, sharey=True, squeeze=False)
fig.subplots_adjust(left=0.135, right=0.895, top=0.80, bottom=0.2, wspace=0.36)     # room right of each panel for the row summaries
rng = np.random.default_rng(1)
for ax, (run, name) in zip(axs[0], [mm for mm in MODELS if mm[0] in data]):
    R = data[run]
    videos = [r["video"] for r in R]
    ok0 = np.array([r["runs"]["clean"]["pick"] == r["gt"] for r in R])
    for y, (c, _) in enumerate(CONDS):
        d = np.array([r["runs"][c]["margin"] - r["runs"]["clean"]["margin"] for r in R])
        ok = np.array([r["runs"][c]["pick"] == r["gt"] for r in R])
        jit = y + rng.uniform(-0.27, 0.27, len(d))
        same, lost, won = ok == ok0, ok0 & ~ok, ~ok0 & ok
        ax.scatter(d[same], jit[same], s=9, color=PALE, alpha=0.55, lw=0, zorder=2)
        ax.scatter(d[lost], jit[lost], s=16, color=WARM, marker="v", lw=0, zorder=3)
        ax.scatter(d[won], jit[won], s=16, color=ACC, marker="^", lw=0, zorder=3)
        lo, hi = interval(d, videos)
        ax.plot([lo, hi], [y + 0.4] * 2, color=INK, lw=1.6, zorder=4, solid_capstyle="butt")
        ax.scatter([d.mean()], [y + 0.4], s=34, marker="D", color=INK, zorder=5, lw=0)
        ax.text(1.02, y, f"mean {d.mean():+.2f}".replace("-", "−") + f"\n{lost.sum()} lost, {won.sum()} gained",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8, color=INK, linespacing=1.25)
    ax.axvline(0, color=GREY, lw=0.9, zorder=1)
    ax.set_xlim(-lim, lim); ax.set_xticks(np.arange(-15, 16, 5)); ax.set_ylim(len(CONDS) - 0.4, -0.6)
    ax.set_yticks(range(len(CONDS))); ax.set_yticklabels([lab for _, lab in CONDS])
    ax.xaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{name}  ({len(R)} questions, {int(ok0.sum())} correct in the clean run)", loc="left", fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xlabel("Change of the answer margin against the clean run (logits)")
axs[0][0].set_ylabel("Geometry condition")
n = len(next(iter(data.values())))
fig.text(0.012, 0.955, f"Answer margin under changed geometry, {n} relative-direction questions", fontsize=13, fontweight="bold", ha="left", va="center")
fig.text(0.012, 0.905, "Each dot is a question: its margin under the condition minus its margin in the clean run. Left of 0, the condition lowered the margin.",
         fontsize=9, color=GREY, ha="left", va="center")
handles = [Line2D([], [], marker="o", ls="", color=PALE, ms=4, label="answer correctness unchanged"),
           Line2D([], [], marker="v", ls="", color=WARM, ms=5, label="correct answer lost"),
           Line2D([], [], marker="^", ls="", color=ACC, ms=5, label="correct answer gained"),
           Line2D([], [], marker="D", ls="-", color=INK, ms=5, lw=1.6, label="mean and 95% interval")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.13, 0.055), ncol=4, frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.6)
fig.text(0.012, 0.025, f"VSI-Bench relative direction · {n} questions on {len({r['video'] for r in next(iter(data.values()))})} videos · 32 frames · both models seed 0 · "
         "interval: videos resampled, 10,000 draws", fontsize=8, color=GREY, ha="left", va="center")
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/forward_margin_change.{ext}", dpi=200)
print("written:", f"{OUT}/forward_margin_change.png")
