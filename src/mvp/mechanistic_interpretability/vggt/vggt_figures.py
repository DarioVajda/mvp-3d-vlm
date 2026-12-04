"""Figure A.1 of the report: VGGT-1B patch features across encoder depth, in the L344 data-chart style (docs/chart_style.md).
A: similarity maps of one patch, raw vs centred, at five depths.  B: effective rank and shared mean component by layer.
Data: results/explainability/vggt_similarity/{metrics.npz, maps_scene0357_01.npz, meta.json} (H100 job 226711),
written by vggt_layers.py. Output <out dir>/vggt_maps_l344.{png,pdf} and vggt_rank_mean_l344.{png,pdf} (default
results/explainability/paper_figs).
  python3 src/mvp/mechanistic_interpretability/vggt/vggt_figures.py [<results dir> [<out dir>]]   (matplotlib, no model)
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
RES = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/explainability/vggt_similarity"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/results/explainability/paper_figs"
os.makedirs(OUT, exist_ok=True)
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, RULE, GRID, ACC = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844"
PT = dict(title=8.5, axis=7.5, tick=7, src=7)                      # 16 cm wide: every label >= 7 pt
plt.rcParams.update({"font.family": "Open Sans", "font.size": PT["tick"], "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
W_CM = 16 / 2.54
META = json.load(open(f"{RES}/meta.json")); NL = META["layers"]
M = np.load(f"{RES}/metrics.npz")
CONCAT, RAW, CEN = 2, 0, 1
NV = M["eff_rank"].shape[0]
OURS = (11, 17, 23)
SEQ = LinearSegmentedColormap.from_list("white_accent", ["#ffffff", ACC])
DIV = LinearSegmentedColormap.from_list("warm_white_accent", ["#9c5a24", "#ffffff", ACC])   # cosine is signed; a warm negative pole, since grey and accent are too close in tone


def title(fig, x, y, text):
    fig.text(x, y, text, fontsize=PT["title"], fontweight="bold", color=INK, ha="left", va="top")


def source(fig, x, y, text):
    fig.text(x, y, text, fontsize=PT["src"], color=GREY, ha="left", va="bottom")


# ------------------------------------------------------------------ Figure A: maps
z = np.load(f"{RES}/maps_scene0357_01.npz")
T, H, W = (int(v) for v in z["grid"]); Pf = H * W
r = list(z["objects"]).index("backpack"); roi = int(z["rois"][r])
f0, rc0 = roi // Pf, ((roi % Pf) // W, roi % W)
maps = z["maps"][r, :, CONCAT].astype(np.float32).reshape(NL + 1, 2, T, H, W)
SHOW = [("Embedding", 0), ("Layer 4", 5), ("Layer 11", 12), ("Layer 17", 18), ("Layer 23", 24)]

fig = plt.figure(figsize=(W_CM, 2.05))
gs = fig.add_gridspec(2, 8, width_ratios=[1.3, 0.3, 1, 1, 1, 1, 1, 0.06], wspace=0.07, hspace=0.1,
                      left=0.02, right=0.885, top=0.9, bottom=0.04)
ax = fig.add_subplot(gs[:, 0])
ax.imshow(z["images"][f0], extent=(-0.5, W - 0.5, H - 0.5, -0.5))
ax.add_patch(Rectangle((rc0[1] - 1.7, rc0[0] - 1.7), 3.4, 3.4, fill=False, ec="#ffffff", lw=1.6))
ax.add_patch(Rectangle((rc0[1] - 1.7, rc0[0] - 1.7), 3.4, 3.4, fill=False, ec=ACC, lw=0.8))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("Query patch (box)", fontsize=PT["tick"], color=GREY)
for row, (var, name) in enumerate([(RAW, "Raw"), (CEN, "Centred")]):
    for k, (lab, li) in enumerate(SHOW):
        a = fig.add_subplot(gs[row, 2 + k])
        mv = maps[li, var, f0]
        assert -1 - 1e-2 <= mv.min() and mv.max() <= 1 + 1e-2
        a.imshow(mv, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
        a.add_patch(Rectangle((rc0[1] - 1.5, rc0[0] - 1.5), 3, 3, fill=False, ec="#ffffff", lw=1.5))
        a.add_patch(Rectangle((rc0[1] - 1.5, rc0[0] - 1.5), 3, 3, fill=False, ec=INK, lw=0.7))
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color(RULE); s.set_linewidth(0.5)
        if row == 0:
            a.set_title(lab, fontsize=PT["axis"], fontweight="bold" if li - 1 in OURS else "normal", color=INK if li - 1 in OURS else GREY, pad=3)
        if k == 0:
            a.set_ylabel(name, fontsize=PT["axis"], fontweight="bold", labelpad=4)
cax = fig.add_subplot(gs[:, 7])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIV, norm=plt.Normalize(-1, 1)), cax=cax)
cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.set_ticklabels(["−1", "−0.5", "0", "0.5", "1"]); cb.outline.set_edgecolor(RULE); cb.outline.set_linewidth(0.5)
cb.set_label("Cosine similarity to query patch", fontsize=PT["axis"])
fig.savefig(f"{OUT}/vggt_maps_l344.pdf"); fig.savefig(f"{OUT}/vggt_maps_l344.png", dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Figure B: two line charts
def ci(a, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    return np.percentile(m, 2.5, 0), np.percentile(m, 97.5, 0)


x = np.arange(NL + 1)
fig, axs = plt.subplots(1, 2, figsize=(W_CM, 2.2))
fig.subplots_adjust(left=0.08, right=0.985, top=0.96, bottom=0.17, wspace=0.3)
panels = [(axs[0], "Effective rank falls after layer 11", "Effective rank (no. of directions)",
           M["eff_rank"][:, :, CONCAT], 1, (1, 80), [1, 20, 40, 60, 80], "all patch features"),   # axis starts at 1: the minimum of the participation ratio
          (axs[1], "The shared mean component grows late", "Mean component (% of energy)",
           M["mean_share"][:, :, CONCAT], 100, (0, 100), [0, 25, 50, 75, 100], "all patch features")]
for a, ttl, ylab, arr, scale, yl, yt, lab in panels:
    arr = arr * scale
    for l in OURS:
        a.axvspan(l + 1 - 0.5, l + 1 + 0.5, color=GRID, lw=0, zorder=0)
    m = arr.mean(0); lo, hi = ci(arr)
    assert yl[0] <= lo.min() and hi.max() <= yl[1]
    a.fill_between(x, lo, hi, color=ACC, alpha=0.2, lw=0, zorder=2)
    a.plot(x, m, color=ACC, lw=1.3, zorder=3, label=lab)
    a.set_ylim(*yl); a.set_yticks(yt); a.set_xlim(-0.5, NL + 0.5)
    a.set_xticks([0, 6, 12, 18, 24]); a.set_xticklabels(["emb", "5", "11", "17", "23"])
    a.yaxis.grid(True, color=GRID, lw=0.6, zorder=1); a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("VGGT aggregator layer", fontsize=PT["axis"]); a.set_ylabel(ylab, fontsize=PT["axis"])
    lg = a.legend(loc="upper right" if a is axs[0] else "upper center", frameon=True, fontsize=PT["tick"], handlelength=1.6)
    lg.get_frame().set_facecolor("#ffffff"); lg.get_frame().set_edgecolor("none"); lg.get_frame().set_alpha(1)
# one annotation each, in accent
axs[1].annotate("63% at layer 23", xy=(24, 63), xytext=(12.5, 62), fontsize=PT["tick"], color=ACC,
                arrowprops=dict(arrowstyle="-", color=ACC, lw=0.6))
fig.savefig(f"{OUT}/vggt_rank_mean_l344.pdf"); fig.savefig(f"{OUT}/vggt_rank_mean_l344.png", dpi=300); plt.close(fig)
print("done")
