"""Figure C.1 of the report: share of the geometry on/off margin gap recovered by patching geometry-on hidden states into the
fusion-off run, per decoder layer and position set (SpaceTime-VLM seed 0, 211 relative-direction questions).
L344 data-chart style (docs/chart_style.md) with the report exceptions: no chart title and no source line.
Data: results/explainability/patch_both_v10/by_gpu/patch_both_gpu.json, "all211" -> "recovered" (mean and 95% interval over videos),
from the records of src/mvp/mechanistic_interpretability/activation_patching/patch_tokens.py (on2off).

Output <out dir>/onoff_layer_profile.{png,pdf} (default results/explainability/paper_figs).
  python3 src/mvp/mechanistic_interpretability/activation_patching/layers_figure.py [<patch_both_gpu.json> [<out dir>]]   (matplotlib)
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
SRC = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/explainability/patch_both_v10/by_gpu/patch_both_gpu.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/results/explainability/paper_figs"
os.makedirs(OUT, exist_ok=True)
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, RULE, GRID, ACC, WARM, PALE = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#9c5a24", "#9aa1ab"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0, "xtick.major.size": 3})
rec = json.load(open(SRC))["all211"]["recovered"]
# (set in patch_both.py, label, colour, line style, marker, line width)
SERIES = [("VT", "Visual + text", ACC, "-", "o", 2.2),
          ("V", "Visual only", WARM, "-", "s", 1.5),
          ("T", "Text only (incl. $t$)", GREY, "--", "^", 1.5),
          ("last", "$t$ only", PALE, ":", "D", 1.5)]
fig, ax = plt.subplots(figsize=(6.3, 3.0))                                      # ~16 cm wide
fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.16)
for lo, hi, lab in [(2.5, 5.5, "visual"), (6.5, 10.5, "visual + text"), (10.5, 19.5, "text, then $t$")]:
    ax.text((lo + hi) / 2, 109, lab, ha="center", va="bottom", fontsize=7.5, color=GREY, clip_on=False)
for x in (6, 10.5):
    ax.axvline(x, color=RULE, lw=0.8, ls=(0, (2, 2)), zorder=0)
for key, lab, col, ls, mk, lw in SERIES:
    L = sorted(rec[key], key=int)
    x = [int(l) for l in L]
    m, lo, hi = ([100 * rec[key][l][i] for l in L] for i in range(3))
    ax.fill_between(x, lo, hi, color=col, alpha=0.2, lw=0, zorder=1)
    ax.plot(x, m, color=col, ls=ls, lw=lw, marker=mk, ms=3.5, label=lab, zorder=3, clip_on=True)
ax.axhline(0, color=GREY, lw=0.8, zorder=1)
ax.set_xlim(2.5, 19.5); ax.set_xticks([3, 5, 7, 9, 11, 13, 15, 19])
ax.set_ylim(-15, 108); ax.set_yticks(range(0, 101, 25))
ax.set_xlabel("Decoder layer after which the states are patched")
ax.set_ylabel("Margin gap recovered (%)")
ax.yaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.19), frameon=True, facecolor="white", edgecolor="none",
          framealpha=1, fontsize=7.5, handlelength=2.6, borderpad=0.5, labelspacing=0.35)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/onoff_layer_profile.{ext}", dpi=300)
print("written:", f"{OUT}/onoff_layer_profile.pdf")
