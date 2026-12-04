"""Shared style of the paper figures (docs/chart_style.md with the report exceptions: no chart title, no subtitle,
no source line; the LaTeX caption says what is shown): fonts, colours, sizes, axis style, legend and saving to
experiments/results/explainability/paper_figs. Imported by the figure scripts; needs matplotlib (the login node's python3)."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
OUT = f"{ROOT}/experiments/results/explainability/paper_figs"
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, RULE, GRID, ACC, WARM = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#9c5a24"
VIS, TXT, ACC_LIGHT = "#4b8a45", "#7a5ba8", "#7fa3ae"                    # report colours: visual tokens, text
plt.rcParams.update({"font.family": "Open Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "axes.labelsize": 8.5, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE,
                     "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0, "xtick.major.size": 3,
                     "mathtext.fontset": "custom", "mathtext.it": "Open Sans:italic", "mathtext.rm": "Open Sans"})
RUNS = {"SpaceTime-VLM": ("2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1"), "LoRA-only": ("2B_v9_fmix_lora_s0", "2B_v9_fmix_lora_s1")}
SOFTMAX = (3, 7, 11, 15, 19, 23)                                         # full-attention layers of Qwen3.5-2B
SIZE = (3.4, 2.5)                                                        # inches: one column of a two-column paper



def style(ax, grid="y"):
    getattr(ax, f"{grid}axis").grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

def legend(ax, **kw):
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=7, borderpad=0.4,
              labelspacing=0.35, handlelength=1.8, **kw)

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    plt.close(fig)
    print("written:", f"{OUT}/{name}.png")
