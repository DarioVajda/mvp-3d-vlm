"""Figure C.2 of the report: mirror pairs from ReVSI-32, discovery rooms, mean of two seeds (band: the two seeds).
(a) share of answers that move to the mirrored side when only one decoder layer reads the mirrored video
(vread/L<l>); (b) the same when the states of one group of tokens are replaced after a layer (joint/question, visual,
joint/tail_not_t). Data: results/explainability/revsi/interchange/report.json (interchange_report.py).
Output results/explainability/revsi/paper_figs/side_layers.{png,pdf}.
  PYTHONPATH=src python3 -m mvp.mechanistic_interpretability.mirror_layer_map.mirror_layers_figure   (matplotlib, no model)
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
INTER = f"{ROOT}/results/explainability/revsi/interchange/report.json"
OUT = f"{ROOT}/results/explainability/revsi/paper_figs"
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, RULE, GRID, ACC, WARM, PALE = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#9c5a24", "#9aa1ab"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0, "xtick.major.size": 3})
RUNS = {"SpaceTime-VLM": ("2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1"), "LoRA-only": ("2B_v9_fmix_lora_s0", "2B_v9_fmix_lora_s1")}
SOFTMAX = (3, 7, 11, 15, 19, 23)                                         # full-attention layers of Qwen3.5-2B


def style(ax, ylabel=None):
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    print("written:", f"{OUT}/{name}.png")

def side_layers():
    est = json.load(open(INTER))["estimates"]

    def curve(model, fam):
        L = [l for l in range(24) if all(f"{fam}/L{l}/to_src" in est[r]["disc"] for r in RUNS[model])]
        v = np.array([[100 * est[r]["disc"][f"{fam}/L{l}/to_src"][0] for l in L] for r in RUNS[model]])
        return np.array(L), v.mean(0), v.min(0), v.max(0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.36, wspace=0.08)
    # (label, model, family, colour, line style, marker, line width)
    A = [("SpaceTime-VLM", "SpaceTime-VLM", "vread", ACC, "-", "o", 1.8),
         ("LoRA-only", "LoRA-only", "vread", WARM, "-", "s", 1.5)]
    B = [("SpaceTime-VLM, question tokens", "SpaceTime-VLM", "joint/question", ACC, "-", "o", 1.8),
         ("SpaceTime-VLM, video tokens", "SpaceTime-VLM", "visual", ACC, ":", "o", 1.3),
         ("LoRA-only, question tokens", "LoRA-only", "joint/question", WARM, "-", "s", 1.5),
         ("LoRA-only, tokens after the question", "LoRA-only", "joint/tail_not_t", WARM, "--", "s", 1.3)]
    for ax, S, xl in ((a, A, "Layer that reads the mirrored video"), (b, B, "Layer after which the states are replaced")):
        for x in SOFTMAX:
            ax.axvline(x, color=GRID, lw=0.8, zorder=0)
        for lab, m, fam, col, ls, mk, lw in S:
            x, y, lo, hi = curve(m, fam)
            ax.fill_between(x, lo, hi, color=col, alpha=0.2, lw=0, zorder=1)
            ax.plot(x, y, color=col, ls=ls, lw=lw, marker=mk, ms=2.6, label=lab, zorder=3)
        ax.axhline(0, color=GREY, lw=0.8, zorder=1)
        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks(SOFTMAX)
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 25))
        ax.set_xlabel(xl)
        style(ax)
    a.set_ylabel("Answers moved to the mirrored side (%)")
    for ax, nc in ((a, 1), (b, 1)):                                     # legends under the panels, clear of the curves
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=nc, frameon=False, fontsize=7,
                  handlelength=2.4, labelspacing=0.3, columnspacing=1.2)
    for ax, t in ((a, "(a)"), (b, "(b)")):
        ax.text(0.0, 1.03, t, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    save(fig, "side_layers")


if __name__ == "__main__":
    side_layers()
