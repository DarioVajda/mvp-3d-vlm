"""Heading pairs by room (not used in the report): original video, edit after layer 9, one dot per room (mean of two
seeds), bar: mean over rooms. Data: results/explainability/revsi/seedavg_v1/report.json (seed_average.py).
Output results/explainability/revsi/paper_figs/heading_rooms.{png,pdf}.
  PYTHONPATH=src python3 -m mvp.mechanistic_interpretability.misc.heading_rooms_figure   (matplotlib, no model)
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
SEEDAVG = f"{ROOT}/results/explainability/revsi/seedavg_v1/report.json"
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

def heading_rooms():
    h = json.load(open(SEEDAVG))["heading"]["SpaceTime-VLM"]
    # (key, x label, colour)
    C = [("on/original|q/das/target|side-only|eff_S", "$Q$ at the\ntarget name", ACC),
         ("on/original|q/rand/target|side-only|eff_S", "random at the\ntarget name", PALE),
         ("on/original|q/das/facing|side-only|eff_S", "$Q$ at the\nfacing name", ACC),
         ("off/original|q/das/facing|side-only|eff_S", "$Q$ at the facing\nname, fusion off", PALE),
         ("on/original|q/das/facing|front/back-only|eff_F", "$Q$ at the\nfacing name", ACC)]
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.2)
    rng = np.random.default_rng(0)
    for i, (k, lab, col) in enumerate(C):
        v = np.array(list(h[k]["room_values"].values()))
        x = i + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=16, color=col, edgecolor="white", lw=0.6, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=1.6, zorder=4)
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    ax.axvline(3.5, color=RULE, lw=0.8, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([c[1] for c in C], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(C) - 0.4)
    ax.set_ylim(-0.6, 5.6)
    ax.set_yticks(range(0, 6))
    for lo, hi, t in ((-0.5, 3.5, "left/right pairs: change of the left/right score"),
                      (3.5, 4.5, "front/back pairs: change\nof the front/back score")):
        ax.text((lo + hi) / 2, 5.75, t, ha="center", va="bottom", fontsize=7.5, color=INK, clip_on=False)
    style(ax, "Change toward the source (logits)")
    ax.scatter([], [], s=16, color=ACC, edgecolor="white", label="one room")
    ax.plot([], [], color=INK, lw=1.6, label="mean over rooms")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=7,
              borderpad=0.4, labelspacing=0.3, handlelength=1.6)
    save(fig, "heading_rooms")


if __name__ == "__main__":
    heading_rooms()
