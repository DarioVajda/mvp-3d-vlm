"""Paper-style figures drawn for the mechanistic section but not used in the report: mech_when (single-layer reads of
the mirrored video at the softmax layers) and mech_what (heading swaps per location, mean of two seeds).
Output results/explainability/paper_figs/mech_{when,what}.{png,pdf}.
  PYTHONPATH=src python3 -m mvp.mechanistic_interpretability.misc.unused_paper_figures   (matplotlib, no model)
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from mvp.mechanistic_interpretability.shared.figure_style import (ACC, ACC_LIGHT, GREY, INK, ROOT, RUNS, SIZE, SOFTMAX, WARM,
                                                                legend, save, style)

INTER, HEAD, SEEDAVG = (f"{ROOT}/results/explainability/revsi/{p}" for p in ("interchange/report.json", "heading_v1/report/report.json",
                                                              "seedavg_v1/report.json"))


def when():
    est = json.load(open(INTER))["estimates"]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.18)
    w = 0.36
    for i, (m, col) in enumerate((("SpaceTime-VLM", ACC), ("LoRA-only", WARM))):
        v = np.array([[100 * est[r]["disc"][f"vread/L{l}/to_src"][0] for l in SOFTMAX] for r in RUNS[m]])
        x = np.arange(len(SOFTMAX)) + (i - 0.5) * w
        ax.bar(x, v.mean(0), w, color=col, label=m, zorder=2)
        ax.vlines(x, v.min(0), v.max(0), color=INK, lw=0.8, zorder=3)
        for xi, y, top in zip(x, v.mean(0), v.max(0)):                     # value label above the higher seed
            if y >= 1:                                                   # values below 1% are left unlabelled
                ax.text(xi, top + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=7,
                        fontweight="bold" if y > 50 else "normal", color=INK)
    ax.set_xticks(range(len(SOFTMAX)))
    ax.set_xticklabels([str(l) for l in SOFTMAX])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel(r"Layer $\ell$ reading the mirrored video")
    ax.set_ylabel("Flip rate (%)")
    style(ax)
    legend(ax, loc="upper right")
    save(fig, "mech_when")


def heading_rows():
    """Rooms averaged over the two seeds (as seed_average.avg and the report's heading table)."""
    HD, AH = json.load(open(HEAD)), json.load(open(SEEDAVG))["heading"]["SpaceTime-VLM"]

    def row(setting, cond, ptype, key):
        s = [HD["runs"][r]["patch"][setting]["conditions"][cond][ptype]["all"][key] for r in RUNS["SpaceTime-VLM"]]
        rooms = sorted(set(s[0]["rooms"]) & set(s[1]["rooms"]))
        m = float(np.mean([(s[0]["rooms"][r] + s[1]["rooms"][r]) / 2 for r in rooms]))
        k = f"{setting}|{cond}|{ptype}|{key}"
        if k in AH:
            assert abs(AH[k]["mean"] - m) < 1e-9, k
        return m, [x["mean"] for x in s]

    # (label, setting, condition): the rows of the report's heading table, without the whole-state rows
    R = [("$Q$, facing token", "on/original", "q/das/facing"),
         ("Top-$k$ PCA, facing token", "on/original", "q/pca/facing"),
         ("Random, facing token", "on/original", "q/rand/facing"),
         ("$Q$ (fusion off), facing token", "off/original", "q/das/facing"),
         ("$Q$, target token", "on/original", "q/das/target")]
    return [(lab, row(st, c, "side-only", "eff_S"), row(st, c, "front/back-only", "eff_F")) for lab, st, c in R]


def what():
    R = heading_rows()
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    fig.subplots_adjust(left=0.39, right=0.98, top=0.97, bottom=0.18)
    h = 0.36
    for j, (lab, col, sel) in enumerate((("Left/right pairs", ACC, 1), ("Front/back pairs", ACC_LIGHT, 2))):
        y = np.arange(len(R)) + (j - 0.5) * h
        m = np.array([r[sel][0] for r in R])
        s = np.array([r[sel][1] for r in R])
        ax.barh(y, m, h, color=col, label=lab, zorder=2)
        ax.hlines(y, s.min(1), s.max(1), color=INK, lw=0.8, zorder=3, label="Seed range" if j == 0 else None)
        for yi, v, sv in zip(y, m, s):
            ax.text(max(v, sv.max(), 0) + 0.1, yi, f"{v:+.2f}".replace("-", "−") if abs(v) >= 0.005 else "0.00",
                    va="center", ha="left", fontsize=6.8, fontweight="bold" if v > 1 else "normal", color=INK)
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels([r[0] for r in R])
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    ax.set_xlim(-0.25, 4.0)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"$\Delta$ logit toward swapped heading")
    style(ax, grid="x")
    legend(ax, loc="lower right")
    save(fig, "mech_what")


if __name__ == "__main__":
    when()
    what()
