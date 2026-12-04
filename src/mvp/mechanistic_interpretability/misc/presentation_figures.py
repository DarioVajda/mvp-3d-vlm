"""Visuals for the two explainability slides of the project presentation, slide style of docs/chart_style.md (title,
axis labels, legend inside, source line; sizes in px of a 1920x1080 slide, drawn at 72 dpi so 1 pt = 1 px and saved
at 2x). Nothing is fitted or selected here; every number is read from stored results.

  slide_vggt_curve     over 31 videos and all VGGT layers, how well the similarity of patches from different frames
                       follows 3D distance and object identity (results/explainability/vggt_similarity/metrics.npz; vggt_layers.py)
  slide_xattn_evidence three panels, why cross-attention adds little over additive fusion:
                       (1) quadrant accuracy with the cross-attention masked at inference
                           (results/explainability/revsi/xattn_mask_v1/report.json; mean of seeds 0 and 1, dots: the seeds)
                       (2) where the cross-attention looks against what it writes, own cell vs distant cells in other
                           frames (same file; all heads, mean over the three fusion layers and the two seeds)
                       (3) VSI-Bench at the step-5750 decay branch by VGGT layers read and fusion type
                           (results/train/<run>/branches.json; dots: the seeds)
  slide_geometry_route the causal trace of the geometry's effect, three rows of panel (e) of causal_trace_figure.py
                       (task-results/2026-11-15-lm-attention-weights-3584/page/v10_all/patch_both.json)

Needs matplotlib (login node python3, light, no model):
  python3 src/mvp/mechanistic_interpretability/misc/presentation_figures.py
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
MAIN = "/shared/workspace/povejmo/math/projects/mvp"                    # training runs live in the main checkout
MASK = f"{ROOT}/results/explainability/revsi/xattn_mask_v1/report.json"
PATCH = f"{ROOT}/task-results/2026-11-15-lm-attention-weights-3584/page/v10_all/patch_both.json"
OUT = f"{ROOT}/results/slide_figs"
for p in glob.glob("/shared/workspace/povejmo/fonts/open-sans/*.ttf"):
    fm.fontManager.addfont(p)
INK, GREY, GREY2, RULE, GRID, ACC, WARM = "#232830", "#5f6670", "#9aa1ab", "#c9ced6", "#eceef1", "#133844", "#9c5a24"
ADD, LORA, VIS, TXT = "#5e9a55", "#7d60b6", "#4b8a45", "#7a5ba8"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 22, "text.color": INK, "axes.labelcolor": INK,
                     "axes.labelsize": 26, "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 22,
                     "ytick.labelsize": 22, "axes.edgecolor": RULE, "axes.linewidth": 1.2, "ytick.major.size": 0,
                     "mathtext.fontset": "custom", "mathtext.it": "Open Sans:italic", "mathtext.rm": "Open Sans"})
SEEDS = {"Cross-attention": [f"2B_v10_xa3_nu_s{i}" for i in range(3)], "Additive": [f"2B_v9_fmix_additive_s{i}" for i in range(3)],
         "LoRA-only": [f"2B_v9_fmix_lora_s{i}" for i in range(3)], "early": ["2B_pool_early_s0"]}


def style(ax, grid="y"):
    getattr(ax, f"{grid}axis").grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def head(fig, title, source, x=0.035):
    fig.text(x, 0.975, title, fontsize=34, fontweight="bold", va="top")
    fig.text(x, 0.018, source, fontsize=19, color=GREY, va="bottom")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=144)
    plt.close(fig)
    print("written:", f"{OUT}/{name}.png")


def branch(run):
    b = [x for x in json.load(open(f"{MAIN}/results/train/{run}/branches.json"))["branches"] if x["trunk_step"] == 5750]
    assert len(b) == 1 and b[0]["vsi_n"] == 5130, run
    return b[0]


# ---------------------------------------------------------------------------------------------------------------- 1
def vggt_curve():
    """Over 31 videos and all VGGT layers: how well the similarity of patches from different frames follows their 3D
    distance (-Spearman) and picks out the same object (AUC); results/explainability/vggt_similarity/metrics.npz (vggt_layers.py;
    index l + 1 = aggregator layer l; concat view, centred tokens)."""
    Mx = np.load(f"{ROOT}/results/explainability/vggt_similarity/metrics.npz")
    assert Mx["rho3c"].shape[:2] == (31, 25)
    Ls = np.arange(24)
    geo = -np.nanmean(Mx["rho3c"][:, 1:, 2, 1], 0)
    hit = np.nanmean(Mx["nn_hit"][:, 1:, 2, 1], 0)                        # most similar other-frame patch within 2 units in 3D
    chance = np.nanmean([v["nn_chance"] for v in json.load(open(f"{ROOT}/results/explainability/vggt_similarity/meta.json"))["videos"]])
    fig = plt.figure(figsize=(1000 / 72, 820 / 72), dpi=72)
    ax = fig.add_axes([0.13, 0.2, 0.83, 0.6])
    ax.axvspan(1.5, 9.5, color=GRID, zorder=0)
    ax.plot(Ls, geo, color=ACC, lw=4, label="closer in 3D = more alike\n(scene layout)")
    ax.plot(Ls, hit, color=GREY2, lw=3, ls="--", label=f"most alike patch is the same spot\n(chance {chance * 100:.1f}%)")
    for L in (11, 17, 23):
        ax.plot(L, geo[L], "o", ms=13, color=ACC, zorder=5)
    for L in (2, 5, 9):
        ax.plot(L, geo[L], "o", ms=11, mfc="white", mec=GREY, mew=2.5, zorder=5)
    ax.text(5.5, 0.30, "early ablation\nreads 2, 5, 9", ha="center", va="bottom", fontsize=20, color=GREY)
    ax.text(17, 0.90, "SpaceTime-VLM reads 11, 17, 23", ha="center", va="bottom", fontsize=20, color=ACC)
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 2, 5, 9, 11, 17, 23])
    ax.set_xlabel("VGGT layer")
    ax.set_ylabel("Score (0 to 1)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.64), frameon=True, facecolor="white", edgecolor="none", fontsize=19,
              title="patches from different frames", title_fontsize=19, labelspacing=0.8)
    style(ax)
    fig.text(0.03, 0.965, "Deep VGGT layers add where things sit in the scene", fontsize=28, fontweight="bold", va="top")
    fig.text(0.03, 0.885, "VGGT-1B, 31 VSI-Bench videos, 32 frames each", fontsize=20, color=GREY, va="top")
    fig.text(0.03, 0.02, "Solid: −Spearman correlation of cosine similarity with 3D distance (VGGT point head, which reads layers 4, 11, 17, 23).\n"
             "Dashed: share of patches whose most similar patch in another frame lies within 2 patch widths in 3D.",
             fontsize=17, color=GREY, va="bottom")
    save(fig, "slide_vggt_curve")


# ---------------------------------------------------------------------------------------------------------------- 2
def xattn_evidence():
    M = json.load(open(MASK))["results"]
    runs = list(M)
    fig = plt.figure(figsize=(1800 / 72, 820 / 72), dpi=72)
    axs = [fig.add_axes([0.06 + i * 0.325, 0.2, 0.255, 0.6]) for i in range(3)]

    # (1) masking
    ax = axs[0]
    modes = [("full", "full, as\ntrained"), ("same_frame", "own frame\nonly"), ("diag", "own cell\nonly"), ("cross_frame", "other\nframes only")]
    vals = np.array([[M[r]["modes"][m]["quadrant"][0] * 100 for r in runs] for m, _ in modes])
    col = [GREY2, GREY2, ACC, GREY2]
    ax.bar(range(4), vals.mean(1), color=col, width=0.62)
    for i, v in enumerate(vals):
        ax.plot([i - 0.1, i + 0.1], v, "o", color=INK, ms=6, zorder=4)
        ax.text(i, v.mean() + 1.0, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=22,
                fontweight="bold" if i == 2 else "normal")
    ax.set_ylim(80, 96)
    ax.set_xticks(range(4))
    ax.set_xticklabels([l for _, l in modes], fontsize=19)
    ax.set_ylabel("Quadrant accuracy (%)")
    ax.set_title("Seeing only its own cell\ncosts 2 points", loc="left", fontsize=24, fontweight="bold", pad=12)
    style(ax)

    # (2) where it looks vs what it writes
    ax = axs[1]
    A = [M[r]["attention"][l] for r in runs for l in M[r]["attention"]]              # 2 seeds x 3 fusion layers
    look = [np.mean([a["all heads"]["mass"][c] for a in A]) * 100 for c in ("diag", "cross_far")]
    write = [np.mean([a["write"][c] for a in A]) * 100 for c in ("diag", "cross_far")]
    x = np.arange(2)
    ax.bar(x - 0.19, look, 0.36, color=GREY2, label="share of attention")
    ax.bar(x + 0.19, write, 0.36, color=ACC, label="share of the update written")
    for i in range(2):
        ax.text(i - 0.19, look[i] + 1.5, f"{look[i]:.0f}%", ha="center", va="bottom", fontsize=21)
        ax.text(i + 0.19, write[i] + 1.5, f"{write[i]:.0f}%", ha="center", va="bottom", fontsize=21,
                fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(["own cell", "distant cells,\nother frames"], fontsize=19)
    ax.set_ylim(0, 90)
    ax.set_ylabel("Share (%)")
    ax.set_title("Most attention goes far away,\nbut the own cell writes a third", loc="left", fontsize=24, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", fontsize=19)
    style(ax)

    # (3) VSI-Bench by VGGT layers and fusion type
    ax = axs[2]
    arms = [("LoRA-only,\nno VGGT", SEEDS["LoRA-only"], LORA), ("cross-attn,\nVGGT 2/5/9", SEEDS["early"], GREY2),
            ("additive,\nVGGT 11/17/23", SEEDS["Additive"], ADD), ("cross-attn,\nVGGT 11/17/23", SEEDS["Cross-attention"], ACC)]
    key = "vsi/object_rel_direction"
    for i, (lab, rs, c) in enumerate(arms):
        v = np.array([branch(r)[key] for r in rs])
        ax.bar(i, v.mean(), color=c, width=0.62)
        ax.plot(np.linspace(i - 0.12, i + 0.12, len(v)) if len(v) > 1 else [i], v, "o", color=INK, ms=6, zorder=4)
        ax.text(i, v.max() + 0.6, f"{v.mean():.1f}" + ("\n1 seed" if len(v) == 1 else ""), ha="center", va="bottom", fontsize=21)
    ax.set_ylim(70, 93)
    ax.set_xticks(range(4))
    ax.set_xticklabels([a[0] for a in arms], fontsize=16)
    ax.set_ylabel("Relative direction acc. (%)")
    ax.set_title("Deep VGGT layers matter;\nthe fusion type does not", loc="left", fontsize=24, fontweight="bold", pad=12)
    style(ax)

    head(fig, "Cross-attention adds little that VGGT has not already done",
         "Left, middle: SpaceTime-VLM-2B, cross-attention masked at inference, 636 relative-direction questions (318 mirror pairs, "
         "102 rooms), mean of 2 seeds (dots).\nRight: VSI-Bench relative direction (5,130 questions), step-5750 branch, mean of 3 seeds "
         "(dots) unless marked.",
         x=0.035)
    save(fig, "slide_xattn_evidence")


# ---------------------------------------------------------------------------------------------------------------- 2b
def mask_icon(ax, x0, y0, mode, cw=0.32):
    """Three frames of 3x3 cells; the query cell (middle frame, centre) outlined; the keys the mask lets it see filled."""
    for f in range(3):
        for r in range(3):
            for c in range(3):
                own_frame, own_cell = f == 1, f == 1 and r == 1 and c == 1
                seen = {"full": True, "same_frame": own_frame, "diag": own_cell, "cross_frame": not own_frame}[mode]
                x, y = x0 + f * (3 * cw + 0.22) + c * cw, y0 + (2 - r) * cw
                ax.add_patch(Rectangle((x, y), cw, cw, fc=ACC if seen else "white", ec=RULE, lw=1, zorder=3))
                if own_cell:
                    ax.add_patch(Rectangle((x, y), cw, cw, fc="none", ec=WARM, lw=3, zorder=4))


def xattn_clear():
    M = json.load(open(MASK))["results"]
    runs = list(M)
    fig = plt.figure(figsize=(1800 / 72, 860 / 72), dpi=72)

    # left: what each token may see, and what that costs
    ax = fig.add_axes([0.035, 0.14, 0.53, 0.63])
    modes = [("full", "everything\n(as trained)"), ("same_frame", "only its\nown frame"), ("diag", "only its\nown cell"),
             ("cross_frame", "only the\nother frames")]
    acc = {m: np.mean([M[r]["modes"][m]["quadrant"][0] for r in runs]) * 100 for m, _ in modes}
    cw, step = 0.26, 1.0                                           # icon cell size, row step (data units)
    icon_x, bar_x, scale, acc_x = -3.4, 0.25, 1.35, 5.6
    ax.set_xlim(-6.1, 5.8)
    ax.set_ylim(len(modes) - 0.35, -0.95)
    ax.axis("off")
    for i, (m, lab) in enumerate(modes):
        ax.text(-6.0, i, lab, va="center", ha="left", fontsize=22)
        mask_icon(ax, icon_x, i - 1.5 * cw, m, cw=cw)
        drop = acc["full"] - acc[m]
        if drop >= 0.05:
            ax.add_patch(Rectangle((bar_x, i - 0.2), drop * scale, 0.4, fc=ACC if m == "diag" else GREY2, ec="none"))
        ax.text(bar_x + max(drop, 0) * scale + 0.12, i, f"−{drop:.1f}" if drop >= 0.05 else "0.0", ha="left", va="center",
                fontsize=22, fontweight="bold" if m == "diag" else "normal")
        ax.text(acc_x, i, f"{acc[m]:.1f}%", ha="right", va="center", fontsize=22, color=GREY)
    ax.plot([bar_x, bar_x], [-0.4, len(modes) - 0.6], color=INK, lw=1.2)
    for f in range(3):
        ax.text(icon_x + f * (3 * cw + 0.22) + 1.5 * cw, -0.62, f"frame {f + 1}", ha="center", va="bottom", fontsize=16, color=GREY)
    hdr = -0.62
    ax.text(-6.0, hdr, "the token may look at", ha="left", va="bottom", fontsize=18, color=GREY)
    ax.text(bar_x, hdr, "points lost", ha="left", va="bottom", fontsize=18, color=GREY)
    ax.text(acc_x, hdr, "accuracy", ha="right", va="bottom", fontsize=18, color=GREY)
    ax.text(icon_x, len(modes) - 0.45, "filled = visible key    outlined = the token itself", ha="left", va="top", fontsize=16,
            color=GREY)
    fig.text(0.035, 0.86, "Letting each token see only its own cell costs just 2 points", fontsize=26, fontweight="bold")
    fig.text(0.035, 0.815, "Accuracy at picking the right one of four directions (front/back × left/right)",
             fontsize=20, color=GREY)

    # right: where it looks vs what it writes
    ax = fig.add_axes([0.70, 0.3, 0.28, 0.38])
    A = [M[r]["attention"][l] for r in runs for l in M[r]["attention"]]
    groups = [("own cell", ["diag"], ACC, "white"), ("rest of its\nown frame", ["same_3x3", "same_far"], "#7fa3ae", INK),
              ("other frames,\nsame 3D spot", ["cross_d1", "cross_d2"], "#b9cfe0", INK),
              ("other frames,\nfar away", ["cross_far"], "#dfe3e8", INK)]
    rows = [("where it looks\n(attention)", lambda a, c: a["all heads"]["mass"][c]),
            ("what it writes\n(the update)", lambda a, c: a["write"][c])]
    for i, (rl, get) in enumerate(rows):
        left = 0
        for gl, cs, col, tc in groups:
            v = np.mean([sum(get(a, c) for c in cs) for a in A]) * 100
            ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", lw=2)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=24, color=tc,
                        fontweight="bold" if cs == ["diag"] else "normal")
            left += v
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r[0] for r in rows], fontsize=22)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=19)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, fc=g[2]) for g in groups]
    ax.legend(handles, [g[0] for g in groups], loc="upper center", bbox_to_anchor=(0.38, -0.2), ncol=2, frameon=False,
              fontsize=19, handlelength=1.2, columnspacing=1.4)
    fig.text(0.60, 0.86, "It looks mostly far away,\nbut its own cell writes a third", fontsize=26, fontweight="bold")
    fig.text(0.60, 0.77, "Share, split by where the keys are", fontsize=20, color=GREY)

    fig.text(0.035, 0.975, "Cross-frame attention adds little: VGGT already did that work", fontsize=34, fontweight="bold", va="top")
    fig.text(0.035, 0.018, "SpaceTime-VLM-2B, cross-attention masked at inference (no retraining), 636 relative-direction "
             "questions (318 mirror pairs, 102 rooms), mean of 2 seeds.\nRight: all heads, mean of the three fusion layers; "
             "same 3D spot = within 2 cells in 3D.", fontsize=18, color=GREY, va="bottom")
    save(fig, "slide_xattn_mask_clear")


# ---------------------------------------------------------------------------------------------------------------- 3
def geometry_route():
    R = json.load(open(PATCH))["2B_v10_xa3_qknu_s0"]
    assert R["n"] == 211
    L = [int(l) for l in R["layers"]]
    rows = [("V", "video tokens"), ("T_wo_last", "question and options"), ("last", "answer token")]
    V = np.array([[R["recovered"][s][str(l)][0] for l in L] for s, _ in rows])
    fig = plt.figure(figsize=(1800 / 72, 640 / 72), dpi=72)
    ax = fig.add_axes([0.17, 0.25, 0.7, 0.55])
    im = ax.imshow(np.clip(V, 0, 1), cmap=LinearSegmentedColormap.from_list("a", ["#ffffff", ACC]), vmin=0, vmax=1,
                   aspect="auto", interpolation="nearest")
    for (r, c), v in np.ndenumerate(V):
        if v >= 0.1:
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=19, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(L)))
    ax.set_xticklabels(L)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l for _, l in rows], fontsize=24)
    ax.set_xlabel("Layer after which the geometry-on states are copied in")
    ax.axvline(L.index(19) - 0.5, color="white", lw=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for (c, r, lab) in [(0.5, -0.75, "layers 3–5: still in the image"), (5.0, -0.75, "7–10: image and text together"),
                        (8.5, -0.75, "11+: the question words alone")]:
        ax.text(c, r, lab, ha="center", va="bottom", fontsize=20, color=GREY)
    cax = fig.add_axes([0.895, 0.25, 0.012, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("Share of the geometry's\neffect recovered", fontsize=20)
    cb.ax.tick_params(labelsize=18)
    head(fig, "The geometry leaves the image by layer 11 and lives in the question words",
         "SpaceTime-VLM-2B seed 0, 211 VSI-Bench relative-direction questions; geometry-on states of one group copied into the "
         "geometry-off run; empty cells < 0.10")
    save(fig, "slide_geometry_route")


# ---------------------------------------------------------------------------------------------------------------- simple
def vggt_ablation():
    """VSI-Bench of the training runs that differ in which VGGT layers they read (step-5750 branch, branches.json)."""
    arms = [("LoRA-only\n(no VGGT)", SEEDS["LoRA-only"], LORA), ("cross-attn,\nVGGT layers 2, 5, 9", SEEDS["early"], GREY2),
            ("additive,\nVGGT layers 11, 17, 23", SEEDS["Additive"], ADD),
            ("cross-attn,\nVGGT layers 11, 17, 23", SEEDS["Cross-attention"], ACC)]
    metrics = [("vsi_overall", "VSI-Bench overall"), ("vsi/object_rel_direction", "Relative direction")]
    fig = plt.figure(figsize=(1100 / 72, 760 / 72), dpi=72)
    ax = fig.add_axes([0.1, 0.24, 0.87, 0.6])
    w = 0.19
    for k, (lab, rs, c) in enumerate(arms):
        for g, (key, _) in enumerate(metrics):
            v = np.array([branch(r)[key] for r in rs])
            x = g + (k - 1.5) * (w + 0.02)
            ax.bar(x, v.mean(), w, color=c, label=lab if g == 0 else None)
            ax.text(x, v.mean() + 0.6, f"{v.mean():.1f}" + ("*" if len(v) == 1 else ""), ha="center", va="bottom", fontsize=20)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics], fontsize=24)
    ax.set_ylim(50, 92)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=17, handlelength=1.2)
    style(ax)
    fig.text(0.03, 0.965, "Only the deep VGGT layers help", fontsize=30, fontweight="bold", va="top")
    fig.text(0.03, 0.895, "Training runs that differ only in the VGGT layers read or the fusion type", fontsize=20, color=GREY, va="top")
    fig.text(0.03, 0.015, "Qwen3.5-2B, same data and recipe, step-5750 branch; mean of 3 seeds, * 1 seed.", fontsize=17,
             color=GREY, va="bottom")
    save(fig, "simple_vggt_ablation")


def mask_simple():
    """Quadrant accuracy lost when the cross-attention is masked at inference (xattn_mask_v1, mean of 2 seeds)."""
    M = json.load(open(MASK))["results"]
    modes = [("other frames only", "cross_frame"), ("own frame only", "same_frame"), ("own cell only", "diag")]
    acc = {m: np.mean([M[r]["modes"][m]["quadrant"][0] for r in M]) * 100 for _, m in modes + [("", "full")]}
    fig = plt.figure(figsize=(1100 / 72, 620 / 72), dpi=72)
    ax = fig.add_axes([0.3, 0.2, 0.62, 0.58])
    for i, (lab, m) in enumerate(modes):
        d = acc["full"] - acc[m]
        ax.barh(i, d, 0.55, color=ACC if m == "diag" else GREY2)
        ax.text(d + 0.05, i, f"−{d:.1f} points" if d >= 0.05 else "no loss", va="center", fontsize=22,
                fontweight="bold" if m == "diag" else "normal")
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels([m[0] for m in modes], fontsize=24)
    ax.set_xlim(0, 3)
    ax.set_xlabel("Accuracy lost vs. full cross-attention (points)")
    style(ax, grid="x")
    fig.text(0.03, 0.96, "Each token barely needs other frames", fontsize=30, fontweight="bold", va="top")
    fig.text(0.03, 0.88, f"Cross-attention masked at inference; full accuracy {acc['full']:.1f}%", fontsize=20, color=GREY, va="top")
    fig.text(0.03, 0.015, "SpaceTime-VLM-2B, 636 relative-direction questions (102 rooms), mean of 2 seeds; no retraining.",
             fontsize=17, color=GREY, va="bottom")
    save(fig, "simple_mask")


# ---------------------------------------------------------------------------------------------------------------- paper
FWD = f"{ROOT}/results/explainability/forward_conditions/report_s{{}}_final.log"
HEADING = f"{ROOT}/results/explainability/revsi/heading_v1/report_with_additive/report.json"


def forward_acc(seed):
    """SpaceTime-VLM accuracy on the 211 questions by geometry input, read from the forward-conditions report."""
    import re
    txt = open(FWD.format(seed)).read()
    own = float(re.search(r"Test 1.*?\n\s+SpaceTime-VLM[^\n]*?= ([0-9.]+)", txt, re.S).group(1))
    blk = re.search(r"Test 2\. SpaceTime-VLM.*?\n\n", txt, re.S).group(0)
    get = lambda name: float(re.search(rf"\n\s+{name}\s.*?accuracy ([0-9.]+)", blk).group(1))
    return {"own": own, "mirror": get("mirror"), "off": get("off"), "donor": get("donors_mean")}


def geometry_used():
    A = [forward_acc(s) for s in (0, 1)]
    rows = [("own geometry", "own", ACC), ("mirrored geometry", "mirror", GREY2), ("fusion off", "off", GREY2),
            ("another video's geometry", "donor", WARM)]
    fig = plt.figure(figsize=(1000 / 72, 520 / 72), dpi=72)
    ax = fig.add_axes([0.36, 0.2, 0.56, 0.6])
    for i, (lab, k, c) in enumerate(rows):
        v = np.array([a[k] for a in A]) * 100
        ax.barh(i, v.mean(), 0.6, color=c)
        ax.plot(v, [i, i], "o", color=INK, ms=6, zorder=4)
        ax.text(v.max() + 3, i, f"{v.mean():.1f}%", va="center", fontsize=22, fontweight="bold" if k == "own" else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=22)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Accuracy (%)")
    style(ax, grid="x")
    fig.text(0.03, 0.96, "The model uses the geometry", fontsize=28, fontweight="bold", va="top")
    fig.text(0.03, 0.865, "SpaceTimeVLM, 211 relative-direction questions; mean of 2 seeds (dots)", fontsize=18, color=GREY, va="top")
    save(fig, "paper_geometry_used")


def q_swap():
    H = json.load(open(HEADING))["runs"]
    runs = [f"2B_v10_xa3_qknu_s{i}" for i in (0, 1)]
    rows = [("orientation\nsubspace Q", "on/original", "q/das/facing", ACC), ("principal\ndirections", "on/original", "q/pca/facing", GREY2),
            ("random\nsubspace", "on/original", "q/rand/facing", GREY2), ("Q, fusion off", "off/original", "q/das/facing", GREY2)]
    fig = plt.figure(figsize=(1000 / 72, 640 / 72), dpi=72)
    ax = fig.add_axes([0.12, 0.2, 0.84, 0.6])
    for i, (lab, st, c, col) in enumerate(rows):
        v = np.array([H[r]["patch"][st]["conditions"][c]["side-only"]["all"]["eff_S"]["mean"] for r in runs])
        ax.bar(i, v.mean(), 0.6, color=col)
        ax.plot([i - 0.1, i + 0.1], v, "o", color=INK, ms=8, zorder=4)
        ax.text(i, max(v.max(), v.mean()) + 0.15, f"{v.mean():+.2f}", ha="center", va="bottom", fontsize=22,
                fontweight="bold" if c == "q/das/facing" and st.startswith("on") else "normal")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=20)
    ax.set_ylim(-0.4, 4)
    ax.set_ylabel("Shift towards the other\nanswer (logits)")
    style(ax)
    fig.text(0.03, 0.96, "Swapping Q at the faced object flips left/right", fontsize=28, fontweight="bold", va="top")
    fig.text(0.03, 0.865, "Layer 9, 20 held-out orientation pairs (6 rooms); mean of 2 seeds (dots)", fontsize=18, color=GREY, va="top")
    save(fig, "paper_q_swap")


def vggt_maps_vertical():
    """The appendix figure of the VGGT layer study (task-results/2026-11-17-vggt-layer-similarity/page/report_figs.py,
    figure A) as one column: the query patch, then its cosine similarity to every patch of the same frame at five
    depths, raw and centred tokens (concat view). Same video (scene0357_01), patch (backpack) and colour scale."""
    from matplotlib.colors import LinearSegmentedColormap as LSC
    z = np.load(f"{ROOT}/results/explainability/vggt_similarity/maps_scene0357_01.npz")
    NL = json.load(open(f"{ROOT}/results/explainability/vggt_similarity/meta.json"))["layers"]
    T, H, W = (int(v) for v in z["grid"])
    r = list(z["objects"]).index("backpack")
    roi = int(z["rois"][r])
    f0, (r0, c0) = roi // (H * W), divmod(roi % (H * W), W)
    maps = z["maps"][r, :, 2].astype(np.float32).reshape(NL + 1, 2, T, H, W)
    DIV = LSC.from_list("warm_white_accent", [WARM, "#ffffff", ACC])
    show = [("Embedding", 0), ("Layer 4", 5), ("Layer 11", 12), ("Layer 17", 18), ("Layer 23", 24)]
    fig = plt.figure(figsize=(470 / 72, 960 / 72), dpi=72)
    cw, x0, y_top = 0.30, 0.31, 0.88
    chh = cw * 470 / 960 * H / W                                         # panel height in figure units (aspect kept)
    qh = (2 * cw + 0.02) * 470 / 960 * H / W
    ax = fig.add_axes([x0, y_top - qh, 2 * cw + 0.02, qh])
    ax.imshow(z["images"][f0], extent=(-0.5, W - 0.5, H - 0.5, -0.5))
    for ec, lw in (("white", 3), (ACC, 1.5)):
        ax.add_patch(Rectangle((c0 - 1.7, r0 - 1.7), 3.4, 3.4, fill=False, ec=ec, lw=lw))
    ax.axis("off")
    fig.text(x0 - 0.02, y_top - qh / 2, "query\npatch", ha="right", va="center", fontsize=18, color=GREY)
    y = y_top - qh - 0.035
    for j, lab in enumerate(["raw", "centred"]):
        fig.text(x0 + j * (cw + 0.02) + cw / 2, y + 0.005, lab, ha="center", va="bottom", fontsize=18, color=GREY)
    for lab, li in show:
        y -= chh + 0.008
        ours = li - 1 in (11, 17, 23)
        for j in range(2):
            a = fig.add_axes([x0 + j * (cw + 0.02), y, cw, chh])
            a.imshow(maps[li, j, f0], cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
            for ec, lw in (("white", 2.5), (INK, 1)):
                a.add_patch(Rectangle((c0 - 1.5, r0 - 1.5), 3, 3, fill=False, ec=ec, lw=lw))
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(ACC if ours else RULE)
                sp.set_linewidth(2.5 if ours else 0.8)
        fig.text(x0 - 0.02, y + chh / 2, lab, ha="right", va="center", fontsize=19, color=INK if ours else GREY,
                 fontweight="bold" if ours else "normal")
    fig.text(0.04, 0.985, "Inside VGGT, layer by layer", fontsize=26, fontweight="bold", va="top")
    fig.text(0.04, 0.945, "Similarity to the boxed patch (dark = similar,\nbrown = opposite). Bold: layers we read.",
             fontsize=16, color=GREY, va="top")
    save(fig, "slide_vggt_maps_vertical")


# ---------------------------------------------------------------------------------------------------------------- slides
def slide(name, title, bullets, images, note=None, boxes=(), bx=0.04):
    """A full 1920x1080 mock-up: deck title ("Sub-topic: Section"), talking points on the left (line breaks given, a
    leading two spaces = sub-point), visuals placed at [left, bottom, width, height] in slide fractions, and dashed
    placeholder boxes [(label, box)] for material that lives in the deck already."""
    fig = plt.figure(figsize=(1920 / 72, 1080 / 72), dpi=72)
    fig.text(0.04, 0.93, title, fontsize=44, fontweight="bold", va="top")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.855, 0.855], color=RULE, lw=1.5))
    y = 0.80
    for b in bullets:
        sub = b.startswith("  ")
        lines = b.strip().count("\n") + 1
        fig.text(bx + 0.015 if sub else bx, y, ("– " if sub else "• ") + b.strip().replace("\n", "\n   "),
                 fontsize=20 if sub else 24, color=GREY if sub else INK, va="top", linespacing=1.3)
        y -= lines * (20 if sub else 24) * 1.3 / 1080 + (0.018 if sub else 0.03)
    for png, box in images:
        ax = fig.add_axes(box)
        ax.imshow(plt.imread(f"{OUT}/{png}.png"))
        ax.axis("off")
    for lab, box in boxes:
        fig.add_artist(Rectangle(box[:2], box[2], box[3], transform=fig.transFigure, fc="none", ec=GREY2, lw=2, ls=(0, (6, 4))))
        fig.text(box[0] + box[2] / 2, box[1] + box[3] / 2, lab, ha="center", va="center", fontsize=22, color=GREY)
    if note:
        fig.text(0.04, 0.03, note, fontsize=18, color=GREY, va="bottom", style="italic")
    save(fig, name)


def slides():
    slide("final_slide_A_vggt", "Additive ≈ cross-attention: Explainability",
          ["We expected cross-\nattention to beat\nadditive fusion.\nIt did not:\n70.1 vs 69.8.",
           "Likely reason: VGGT's\ndeep layers already\ncombine the frames\n(not tested directly).",
           "Early VGGT layers:\nno gain over no\nVGGT (1 seed)."],
          [("slide_vggt_maps_vertical", [0.03, 0.02, 0.23, 0.82]), ("simple_vggt_ablation", [0.27, 0.10, 0.52, 0.72])],
          bx=0.80)
    slide("final_slide_B_flow", "Where geometry goes: Explainability",
          ["Geometry is used: swapped\nstanding/facing pairs 88.6%\nvs 71.0% for LoRA-only",
           "Activation patching:\nfour stages",
           "  layers 3–5: image tokens", "  7–10: image + text together",
           "  11: text alone", "  15+: the answer token"],
          [("paper_geometry_used", [0.33, 0.50, 0.40, 0.33]), ("slide_geometry_route", [0.30, 0.06, 0.68, 0.42])])
    slide("final_slide_C_orientation", "Orientation subspace: Explainability",
          ["DAS finds a small subspace Q\nat layer 9 that carries\nleft/right (mirror pairs)",
           "Geometry moves Q (97%);\nthe RGB frames set the\nanswer (96% of flips)",
           "Own-cell-only cross-attention:\n−2 points, so the two fusion\ntypes behave alike"],
          [("paper_q_swap", [0.56, 0.12, 0.42, 0.62])],
          boxes=[("your orientation-pair image\n(printer, TV, microwave)", [0.31, 0.14, 0.23, 0.58])])

if __name__ == "__main__":
    vggt_curve()
    xattn_evidence()
    xattn_clear()
    geometry_route()
    vggt_ablation()
    mask_simple()
    vggt_maps_vertical()
    geometry_used()
    q_swap()
    slides()
