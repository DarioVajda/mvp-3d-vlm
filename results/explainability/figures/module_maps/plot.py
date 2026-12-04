"""Figures of the module maps from aggregate.json (docs/chart_style.md, report exceptions: no titles, no source line).
Diverging scale: accent (#133844) positive, white zero, warm (#9c5a24) negative. Layout in print centimetres (16 cm wide)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = "/shared/workspace/povejmo/math/projects/mvp/.worktrees/interpretability"
OUT = f"{ROOT}/results/figures/module_maps"
F = "/shared/workspace/povejmo/fonts/open-sans/"
for w in ("Regular", "Bold", "SemiBold"):
    font_manager.fontManager.addfont(F + f"OpenSans-{w}.ttf")
INK, GREY, RULE, ACC, WARM = "#232830", "#5f6670", "#c9ced6", "#133844", "#9c5a24"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 7.5, "mathtext.fontset": "dejavusans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "legend.fontsize": 7, "hatch.linewidth": 0.5})
DIV = LinearSegmentedColormap.from_list("div", [WARM, "#ffffff", ACC])
A = json.load(open(f"{OUT}/aggregate.json"))
RUNS = {"2B_v10_xa3_qknu_s0": "SpaceTime-VLM", "2B_v9_fmix_additive_s0": "Additive"}
NL, SOFTMAX, NA_COLOR = 24, [3, 7, 11, 15, 19, 23], "#eceef1"
ROW_H = 0.34          # cm per heatmap row
W, LEFT, RIGHT, GAP = 16.0, 4.0, 0.3, 0.35   # cm


def cm_axes(fig, x, y, w, h):
    fw, fh = fig.get_figwidth() * 2.54, fig.get_figheight() * 2.54
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def draw(ax, M, status, vlim, rowlabels, blocks, agg_rows=()):
    """M [rows, 24]; status per cell: 'na', 'zero' or ''. blocks: [(first row, n rows, name)]."""
    ax.imshow(np.where(np.isnan(M), 0, M), cmap=DIV, norm=TwoSlopeNorm(0, -vlim, vlim), aspect="auto",
              interpolation="nearest", extent=(-0.5, NL - 0.5, len(M) - 0.5, -0.5))
    for r in range(len(M)):
        for c in range(NL):
            if status[r][c] == "na":
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=NA_COLOR, edgecolor="#b9bfc8", hatch="//////", lw=0))
            elif status[r][c] == "zero":
                ax.plot(c, r, marker="o", ms=1.2, color=GREY, mec="none")
    for first, n, name in blocks:
        if first: ax.axhline(first - 0.5, color=INK, lw=0.7)
    for r in agg_rows:
        ax.axhline(r - 0.5, color=GREY, lw=0.5, ls=(0, (2, 2)))
    for l in SOFTMAX:
        ax.plot(l, -0.5, marker="v", ms=2.6, color=GREY, mec="none", clip_on=False, transform=ax.transData)
    ax.set_xticks(range(0, NL, 2)); ax.set_xticks(range(NL), minor=True)
    ax.tick_params(axis="x", which="minor", length=1.5); ax.tick_params(length=2, pad=1.5)
    ax.set_yticks(range(len(M)), rowlabels)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlim(-0.5, NL - 0.5); ax.set_ylim(len(M) - 0.5, -0.5)


def block_labels(fig, ax, blocks, n):
    for first, k, name in blocks:
        y = 1 - (first + k / 2) / n
        ax.text(-(LEFT - 0.55) / ax.get_position().width / (fig.get_figwidth() * 2.54), y, name, transform=ax.transAxes, rotation=90 if k >= 3 else 0, ha="center", va="center", fontsize=7, fontweight="semibold", color=GREY)


def panel_title(ax, text):
    ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, 7), textcoords="offset points", fontsize=7.5,
                fontweight="semibold", va="bottom")


def colorbar_and_key(fig, vlim, label, y):
    """colour bar at height y (cm), key line under it."""
    cax = cm_axes(fig, LEFT + 1.5, y, 7.5, 0.22)
    sm = plt.cm.ScalarMappable(cmap=DIV, norm=TwoSlopeNorm(0, -vlim, vlim))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(length=2, labelsize=6.5, pad=1)
    cb.set_label(label, fontsize=7, labelpad=2)
    k = cm_axes(fig, 0.3, 0.12, W - 0.6, 0.35); k.axis("off")
    k.add_patch(Rectangle((0.0, 0.2), 0.012, 0.6, facecolor=NA_COLOR, edgecolor="#b9bfc8", hatch="//////", lw=0.4, transform=k.transAxes))
    k.text(0.018, 0.5, "n/a: absent or not aligned", transform=k.transAxes, va="center", fontsize=6.5, color=GREY)
    k.plot([0.3], [0.5], marker="o", ms=1.6, color=GREY, transform=k.transAxes)
    k.text(0.31, 0.5, "verified zero (no-op in every case, not run)", transform=k.transAxes, va="center", fontsize=6.5, color=GREY)
    k.plot([0.645], [0.5], marker="v", ms=2.8, color=GREY, transform=k.transAxes)
    k.text(0.655, 0.5, "softmax-attention layer; others Gated DeltaNet", transform=k.transAxes, va="center", fontsize=6.5, color=GREY)


def grid_figure(name, panels, vlim, cblabel):
    """panels: rows of [(M, status, rowlabels, blocks, title)], two per row."""
    pw = (W - LEFT - RIGHT - GAP) / 2
    heights = [len(p[0][0]) * ROW_H for p in panels]
    top_pad, between, bottom = 0.75, 1.55, 2.0
    H = top_pad + sum(heights) + between * (len(panels) - 1) + 0.75 + bottom
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    y = H - top_pad
    for i, (row, h) in enumerate(zip(panels, heights)):
        y -= h
        for j, (M, st, lab, blocks, title, *agg) in enumerate(row):
            ax = cm_axes(fig, LEFT + j * (pw + GAP), y, pw, h)
            draw(ax, M, st, vlim, lab if j == 0 else [""] * len(lab), blocks, agg[0] if agg else ())
            if j == 0: block_labels(fig, ax, blocks, len(M))
            else: ax.tick_params(axis="y", length=0)
            panel_title(ax, title)
            ax.set_xlabel("Decoder layer", labelpad=1.5)
        y -= between
    colorbar_and_key(fig, vlim, cblabel, 1.1)
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=250); plt.close(fig)


# ---------------- broad module map
MASKS = [("V", "Visual tokens (V)"), ("T_wo_last", "Text after video, excl. t"), ("last", "Last position t")]
def broad_matrix(run, d):
    cells = A["broad"][run]["cells"]
    rows, labels, status = [], [], []
    for mod in ["mix", "mlp"]:
        for mask, mlabel in MASKS:
            rows.append([cells[f"{d}|{mod}@{l}|{mask}"]["mean"] for l in range(NL)]); status.append([""] * NL); labels.append(mlabel)
    fu = [cells.get(f"{d}|fuse@{l}|V", {}).get("mean", np.nan) for l in range(NL)]
    rows.append(fu); status.append(["" if not np.isnan(v) else "na" for v in fu]); labels.append("Visual tokens (V)")
    return np.array(rows, float), status, labels, [(0, 3, "Mixer"), (3, 3, "MLP"), (6, 1, "Fusion")]

DIRS_C = [("R", r"R: clean $\rightarrow$ donor run"), ("L", r"L: donor $\rightarrow$ clean run")]
panels = []
for run, rname in RUNS.items():
    panels.append([(*broad_matrix(run, d), f"{rname} · {dl}") for d, dl in DIRS_C])
grid_figure("broad_module_map", panels, 4.0, "Effect on the margin m (logits); > 0: the component carries the donor effect")

# ---------------- residual-state scan at the landmarks, shown separately
fig = plt.figure(figsize=(16 / 2.54, 6.2 / 2.54))
LM = [3, 7, 9, 11, 13, 15, 19]
style = {"V": ("-", ACC), "T_wo_last": ("--", GREY), "last": (":", WARM)}
for j, run in enumerate(RUNS):
    ax = cm_axes(fig, 1.3 + j * 7.4, 1.1, 6.6, 4.4)
    b = A["broad"][run]; gap = b["gap"][0]
    for mask, mlabel in MASKS:
        for d, mk in [("R", "o"), ("L", "s")]:
            v = [b["cells"][f"{d}|res@{l}|{mask}"] for l in LM]
            ls, col = style[mask]
            ax.plot(LM, [x["mean"] for x in v], ls=ls, color=col, marker=mk, ms=3, lw=1.3, mfc=col if d == "R" else "white",
                    label=f"{mlabel} · {d}")
            ax.fill_between(LM, [x["ci"][0] for x in v], [x["ci"][1] for x in v], color=col, alpha=0.12, lw=0)
    ax.axhline(gap, color=GREY, lw=0.8, ls=(0, (1, 2)), label=f"gap m(C) − m(D)")
    ax.set_xticks(LM); ax.set_xlabel("Decoder layer (residual state after it)", labelpad=1.5)
    ax.set_ylim(-0.5, 6.5); ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    panel_title(ax, RUNS[run])
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eceef1", lw=0.6); ax.set_axisbelow(True); ax.set_xlim(2, 22.5)
    if j == 0:
        ax.set_ylabel("Effect on the margin m (logits)")
        ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="none", fontsize=6, handlelength=2.4,
                  columnspacing=0.8, framealpha=0.9)
fig.savefig(f"{OUT}/residual_state_scan.pdf"); fig.savefig(f"{OUT}/residual_state_scan.png", dpi=250); plt.close(fig)

# ---------------- fine maps
ROWNAME = {"V": "Visual tokens (V)", "V_mirror": "V, mirror-matched", "M": "Frame markers", "video_boundary": "Video end",
           "anchor": "Anchor object", "facing": "Facing object", "target": "Target object", "question_rest": "Other question words",
           "options_header": "Options header", "option_ref": "Option: benchmark answer", "option_a": "Option: answer of a",
           "option_b": "Option: answer of b", "option_other": "Other option lines", "tail_wo_last": "Instruction, excl. t",
           "last": "Last position t", "question": "Whole question (agg.)", "options": "All options (agg.)"}
ORDER = ["V", "V_mirror", "M", "video_boundary", "anchor", "facing", "target", "question_rest", "options_header", "option_ref",
         "option_a", "option_b", "option_other", "tail_wo_last", "last", "question", "options"]
CON = {"C": ("C", DIRS_C, "Effect on the margin m (logits); > 0: the component carries the donor effect"),
       "A": ("A", [("b<-a", r"partner b $\leftarrow$ question a"), ("a<-b", r"question a $\leftarrow$ partner b")],
             "Effect on d = z(answer of a) − z(answer of b) (logits); > 0: carries the a/b difference"),
       "B_reflection": ("B", [("b<-a", r"mirrored $\leftarrow$ original"), ("a<-b", r"original $\leftarrow$ mirrored")],
                        "Effect on d = z(answer of a) − z(answer of b) (logits); > 0: carries the a/b difference")}
for con, (cname, dirs, cblabel) in CON.items():
    allv = [abs(v["mean"]) for run in RUNS for k, v in A["fine"][con][run]["cells"].items()]
    vlim = float(np.ceil(max(allv) * 2) / 2)          # full range: no cell saturates
    for run, rname in RUNS.items():
        f = A["fine"][con][run]; cells = f["cells"]
        rows = [r for r in ORDER if r in f["rows"]]
        row_panels = []
        for d, dl in dirs:
            M, st, lab = [], [], []
            for mod in ["mix", "mlp"]:
                for r in rows:
                    vals, s = [], []
                    for l in range(NL):
                        c = cells.get(f"{d}|{mod}@{l}|{r}")
                        if c is None: vals.append(np.nan); s.append("na")
                        else: vals.append(c["mean"]); s.append("zero" if c["n_noop"] == c["n"] else "")
                    M.append(vals); st.append(s); lab.append(ROWNAME[r])
            vr = [x for x in ("V", "V_mirror") if x in rows]
            for r in vr:
                vals, s = [], []
                for l in range(NL):
                    c = cells.get(f"{d}|fuse@{l}|{r}")
                    if c is None: vals.append(np.nan); s.append("na")
                    else: vals.append(c["mean"]); s.append("zero" if c["n_noop"] == c["n"] else "")
                M.append(vals); st.append(s); lab.append(ROWNAME[r])
            blocks = [(0, len(rows), "Mixer"), (len(rows), len(rows), "MLP"), (2 * len(rows), len(vr), "Fusion")]
            na = len([r for r in rows if r in ("question", "options")])
            agg = [len(rows) - na, 2 * len(rows) - na] if na else []
            row_panels.append((np.array(M, float), st, lab, blocks, f"{rname} · {dl}", agg))
        grid_figure(f"fine_{con}_{run}", [row_panels], vlim, cblabel)
        print(con, run, "vlim", vlim)
