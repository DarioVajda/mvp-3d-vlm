"""Illustrative figure of the attention-to-area ratio (toy values, not model output)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path

F = "/shared/workspace/povejmo/fonts/open-sans/"
for w in ("Regular", "Bold", "SemiBold", "Italic"):
    font_manager.fontManager.addfont(F + f"OpenSans-{w}.ttf")
INK, GREY, RULE, GRID, ACC, WARM = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#9c5a24"
plt.rcParams.update({"font.family": "Open Sans", "mathtext.fontset": "dejavusans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE})
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", ACC])

R, C = 6, 8                                     # one frame of visual cells (illustrative grid)
towel = np.array([[3.5, 1.4], [6.2, 1.1], [6.6, 2.6], [5.9, 4.0], [3.9, 4.3], [3.2, 2.9]])   # (x, y) in cell units
path = Path(towel)
n = 40                                           # area pooling: fraction of each cell inside the mask
cov = np.zeros((R, C))
g = (np.arange(n) + 0.5) / n
for r in range(R):
    for c in range(C):
        pts = np.stack(np.meshgrid(c + g, r + g), -1).reshape(-1, 2)
        cov[r, c] = path.contains_points(pts).mean()
cov = np.round(cov, 2)

# attention from t to the cells: a weak floor, a hotspot off the object, and mass on the object; scaled so the
# object's share of attention is exactly twice its share of the grid in this toy example
yy, xx = np.mgrid[0:R, 0:C] + 0.5
hot = np.exp(-((xx - 1.5) ** 2 + (yy - 4.6) ** 2) / 1.2)
area_share = cov.sum() / cov.size
def att(lam):
    a = 0.6 * np.ones((R, C)) / cov.size + 0.4 * hot / hot.sum()
    a = (1 - lam) * a + lam * cov / cov.sum()
    return a / a.sum()
lo, hi = 0.0, 1.0
for _ in range(60):
    mid = (lo + hi) / 2
    a = att(mid)
    lo, hi = (mid, hi) if (cov * a).sum() / a.sum() < 2 * area_share else (lo, mid)
A = att(lo)
att_share = (cov * A).sum() / A.sum()
ratio = att_share / area_share

fig = plt.figure(figsize=(19.2, 9.6), dpi=100)
fig.text(0.05, 0.955, "Attention-to-area ratio: the object's share of visual attention over its share of the visual grid",
         fontsize=24, fontweight="bold", color=INK)
fig.text(0.05, 0.915, "Illustrative values for one object (a towel) in one frame of 6 × 8 visual cells; in the analysis V spans every frame of the sampled video",
         fontsize=16, color=GREY)

def grid_panel(ax, M, title, sub, cbar_label, fmt, vmax, show=0.004):
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=vmax, extent=(0, C, R, 0))
    for r in range(R + 1):
        ax.plot([0, C], [r, r], color=RULE, lw=1)
    for c in range(C + 1):
        ax.plot([c, c], [0, R], color=RULE, lw=1)
    for r in range(R):
        for c in range(C):
            if M[r, c] >= show:
                ax.text(c + 0.5, r + 0.5, fmt(M[r, c]), ha="center", va="center", fontsize=12,
                        color="white" if M[r, c] > 0.55 * vmax else INK)
    ax.add_patch(Polygon(towel, closed=True, fill=False, ec=WARM, lw=2.5, ls="--"))
    ax.set_xlim(0, C); ax.set_ylim(R, 0)
    ax.set_xticks(np.arange(C) + 0.5, [str(i) for i in range(C)], fontsize=14)
    ax.set_yticks(np.arange(R) + 0.5, [str(i) for i in range(R)], fontsize=14)
    ax.set_xlabel("Cell column", fontsize=17); ax.set_ylabel("Cell row", fontsize=17)
    ax.set_title(title, loc="left", fontsize=19, fontweight="bold", pad=34)
    ax.text(0, -0.035, sub, transform=ax.transAxes, fontsize=14, color=GREY, va="bottom") if False else None
    ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points", fontsize=14, color=GREY)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.2)
    cb.set_label(cbar_label, fontsize=15); cb.ax.tick_params(labelsize=13); cb.outline.set_visible(False)
    h = [matplotlib.lines.Line2D([], [], color=WARM, lw=2.5, ls="--", label="Object mask")]
    ax.legend(handles=h, loc="upper left", fontsize=13, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

ax1 = fig.add_axes([0.05, 0.17, 0.27, 0.62])
grid_panel(ax1, cov, "1. Area-pool the mask onto the cells", r"coverage $c_i(o)$: fraction of cell $i$ inside the mask",
           r"Mask coverage $c_i(o)$ (fraction of the cell)", lambda v: f"{v:.2f}".lstrip("0") if v < 1 else "1", 1.0)
ax2 = fig.add_axes([0.37, 0.17, 0.27, 0.62])
grid_panel(ax2, A * 100, "2. Attention from t to every cell", r"$\bar\alpha^{(\ell)}_{t,i}$: mean of the 8 heads of layer $\ell$; values $\geq$ 1% printed",
           r"Attention $\bar\alpha^{(\ell)}_{t,i}$ (% of visual attention)", lambda v: f"{v:.1f}", float((A * 100).max()), show=1.0)

ax3 = fig.add_axes([0.72, 0.40, 0.24, 0.39])
vals = [area_share * 100, att_share * 100]
bars = ax3.bar([0, 1], vals, width=0.55, color=["#9aa1ab", ACC], label=None)
for x, v in zip([0, 1], vals):
    ax3.text(x, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=16, fontweight="bold" if x else "normal")
ax3.set_xticks([0, 1], ["Share of the\nvisual grid", "Share of visual\nattention"], fontsize=15)
ax3.set_ylabel("Share for the object (%)", fontsize=17)
ax3.set_ylim(0, 45); ax3.set_yticks([0, 10, 20, 30, 40], ["0", "10", "20", "30", "40"], fontsize=14)
ax3.grid(axis="y", color=GRID, lw=1); ax3.set_axisbelow(True)
for s in ("top", "right"): ax3.spines[s].set_visible(False)
for s in ("left", "bottom"): ax3.spines[s].set_linewidth(2)
ax3.set_xlabel("Quantity", fontsize=17)
ax3.set_title(f"3. Ratio of the two shares: {ratio:.1f}", loc="left", fontsize=19, fontweight="bold", pad=34)
ax3.annotate("1 = attention in proportion to area", (0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points", fontsize=14, color=GREY)
ax3.legend(handles=[Rectangle((0, 0), 1, 1, color="#9aa1ab", label=r"$\sum_i c_i(o)\,/\,|V|$"),
                    Rectangle((0, 0), 1, 1, color=ACC, label=r"$\sum_i c_i(o)\,\bar\alpha_{t,i}\,/\,\sum_i \bar\alpha_{t,i}$")],
           loc="upper left", fontsize=13, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
fig.text(0.70, 0.13, r"$\rho_\ell(o)=\dfrac{\sum_{i\in V} c_i(o)\,\bar\alpha^{(\ell)}_{t,i}\ /\ \sum_{i\in V}\bar\alpha^{(\ell)}_{t,i}}{\sum_{i\in V} c_i(o)\ /\ |V|}$",
         fontsize=21, color=INK)
fig.text(0.05, 0.035, f"Illustrative example, not model output: coverage {cov.sum():.2f} of {cov.size} cells ({area_share * 100:.1f}% of the grid), "
         f"attention scaled so the object receives {att_share * 100:.1f}%. A half-covered cell counts half of its attention towards the object.",
         fontsize=14, color=GREY)
out = "/shared/workspace/povejmo/math/projects/mvp/.worktrees/interpretability/results/figures/attention_area_ratio/attention_area_ratio"
fig.savefig(out + ".png", dpi=100); fig.savefig(out + ".pdf")
print(cov.sum(), area_share, att_share, ratio)
