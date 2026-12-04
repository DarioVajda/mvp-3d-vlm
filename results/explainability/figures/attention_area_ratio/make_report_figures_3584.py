"""Report figures for the attention-to-area ratio (docs/chart_style.md with the report exceptions: no titles, no source
line). Towel in VSI-Bench question 3584, SpaceTime-VLM (2B_v10_xa3_qknu_s0, step 5750); saved results only.
  a: mask coverage and attention from t on one frame (crop around the towel), two panels, 16 cm wide
  b: the ratio at the six softmax layers, 8 cm wide
Sizes are in print units, so every label is at least 7 pt at the stated width."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]
HALO_DARK = [pe.withStroke(linewidth=1.6, foreground="#232830")]

ROOT = "/shared/workspace/povejmo/math/projects/mvp/.worktrees/interpretability"
FRAMES = sys.argv[1]                                   # folder with f3584_<k>.png (the 32 model frames, 560 x 420)
RUN, Q, OBJ, LAYER, FRAME = "2B_v10_xa3_qknu_s0", 3584, "towel", 15, 24
R0, R1, C0, C1 = 3, 13, 1, 11                          # crop (cell rows R0..R1-1, columns C0..C1-1)
F = "/shared/workspace/povejmo/fonts/open-sans/"
for w in ("Regular", "Bold", "SemiBold"):
    font_manager.fontManager.addfont(F + f"OpenSans-{w}.ttf")
INK, GREY, RULE, GRID, ACC, WARM = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#9c5a24"
plt.rcParams.update({"font.family": "Open Sans", "font.size": 8, "mathtext.fontset": "dejavusans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": RULE,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5})
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", ACC])
CM = 1 / 2.54

m = np.load(f"{ROOT}/results/detail_v10/{RUN}/{Q}_masks.npz"); fr = m["frame_of_cell"]; cov = m[OBJ]
z = np.load(f"{ROOT}/results/attn_v10_all/{RUN}/{Q}_attn.npz"); vis = z["visual"]
H, W = 15, 20
assert len(cov) == 32 * H * W and (np.bincount(fr) == H * W).all()
ratio, share = {}, {}
keep = np.isin(fr, np.unique(fr[cov > 0]))               # V_o: the cells of the frames where the object is detected (E_pooled)
for l in [3, 7, 11, 15, 19, 23]:
    a = z[f"a_{l}"].mean(0)[vis][keep]
    s, area = (cov[keep] * a).sum() / a.sum(), cov[keep].sum() / keep.sum()
    ratio[l], share[l] = s / area, (s, area)
a = z[f"a_{LAYER}"].mean(0)[vis]
att = (a / a.sum() * 100)[fr == FRAME].reshape(H, W)          # % of the visual attention of the 32 frames
cf = cov[fr == FRAME].reshape(H, W)
img = np.asarray(Image.open(f"{FRAMES}/f3584_{FRAME:02d}.png").convert("RGB"))
assert img.shape[:2] == (H * 28, W * 28)

# ---- a: two panels on the same crop of frame 24 ----
fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 7.7 * CM))
fig.subplots_adjust(left=0.07, right=0.985, top=0.98, bottom=0.16, wspace=0.18)
panels = [(cf, 1.0, r"Towel mask coverage $c_i(o)$ (fraction of the cell)", lambda v: f"{v:.2f}".lstrip("0") if v < 1 else "1", 0.05, 0.6, 0.0),
          (att[R0:R1, C0:C1] * 0 + att[R0:R1, C0:C1], 0.4, rf"Attention $\bar\alpha^{{({LAYER})}}_{{t,i}}$ (% of visual attention, 32 frames)", lambda v: f"{v:.2f}".lstrip("0"), 0.05, 0.85, 0.35)]
for k, (ax, (M, vmax, label, fmt, show, alpha, dim)) in enumerate(zip(axes, panels)):
    M = cf if k == 0 else att
    ax.imshow(img, extent=(0, W, H, 0))
    if dim:
        ax.imshow(np.zeros((H, W)), extent=(0, W, H, 0), cmap="gray", vmin=-1, vmax=0, alpha=dim)
    rgba = SEQ(np.clip(M / vmax, 0, 1)); rgba[..., 3] = np.clip(M / vmax, 0, 1) * alpha
    ax.imshow(rgba, extent=(0, W, H, 0), interpolation="nearest")
    for r in range(R0, R1 + 1): ax.plot([C0, C1], [r, r], color="white", lw=0.4, alpha=0.6)
    for c in range(C0, C1 + 1): ax.plot([c, c], [R0, R1], color="white", lw=0.4, alpha=0.6)
    for r in range(R0, R1):
        for c in range(C0, C1):
            if M[r, c] >= show:
                light = M[r, c] > 0.45 * vmax or k == 0
                ax.text(c + 0.5, r + 0.5, fmt(M[r, c]), ha="center", va="center", fontsize=7, fontweight="semibold",
                        color="white" if light else INK, path_effects=HALO_DARK if light else HALO)
            if k == 1 and cf[r, c] > 0:
                ax.add_patch(Rectangle((c, r), 1, 1, fill=False, ec=WARM, lw=1.2))
    ax.set_xlim(C0, C1); ax.set_ylim(R1, R0)
    ax.set_xticks(np.arange(C0, C1, 2) + 0.5, [str(c) for c in range(C0, C1, 2)])
    ax.set_yticks(np.arange(R0, R1, 2) + 0.5, [str(r) for r in range(R0, R1, 2)])
    ax.set_xlabel("Cell column"); ax.set_ylabel("Cell row")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=2)
    h = [Rectangle((0, 0), 1, 1, color=ACC, alpha=0.6, label="Towel mask (SAM 3)")] if k == 0 else \
        [Rectangle((0, 0), 1, 1, fill=False, ec=WARM, lw=1.2, label="Cells the towel mask touches")]
    ax.legend(handles=h, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              borderpad=0.4, handlelength=1.2)
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.17, aspect=30)
    cb.set_label(label); cb.outline.set_visible(False); cb.ax.tick_params(length=2)
    cb.set_ticks(np.linspace(0, vmax, 5))
    cb.set_ticklabels([f"{v:g}" for v in np.round(np.linspace(0, vmax, 5), 2)])
out = f"{ROOT}/results/figures/attention_area_ratio/aar_3584_towel_frame{FRAME}_layer{LAYER}"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)

# ---- b: the ratio at every softmax layer ----
fig, ax = plt.subplots(figsize=(8 * CM, 6 * CM))
fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.2)
L = list(ratio)
ax.bar(range(len(L)), [ratio[l] for l in L], width=0.6, color=[ACC if l == LAYER else "#9aa1ab" for l in L])
for i, l in enumerate(L):
    ax.text(i, max(ratio[l], 1) + 0.25, f"{ratio[l]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if l == LAYER else "normal")
ax.axhline(1, color=GREY, lw=1, ls="--", zorder=1)
ax.set_xticks(range(len(L)), [str(l) for l in L])
ax.set_xlabel("Decoder layer (softmax attention)")
ax.set_ylabel(r"Attention-to-area ratio $E^{\mathrm{pooled}}_\ell$")
ax.set_ylim(0, 10); ax.set_yticks([0, 2, 4, 6, 8, 10])
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_linewidth(1)
ax.tick_params(length=2)
ax.legend(handles=[Rectangle((0, 0), 1, 1, color=ACC, label=f"Layer {LAYER} (Fig. a)"),
                   Rectangle((0, 0), 1, 1, color="#9aa1ab", label="Other layers"),
                   Line2D([], [], color=GREY, lw=1, ls="--", label="Ratio = 1")],
          loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, handlelength=1.6)
out = f"{ROOT}/results/figures/attention_area_ratio/aar_3584_towel_by_layer"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
print({l: round(float(r), 2) for l, r in ratio.items()}, {l: (round(float(s) * 100, 2), round(float(a_) * 100, 3)) for l, (s, a_) in share.items()},
      "crop max attention", round(float(att[R0:R1, C0:C1].max()), 3), "frame max", round(float(att.max()), 3))
