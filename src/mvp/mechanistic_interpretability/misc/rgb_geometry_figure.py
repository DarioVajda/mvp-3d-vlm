"""What Q looks like. (a) SpaceTime-VLM seed 1, whose Q is a single direction: the coordinate of the layer-9 question
tokens along Q (mean over the question tokens), per mirror pair, under the four 2x2 inputs; colour = the side the model
answers on the original video. Sign of Q oriented so that 'right' answers are positive. (b) How similar the single-
direction Q of every checkpoint is (|cosine|; a random pair of directions in 2,048 dimensions: about 0.02).
Data: results/explainability/revsi/rgbgeo_v1/<run>/{coords,logits}.npy, results/explainability/revsi/upstream/question/<run>/das_bases.npz.
Output results/explainability/paper_figs/see_q.{png,pdf}.
  PYTHONPATH=src python3 src/mvp/mechanistic_interpretability/misc/rgb_geometry_figure.py   (login python3: matplotlib, no model)
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, f"{ROOT}/src")
import numpy as np
from mvp.mechanistic_interpretability.shared import figure_style as F
from matplotlib.lines import Line2D
plt = F.plt
OUT = F.OUT
RIGHT = np.array([False, True, False, True])                          # front-left, front-right, back-left, back-right
RUN = "2B_v10_xa3_qknu_s1"
d = f"{ROOT}/results/explainability/revsi/rgbgeo_v1/{RUN}"
import json
from matplotlib.colors import LinearSegmentedColormap
X = np.load(f"{d}/coords.npy", mmap_mode="r")[:, :, :, 0, 0]          # [pairs, condition, token] along das (k = 1)
L = np.load(f"{d}/logits.npy")                                        # [pairs, condition, 4]
SP = json.load(open(f"{d}/spans.json"))
fac = np.array([[X[i, k, SP[str(i)]["facing"][0]:SP[str(i)]["facing"][1]].mean() for k in range(4)] for i in range(len(X))])
p = np.exp(L - L.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
lr = np.log(p[..., RIGHT].sum(-1)) - np.log(p[..., ~RIGHT].sum(-1))
right = lr[:, 0] > 0                                                  # side the model answers on the original video
full, geo, rgb = fac[:, 1] - fac[:, 0], fac[:, 2] - fac[:, 0], fac[:, 3] - fac[:, 0]
flip = {k: np.mean((lr[:, k] > 0) != right) for k in (1, 2, 3)}
runs = ["2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1", "2B_v9_fmix_additive_s0", "2B_v9_fmix_additive_s1"]
labs = ["SpaceTime\nseed 0", "SpaceTime\nseed 1", "Additive\nseed 0", "Additive\nseed 1"]
V = []
for r in runs:
    B = np.load(f"{ROOT}/results/explainability/revsi/upstream/question/{r}/das_bases.npz", allow_pickle=True)
    V.append(B["Q"][[str(n) for n in B["names"]].index("das/k1/final")][:, 0])
V = np.array(V); C = np.abs(V @ V.T)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.3), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.6})
fig.subplots_adjust(left=0.1, right=0.97, top=0.86, bottom=0.2)
lim = np.abs(np.r_[full, geo, rgb]).max() * 1.05
a1.plot([-lim, lim], [-lim, lim], color=F.RULE, lw=0.9, ls=(0, (3, 2)), zorder=1)
a1.axhline(0, color=F.RULE, lw=0.8, zorder=1); a1.axvline(0, color=F.RULE, lw=0.8, zorder=1)
for m, col in ((right, F.ACC), (~right, F.VIS)):
    a1.scatter(full[m], geo[m], s=6, color=col, alpha=0.7, lw=0, zorder=3)
a1.scatter(full, rgb, s=6, marker="x", color=F.GREY, lw=0.6, alpha=0.6, zorder=2)
a1.set_xlim(-lim, lim); a1.set_ylim(-lim, lim); a1.set_aspect("equal")
a1.set_xlabel("Change along $Q$ when the whole video is mirrored")
a1.set_ylabel("Change along $Q$, one input mirrored")
a1.set_title("(a) $Q$ moves with the geometry, not the RGB", fontsize=8, fontweight="bold", loc="left", pad=4)
for sp in ("top", "right"):
    a1.spines[sp].set_visible(False)
a1.legend([Line2D([], [], marker="o", ls="", ms=3.5, color=F.ACC), Line2D([], [], marker="o", ls="", ms=3.5, color=F.VIS),
           Line2D([], [], marker="x", ls="", ms=3.5, color=F.GREY)],
          [f"geometry only; answers right", f"geometry only; answers left", f"RGB only"],
          loc="upper left", frameon=True, facecolor="white", edgecolor="none", fontsize=5.8, handletextpad=0.2, borderpad=0.3)
a1.text(0.98, 0.03, f"answers that change side:\ngeometry only {100*flip[2]:.0f}%\nRGB only {100*flip[3]:.0f}%\nwhole video {100*flip[1]:.0f}%",
        transform=a1.transAxes, ha="right", va="bottom", fontsize=5.8, color=F.GREY)
im = a2.imshow(C, cmap=LinearSegmentedColormap.from_list("a", ["#ffffff", F.ACC]), vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        a2.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if C[i, j] > 0.55 else F.INK)
a2.set_xticks(range(4), labs, fontsize=6); a2.set_yticks(range(4), labs, fontsize=6)
a2.tick_params(length=0)
for s in a2.spines.values():
    s.set_visible(False)
a2.set_title("(b) Same direction across models", fontsize=8, fontweight="bold", loc="left", pad=16)
a2.text(0, 1.02, "|cosine| of the 1-direction $Q$; random ≈ 0.02", transform=a2.transAxes, fontsize=6, color=F.GREY, va="bottom")
fig.text(0.01, 0.015, "(a) SpaceTimeVLM seed 1 (Q = 1 direction) · 318 ReVSI mirror pairs · layer 9, mean over the facing object's name · "
         "(b) the k = 1 fit of each checkpoint", fontsize=5.6, color=F.GREY)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/see_q.{ext}", dpi=300)
print("flip", flip, "corr geo/full", round(float(np.corrcoef(geo, full)[0, 1]), 3), "written", f"{OUT}/see_q.png")
