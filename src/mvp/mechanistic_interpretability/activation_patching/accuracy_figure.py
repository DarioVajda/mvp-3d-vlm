"""Panel (a) of the activation-patching figure (fig:mech-summary): the panel of margin_figure.py with accuracy
instead of the log-odds margin: accuracy of the fusion-off run when one group of tokens
receives the normal run's hidden states after layer l. SpaceTime-VLM seed 0, 211 relative-direction questions.
Band: 95% bootstrap interval over videos (2000 draws). Data: results/explainability/patch_both_v10/2B_v10_xa3_qknu_s0/patch_shard*.jsonl
(records of activation_patching/patch_tokens.py, on2off cells "<set>@<layer>" = [margin, pick]).
Output results/explainability/paper_figs/mech_where_accuracy.{png,pdf}.
  PYTHONPATH=src python3 src/mvp/mechanistic_interpretability/activation_patching/accuracy_figure.py   (login python3: matplotlib, no model)
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, f"{ROOT}/src")
from mvp.mechanistic_interpretability.shared import figure_style as F   # style, colours, size (main is guarded)
from mvp.benchmarks.vsibench import load_vsibench
plt = F.plt
OUT = F.OUT

R = [json.loads(l) for p in sorted(glob.glob(f"{ROOT}/results/explainability/patch_both_v10/2B_v10_xa3_qknu_s0/patch_shard*.jsonl")) for l in open(p)]
R = sorted(R, key=lambda r: r["id"])
assert len(R) == 211
video = load_vsibench("full").set_index("id")["video_path"].to_dict()
u, grp = np.unique([video[r["id"]] for r in R], return_inverse=True)
rng = np.random.default_rng(0)
draws = rng.integers(0, len(u), (2000, len(u)))
cnt = np.bincount(grp, minlength=len(u))


def acc(correct):
    """[mean, lo, hi] in %, the interval from resampling videos."""
    s = np.bincount(grp, np.asarray(correct, float), minlength=len(u))
    boot = s[draws].sum(1) / cnt[draws].sum(1)
    return [100 * np.mean(correct), *(100 * np.percentile(boot, [2.5, 97.5]))]


L = [3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19]
on = acc([r["pick_on"] == r["gt"] for r in R])
off = acc([r["pick_off"] == r["gt"] for r in R])
cell = lambda s, l: acc([r["on2off"][f"{s}@{l}"][1] == r["gt"] for r in R])
S = [("Visual tokens $V$", "V", F.VIS, "-", "o"),
     ("Text tokens $T$ (incl. $t$)", "T", F.TXT, "-", "s"),
     ("Answer token $t$", "last", F.ACC, "-", "D"),
     ("$V$ and $T$ together", "VT", F.GREY, "--", None)]

fig, ax = plt.subplots(figsize=F.SIZE)
fig.subplots_adjust(left=0.15, right=0.98, top=0.80, bottom=0.18)
for y, lab in ((on[0], f"fusion on {on[0]:.0f}%"), (off[0], f"fusion off {off[0]:.0f}%")):
    ax.axhline(y, color=F.RULE, lw=0.9, ls=(0, (2, 2)), zorder=0)
    ax.text(19.6, y + 0.6, lab, ha="right", va="bottom", fontsize=6.3, color=F.GREY)
for lab, key, col, ls, mk in S:
    v = np.array([cell(key, l) for l in L])
    if mk:
        ax.fill_between(L, v[:, 1], v[:, 2], color=col, alpha=0.18, lw=0, zorder=1)
    ax.plot(L, v[:, 0], color=col, ls=ls, lw=1.4, marker=mk, ms=2.8, label=lab, zorder=3)
    print(key, [round(x, 1) for x in v[:, 0]])
ax.set_xticks([3, 5, 7, 9, 11, 13, 15, 19]); ax.set_xlim(2.3, 19.7)
ax.set_ylim(55, 100); ax.set_yticks([60, 70, 80, 90, 100])
ax.set_xlabel(r"Layer $\ell$"); ax.set_ylabel("Accuracy (%)")
F.style(ax)
F.legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2)
print("on", [round(x, 1) for x in on], "off", [round(x, 1) for x in off])
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/mech_where_accuracy.{ext}", dpi=300)
print("written", f"{OUT}/mech_where_accuracy.png")
