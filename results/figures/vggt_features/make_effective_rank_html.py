"""Standalone HTML report: effective rank and mean share of VGGT-1B patch features per layer.
Reads results/vggt_similarity/{metrics.npz, meta.json} and the figure vggt_rank_mean_l344.png. Login node, numpy only."""
import base64, json
import numpy as np

ROOT = "/shared/workspace/povejmo/math/projects/mvp/.worktrees/interpretability"
z = np.load(f"{ROOT}/results/vggt_similarity/metrics.npz")
meta = json.load(open(f"{ROOT}/results/vggt_similarity/meta.json"))
CONCAT = meta["views"].index("concat")
er, ms = z["eff_rank"][:, :, CONCAT], z["mean_share"][:, :, CONCAT]
nv = er.shape[0]
rng = np.random.default_rng(0)
idx = rng.integers(0, nv, (10000, nv))
ci = lambda a: (np.percentile(a[idx].mean(1), 2.5, 0), np.percentile(a[idx].mean(1), 97.5, 0))
(el, eh), (ml, mh) = ci(er), ci(ms)
ds = {}
for v in meta["videos"]:
    ds[v["dataset"]] = ds.get(v["dataset"], 0) + 1
T, Hp, Wp = meta["videos"][0]["grid"]
USED = {11, 17, 23}
rows = []
for i in range(er.shape[1]):
    lab = "Patch embedding" if i == 0 else str(i - 1)
    b = (i - 1) in USED
    w = (lambda s: f"<b>{s}</b>") if b else (lambda s: s)
    rows.append(f'<tr{" class=used" if b else ""}><td>{w(lab)}</td><td class=n>{w(f"{er[:, i].mean():.1f}")}</td>'
                f'<td class=n>[{el[i]:.1f}, {eh[i]:.1f}]</td><td class=n>{w(f"{100 * ms[:, i].mean():.1f}")}</td>'
                f'<td class=n>[{100 * ml[i]:.1f}, {100 * mh[i]:.1f}]</td></tr>')
fig = base64.b64encode(open(f"{ROOT}/task-results/2026-11-17-vggt-layer-similarity/report_figures/vggt_rank_mean_l344.png", "rb").read()).decode()
r = lambda l: er[:, l + 1].mean()
s = lambda l: 100 * ms[:, l + 1].mean()

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Effective rank and mean share of VGGT patch features</title>
<link href="https://fonts.googleapis.com/css2?family=Open+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap" rel="stylesheet">
<script>window.MathJax = {{ tex: {{ inlineMath: [["\\\\(", "\\\\)"]], displayMath: [["\\\\[", "\\\\]"]] }} }};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js" defer></script>
<style>
:root {{ --ink:#232830; --grey:#5f6670; --rule:#c9ced6; --grid:#eceef1; --accent:#133844; --fill:#eef2f5; }}
body {{ font-family:"Open Sans",sans-serif; color:var(--ink); background:#fff; margin:0; line-height:1.55; font-size:16px; }}
main {{ max-width:900px; margin:0 auto; padding:40px 24px 72px; }}
h1 {{ font-size:28px; margin:0 0 6px; }} h2 {{ font-size:21px; margin:36px 0 10px; border-bottom:2px solid var(--rule); padding-bottom:4px; }}
.sub {{ color:var(--grey); margin:0 0 20px; }}
table {{ border-collapse:collapse; width:100%; margin:12px 0; font-variant-numeric:tabular-nums; }}
caption {{ text-align:left; color:var(--grey); font-size:14px; padding-bottom:8px; caption-side:bottom; padding-top:8px; }}
th {{ text-align:left; font-weight:700; border-bottom:2px solid var(--rule); padding:6px 10px; font-size:14px; }}
td {{ padding:4px 10px; font-size:14.5px; }} td.n, th.n {{ text-align:right; }}
tbody tr:last-child td {{ border-bottom:1px solid var(--rule); }}
tr.used td {{ background:var(--fill); }}
.terms td:first-child {{ font-weight:600; white-space:nowrap; }}
figure {{ margin:18px 0; }} figure img {{ width:100%; border:1px solid var(--grid); }}
figcaption {{ color:var(--grey); font-size:14px; margin-top:6px; }}
ol li, ul li {{ margin-bottom:8px; }}
.src {{ color:var(--grey); font-size:13px; }}
code {{ font-size:13px; background:var(--grid); padding:1px 4px; border-radius:3px; }}
</style></head>
<body><main>
<h1>Effective rank and mean share of VGGT patch features</h1>
<p class="sub">VGGT-1B, every aggregator layer, {nv} VSI-Bench videos. Supports the paragraph "Patch features across VGGT".</p>

<h2>1. Definitions</h2>
<table class="terms"><thead><tr><th>Term</th><th>Symbol</th><th>Meaning</th></tr></thead><tbody>
<tr><td>Patch feature</td><td>\\(x_i \\in \\mathbb{{R}}^{{2048}}\\)</td><td>The output of one VGGT aggregator layer for image patch \\(i\\): the frame-attention and global-attention streams, concatenated. This is the representation SpaceTime-VLM reads.</td></tr>
<tr><td>Patch embedding</td><td></td><td>The patch features that enter aggregator layer 0 (DINOv2 patch embedding).</td></tr>
<tr><td>Patch set of a video</td><td>\\(\\{{x_i\\}}_{{i=1}}^{{N}}\\)</td><td>All patch features of one video at one layer, over all frames; \\(N\\) is the number of patches.</td></tr>
<tr><td>Mean feature</td><td>\\(\\mu\\)</td><td>\\(\\mu = \\tfrac{{1}}{{N}}\\sum_i x_i\\), the component shared by all patches of the video.</td></tr>
<tr><td>Covariance</td><td>\\(\\Sigma\\)</td><td>\\(\\Sigma = \\tfrac{{1}}{{N}}\\sum_i (x_i-\\mu)(x_i-\\mu)^\\top\\), the covariance of the centred patch features.</td></tr>
</tbody></table>
<p>The <b>effective rank</b> (participation ratio) is</p>
\\[ r_{{\\text{{eff}}}} = \\frac{{(\\operatorname{{tr}}\\Sigma)^2}}{{\\operatorname{{tr}}(\\Sigma^2)}} = \\frac{{\\left(\\sum_k \\lambda_k\\right)^2}}{{\\sum_k \\lambda_k^2}}, \\]
<p>where \\(\\lambda_k\\) are the eigenvalues of \\(\\Sigma\\). It is 1 when all variation lies along one direction, and \\(d\\) when it is spread equally over \\(d\\) directions.</p>
<p>The <b>mean share</b> is</p>
\\[ s_\\mu = \\frac{{\\lVert\\mu\\rVert^2}}{{\\tfrac{{1}}{{N}}\\sum_i \\lVert x_i\\rVert^2}}, \\]
<p>the fraction of the patch features' average squared norm carried by the mean feature: 1 if all patches are identical, 0 if the features are centred.</p>

<h2>2. Set-up</h2>
<ul>
<li><b>Model:</b> VGGT-1B (<code>{meta['model']}</code>), the weights SpaceTime-VLM uses, run unchanged.</li>
<li><b>Data:</b> the {nv} videos of the 91 screened relative-direction questions ({", ".join(f"{n} {d}" for d, n in sorted(ds.items(), key=lambda x: -x[1]))}). These videos were chosen through the earlier screening, not at random.</li>
<li><b>Input:</b> {T} uniformly sampled frames per video at 420 × 560 px, giving {Hp} × {Wp} = {Hp * Wp:,} patches of 14 × 14 px per frame and \\(N = {T * Hp * Wp:,}\\) patch features per video.</li>
<li><b>Statistic:</b> both measures computed per video and layer, then averaged over the {nv} videos. 95% percentile bootstrap intervals over videos (10,000 resamples).</li>
<li><b>Layers:</b> aggregator layers numbered from 0 to 23; the patch embedding is reported separately.</li>
</ul>
<p class="src">Source: <code>results/vggt_similarity/metrics.npz</code>, written by <code>src/mvp/explain/vggt_similarity.py</code> (H100, job 226711).</p>

<h2>3. Results</h2>
<table><thead><tr><th>Layer</th><th class=n>Effective rank \\(r_{{\\text{{eff}}}}\\)</th><th class=n>95% CI</th><th class=n>Mean share \\(s_\\mu\\) (%)</th><th class=n>95% CI</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
<caption>Means over {nv} videos with 95% bootstrap intervals over videos. Shaded rows: the three layers whose patch features SpaceTime-VLM receives (11, 17, 23).</caption></table>
<figure><img alt="Effective rank and mean share by VGGT layer" src="data:image/png;base64,{fig}">
<figcaption>Left: effective rank by layer (axis starts at 1, its minimum). Right: mean share by layer. Lines are means over {nv} videos, bands 95% bootstrap intervals over videos; shaded columns mark layers 11, 17 and 23.</figcaption></figure>

<h2>4. Interpretation</h2>
<ol>
<li><b>Three regimes.</b> In layers 1–10, \\(r_{{\\text{{eff}}}}\\) rises from {r(1):.0f} to {r(10):.0f}: the patch features vary along many directions, consistent with local, patch-specific content. In layers 11–14 it falls from {r(11):.1f} to {r(14):.1f}: the variation collapses onto a few directions. In layers 15–23 it stays between {min(r(l) for l in range(15, 24)):.1f} and {max(r(l) for l in range(15, 24)):.1f}.</li>
<li><b>The model's three layers sample this collapse.</b> Layer 11 lies at its start, layer 17 in the low-rank regime and layer 23 at its end, so they supply features of different dimensionality rather than three copies of one. This fits the choice of reading several layers; it does not show which layer the model relies on, which needs the planned per-layer ablation.</li>
<li><b>The mean share does not rise steadily.</b> It is high at the patch embedding ({s(-1):.0f}%), about 20% in layers 5–10 with a one-layer spike at layer 4 ({s(4):.1f}%), and rises from layer 11 to {s(23):.0f}% at layer 23. "The mean component grows to {s(23):.0f}%" holds for layers 10–23 only. In the late layers a large and growing part of every patch feature is a common offset; the differences between patches, which carry spatial content, sit on top of it.</li>
<li><b>The rank does not measure geometric accuracy.</b> A low \\(r_{{\\text{{eff}}}}\\) means the features vary along few directions, not that those directions encode 3D layout correctly. The link to 3D in the companion analysis uses VGGT's own predicted points, which its point head computes from layers 4, 11, 17 and 23, so that agreement is partly by construction.</li>
<li><b>Scope.</b> {nv} screened videos, mostly ScanNet ({ds.get('scannet', 0)} of {nv}). The intervals cover variation between these videos, not between datasets or VGGT checkpoints; the planned rerun on VGGT-Ω would test whether the pattern belongs to this model.</li>
</ol>
</main></body></html>"""
out = f"{ROOT}/results/figures/vggt_features/effective_rank_report.html"
open(out, "w").write(html)
print(out, len(html))
