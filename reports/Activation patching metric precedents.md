# Normalised logit recovery is standard; our two additions are not

The core of our activation-patching metric is established practice. Wang et al. (IOI) introduced the logit difference as a patching score. Zhang & Nanda (ICLR 2024) wrote down the normalisation $(\text{patched}-\text{corrupt})/(\text{clean}-\text{corrupt})$, and TransformerLens and Marks et al. compute it as a ratio of dataset means. Heimersheim & Nanda give the clearest arguments for logit-based scores over probability or accuracy. Two parts of our metric have **no verified precedent** in interpretability work and should be presented as our own choices. The first is the **logsumexp over the wrong options**. Multiple-choice circuit papers use the mean of the wrong-option logits (Lieberum et al.; Piórczyński et al. 2026) or their maximum (Wiegreffe et al.). The exact quantity $z_c-\operatorname{LSE}_{w\ne c}z_w$ appears only outside interpretability, as the negated "soft logit margin" loss of Ding et al. (MMA). The second is the **per-example $\operatorname{sign}(g_i)$ with $\sum_i|g_i|$** in the denominator. Prior work instead filters out such examples, lets them cancel, or takes absolute values. The **video-level bootstrap** of a normalised recovery fraction and the **geometry-on/off contrast** are also new. For the DAS scores, the switch share is interchange intervention accuracy (IIA) from the DAS papers. The left/right log-odds shift is closest to CausalGym's log odds-ratio. Our version pools quadrants with logsumexp and normalises with the same sign/ratio-of-sums construction, and neither of those has a precedent. Venues and several 2026 arXiv papers in the notes are unverified; they are flagged below.

| Term | Definition (as in our code) |
|---|---|
| margin $m$ | $z_c-\log\sum_{w\ne c}e^{z_w}$ over the option-letter logits at the answer position (`.worktrees/interpretability/src/mvp/explain/patch_text.py:8`, `:130`) |
| gap $g_i$ | $m_{\text{on},i}-m_{\text{off},i}$, geometry fusion on minus off |
| fraction recovered $R$ | $\sum_i\operatorname{sign}(g_i)(m_{\text{patched},i}-m_{\text{off},i})/\sum_i\lvert g_i\rvert$, where the off-run has on-run activations written in (`.worktrees/interpretability/task-results/2026-11-15-lm-attention-weights-3584/aggregate_patch.py:18-19`) |
| side log-odds $\mathrm{LO}_{LR}$ | $\operatorname{LSE}(z_{FR},z_{BR})-\operatorname{LSE}(z_{FL},z_{BL})$ over the four quadrant options (`revsi_steer_report.py:5-6`, `revsi_heading_report.py:10`) |
| `frac_LR` | the change in $\mathrm{LO}_{LR}$ towards the source's baseline value, sign-oriented ratio of sums (`revsi_interchange_report.py:128`) |
| `to_src` (switch share) | share of side-only pairs whose pick becomes the source's pick (`revsi_interchange_report.py:125`) |

## Four metric families, one normalisation

LLM patching work uses four kinds of score. The first is **logit or log-prob difference**: IOI ([ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)), Zhang & Nanda ([arXiv 2309.16042](https://arxiv.org/html/2309.16042)), TransformerLens and Marks et al. ([arXiv 2403.19647](https://arxiv.org/html/2403.19647)). The second is **probability**: ROME ([ar5iv 2202.05262](https://ar5iv.labs.arxiv.org/html/2202.05262)) and Hanna et al. ([ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)). The third is **loss or negative log-probability**: causal scrubbing, path patching, Lieberum et al. and AtP* ([arXiv 2403.00745](https://arxiv.org/html/2403.00745)). The fourth is **KL divergence**, used by ACDC to search for circuits ([ar5iv 2304.14997](https://ar5iv.labs.arxiv.org/html/2304.14997)).

**The explicit clean-minus-corrupt normalisation** comes from Zhang & Nanda: "we always normalize this by $LD_{cl}(r,r')-LD_*(r,r')$, so it typically lies in [0,1]" ([arXiv 2309.16042](https://arxiv.org/html/2309.16042)). The TransformerLens demo implements it as `(patched_logit_diff - corrupted_average_logit_diff) / (original_average_logit_diff - corrupted_average_logit_diff)` ([notebook](https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/main/demos/Exploratory_Analysis_Demo.ipynb)). Marks et al. define faithfulness as $(m(C)-m(\emptyset))/(m(M)-m(\emptyset))$, with $m$ "the average value of m over inputs" ([arXiv 2403.19647](https://arxiv.org/html/2403.19647)). Those last two are **ratios of means**. A ratio of means over one example set is identical to our ratio of sums. Path patching's "proportion explained", $1-\mathrm{AUE}/\mathrm{ATE}$, is also a ratio of expectations ([ar5iv 2304.05969](https://ar5iv.labs.arxiv.org/html/2304.05969)). The exceptions are **means of per-example ratios**: Vig et al. ([ar5iv 2004.12265](https://ar5iv.labs.arxiv.org/html/2004.12265)) and, among VLM papers, Nikankin et al. ([arXiv 2506.09047](https://arxiv.org/html/2506.09047)). Zhang & Nanda average over 500 prompts but do not say whether they normalise per prompt or after averaging. IOI reports percentages of the clean score $F(M)$ rather than of clean minus corrupt, and so does Hanna et al.

**The arguments for logit-based scores** are well documented. Zhang & Nanda show that probability's "non-negative nature makes it incapable of discovering negative model components", and they recommend logit difference ([arXiv 2309.16042](https://arxiv.org/html/2309.16042)). Heimersheim & Nanda make three points ([arXiv 2404.15255](https://arxiv.org/html/2404.15255)). Logit difference is "a mostly linear function of the residual stream (unlike probability-based metrics)". It shows partial effects that do not change the rank. Probability "can create a 1 or 40 percentage point probability increase, just depending on what the baseline was". They also say log-probs saturate and recommend continuous over discrete metrics, keeping discrete ones for confirmatory patching. Wiegreffe et al. add that logits detect components "which demote particular answer choices" ([arXiv 2407.15018](https://arxiv.org/html/2407.15018)). Hanna et al. prefer continuous scores over 0–1 accuracy. There are counter-arguments we should acknowledge. ACDC prefers KL because a task metric "can be over-optimized" ([ar5iv 2304.14997](https://ar5iv.labs.arxiv.org/html/2304.14997)). Heimersheim & Nanda warn that a logit difference cannot separate "better at the correct answer" from "worse at the incorrect answer". Lieberum et al. note that restricting to the option letters misses nodes that pick out the relevant tokens from the whole vocabulary ([arXiv 2307.09458](https://arxiv.org/abs/2307.09458)). Our margin restricts to the option letters, so the same limitation applies to it.

## Multi-option margins exist, but as mean or max, not logsumexp

Three multiple-choice precedents aggregate over the wrong options. **Lieberum et al.** subtract "the mean logit over the set of possible tokens (i.e. A, B, C, or D)" ([arXiv 2307.09458](https://arxiv.org/abs/2307.09458)). **Wiegreffe et al.** plot the gap "between the predicted token and the next-largest of the answer choices", a max over the other options; this formula is read from figure labels, not from a displayed equation ([arXiv 2407.15018](https://arxiv.org/html/2407.15018)). **Piórczyński et al. 2026** is the only VLM paper that combines an option margin with clean-minus-corrupt normalisation. Their margin is "the logit of the correct option minus the mean logit of the incorrect ones", and their recovery is $(M_u-M^{corr})/(M^{clean}-M^{corr})$ ([arXiv 2610.19892](https://arxiv.org/html/2610.19892)). Hanna et al.'s probability difference, $\sum_{y>YY}p_y-\sum_{y\le YY}p_y$, is a set-against-set margin in probability space ([ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)).

Outside interpretability, **the exact quantity is published**. Ding et al. define the soft logit margin loss $L^{\text{SLM}}=\log\sum_{j\ne y}\exp f^j-f^y$ by "replacing the max function by the LogSumExp" in the Carlini–Wagner-style margin ([ar5iv 1812.02637](https://ar5iv.labs.arxiv.org/html/1812.02637)). Three identities follow from the definitions and need no citation. With $p$ the softmax over the $K$ option letters,

$$m=\log\frac{p_c}{1-p_c}=-L^{\text{SLM}},\qquad \max_w z_w\le\operatorname{LSE}_w z_w\le\max_w z_w+\log(K-1),$$

and for $K=2$, $m=z_c-z_w$, which is the IOI logit difference. Lieberum's net logit equals $\tfrac{K-1}{K}(z_c-\bar z_{\text{wrong}})$, so Piórczyński's margin is the same quantity rescaled, and the scale cancels in the recovery ratio. These identities give the justification. Our margin is the only one of the three aggregates that is a log-odds, so it keeps the log-prob reading that Heimersheim & Nanda value. It weights wrong options by their probability instead of letting an ignored option move the mean. It stays within $\log(K-1)$ of Wiegreffe's max margin. Two search leads were never opened. One, arXiv:2610.22515, reportedly pools answers with logsumexp into a "log-odds margin". If confirmed, it would be the only interpretability-adjacent precedent.

## Sign orientation and the video bootstrap are ours

None of the roughly 30 sources orients each example by $\operatorname{sign}(g_i)$. The alternatives in the literature are these. Wiegreffe et al. ([arXiv 2407.15018](https://arxiv.org/html/2407.15018)) and Stöhr et al. 2026 ([arXiv 2611.38708](https://arxiv.org/html/2611.38708v1)) **filter** to examples answered correctly on both runs. TransformerLens and IOI-style ratios of means **let them cancel**. AtP* and path patching **take absolute values**, AtP* as $c(n)=\lvert\mathbb E[\mathcal I]\rvert$ ([arXiv 2403.00745](https://arxiv.org/html/2403.00745)). Our construction has a clean reading:

$$R=\frac{\sum_i\operatorname{sign}(g_i)\,\Delta_i}{\sum_i\lvert g_i\rvert}=\sum_i w_i\,\frac{\Delta_i}{g_i},\qquad w_i=\frac{\lvert g_i\rvert}{\sum_j\lvert g_j\rvert},\quad \Delta_i=m_{\text{patched},i}-m_{\text{off},i}.$$

It is a $\lvert g\rvert$-weighted mean of per-example recovered fractions. If every $g_i>0$, it equals the Marks/TransformerLens ratio of means exactly. The weighting fixes the failure that Piórczyński et al. report for a mean of ratios, "noisier rows for corruptions with a small gap" ([arXiv 2610.19892](https://arxiv.org/html/2610.19892)).

**No source bootstraps a normalised recovery fraction by groups.** Nikankin et al. bootstrap prompts (1,000 draws), and only for accuracy ([arXiv 2506.09047](https://arxiv.org/html/2506.09047)). Zhang & Nanda use a 2-SD threshold. Most VLM papers report no intervals. Resampling videos therefore needs only the one-line reason the code already gives: questions about one video are not independent (`forward_report.py:18-19`, `:63`). One check on our side before writing: `aggregate_patch.py:33-36` resamples *questions*, not videos. `patch_text.py:9-10` still describes the unsigned ratio of means in its docstring. The methods text has to match the script that produced the reported numbers.

## DAS scores map onto IIA and CausalGym's log odds-ratio

Our **switch share** is **interchange intervention accuracy (IIA)**. IIA is "the proportion of aligned interchange interventions that have equivalent high-level and low-level effects" ([arXiv 2303.02536](https://arxiv.org/html/2303.02536v4)). DAS reports only IIA, although it trains with cross-entropy. Boundless DAS learns the same rotated orthonormal subspace swap that we use. It also warns that IIA is poorly calibrated: random rotations give about 0.53, and a random model reaches 0–69% against a 66% most-frequent-label baseline ([arXiv 2305.08809](https://arxiv.org/abs/2305.08809)). That argues for keeping our graded log-odds next to the switch share, and for reporting our random and PCA control subspaces. The graded score has a direct precedent in **CausalGym**, which scores DAS by a per-example log odds-ratio,

$$\log\!\Big(\tfrac{p(y_b\mid b)}{p(y_s\mid b)}\cdot\tfrac{p_{f\leftarrow f^*}(y_s\mid b,s)}{p_{f\leftarrow f^*}(y_b\mid b,s)}\Big),$$

averaged over examples ([arXiv 2402.12560](https://arxiv.org/html/2402.12560)). This is the shift in a two-token log-odds towards the source label. Our `frac_LR` differs in two ways. It **pools quadrants with logsumexp**, which makes it a set-against-set log-odds, the log-space analogue of Hanna's probability difference. It also normalises by the base-to-source distance with the same sign/ratio-of-sums form as $R$. Neither of these two features has a precedent.

## Paper-by-paper metrics

LD = logit difference; "norm." = divided by clean minus corrupt (or by an equivalent baseline gap). † = venue not confirmed from a venue record (see the last section).

| Paper | arXiv | Venue, year | Score | Norm.? | Aggregation |
|---|---|---|---|---|---|
| Vig et al. | 2004.12265 | NeurIPS 2020† | 2-token prob. ratio (log = LD) | no; relative $y/y_{\text{null}}-1$ | mean of per-example ratios |
| Meng et al. (ROME) | 2202.05262 | NeurIPS 2022† | answer prob., $P_{\text{patch}}-P_*$ | no | mean (AIE, 1,000 facts) |
| Wang et al. (IOI) | 2211.00593 | ICLR 2023† | LD IO − S | % of clean $F(M)$ | ratio of means |
| Chan et al. (causal scrubbing) | blog, Dec 2022 | Alignment Forum | loss | yes, random-label to model loss | expected loss (formula not seen) |
| Goldowsky-Dill et al. (path patching) | 2304.05969 | arXiv 2023 | loss differences | "proportion explained" $1-\mathrm{AUE}/\mathrm{ATE}$ | ratio of expectations |
| Conmy et al. (ACDC) | 2304.14997 | NeurIPS 2023† | KL for search; LD / prob. diff. / NLL per task | no | dataset mean |
| Hanna et al. | 2305.00586 | NeurIPS 2023† | prob. diff. (set vs set) | % of clean | mean |
| Lieberum et al. | 2307.09458 | DeepMind preprint 2023 | correct letter − mean ABCD logit; NLL | no | mean over 128 prompts |
| Zhang & Nanda | 2309.16042 | ICLR 2024† | prob., LD, KL | **yes** (LD) | mean over 500; order not stated |
| TransformerLens demo (Nanda) | notebook | n/a (date unverified) | LD | **yes** | ratio of batch means |
| Kramár et al. (AtP*) | 2403.00745 | arXiv 2024 | NLL | no | $\lvert$mean effect$\rvert$ |
| Marks et al. | 2403.19647 | ICLR 2025† | log-prob diff. | **yes** (faithfulness) | ratio of means |
| Heimersheim & Nanda | 2404.15255 | arXiv 2024 | recommends LD; lists logprob, prob., rank, KL | no formula | n/a |
| Wiegreffe et al. | 2407.15018 | ICLR 2025† | raw letter logit/probit; max-margin LD in plots | no | filters to both-correct |
| Geiger et al. (DAS) | 2303.02536 | CLeaR 2024† | IIA (trained with CE) | n/a | proportion |
| Wu et al. (Boundless DAS) | 2305.08809 | NeurIPS 2023† | IIA; random-rotation baseline | n/a | proportion |
| Arora et al. (CausalGym) | 2402.12560 | ACL 2024† | 2-token log odds-ratio | no | mean of per-example |
| Mueller et al. (MIB) | 2504.13151 | ICML 2025† | IIA (variables); LD faithfulness (circuits), citing Zhang & Nanda | **yes** (circuits) | not stated |
| Ding et al. (MMA) | 1812.02637 | ICLR 2020† | soft logit margin $=-m$ (training loss) | n/a | n/a |
| Palit et al. | 2308.14179 | ICCV 2023 CLVL workshop | answer prob. | **yes**, per (layer, token) | per-example Γ averaged (200) |
| Golovanevsky et al. | 2406.16320 | NAACL 2025† | restoration prob.; 2-option LD (heads) | no | mean (500) |
| Basu et al. | 2406.04236 | NeurIPS 2024† | prob. restored − corrupted | no | point estimates |
| Neo et al. | 2410.07149 | ICLR 2025† | accuracy drop; relative accuracy | relative to clean | point estimates |
| Zhang, Yang, Shutova† | 2411.18620 | CVPR 2025† | relative prob. change $(p_2-p_1)/p_1$ | no | not stated |
| Nikankin et al. | 2506.09047 | 2025, venue unknown | LD faithfulness (all-ablated baseline) | **yes** | **mean of ratios**; bootstrap (accuracy only) |
| Piórczyński et al. | 2610.19892 | VLM4RWD workshop 2026† | correct − **mean** wrong option logit | **yes** | averaged over 100 images |
| Stöhr et al. | 2611.38708 | arXiv 2026 | LD faithfulness; "recovery score" undefined in read part | **yes** | **ratio of means** |
| Neo, Zheng, Lam, Ong (Spectra) | n/a | ACL 2026 System Demos, pp. 794–803 | 2-token LD ÷ unpatched LD | partial | single image pair |
| Nooralahzadeh et al. | 2604.09364 | arXiv 2026 | flip rate | no | counts (100) |
| Cui et al. | 2611.14060 | arXiv 2026 | agreement with the flipped-image answer | no | abstract only |

## Claims to check before citing

**Venues.** Only two venues were confirmed from a venue record: Palit et al. (arXiv comment, CLVL @ ICCV 2023) and Spectra (ACL Anthology `2026.acl-demo.78`). Every other venue marked † comes from recollection, a keyword field or a note header, including IOI, ROME, Vig, Zhang & Nanda, ACDC, Hanna, Marks, Wiegreffe, DAS (CLeaR), Boundless DAS, CausalGym, MIB, MMA, Neo, Golovanevsky, Basu, Zhang et al. and Piórczyński. The JMLR 2025 venue of the causal-abstraction theory paper (arXiv:2301.04709) is also unverified, and its graded-faithfulness definition was not read. The author list "Zhang, Yang, Shutova" for arXiv:2411.18620 is unverified.

**Very recent 2026 arXiv papers.** Piórczyński et al. (2610.19892): the mean-margin definition comes from Appendix D as reported by a fetch tool, not read by eye. Stöhr et al. (2611.38708): only the first 100k characters were read, and the per-head "recovery score" was never seen defined. Cui et al. (2611.14060) and Du et al. (2611.25713): abstract only. Nooralahzadeh et al. (2604.09364): read in HTML. Seen only as search snippets and never opened: 2608.11403 (max-other-letter log-prob margin), **2610.22515 (logsumexp-pooled "log-odds margin", a possible precedent for our margin)**, 2402.13213 and 2512.18231.

**Paraphrased or partly read.** The IOI logit-difference definition came back paraphrased. The causal scrubbing formula was inferred from a footnote. Nanda's blog `ioi_metric` code was truncated. The date of the TransformerLens demo, and so whether it predates IOI, is unchecked. Wiegreffe's max-margin comes from figure labels. The Neo et al. Table 1 caption inconsistency was reported by the fetch tool and not checked by eye. MMA's claim that the hard margin gives unstable gradients is from a search snippet. The Carlini & Wagner margin was seen only through a secondary source. The origin of the term "IIA" (Geiger et al. 2021) and pyvene's default metric were not checked. Tulchinskii et al., Li et al. (MCQ symbol binding), RAVEL, Makelov et al. and Hanna et al.'s "Have Faith in Faithfulness" were not read, so a logsumexp or sign-orientation precedent there cannot be ruled out.

## Suggested citations and methods wording

Cite as precedent: **Wang et al. 2023** (logit difference as a patching score), **Zhang & Nanda 2024** (normalised recovery; logit over probability), **Heimersheim & Nanda 2024** (rationale), **Marks et al. 2025** (ratio-of-means faithfulness), **Lieberum et al. 2023** and **Wiegreffe et al. 2025** (multiple-choice margins), **Ding et al. 2020** (the logsumexp margin), **Palit et al. 2023** (normalised recovery in a VLM), **Geiger et al. 2024** and **Wu et al. 2023** (DAS, IIA), and **Arora et al. 2024** (CausalGym log odds-ratio). Optionally add Piórczyński et al. 2026 as the nearest VLM analogue, once it has been read by eye.

```latex
\paragraph{Patching metric.}
For example $i$ with option-letter logits $z$ at the answer position and correct option $c$, we score the model by the margin
\begin{equation}
  m_i \;=\; z_c - \log\sum_{w\neq c} e^{z_w} \;=\; \log\frac{p_c}{1-p_c},
\end{equation}
where $p$ is the softmax over the $K$ option letters only, so $m_i$ is the log-odds of the correct option against all others.
For $K=2$ it is the logit difference of circuit analysis \citep{wang2023ioi,zhang2024bestpractices}; for $K>2$ it replaces the mean
\citep{lieberum2023chinchilla} or the maximum \citep{wiegreffe2025mcq} over wrong options by their log-sum-exp, which lies between the
maximum and the maximum plus $\log(K-1)$ and equals the negated soft logit margin of \citet{ding2020mma}. We use a logit-based score
rather than probability or accuracy because it is continuous, close to linear in the residual stream and able to show components
that lower the correct answer \citep{zhang2024bestpractices,heimersheim2024patching}.

Let $g_i = m_i^{\mathrm{on}} - m_i^{\mathrm{off}}$ be the effect of geometry fusion on example $i$, and $m_i^{\mathrm{patch}}$ the margin
of the fusion-off run with the fusion-on activations written in at the patched layer and positions. We report the fraction of the
gap recovered,
\begin{equation}
  R \;=\; \frac{\sum_i \operatorname{sign}(g_i)\,\bigl(m_i^{\mathrm{patch}} - m_i^{\mathrm{off}}\bigr)}{\sum_i |g_i|},
\end{equation}
which is $0$ without recovery and $1$ at full recovery. It follows the normalisation
$(\text{patched}-\text{corrupt})/(\text{clean}-\text{corrupt})$ \citep{zhang2024bestpractices,marks2025sfc}, used for vision-language
models by \citet{palit2023blip}, taken as a ratio of sums over examples so that examples with $g_i\approx 0$ cannot dominate.
The factor $\operatorname{sign}(g_i)$ is our addition: examples where fusion lowers the margin count as recovered when patching
lowers it too, instead of cancelling the others. Equivalently,
$R=\sum_i w_i\,(m_i^{\mathrm{patch}}-m_i^{\mathrm{off}})/g_i$ with $w_i=|g_i|/\sum_j|g_j|$, and $R$ equals the usual ratio of mean
effects when every $g_i>0$. Intervals are 95\% percentile bootstrap intervals that resample videos, with all their questions,
because questions about one video are not independent.

\paragraph{Subspace interventions.}
With distributed alignment search \citep{geiger2024das,wu2023boundless} we replace the component of a recipient's state in a learned
subspace by that of a source. We report the share of pairs whose answer switches to the source's answer, which is interchange
intervention accuracy for a high-level model in which the swapped variable sets the answer \citep{geiger2024das}, and a graded score
in the spirit of the log odds-ratio of \citet{arora2024causalgym}: the side log-odds
$\ell=\log\sum_{q\in\mathrm{right}}e^{z_q}-\log\sum_{q\in\mathrm{left}}e^{z_q}$ over the four quadrant options, and the share of
the distance to the source's $\ell$ that the intervention covers, aggregated as for $R$. Because the chance level of interchange
accuracy depends on the label distribution \citep{wu2023boundless}, we compare against random and principal-component subspaces of
the same dimension.
```

Bib keys: `wang2023ioi` (2211.00593), `zhang2024bestpractices` (2309.16042), `heimersheim2024patching` (2404.15255), `marks2025sfc` (2403.19647), `lieberum2023chinchilla` (2307.09458), `wiegreffe2025mcq` (2407.15018), `ding2020mma` (1812.02637), `palit2023blip` (2308.14179), `geiger2024das` (2303.02536), `wu2023boundless` (2305.08809), `arora2024causalgym` (2402.12560). The bootstrap sentence and the control-subspace sentence describe `forward_report.py` and `revsi_interchange_report.py`. Keep them only if the reported numbers come from those scripts.

## Conclusion

The defensible framing is "standard metric, two explicit choices". Normalised logit recovery as a ratio of means is mainstream, and the literature's own arguments carry over to a $K$-option log-odds. The logsumexp aggregate and the sign orientation are both easy to justify, through the log-odds identity and the $\lvert g\rvert$-weighted reading. Reviewers are more likely to ask why we did not filter to examples answered correctly on both runs, as Wiegreffe and Stöhr do, than to object to the metric itself. A short robustness line reporting $R$ on the $g_i>0$ subset, where it equals the standard ratio, would pre-empt that question. The most useful remaining check is to open arXiv:2610.22515 and Piórczyński et al. Either could turn our margin from an unprecedented choice into a cited one.
