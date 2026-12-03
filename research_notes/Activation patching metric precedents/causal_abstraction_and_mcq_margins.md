# Causal-abstraction / DAS metrics and multiple-choice margin precedents

Scope: precedents for our metric. Per example, margin $m = z_c - \mathrm{LSE}_{j \ne c}\, z_j$ over the option-letter logits. Gap $g_i = m^{\text{clean}}_i - m^{\text{corrupt}}_i$. Patched score $= \sum_i \mathrm{sign}(g_i)\,(m^{\text{patched}}_i - m^{\text{corrupt}}_i) \,/\, \sum_i |g_i|$. We also report a DAS log-odds shift and the share of answers that switch to the source's answer.

Verification legend. "Verified" means read in the paper text during this session: by extracting the PDF text myself, or through a WebFetch of the arXiv HTML. A WebFetch answer comes from a small model's reading of the page, so formulas given as verbatim quotes are reliable, but paraphrases should be re-checked before they are quoted in a paper. "Unverified" means it comes from memory or a search snippet only.

## Q1. Which metric do the causal-abstraction / DAS papers report? IIA definition; any logit or log-odds shifts?

### Takeaway
The Geiger/Wu line of work (DAS, Boundless DAS, MIB's causal-variable track) reports **interchange intervention accuracy (IIA)**: the fraction of interchange interventions after which the network's output exactly matches the high-level model's counterfactual output. DAS *trains* with cross-entropy, but reports only IIA. Within the DAS ecosystem, the clear precedent for a graded **log-odds** effect is **CausalGym** (Arora, Jurafsky, Potts 2024), which scores DAS and other interventions with a per-example log odds-ratio averaged over examples.

### Cited Findings
- **DAS paper.** Geiger, Wu, Potts, Icard, Goodman, "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations", arXiv:2303.02536 (v1 Mar 2023, v4 21 Feb 2024). The arXiv page names no venue. My recollection, unverified here, is CLeaR 2024 (PMLR 236). — [arXiv abs](https://arxiv.org/abs/2303.02536)
  - IIA (Definition 5) is, as rendered, $\frac{1}{|\mathrm{Inputs}_L|^{k+1}}\sum_{\mathbf b, \mathbf s_1..\mathbf s_k} \mathbb 1[\tau(\mathrm{DII}(\mathcal L, \mathbf R_\theta, \dots)(\mathbf b)) = \mathrm{II}(\mathcal H, \dots)(\tau(\mathbf b))]$. Verbal definition: "IIA is the proportion of aligned interchange interventions that have equivalent high-level and low-level effects." — [arXiv HTML v4](https://arxiv.org/html/2303.02536v4)
  - The DAS training objective (Definition 4) is "any differentiable loss function" between the high-level counterfactual output distribution and the low-level intervened output distribution: "For our experiments, we compute the cross entropy loss". — [arXiv HTML v4](https://arxiv.org/html/2303.02536v4)
  - Reported results use only IIA, plus task accuracy in Appendix E. No logit- or probability-based evaluation metric is reported. The paper calls IIA "a graded notion" that coincides with "α-on-average" approximate causal abstraction (Sec. 3.6). — [arXiv HTML v4](https://arxiv.org/html/2303.02536v4)
- **Boundless DAS.** Wu, Geiger, Icard, Potts, Goodman, "Interpretability at Scale: Identifying Causal Mechanisms in Alpaca", arXiv:2305.08809. It is set in the NeurIPS 2023 template; NeurIPS 2023 acceptance is my recollection, unverified. Verified from the PDF text:
  - "Interchange intervention accuracy (IIA) is a graded measure of abstraction that computes the proportion of aligned interchange interventions on the algorithm and neural network that have the same output. The IIA for an alignment of high-level variables $Z_j$ to orthogonal subspace $Y_j$ … is $\frac{1}{|\mathrm{Inputs}|^{k+1}}\sum_{b,s_1,\dots,s_k\in \mathrm{Inputs}}[\tau(\mathrm{DII}(\mathcal N, R, \{s_j\}_1^k, \{Y_j\}_1^k)(b)) = \mathrm{INTINV}(\mathcal A, \{\tau(s_j)\}_1^k, \{Z_j\}_1^k)(b)]$ (2)" (Sec. 3.1). — [arXiv:2305.08809](https://arxiv.org/abs/2305.08809)
  - The distributed interchange intervention is Eq. (1), $F^*_N(b) = R^{-1}(\mathrm{Proj}_{Y_0}(R(F_N(b))) + \sum_{j=1}^k \mathrm{Proj}_{Y_j}(R(F_N(s_j))))$. This is the same "learned orthonormal subspace swapped between runs" that we use. — [arXiv:2305.08809](https://arxiv.org/abs/2305.08809)
  - "an orthogonal matrix R … is trained to maximize interchange intervention accuracy". "IIA is bounded between 0.0 and 1.0. We measure the baseline IIA by replacing the learned rotation matrix with a random one." Random-rotation baselines are about 0.50–0.60 "because they are conditioned on the distribution of our output labels". "IIA can occasionally go above the model's task performance". — [arXiv:2305.08809](https://arxiv.org/abs/2305.08809)
  - Sec. 4.7 "Metric Calibration": "One concern brought up by our reviewers is whether our metric, interchange intervention accuracy (IIA), is well calibrated." With a random rotation, IIA "drops from 0.83 to 0.53". On a randomly initialised LLaMA-7B, alignments reached "0% to 69% IIA, which is comparable to a most frequent label dummy model (66%)". They "were able to find a distributed neural representation that shifts the probability mass to 'yes' or 'no', but does not differentiate between the two". — [arXiv:2305.08809](https://arxiv.org/abs/2305.08809)
- **Causal abstraction theory paper.** Geiger, Ibeling, Zur, Chaudhary, Chauhan, Huang, Arora, Wu, Goodman, Potts, Icard, "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability", arXiv:2301.04709 (v1 Jan 2023, v4 8 May 2025). The arXiv page lists no venue; I believe it appeared in JMLR 2025, unverified. The abstract claims a formalization of "graded faithfulness". I did not read its body for the exact graded-faithfulness definition. — [arXiv abs](https://arxiv.org/abs/2301.04709)
- **MIB.** Mueller et al., "MIB: A Mechanistic Interpretability Benchmark", arXiv:2504.13151. The keywords say ICML; ICML 2025 acceptance is not confirmed on the page.
  - Causal-variable track: IIA is "the proportion of aligned interventions on the causal model and deep learning model that result in the same output token(s)". The paper notes "This metric of interchange intervention accuracy (IIA) is for all tasks except IOI, which has a logit-based metric", namely MSE between logits. — [arXiv HTML](https://arxiv.org/html/2504.13151)
  - Circuit track: faithfulness is $f(C,N;m) = (m(C) - m(\varnothing))/(m(N) - m(\varnothing))$, with $m$ a logit difference between the original input's answer and the counterfactual's answer, following "Zhang & Nanda (2024), who recommend the logit difference based on empirical evidence". — [arXiv HTML](https://arxiv.org/html/2504.13151)
- **CausalGym.** Arora, Jurafsky, Potts, "CausalGym: Benchmarking causal interpretability methods on linguistic tasks", arXiv:2402.12560 (ACL 2024 per my recollection, unverified). It benchmarks DAS against other methods using a log odds-ratio:
  - Eq. 1: $\mathsf{Odds}(p, p_{f\leftarrow f^*}, \langle \mathbf b,\mathbf s,y_b,y_s\rangle) = \log\left(\frac{p(y_b\mid\mathbf b)}{p(y_s\mid\mathbf b)}\cdot\frac{p_{f\leftarrow f^*}(y_s\mid\mathbf b,\mathbf s)}{p_{f\leftarrow f^*}(y_b\mid\mathbf b,\mathbf s)}\right)$
  - Eq. 2: $\mathsf{AvgOdds} = \frac{1}{|E|}\sum_{e\in E}\mathsf{Odds}(\cdot)$
  - "We measure the strength of an intervention by its log odds-ratio." The fetched portion contains no explicit argument against IIA. — [arXiv HTML](https://arxiv.org/html/2402.12560)
- Not verified this session: that "interchange intervention accuracy" was introduced in Geiger et al. 2021, "Causal Abstractions of Neural Networks" (NeurIPS 2021, arXiv:2106.02997), or in Geiger et al. 2022 "Inducing Causal Structure" (IIT, ICML 2022). Also not verified: pyvene's (Wu et al., NAACL 2024 demo, arXiv:2403.07809) default metric. I did not fetch either.

### Inferences
- Our "share of answers that switch to the source's answer" is effectively IIA, specialised to a high-level model whose counterfactual output is "the source's answer". Calling it IIA, or noting the equivalence, connects it directly to DAS / Boundless DAS / MIB.
- Our DAS "log-odds shift" is closest to CausalGym's log odds-ratio. CausalGym uses two tokens ($y_b$ vs $y_s$), not one option against all others. With four options our log-odds is $\log P(\text{target})/P(\text{any other option})$, a multi-option generalisation of the same quantity. CausalGym also averages per-example log-odds (a mean of per-example values), not a ratio of sums.
- Boundless DAS's Sec. 4.7 shows a known weakness of IIA. Chance IIA depends on the label distribution, and a random model can reach most-frequent-label IIA. This is an argument for also reporting a graded logit or log-odds measure next to IIA, together with random-rotation baselines.

### Gaps
- I did not verify pyvene's default metric (its docs and tutorials typically show IIA or exact-match accuracy), nor the exact graded-faithfulness definitions in arXiv:2301.04709.
- I did not open the Geiger 2021 NeurIPS paper, so the origin of the term "IIA" is unconfirmed.
- I did not check RAVEL (Huang et al. 2024) and the "Is This the Subspace You Are Looking For?" illusion paper (Makelov et al., ICLR 2024). The latter uses logit-difference-type metrics with subspace patching, from memory, unverified.

## Q2. Multiple-choice QA circuit papers: which margin (correct letter vs which wrong letters)?

### Takeaway
No MCQ circuit paper I checked uses a logsumexp over wrong letters. Lieberum et al. 2023 (Chinchilla) use the correct letter's logit **minus the mean over the four ABCD letter logits**, and the change in negative log-probability of the correct letter. Wiegreffe et al. (2024/2025) plot raw per-letter logits or probabilities, and their "logit difference" is the gap between the predicted letter and the **next-largest answer choice**, i.e. a max over the others.

### Cited Findings
- **Lieberum et al.** Lieberum, Rahtz, Kramár, Nanda, Irving, Shah, Mikulik, "Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla", arXiv:2307.09458v3 (24 Jul 2023), Google DeepMind preprint. Verified from the PDF text:
  - "the softmax converting logits to probabilities is invariant under constant shifts. To isolate the net effect, we can either subtract the mean logit over the full vocabulary, or the mean logit over the set of possible tokens (i.e. A, B, C, or D)… In this work we focus on the latter approach". — [arXiv:2307.09458](https://arxiv.org/abs/2307.09458)
  - "$\Delta_{ABCD}(p) = \frac{1}{RMS_p} W_U^{ABCD} f(p)$ (3); $\Delta_{ABCD}^{net}(p) = \Delta_{ABCD}(p) - \mathrm{mean}_{ABCD}[\Delta_{ABCD}(p)]$ (4) where the mean is taken over the token axis… the unit of this quantity is delta logits". — [arXiv:2307.09458](https://arxiv.org/abs/2307.09458)
  - Activation patching: "measure the difference in loss (the difference in negative log probability of the correct answer from $p_{intervention}$)". For total effects, "record the net change in logits on the token corresponding to the correct answer letter according to $p_{intervention}$". Effects are averaged over 128 prompts. — [arXiv:2307.09458](https://arxiv.org/abs/2307.09458)
  - They explicitly discuss the trade-off between normalising over the full vocabulary and over the option set. Restricting to ABCD "does not capture nodes which serve the task of identifying the set of relevant tokens among all possible tokens". — [arXiv:2307.09458](https://arxiv.org/abs/2307.09458)
- **Wiegreffe et al.** Wiegreffe, Tafjord, Belinkov, Hajishirzi, Sabharwal, "Answer, Assemble, Ace: Understanding How LMs Answer Multiple Choice Questions", arXiv:2407.15018 (v2 7 Mar 2025). I believe it is ICLR 2025, but the page does not state a venue (unverified).
  - Vocabulary projection uses $sc = W_U\cdot \mathrm{LN}(h)$ (logits) and $p = \mathrm{Softmax}(sc)$ (probits). "The 'logit difference' line plots the gap between the predicted token and the next-largest of the answer choices." They also plot the max value "assigned to any other token". — [arXiv HTML](https://arxiv.org/html/2407.15018)
  - Activation patching (Sec. 4.1) plots the score of each answer symbol after patching, e.g. $sc(A\mid x_A, h^{(B)})$. The score "can be either a logit or probit value". No clean/corrupt normalisation was found in the fetched text. — [arXiv HTML](https://arxiv.org/html/2407.15018)
- **Search leads, unverified (snippets only, not opened):**
  - arXiv:2608.11403, "When Self-Consistency Backfires…", reportedly defines a margin as "log-probability of the emitted option letter minus that of the best other option letter". — [search result](https://arxiv.org/pdf/2608.11403)
  - arXiv:2610.22515 reportedly pools answer surface forms with logsumexp and scores a "log-odds margin". — [search result](https://arxiv.org/pdf/2610.22515)
  - arXiv:2402.13213 (calibration of chat LLMs on MCQ) uses max logit and MSP, not a margin. — [search result](https://arxiv.org/pdf/2402.13213)
- Not checked: Tulchinskii et al., and Li et al. on MCQ symbol binding (I could not reach them within the tool budget).

### Inferences
- Precedents for aggregating over wrong options: Lieberum uses the mean over all options (including the correct one); Wiegreffe uses the max (runner-up). Logsumexp lies between the two: $\max_j z_j \le \mathrm{LSE}_j z_j \le \max_j z_j + \log(K-1)$. It is the only aggregate under which the margin equals the log-odds of the correct option against the rest, restricted to the option letters. It is also shift-invariant, which addresses the same softmax-shift concern Lieberum raise, so it needs no mean-centring.
- Lieberum's mean-centred net logit $z_c - \frac{1}{K}\sum_j z_j$ equals $\frac{K-1}{K}\,(z_c - \overline{z}_{\text{wrong}})$. This is a mean-of-wrong-letters margin, rescaled. So a "mean over wrong letters" variant of our metric has a direct precedent, and the logsumexp variant does not, in MCQ circuit work.

### Gaps
- I found no MCQ interpretability paper that uses exactly $z_c - \mathrm{LSE}_{j\ne c} z_j$. This is absence of evidence within roughly 15 sources, not proof of absence.
- Tulchinskii et al. and Li et al. (MCQ symbol binding) were not checked.

## Q3. Exact $z_c - \mathrm{LSE}_{j\ne c} z_j$ as a general precedent (robustness / calibration)

### Takeaway
The exact quantity appears, with a sign flip, as the **"soft logit margin loss" (SLM)** in MMA training (Ding, Sharma, Lui, Huang; arXiv:1812.02637, ICLR 2020 per my recollection). It is introduced explicitly as the LogSumExp smoothing of the Carlini–Wagner-style max-over-others logit margin. This is the cleanest published precedent.

### Cited Findings
- MMA paper, verified verbatim from the HTML:
  - Logit margin loss: "$L^{\text{LM}}_{\theta}(x,y)=\max_{j\neq y}f_{\theta}^{j}(x)-f_{\theta}^{y}(x)$" (Sec. 1.2).
  - Soft logit margin loss: "$L^{\text{SLM}}_{\theta}(x,y)=\log\sum_{j\neq y}\exp(f_{\theta}^{j}(x))-f_{\theta}^{y}(x)$" (Sec. 2.2).
  - "serves as a surrogate loss to the 'logit margin loss'" by "replacing the max function by the LogSumExp (sometimes also called softmax) function".
  - Source: [ar5iv 1812.02637](https://ar5iv.labs.arxiv.org/html/1812.02637)
- A search summary says MMA reports that SLM is smooth and convex in the logits and that the hard margin gave unstable gradients. This is from the search snippet only; not verified in the text. — [search: MMA](https://arxiv.org/pdf/1812.02637)
- Max-over-others (C&W) margins are standard in adversarial robustness. This rests on a secondary source (Bridged Adversarial Training) citing Carlini & Wagner 2017; I did not open C&W itself. — [Bridged Adversarial Training](https://ar5iv.labs.arxiv.org/html/2108.11135)
- Awasthi et al. (PMLR v206, 2023) derive smooth adversarial surrogate losses from multi-class max/sum losses. I read only the search snippet. — [PMLR](https://proceedings.mlr.press/v206/awasthi23c/awasthi23c.pdf)

### Inferences
- These are mathematical identities, not from a source. With $K$ option letters, $p_j = \mathrm{softmax}(z)_j$ over the options only, and margin $m = z_c - \mathrm{LSE}_{j\ne c} z_j$:
  - $m = \log\frac{p_c}{1-p_c}$, the log-odds of the correct option against any wrong option;
  - $m = -L^{\text{SLM}}$ exactly, with $f$ = the option-letter logits;
  - the option-restricted cross-entropy is $-\log p_c = \log(1+e^{-m}) = \mathrm{softplus}(-m)$.

  So our margin is the natural-parameter (log-odds) version of the option-restricted loss that Lieberum report as "loss".
- With $K = 2$, $m$ reduces to the standard IOI-style logit difference $z_c - z_w$. This is the logit difference that Zhang & Nanda and Heimersheim & Nanda recommend.

### Gaps
- I did not verify the Carlini & Wagner 2017 formula directly, nor any calibration paper that uses "logsumexp margin" by name.

## Q4. Ratio-of-sums normalisation and sign(gap) handling

### Takeaway
Normalising a patching effect by the clean–corrupt gap, $(m_{\text{patched}} - m_{\text{corrupt}})/(m_{\text{clean}} - m_{\text{corrupt}})$, is standard (Zhang & Nanda; MIB faithfulness). None of the sources I read states whether it is applied per example or to dataset averages. I found **no** source that uses an explicit $\mathrm{sign}(g_i)$ to handle examples whose clean–corrupt gap is negative.

### Cited Findings
- Zhang & Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods", arXiv:2309.16042 (ICLR 2024 per my recollection, unverified). For logit difference, "we always normalize this by" the clean-minus-corrupted logit difference, "so it typically lies in [0,1]", where "1 corresponds to fully restored performance and 0 to the corrupted run performance". Results are "averaged over 500 prompts". The fetched text does not say whether normalisation is per prompt or on averages, and does not address negative or small gaps. — [arXiv HTML](https://arxiv.org/html/2309.16042)
- MIB faithfulness, $f(C,N;m) = (m(C)-m(\varnothing))/(m(N)-m(\varnothing))$: the paper does not say whether this is per example or on averages. — [arXiv HTML](https://arxiv.org/html/2504.13151)
- Heimersheim & Nanda, "How to use and interpret activation patching", arXiv:2404.15255. No normalisation formula and no per-prompt vs averaged discussion in the fetched text. — [arXiv HTML](https://arxiv.org/html/2404.15255)
- Unverified recollection: IOI (Wang et al. 2022, arXiv:2211.00593) and Marks et al. 2024 (sparse feature circuits) compute faithfulness as a ratio of dataset-mean metrics, i.e. a ratio of means, which equals a ratio of sums. I did not open them this session.

### Inferences
- A ratio of sums equals a ratio of means: $\sum_i \Delta_i / \sum_i g_i = \bar\Delta / \bar g$. This is what one gets when the metric is averaged over prompts *before* normalising, as "faithfulness = metric(circuit)/metric(model)" papers typically do. Treat that as a likely but unverified common practice. It avoids the instability of per-example ratios when $g_i \approx 0$.
- Using $\mathrm{sign}(g_i)$ with $\sum|g_i|$ in the denominator orients each example's effect towards its own clean answer. Without it, examples where the corruption *raises* the margin would cancel the rest. The result is a weighted average of per-example normalised effects, with weights $|g_i|/\sum|g_i|$:

  $$\frac{\sum_i \mathrm{sign}(g_i)\,\Delta_i}{\sum_i |g_i|} = \sum_i w_i \frac{\Delta_i}{g_i}, \qquad w_i = \frac{|g_i|}{\sum_j |g_j|}.$$

  This is a defensible, explicit construction. I found no published precedent for it, so it should be presented as our own choice and justified as above.

### Gaps
- No source found for $\mathrm{sign}(g_i)$ handling. No source explicitly compares per-example ratios with ratios of sums. IOI, Marks et al. and Hanna et al. ("Have Faith in Faithfulness", 2024) were not opened.

## Q5. Arguments about logit-based vs accuracy-based (IIA) measures

### Takeaway
The activation-patching best-practice papers favour logit difference because it is graded, near-linear in the residual stream, and can show negative components. They reserve discrete metrics such as accuracy or rank for confirmatory rather than exploratory patching. The DAS papers keep IIA but acknowledge its calibration problems.

### Cited Findings
- Heimersheim & Nanda (Sec. 4.1): logit difference measures "to what extent the model knows the correct answer". It is "a mostly linear function of the residual stream (unlike probability-based metrics)" and shows "partial effects… even if they don't change the rank of the output tokens". The authors "personally trust logit difference (or equivalently logprob difference) the most". — [arXiv HTML](https://arxiv.org/html/2404.15255)
- Heimersheim & Nanda (Sec. 4.2), partly paraphrased by the fetch: accuracy and rank are discrete and can make a component look unimportant when it does not cross a threshold. Verbatim: "Discrete metrics can be a good fit for confirmatory patching rather than exploratory patching." They describe the metric as "The difference between the logit of the correct answer, and the incorrect answer(s)" without saying how several incorrect answers are aggregated. — [arXiv HTML](https://arxiv.org/html/2404.15255)
- Zhang & Nanda: "We generally recommend avoiding using probability as the metric, given that it may fail to detect negative model components". Logit difference "offers fine-grained control over the localization outcomes and is capable of detecting negative modules". — [arXiv HTML](https://arxiv.org/html/2309.16042)
- Boundless DAS (Sec. 4.7): reviewers questioned whether IIA "is well calibrated". Random-rotation and random-model baselines reach 0.53–0.69 IIA, and these baselines are partly driven by the label distribution. — [arXiv:2305.08809](https://arxiv.org/abs/2305.08809)
- MIB keeps IIA (exact match) for causal-variable localization, except for IOI, where it uses a logit-based MSE. Its circuit track uses logit difference, citing Zhang & Nanda. — [arXiv HTML](https://arxiv.org/html/2504.13151)

### Inferences
- Reporting both a graded log-odds measure (our margin-based score and DAS log-odds shift) and an IIA-like switch rate matches the literature. The graded measure follows the patching best-practice papers, and the switch rate follows DAS/MIB convention. Random-rotation baselines for the switch rate would follow Boundless DAS's calibration practice.

### Gaps
- I found no paper that argues directly for a multi-option log-odds metric over IIA for DAS. CausalGym's motivation for log odds-ratio over IIA was not in the fetched portion.
