# Activation patching metric precedents in language-model interpretability

Our metric, for reference: per example $i$, margin $m = z_{\text{correct}} - \operatorname{logsumexp}_{w \in \text{wrong options}} z_w$; gap $g_i = m_{\text{clean},i} - m_{\text{corrupt},i}$; patched score $S = \sum_i \operatorname{sign}(g_i)\,(m_{\text{patched},i} - m_{\text{corrupt},i}) / \sum_i |g_i|$, with a group bootstrap.

Note on verification: all papers were read through ar5iv / arXiv HTML / the original web pages with a text-extraction tool. Quotes below are as returned from the page text. Where only a paraphrase or a figure label was available, this is said. No PDF was read page by page, so page numbers are not given; section numbers are.

## 1. Exact metric formula per paper, and whether it is normalised as (patched − corrupt)/(clean − corrupt)

### Takeaway
The field uses four families of score: logit (or log-prob) difference (IOI, Zhang & Nanda, Heimersheim & Nanda, TransformerLens, Marks et al.), raw probability (ROME, Vig et al., Hanna et al.), loss or negative log-prob (causal scrubbing, path patching, AtP*, Lieberum et al.) and KL divergence (ACDC). The explicit form $(\text{patched} - \text{corrupt})/(\text{clean} - \text{corrupt})$ appears in Zhang & Nanda (2023) and in the TransformerLens Exploratory Analysis Demo (Nanda). Close equivalents appear in Marks et al. (2024, "faithfulness"), causal scrubbing ("% loss recovered") and path patching ("proportion explained"). ROME, Vig et al., Lieberum et al. and AtP* report raw differences without normalisation.

### Cited Findings

**Wang et al. 2022, "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small" (arXiv:2211.00593, ICLR 2023)**
- Section 2 defines two metrics. "Logit difference" is the logit of the indirect object (IO) name minus the logit of the subject (S) name, so a positive score means the correct name is preferred. "IO probability" is the absolute probability of the IO token. "Both metrics are averaged over p_IOI." GPT-2 small "has mean logit difference of 3.56" over 100k examples. The definition is a paraphrase from the extraction tool; the exact sentence was not returned. — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)
- Section 4: $f(C(X);X)$ is "the logit difference between the IO and S tokens when the circuit C is run on input X", and $F(C) = \mathbb{E}_{X\sim p_{IOI}}[f(C(X);X)]$. Faithfulness is $|F(M) - F(C)|$. They report "|F(M)−F(C)|=0.46, or only 13% of F(M)=3.56", i.e. "C achieves 87% of the performance of M". — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)
- Completeness score: $|F(C\setminus K) - F(M\setminus K)|$. Minimality score: $|F(C\setminus(K\cup\{v\})) - F(C\setminus K)|$, reported "as percentages of F(M)". — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)
- Path patching (Appendix B): "we measure the logit difference on the forward pass D compared to the logit difference of the model, as a measure of the importance of the path." There is no explicit $(\text{patched}-\text{corrupt})/(\text{clean}-\text{corrupt})$ formula in IOI. Results are given as a percentage of the clean mean logit difference, with the mean-ablated or knocked-out circuit as the implicit baseline. — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)

**Meng et al. 2022, ROME, "Locating and Editing Factual Associations in GPT" (arXiv:2202.05262, NeurIPS 2022)**
- Section 2.1: "let P[o], P*[o], and P*, clean h_i^(l)[o] denote the probability of emitting o under the clean, corrupted, and corrupted-with-restoration runs, respectively". "The total effect (TE) is the difference between these quantities: TE = P[o] − P*[o]". The indirect effect is $IE = P_{*,\text{clean } h_i^{(l)}}[o] - P_*[o]$. — [ar5iv 2202.05262](https://ar5iv.labs.arxiv.org/html/2202.05262)
- "Averaging over a sample of statements, we obtain the average total effect (ATE) and average indirect effect (AIE) for each hidden state variable", computed "over 1000 factual statements". No normalisation: these are raw probability differences reported as percentages (GPT-2 XL ATE = 18.6%). — [ar5iv 2202.05262](https://ar5iv.labs.arxiv.org/html/2202.05262)

**Vig et al. 2020, "Investigating Gender Bias in Language Models Using Causal Mediation Analysis" (arXiv:2004.12265, NeurIPS 2020)**
- Eq. 1: $y(u) = p_\theta(\text{anti-stereotypical}\mid u) / p_\theta(\text{stereotypical}\mid u)$. This is a ratio of probabilities of two candidate tokens, so $\log y$ is a log-prob (logit) difference between two answers. — [ar5iv 2004.12265](https://ar5iv.labs.arxiv.org/html/2004.12265)
- Eq. 2: $TE = [y_{\text{set-gender}}(u) - y_{\text{null}}(u)]/y_{\text{null}}(u)$. Eq. 4 is the same quantity averaged over units with $\mathbb{E}_u$. NDE (Eq. 5) and NIE (Eq. 6) are $\mathbb{E}_u[y_{\ldots}(u)/y_{\text{null}}(u) - 1]$. Footnote 2: "We make the difference proportional to control for the high variance of y across examples." — [ar5iv 2004.12265](https://ar5iv.labs.arxiv.org/html/2004.12265)
- Section 3.5, Eq. 8 gives an alternative difference-based effect, $y^{alt}_{\text{intervention}}(u) - y^{alt}_{\text{null}}(u)$. — [ar5iv 2004.12265](https://ar5iv.labs.arxiv.org/html/2004.12265)

**Zhang & Nanda 2023, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods" (arXiv:2309.16042, ICLR 2024)**
- Section 2.1 defines four metrics and their patching effects:
  - Probability: $\mathbb{P}_{pt}(r) - \mathbb{P}_*(r)$.
  - Logit difference: $LD(r,r') = \text{Logit}(r) - \text{Logit}(r')$, with effect $LD_{pt}(r,r') - LD_*(r,r')$.
  - Normalisation: "we always normalize this by $LD_{cl}(r,r') - LD_*(r,r')$, so it typically lies in [0,1]", "where 1 corresponds to fully restored performance and 0 to the corrupted run performance."
  - KL: $D_{KL}(P_{cl}\|P_*) - D_{KL}(P_{cl}\|P_{pt})$.

  — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)
- Appendix C reports Stolfo et al.'s relative-change metric for comparison, as distinct from the paper's own metric. — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)

**Heimersheim & Nanda 2024, "How to use and interpret activation patching" (arXiv:2404.15255)**
- Section 4 metric table: Logit difference "Logit(Mary) - Logit(John)"; Logprob "Logprob(Mary)"; Probability "Prob(Mary)"; Accuracy/Rank "Rank(Mary)==0"; plus KL divergence. — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)
- Section 4.2 defines logit difference as "The difference between the logit of the correct answer, and the incorrect answer(s)." No normalisation formula was found in the text. — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)

**TransformerLens Exploratory Analysis Demo (Neel Nanda; TransformerLensOrg/TransformerLens, `demos/Exploratory_Analysis_Demo.ipynb`)**
- Logit difference code: `answer_logit_diff = answer_logits[:, 0] - answer_logits[:, 1]`. The function returns `answer_logit_diff.mean()` unless `per_prompt=True`. — [Exploratory_Analysis_Demo.ipynb](https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/main/demos/Exploratory_Analysis_Demo.ipynb)
- Normalised metric code: `return (patched_logit_diff - corrupted_average_logit_diff) / (original_average_logit_diff - corrupted_average_logit_diff)`, commented "0 means zero change, negative means actively made worse, 1 means totally recovered clean performance, >1 means actively *improved* on clean performance". — [Exploratory_Analysis_Demo.ipynb](https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/main/demos/Exploratory_Analysis_Demo.ipynb)

**Conmy et al. 2023, ACDC, "Towards Automated Circuit Discovery for Mechanistic Interpretability" (arXiv:2304.14997, NeurIPS 2023)**
- Section 3: a subgraph $H$ is scored by "the KL divergence $D_{KL}(G(x_i)\|H(x_i,x_i'))$ between the model and the subgraph's predictions". "We let $D_{KL}(G\|H)$ denote the average KL divergence over a set of datapoints." — [ar5iv 2304.14997](https://ar5iv.labs.arxiv.org/html/2304.14997)
- Table 1 lists the task metrics. IOI and Docstring use logit difference. Greater-Than uses probability difference. tracr tasks use MSE. Induction uses negative log-probability. — [ar5iv 2304.14997](https://ar5iv.labs.arxiv.org/html/2304.14997)
- Appendix C.2: "Logit difference is the difference in logits for a correct output compared to a baseline incorrect output". $F(H)$ is "the metric averaged across the entire dataset". The docstring metric is "mean logit difference between correct and wrong completions" (Table 4). No clean/corrupt normalisation was found. — [ar5iv 2304.14997](https://ar5iv.labs.arxiv.org/html/2304.14997)

**Hanna et al. 2023, "How does GPT-2 compute greater-than?" (arXiv:2305.00586, NeurIPS 2023)**
- Section 2 defines two metrics over two-digit years $y$ with start year $YY$:
  - Probability difference: $\sum_{y>YY} p_y - \sum_{y\le YY} p_y$, which "ranges from -1 to 1; higher is better".
  - Cutoff sharpness: $p_{YY+1} - p_{YY-1}$.

  — [ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)
- Circuit results are given as raw PD and as a percentage of the clean PD, e.g. "The probability difference is 72.7% (89.5% of the original)" (Section 3.2). Here the denominator is the clean value, not clean minus corrupt. — [ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)
- PD sums probability mass over several correct answers and over several wrong answers. It is a probability-space analogue of a set-versus-set margin. — [ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)

**Chan et al. 2022, "Causal Scrubbing: a method for rigorously testing interpretability hypotheses" (Redwood Research, Alignment Forum / LessWrong, Dec 2022)**
- Footnote 16: the metric is computed by "normalizing the loss so 100% is loss of the normal model (0.0003) and 0% is the loss when randomly permuting the labels." Neel Nanda's comment on the post describes it as "what fraction of the expected loss on the subproblem we're studying does our scrubbed circuit recover." — [GreaterWrong mirror](https://www.greaterwrong.com/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)
- The implied formula is $(L_{\text{random}} - L_{\text{scrubbed}})/(L_{\text{random}} - L_{\text{model}})$ on expected losses. It was not found written out in the fetched text; see Gaps.

**Goldowsky-Dill et al. 2023, "Localizing Model Behavior with Path Patching" (arXiv:2304.05969)**
- Eq. 1: $AUE(H) = \mathbb{E}_{(x_r,x_c)\sim D}[\delta(G(x_r), G_H(x_r,x_c))]$. Section 2.5: $ATE(H) = \mathbb{E}[\delta(G(x_r), G(x_c))]$. "Proportion explained" is $(1 - AUE(H)/ATE(H)) \times 100\%$, which "can be less than 0%". — [ar5iv 2304.05969](https://ar5iv.labs.arxiv.org/html/2304.05969)
- Loss variants:
  - Absolute difference in loss.
  - Difference in expected loss, $|\mathbb{E}[L(G_H(x_r,x_c),y_r)] - \mathbb{E}[L(G(x),y)]|$, with the absolute value outside the expectation so that cancelling effects can show as unimportant.
  - A signed version for path attribution: "we drop the absolute value to preserve directional information".

  There is no logit-difference metric in this paper. — [ar5iv 2304.05969](https://ar5iv.labs.arxiv.org/html/2304.05969)

**Lieberum et al. 2023, "Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla" (arXiv:2307.09458)**
- Section 3.1, Eqs. 3–4, direct effect: $\Delta_{ABCD}(p) = \frac{1}{RMS_p} W_U^{ABCD} f(p)$, and $\Delta^{net}_{ABCD}(p) = \Delta_{ABCD}(p) - \operatorname{mean}_{ABCD}[\Delta_{ABCD}(p)]$, read at the correct letter. "We can either subtract the mean logit over the full vocabulary, or the mean logit over the set of possible tokens (i.e. A, B, C, or D)". They chose the A/B/C/D mean. "The unit of this quantity is delta logits." — [ar5iv 2307.09458](https://ar5iv.labs.arxiv.org/html/2307.09458)
- Total effect (activation patching): "the net change in logits on the token corresponding to the correct answer letter". They also use loss, "negative log probability of correct answer letter, taking softmax over the full vocabulary". The intervention prompt is "resampled from the same distribution such that it differs in key details – in our case, which answer is correct". "We average the effect over 128 prompts". No clean/corrupt normalisation. — [ar5iv 2307.09458](https://ar5iv.labs.arxiv.org/html/2307.09458)

**Nanda 2023, "Attribution Patching: Activation Patching At Industrial Scale" (blog)**
- The IOI patching metric is "logit difference", `final_logit[token=" Mary"] - final_logit[token=" John"]`. The exact normalised `ioi_metric` code was cut off in the fetched page. — [neelnanda.io](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching)

**Syed, Rager & Conmy 2023, "Attribution Patching Outperforms Automated Circuit Discovery" (arXiv:2310.10348, NeurIPS 2023 ATTRIB workshop)**
- The abstract reports only AUC for circuit recovery. The per-edge metric was not checked in the body. — [arXiv 2310.10348](https://arxiv.org/abs/2310.10348)

**Kramár et al. 2024, "AtP*: An efficient and scalable method for localizing LLM behaviour to components" (arXiv:2403.00745)**
- Eq. 2: $\mathcal{I}(n, x^{clean}, x^{noise}) := \mathcal{L}(\mathcal{M}(x^{clean}\mid do(n\leftarrow n(x^{noise})))) - \mathcal{L}(\mathcal{M}(x^{clean}))$. Eq. 1: $c(n) := |\mathcal{I}(n)|$ with $\mathcal{I}(n) := \mathbb{E}_{\mathcal{D}}[\mathcal{I}(n,\cdot,\cdot)]$. "All reported results use the negative log probability as their loss function" (Section 4.1). No normalisation. — [arXiv HTML 2403.00745](https://arxiv.org/html/2403.00745)
- Footnote 2 lists common choices of $\mathcal{L}$: next-token loss, log-prob difference between correct and incorrect tokens, and probability of the correct token. — [arXiv HTML 2403.00745](https://arxiv.org/html/2403.00745)

**Marks et al. 2024, "Sparse Feature Circuits" (arXiv:2403.19647, ICLR 2025)**
- Section 3.2: faithfulness $= (m(C) - m(\emptyset))/(m(M) - m(\emptyset))$, where $m$ is "the log probability difference output by the LM", e.g. $\log P(\text{"are"}\mid x) - \log P(\text{"is"}\mid x)$. $m(C)$ is "the average value of m over inputs from D". No precedent is cited for the ratio formula. — [arXiv HTML 2403.19647](https://arxiv.org/html/2403.19647)

### Inferences
- Our score has the same normalised form as Zhang & Nanda's normalised logit difference, the TransformerLens `normalize_patched_logit_diff`, and Marks et al.'s faithfulness: 0 is the corrupted run and 1 is clean behaviour restored.
- Our margin is a log-odds. When restricted to two options it equals the Wang et al. / Zhang & Nanda logit difference exactly, because $\operatorname{logsumexp}$ of one logit is that logit.
- Vig et al.'s $y(u)$ is a two-option probability ratio, so $\log y(u)$ is also a two-option logit difference. That makes Vig et al. an early (2020) precedent for a log-odds-between-candidates quantity, although they normalise multiplicatively rather than by the clean − corrupt gap.

### Gaps
- The exact causal scrubbing formula was not seen written out; only the footnote baselines and the "fraction of the expected loss" wording. It may be in the post's appendix, which was beyond what the fetch returned.
- The exact wording of the IOI logit difference definition (Section 2) came back paraphrased. Check the PDF before quoting it.
- The per-edge metric in Syed et al. 2023 was not verified.
- The exact `ioi_metric` code in Nanda's attribution-patching blog was not retrieved (the page was truncated).

## 2. Aggregation across examples: mean of per-example ratios or ratio of means/sums? Any sign handling?

### Takeaway
Wherever the order is stated or visible in code, the metric is averaged over examples first and normalised afterwards, i.e. a ratio of means. This holds for TransformerLens, Marks et al., path patching and causal scrubbing (implied). Because the denominators share one example set, a ratio of means is the same as our ratio of sums. No source found uses a per-example $\operatorname{sign}(g_i)$ flip. The closest sign handling is absolute values, applied outside the expectation by AtP* and by path patching's expected-loss variant.

### Cited Findings
- TransformerLens: `logits_to_ave_logit_diff` returns `.mean()` over the batch by default, and `normalize_patched_logit_diff` divides by `original_average_logit_diff - corrupted_average_logit_diff`. That is a ratio of batch means. — [Exploratory_Analysis_Demo.ipynb](https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/main/demos/Exploratory_Analysis_Demo.ipynb)
- Marks et al.: $m(C)$ is "the average value of m over inputs from D", taken before the faithfulness ratio. — [arXiv HTML 2403.19647](https://arxiv.org/html/2403.19647)
- Goldowsky-Dill et al.: AUE and ATE are both dataset expectations, so proportion explained $= 1 - AUE/ATE$ is a ratio of expectations. The extraction tool notes the order follows from the definitions rather than being stated. Their expected-loss variant puts the absolute value outside the expectation "so that cancelling effects can test as unimportant". — [ar5iv 2304.05969](https://ar5iv.labs.arxiv.org/html/2304.05969)
- Wang et al.: $F(C) = \mathbb{E}_X[f(C(X);X)]$, and percentages are $F(\cdot)/F(M)$, which is a ratio of means. — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)
- ROME (AIE), Lieberum et al. ("We average the effect over 128 prompts") and Hanna et al. (mean and SD over 10k examples) average raw effects. There is no ratio, so the order question does not arise. — [ROME](https://ar5iv.labs.arxiv.org/html/2202.05262); [Lieberum](https://ar5iv.labs.arxiv.org/html/2307.09458); [Hanna](https://ar5iv.labs.arxiv.org/html/2305.00586)
- Vig et al. are the exception: they normalise each unit, $y_{\text{set}}(u)/y_{\text{null}}(u) - 1$, and then average over $u$, i.e. a mean of per-example ratios. The reason given is "to control for the high variance of y across examples". — [ar5iv 2004.12265](https://ar5iv.labs.arxiv.org/html/2004.12265)
- Zhang & Nanda report results "averaged over 500 prompts" but do not say whether the normalisation by $LD_{cl} - LD_*$ is applied per prompt or after averaging. — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)
- AtP* uses $c(n) = |\mathbb{E}[\mathcal{I}]|$, the absolute value of the mean effect: "The sign of the impact may be of interest, but in this work we'll focus on the magnitude" (footnote 3). The text credits Syed et al. (2023) with putting the absolute value inside the expectation (Eq. 5). — [arXiv HTML 2403.00745](https://arxiv.org/html/2403.00745)
- Wiegreffe et al. run patching only when "the model predicts the correct answer for both" prompts (§4.1). This filters out examples where the clean and corrupted behaviour is not as intended, instead of flipping their sign. — [arXiv HTML 2407.15018](https://arxiv.org/html/2407.15018)

### Inferences
- If every $g_i > 0$, our score equals the TransformerLens / Marks-style ratio of means exactly, since $\sum_i(m_{p,i} - m_{c,i})/\sum_i g_i$ is the mean patched change divided by the mean gap.
- The $\operatorname{sign}(g_i)$ term only matters for examples where corruption *raises* the margin. For those, it counts movement towards the clean value as recovery, which matches the per-example meaning of "restoring clean behaviour".
- Prior work deals with such examples in three other ways: by filtering them out (Wiegreffe et al.), by ignoring the issue (TransformerLens and IOI-style ratios of means, where such examples silently cancel), or by taking absolute values (AtP*, path patching).
- We found no published precedent for the per-example sign flip. It should be presented as our own choice, with this rationale.

### Gaps
- No source was found that computes bootstrap intervals for a normalised recovery fraction by resampling groups. Zhang & Nanda use a "2 standard deviation (SD) away from the mean effect" threshold for detection. — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)
- Whether Zhang & Nanda normalise per prompt or after averaging is unresolved (their code was not checked).

## 3. Explicit arguments for logit difference over probability or accuracy

### Takeaway
Zhang & Nanda (ICLR 2024) and Heimersheim & Nanda (2024) give the main published arguments. Probability is non-negative and exponential in the logits, so it misses negative components and overweights effects near thresholds. Accuracy is discrete. Logit difference is roughly linear in the residual stream and controls for shared, answer-agnostic contributions. The original IOI paper gives no justification. ACDC argues for KL over task metrics such as logit difference, because a task metric can be over-optimised.

### Cited Findings
- Zhang & Nanda, Section 4: probability's "non-negative nature makes it incapable of discovering negative model components in certain settings". Section 4.2: "In general, probability must fail to detect negative model components" when corruption drives the correct-token probability near zero. In the ABC corruption experiment, probability detected neither Negative Name Mover, while logit difference did. — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)
- Zhang & Nanda, Section 1: logit difference "offers fine-grained control over the localization outcomes and is capable of detecting negative modules". Section 6: "We generally recommend avoiding using probability as the metric"; logit difference is "a convincing metric for localization"; KL "can be a reasonable metric for circuit discovery as well". — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)
- Heimersheim & Nanda, Section 4: "we personally trust logit difference (or equivalently logprob difference) the most"; "it's worth implementing many metrics and briefly analysing all of them". — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)
- Heimersheim & Nanda, Section 4.1 makes three points for logit difference:
  - "The metric also is a mostly linear function of the residual stream (unlike probability-based metrics)".
  - It allows "us to see partial effects on the model even if they don't change the rank of the output tokens".
  - "Other metrics (such as probability) judge this component differently, depending on what the baseline was".

  — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)
- Heimersheim & Nanda, Section 4.2, on flaws of the other metrics:
  - Probabilities: "Probabilities are non-linear, in the sense that they track the logits exponentially"; a component "can create a 1 or 40 percentage point probability increase, just depending on what the baseline was".
  - Log-probs: "Once the correct answer becomes the model's top guess, the logprob stops increasing meaningfully".
  - Discrete metrics: "We generally recommend using continuous metrics instead."
  - Raw logits: "somewhat unprincipled because logits have an arbitrary baseline".

  — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)
- Heimersheim & Nanda, Section 4.2, on flaws of logit difference itself: "it may be driven by either getting better at the correct answer or worse at the incorrect answer". "This is particularly concerning because the corrupted model likely puts a high probability on the incorrect answer." There is also a caveat about "any patch that indiscriminately damages the model and gets it closer to uniform". — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)
- Heimersheim & Nanda, Section 5 summary: "try to have at least one metric that is continuous and roughly linear in logits such as logit difference or logprob". "Probability is exponential in logit space, so it overemphasises effects near a threshold and suppresses effects elsewhere." "Logprob can saturate, and cannot control for a patch that boosts both the correct and incorrect answer(s)." — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)
- Nanda's attribution patching blog:
  - Logit difference is "equal to the difference in log prob but also a" "linear-ish" function of the final residual stream, so "neater to analyse".
  - "you should take the logit difference for a binary classification task, and the correct logit/log prob otherwise".
  - "Taking the probability can be highly misleading, because it's an exponential function."

  — [neelnanda.io](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching)
- TransformerLens demo markdown (paraphrased by the extraction tool):
  - Adding a constant to every logit leaves log-probs unchanged, and the difference of two log-probs equals the difference of the two logits, so the constant cancels.
  - The metric isolates the IO-identification capability from other parts of the task.
  - Swapping names controls for token-frequency bias.

  — [Exploratory_Analysis_Demo.ipynb](https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/main/demos/Exploratory_Analysis_Demo.ipynb)
- Wiegreffe et al. §4.3, on multiple choice: logits "are capable of detecting model components which demote particular answer choices" and "measure the direct additive contribution that each model component makes to the residual stream". They also use probits, which put the answer tokens on a normalised 0–1 scale relative to the vocabulary. — [arXiv HTML 2407.15018](https://arxiv.org/html/2407.15018)
- Hanna et al. Appendix H prefer a continuous metric over "0-1 loss/accuracy" because it detects small changes. They call KL "harder to interpret, and less targeted". — [ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)
- ACDC, counter-arguments for KL:
  - Appendix E.1 prefers KL "because the task-specific metric can be over-optimized".
  - Appendix C.3: "the subgraph's logit difference can be both larger and smaller than the model's logit difference".
  - Section 4.1: "The IOI recovery runs were not able to recover negative heads when optimizing for logit difference".

  — [ar5iv 2304.14997](https://ar5iv.labs.arxiv.org/html/2304.14997)
- AtP* footnote 10: logit difference "is linear in the final logits and thus might favor AtP" but is "sensitive to the noise target", which "may not be meaningful if there are multiple plausible completions, such as in IOI". — [arXiv HTML 2403.00745](https://arxiv.org/html/2403.00745)
- Wang et al. (IOI) give no stated reason for preferring logit difference. They report it alongside IO probability. — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)

### Inferences
- Our option-restricted margin keeps the advantages these sources cite for logit difference:
  - It is invariant to a shared shift of all logits, because logsumexp shifts by the same constant.
  - It is close to linear in the logits.
  - It is continuous.
  - Unlike a single wrong option, it does not saturate when the correct option becomes top-1. It keeps growing as wrong-option mass shrinks.
- It shares the Heimersheim & Nanda caveat that it cannot tell "boost correct" apart from "suppress wrong".

### Gaps
- Page numbers were not recorded, because the arXiv HTML has none. Cite by section.

## 4. Who first introduced "logit difference" and "fraction of logit difference recovered"?

### Takeaway
The earliest *named* "logit difference" metric we verified for activation patching is Wang et al. (arXiv Nov 2022, IOI). Vig et al. (2020) already used a log-equivalent probability ratio between two candidate tokens. The explicit normalised "(patched − corrupt)/(clean − corrupt)" form appears in Neel Nanda's TransformerLens Exploratory Analysis Demo and is formalised in Zhang & Nanda (2023). Causal scrubbing (Dec 2022) independently used the same structure on loss ("% loss recovered" between a random baseline and the model). We could not establish a single first citation for "fraction of logit difference recovered".

### Cited Findings
- Vig et al. 2020 measure $y(u) = p(\text{anti})/p(\text{stereo})$, a two-candidate probability ratio (Eq. 1). — [ar5iv 2004.12265](https://ar5iv.labs.arxiv.org/html/2004.12265)
- Wang et al. 2022 (arXiv:2211.00593, Nov 2022) use logit difference IO − S as the main metric and report circuit performance as % of the model's logit difference. — [ar5iv 2211.00593](https://ar5iv.labs.arxiv.org/html/2211.00593)
- Causal scrubbing (Dec 2022) defines 100% as the model's loss and 0% as the loss with labels randomly permuted. — [GreaterWrong](https://www.greaterwrong.com/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)
- The TransformerLens demo defines `normalize_patched_logit_diff` as (patched − corrupted avg)/(clean avg − corrupted avg). — [Exploratory_Analysis_Demo.ipynb](https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/main/demos/Exploratory_Analysis_Demo.ipynb)
- Zhang & Nanda 2023: "we always normalize this by $LD_{cl}(r,r') - LD_*(r,r')$". — [arXiv HTML 2309.16042](https://arxiv.org/html/2309.16042)
- Marks et al. 2024 give the faithfulness ratio without citing a precedent for it. — [arXiv HTML 2403.19647](https://arxiv.org/html/2403.19647)

### Inferences
- For citing precedent:
  - Logit difference as a patching metric: Wang et al. (2023, ICLR).
  - The normalised recovered fraction: Zhang & Nanda (2024, ICLR), which states the normalisation explicitly. Cite Heimersheim & Nanda (2024) for the rationale.
  - Recovered fractions in general: causal scrubbing (Chan et al. 2022) and path patching (Goldowsky-Dill et al. 2023) as conceptual ancestors.
  - The two-candidate log-odds idea: Vig et al. (2020).

### Gaps
- The creation date of the TransformerLens Exploratory Analysis Demo was not verified, and neither was whether it predates the IOI arXiv release (git history not checked). The precise origin of "normalised logit difference" therefore remains unconfirmed.
- Whether an earlier Anthropic or Redwood write-up used "logit difference" before IOI was not checked.

## 5. Multiple-choice settings where the margin is against several wrong options

### Takeaway
We found two primary multiple-choice precedents, and neither uses logsumexp:
- Lieberum et al. (2023, Chinchilla) use the correct letter's logit minus the *mean* logit over A/B/C/D.
- Wiegreffe et al. (2024/2025) use the correct letter's score minus the *max* over the wrong letters.

Hanna et al. (greater-than) use a probability-space set-versus-set margin. Heimersheim & Nanda explicitly allow "incorrect answer(s)" and "multiple-choice answers". Our logsumexp margin is a smooth form of Wiegreffe's max margin; we found no published precedent using logsumexp itself.

### Cited Findings
- Lieberum et al. Section 3.1 compute $\Delta^{net}_{ABCD}(p) = \Delta_{ABCD}(p) - \operatorname{mean}_{ABCD}[\Delta_{ABCD}(p)]$, read at the correct letter. They say they could "subtract the mean logit over the full vocabulary, or the mean logit over the set of possible tokens (i.e. A, B, C, or D)", and chose the latter. Their loss is the negative log-prob of the correct letter over the full vocabulary. — [ar5iv 2307.09458](https://ar5iv.labs.arxiv.org/html/2307.09458)
- Wiegreffe et al., "Answer, Assemble, Ace: Understanding How LMs Answer Multiple Choice Questions" (arXiv:2407.15018):
  - The §4.2 / Fig. 8 "logit difference" "plots the gap between the predicted token and the next-largest of the answer choices", e.g. $sc(A) - \max(sc(B), sc(C), sc(D))$.
  - In activation patching (§4.1) they report the raw letter score (logit or probit) after patching, with no normalisation.
  - The max formula is read from the figure labels, not a displayed equation.

  — [arXiv HTML 2407.15018](https://arxiv.org/html/2407.15018)
- Hanna et al. PD: $\sum_{y>YY} p_y - \sum_{y\le YY} p_y$, which is total correct mass minus total wrong mass over a set of answers. — [ar5iv 2305.00586](https://ar5iv.labs.arxiv.org/html/2305.00586)
- Heimersheim & Nanda §4.1–4.2: logit difference is "The difference between the logit of the correct answer, and the incorrect answer(s)", chosen "by choosing the right logits to compare (e.g. Mary vs John, or multiple-choice answers)". — [arXiv HTML 2404.15255](https://arxiv.org/html/2404.15255)

### Inferences
- Our margin can be rewritten as $m = z_c - \operatorname{logsumexp}_{w} z_w = \log\frac{p'_c}{1 - p'_c}$, where $p'$ is the softmax over the option tokens only. It is therefore the log-odds of the correct option under the option-restricted distribution.
- Relation to the two multiple-choice precedents:
  - Since $\max_w z_w \le \operatorname{logsumexp}_w z_w \le \max_w z_w + \log(K-1)$, our margin is within $\log(K-1)$ of Wiegreffe et al.'s max-margin and lower-bounds it.
  - Unlike Lieberum's mean-centring, it weights the wrong options by their probability, so a wrong option the model barely considers does not dominate.
- With $K = 2$ options our margin reduces exactly to the Wang et al. / Zhang & Nanda logit difference.
- Like Lieberum's and Wiegreffe's metrics, it is invariant to adding a constant to all option logits.

### Gaps
- No paper was found that uses logsumexp, or the option-restricted log-odds, over the wrong options as the patching metric. Other multiple-choice interpretability work was not searched exhaustively (e.g. follow-ups on MMLU letter circuits, or Tulchinskii/Li-style MCQA patching). There may be a precedent we missed.
- Neither multiple-choice paper normalises by the clean − corrupt gap, so the combination "option-restricted margin + normalised recovered fraction" has no single direct precedent in what we read.
