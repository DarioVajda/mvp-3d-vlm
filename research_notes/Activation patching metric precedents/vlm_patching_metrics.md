# Metrics used in activation patching, causal tracing and causal mediation work on vision-language models (VLMs)

Scope note. Our metric, for reference throughout. Per example $i$, the margin is $m = z_{\text{correct}} - \operatorname{logsumexp}_{j \in \text{wrong}} z_j$ over the option-letter logits. The gap is $g_i = m_{\text{geom on},i} - m_{\text{geom off},i}$. The fraction recovered is $\sum_i \operatorname{sign}(g_i)(m_{\text{patched},i} - m_{\text{off},i}) / \sum_i |g_i|$. We patch groups of positions (visual tokens, text tokens, the answer token) layer by layer.

Verification status. Statements marked **[verified in source text]** were read in the paper text during this session: arXiv HTML, a PDF extracted to text, or the ACL Anthology PDF. Statements marked **[abstract only]** come from the arXiv abstract page. Statements marked **[not verified]** are my recollection or a search-engine summary that I could not confirm.

## Q1. What exact metric does each VLM paper use to score a patch or intervention?

### Takeaway
No VLM paper uses our exact metric. Precedents fall into four groups:
- **Normalized recovery of the correct-answer probability.** Palit et al. 2023 is the closest in spirit, but it uses probabilities, not logits.
- **Raw or normalized logit difference.** Golovanevsky et al. (raw), Nikankin et al. (normalized faithfulness), the Spectra library (normalized), and Stöhr et al. 2026 (normalized faithfulness).
- **Relative change in answer probability.** Zhang et al.
- **Accuracy or flip rates.** Neo et al., the AdaptVis paper, Nooralahzadeh et al. 2026, and Cui et al. 2026.

The closest structural match is a 2026 workshop paper (Piórczyński et al.). On multiple-choice VLM questions it defines the margin as the correct option's logit minus the *mean* of the incorrect options' logits. It normalizes recovery as $(M_u - M^{corr})/(M^{clean} - M^{corr})$.

### Cited Findings

**Palit, Pandey, Arora, Liang 2023: "Towards Vision-Language Mechanistic Interpretability: A Causal Tracing Tool for BLIP"** (arXiv 2308.14179; ICCV 2023 workshop CLVL)
- The metric is normalized recovery of the correct-answer probability, computed per (layer $L$, token $T$) state. The paper's Eq. (1), as extracted from the PDF: "ΓL,T = [p(A | patchL,T(E, E∗), Q) − p(A | E∗, Q)] / [p(A | E, Q) − p(A | E∗, Q)]". The authors add: "We expect ΓL,T to be in the range [0, 1], where 0 represents no improvement from complete corruption and 1 represents perfect recovery of the original answer probability." **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- Corruption: "adding noise to all the 577 patch embeddings of the image… we sample a single instance of noise ϵ ∼ N(1, ν)… and multiply ϵ to the embedding for each patch." The noise scale is ν = 5, chosen from a sweep over [0.1, 30]. **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- What is patched: "the output of each individual state (layer L, token T) of the E∗ question encoder run is overwritten with the corresponding state from the clean image embedding run E". The same is repeated for the answer decoder. The patched tokens are **question text tokens**; in BLIP the image enters through cross-attention. Each state is a single layer, not a window. **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- Dataset: COCO-QA, colour split; 200 samples, with 10 noise runs per sample. **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- Venue: "Final version for the 5th Workshop on Closing the Loop Between Vision and Language (CLVL) @ ICCV 2023". **[abstract page]** — [arXiv 2308.14179](https://arxiv.org/abs/2308.14179)

**Neo, Ong, Torr, Geva, Krueger, Barez: "Towards Interpreting Visual Information Processing in Vision-Language Models"** (arXiv 2410.07149; LLaVA-1.5 and LLaVA-Phi; ICLR 2025 venue **[not verified]**)
- Token ablation uses mean ablation of visual tokens: $e_i' = \bar e$ if $i \in S$, and $e_i$ otherwise, where $\bar e$ is averaged over 50,000 ImageNet validation images. The score is the share of initially correct object identifications that become incorrect. It is measured in three ways: generative description, binary polling ("Is there a [o] in this image?"), and VQA (next token after "It is a"). The table column is "Decrease (%)". No formula for the score is given. **[verified in source text, via HTML]** — [arXiv HTML 2410.07149](https://arxiv.org/html/2410.07149)
- Attention knockout sets $M^{\ell+1,j}_{rc} = -\infty$ for all heads. Table 2 reports "relative performance on the correct token being predicted", where "1.00 being no impact and 0.00 being all questions wrong post-ablation". This is an accuracy-type ratio, not a logit metric. **[verified in source text, via HTML]** — [arXiv HTML 2410.07149](https://arxiv.org/html/2410.07149)
- The fetched text says that the Table 1 caption ("A lower percentage indicates a greater impact") is inconsistent with the Figure 2 wording. **[reported by fetch tool, not checked by eye]** — [arXiv HTML 2410.07149](https://arxiv.org/html/2410.07149)

**Golovanevsky, Rudman, Palmer, Singh, Eickhoff: "What Do VLMs NOTICE? A Mechanistic Interpretability Pipeline for Gaussian-Noise-free Text-Image Corruption and Evaluation"** (arXiv 2406.16320; NAACL 2025 venue **[not verified]**)
- The paper uses two metrics:
  - **Restoration probability** for the module-wise (MLP / self-attention / cross-attention × token × layer) maps: $P'(\tau) - P^*(\tau)$, patched minus corrupted probability of the correct token.
  - **Logit difference** for attention heads: $L(\tau, \tau_{inc}) = \text{Logit}(\tau) - \text{Logit}(\tau_{inc})$, scored as $L'(\tau,\tau_{inc}) - L^*(\tau,\tau_{inc})$.

  Neither metric is normalized by the clean-minus-corrupt gap. **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)
- Stated rationale: only that "The most common ways of measuring patching effect are restoration probability and logit difference." **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)
- Corruptions:
  - Semantic Image Pairs (SIP): the two images differ in one semantic attribute, e.g. SVO-Probes, MIT-States, FER-2013.
  - Symmetric Token Replacement (STR): the two multiple-choice options are swapped for two other options of the same token length.
  - Gaussian noise: the baseline. It highlights only the final MLP layers, while SIP highlights the middle layers.

  The paper cites Zhang & Nanda (2024) for Gaussian noise giving "illusory" results. **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)
- Patching the answer-token position in LLaVA gave a maximum average logit difference of only 0.016, so the head analysis patches at the "Assistant:" token instead. **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)

**Basu, Grayson, Morrison, Nushi, Feizi, Massiceti: "Understanding Information Storage and Transfer in Multi-modal Large Language Models"** (arXiv 2406.04236; venue **[not verified]**, possibly NeurIPS 2024)
- MultiModalCausalTrace scores the indirect effect as restored probability minus corrupted probability of the correct output, "similar to [Meng et al.]". The paper defines $P_{clean}(O)$ but does not use it to normalize. **[verified in source text, via HTML; formula rendering partly garbled]** — [arXiv HTML 2406.04236](https://arxiv.org/html/2406.04236)
- Corruption: the constraint token IDs in the question are *replaced* (e.g. "this building" becomes "Taj Mahal") rather than noised. Gaussian-noise tracing on visual tokens "failed to recover causal states" (Appendix C). **[verified in source text, via HTML]** — [arXiv HTML 2406.04236](https://arxiv.org/html/2406.04236)
- Restoration: MLP and self-attention outputs at all positions $k \in [1, M+N]$, which covers visual and text tokens. The layer window is 3 in the main single-constraint results, 1 in the appendices, 6 for multi-constraint questions, and 10 for the standard baseline. **[verified in source text, via HTML]** — [arXiv HTML 2406.04236](https://arxiv.org/html/2406.04236)

**Zhang, Yang, Shutova (attribution [not verified]): "Cross-modal Information Flow in Multimodal Large Language Models"** (arXiv 2411.18620; CVPR 2025 venue **[not verified]**)
- Attention-knockout metric, as stated: "The relative change in probability, pc%, is calculated as" $pc\% = \frac{p_2 - p_1}{p_1} \times 100$. Here $p_1$ is the original probability of the answer word and $p_2$ is the probability after knockout. **[verified in source text, via HTML]** — [arXiv HTML 2411.18620](https://arxiv.org/html/2411.18620)
- Blocked edges:
  - last position → {question, image, last};
  - question → image;
  - question → "related" versus "other" image patches.

  Each knockout is applied in a window of $k = 9$ layers centred on $\ell$, with an ablation over $k \in \{1,3,5,7,9,11,15\}$. Samples are correctly predicted GQA items, at most 1,000 per task type. **[verified in source text, via HTML]** — [arXiv HTML 2411.18620](https://arxiv.org/html/2411.18620)
- The logit-lens analysis tracks the softmax probability of the answer word per layer. The image-token removal experiment reports accuracy. **[verified in source text, via HTML]** — [arXiv HTML 2411.18620](https://arxiv.org/html/2411.18620)

**Nikankin, Arad, Gandelsman, Belinkov: "Same Task, Different Circuits: Disentangling Modality-Specific Mechanisms in VLMs"** (arXiv 2506.09047; venue **[not verified]**)
- Component scores use attribution patching with integrated gradients ($k = 5$), applied to the logit difference $\text{LD}(r, r')$ between the correct answer $r$ and the counterfactual answer $r'$. The score is in absolute value: $E(u,p,p') = |(a_{u,p'} - a_{u,p}) \tfrac{1}{k}\sum_i \partial \text{LD}/\partial a_{u,p}|$. **[verified in source text, via HTML]** — [arXiv HTML 2506.09047](https://arxiv.org/html/2506.09047)
- Faithfulness, Eq. 2, is a **mean of per-example normalized logit differences**:

  $$F(c,T) = \frac{1}{|T|}\sum \frac{\text{LD}(r,r' \mid do(\forall u\notin c: a_{u,p}=a_{u,p'})) - \text{LD}_M(r,r')}{\text{LD}(r,r') - \text{LD}_M(r,r')}$$

  Here $\text{LD}_M$ is the logit difference with all components ablated. The reported circuit is the smallest one with faithfulness above 80%. **[verified in source text, via HTML]** — [arXiv HTML 2506.09047](https://arxiv.org/html/2506.09047)
- The "back-patching" experiment writes visual-token activations from later layers into earlier layers. It is scored by **accuracy**: a 4.6% average absolute gain, closing about 32% of the gap between visual and textual prompts. **[verified in source text, via HTML]** — [arXiv HTML 2506.09047](https://arxiv.org/html/2506.09047)

**"Why Is Spatial Reasoning Hard for VLMs? An Attention Mechanism Perspective on Focus Areas" (AdaptVis)** (arXiv 2503.01773; ICML 2025 per keyword only **[not verified]**)
- The paper does no activation patching. Its interventions rescale the image-token attention logits of the final input token by a factor α in all layers and heads (ScalingVis), or choose α adaptively from the output-probability confidence (AdaptVis). Results are scored by accuracy, pair accuracy and set accuracy on WhatsUp, and by exact match and F1 on VSR. Diagnostics include:
  - the image-to-text attention ratio from the first generated token, with text getting about 9× more attention;
  - the cosine similarity between attention and YOLO object-box masks, with the AUROC of that similarity against correctness.

  **[verified in source text, via HTML]** — [arXiv HTML 2503.01773](https://arxiv.org/html/2503.01773)

**Piórczyński, Masarczyk, Sójka, Cygert, Twardowski 2026: "On the Limits of Representation-Based Test-Time Adaptation for Multimodal LLMs"** (arXiv 2610.19892; VLM4RWD workshop). This is the closest match to our margin.
- Margin: "the logit of the correct option minus the mean logit of the incorrect ones", using option-letter logits at the answer position. Recovery share is $(M_u - M^{corr})/(M^{clean} - M^{corr})$. **[verified in source text via HTML (Appendix D), as reported by the fetch tool]** — [arXiv HTML 2610.19892](https://arxiv.org/html/2610.19892)
- What is patched: one vision-encoder sub-module (the attention or MLP branch of one block), at all tokens, with clean-image activations. Models: InternVL3-2B, Qwen2.5-VL-3B and Ovis2-4B, on RealWorldQA multiple-choice questions under 15 corruptions at severity 5. **[verified in source text, via HTML]** — [arXiv HTML 2610.19892](https://arxiv.org/html/2610.19892)

**Stöhr, Kniesel, Ropinski 2026: "Projective Steering of In Situ-Identified Attention Heads Improves Directional Relation Prediction in Vision-Language Models"** (arXiv 2611.38708). This is spatial left/right and above/below work.
- Per-head activation patching produces a "recovery score", but the fetched text does not define it. Faithfulness uses the per-sample logit difference $F$ and is a **ratio of means**:

  $$\text{Faithfulness}(H) = \frac{\frac1N\sum_i (F_H(x_i) - F_\emptyset(x_i))}{\frac1N\sum_i (F_M(x_i) - F_\emptyset(x_i))}$$

  **[verified in source text, via HTML, first 100k characters]** — [arXiv HTML 2611.38708](https://arxiv.org/html/2611.38708v1)
- Corrupted input: the same question on an image with the two objects' positions swapped, so the answer flips. Only pairs answered correctly on both runs are kept. Vision-encoder heads showed recovery ≈ 0; the important heads were in the LM decoder. Models: Ministral3-3B, Gemma3-4B and InternVL3.5-4B, on 2D Shapes, 3D Objects and WhatsUp. **[verified in source text, via HTML]** — [arXiv HTML 2611.38708](https://arxiv.org/html/2611.38708v1)

**Neo, Zheng, Lam, Ong 2026: "Spectra: A Mechanistic Interpretability Library for Vision-Language Models"** (ACL 2026 System Demonstrations, pp. 794–803)
- The demo uses a CountBench pair (2 vs 7 children) and patches the residual stream at each of 36 layers independently, under three conditions: image-only, text-only, and last 16 or 32 image tokens. The metric is quoted as "the logit difference ∆ℓ = logit(source count) − logit(target count) at the final sequence position, normalized by dividing by the clean logit difference (target run with no patching) so that 0 indicates no effect and 1 indicates full recovery of the source answer." **[verified in source text, PDF extracted]** — [ACL Anthology 2026.acl-demo.78](https://aclanthology.org/2026.acl-demo.78.pdf)
- Results: image-only patching gives near-full recovery in early layers and declines from layer 15 onward. Text-only patching shows the inverse, with a crossover around layers 15–25. Patching the last 16 or 32 image tokens has a near-zero effect. The paper lists Qwen2.5-VL, Qwen3-VL, LLaVA 1.5 and SmolVLM as supported; I did not confirm which 36-layer model was used in this demo. **[verified in source text]** — [ACL Anthology 2026.acl-demo.78](https://aclanthology.org/2026.acl-demo.78.pdf)

**Nooralahzadeh, Rohanian, Zhang, Fürst, Stockinger 2026: "Arbitration Failure, Not Perceptual Blindness"** (arXiv 2604.09364)
- Hidden states are patched from the standard-image run into the counterfactual-image run, at one layer per model (the "MAC" layer). Results are scored by **flip rate**, the share of outputs that flip from the visual answer to the prior answer:
  - full-sequence patching flips 60–84%;
  - last-token patching leaves 90–98% unchanged;
  - text-only patching flips 0–2%.

  "Retention" is the image-only flip count divided by the full-sequence flip count. The logit gap (maximum visual-token logit minus maximum prior-token logit) is used for the layer diagnostic, not as the patching outcome. **[verified in source text, via HTML]** — [arXiv HTML 2604.09364](https://arxiv.org/html/2604.09364v1)

**Cui et al. 2026: "Where Do Vision-Language Models Get Left and Right? Position-Code Counterfactuals in Qwen2.5-VL, Qwen3-VL and InternVL3"** (arXiv 2611.14060)
- The score is agreement with the flipped-image answer. Mirroring ViT width position codes "reproduces the flipped-image answer on 84.3-93.2% of CV-Bench left-right questions". The effect sits in the global-attention ViT blocks of Qwen2.5-VL-7B. Mirroring LLM-side position IDs or token order changes few answers. **[abstract only]** — [arXiv 2611.14060](https://arxiv.org/abs/2611.14060)

**Du et al. 2026: "Interpreting DeepStack-Style Vision-Language Models: Do Input or Deeper-Layer Visual Tokens Drive Answers?"** (arXiv 2611.25713; Qwen3-VL-8B/32B)
- Interventions: conflicting colour between the input visual tokens and the deeper injected visual tokens, desaturation, degrade-then-restore, and zeroing one entry. Results are scored by accuracy (percentage points) and by the relative scores of the two colours. Relevant to us because Qwen3-VL injects visual features at several depths. **[abstract only]** — [arXiv 2611.25713](https://arxiv.org/abs/2611.25713)

### Inferences
- Our $m = z_c - \operatorname{logsumexp}_{j \neq c} z_j$ equals $\log\frac{p_c}{1-p_c}$ under a softmax restricted to the option letters. It is a per-example log-odds that generalizes the two-option logit difference (Golovanevsky, Nikankin, Stöhr, Spectra) to K options. Piórczyński et al. 2026 instead use the *mean* of the wrong-option logits. That version is not a log-probability quantity, and it does not reduce to the two-option logit difference when one wrong option dominates.
- The normalized $(\text{patched} - \text{corrupt})/(\text{clean} - \text{corrupt})$ form has precedents:
  - Palit 2023 (probability, per layer and token);
  - Nikankin 2025 (logit difference, circuit faithfulness, with the all-ablated baseline as "corrupt");
  - Piórczyński 2026 (option margin);
  - Spectra 2026 (logit difference, although it is described as divided by the "clean" logit difference only);
  - Stöhr 2026 (logit difference faithfulness).

  None of these uses a geometry-on/off contrast. The closest analogues are "clean versus corrupted image" (Piórczyński, Golovanevsky SIP, Stöhr's swapped-position image).
- In direction (writing on-run activations into the off-run and measuring recovery), our design matches the Palit, Basu, Spectra and Piórczyński "denoising/restoration" setups.

### Gaps
- I found no VLM paper that uses logsumexp over the wrong options as its margin.
- I did not verify the Stöhr et al. per-head "recovery score" formula; it is in the unread part of the HTML.
- I could not read the venue of Neo et al., Golovanevsky et al., Zhang et al. or Nikankin et al. in source text. The guesses above (ICLR 2025, NAACL 2025, CVPR 2025) are unverified.
- Zhang et al.'s author list was not shown in the fetched text.

## Q2. How do they aggregate across examples (mean of ratios versus ratio of sums), and what intervals and resampling unit do they use?

### Takeaway
Most VLM patching papers report plain means with no intervals. Where normalization is explicit, papers do it two ways:
- **Per example, then averaged (mean of ratios):** Nikankin's faithfulness, and implicitly Palit's per-example Γ heatmaps averaged over 200 samples.
- **Ratio of means:** Stöhr et al. 2026 faithfulness.

The only bootstrap I found resamples prompts (Nikankin, 1,000 iterations), and only for accuracy. Our sign-oriented ratio of sums with examples as the resampling unit has partial precedent: Stöhr uses the ratio-of-means form, but no paper uses the sign orientation.

### Cited Findings
- Palit et al. plot $\Gamma_{L,T}$ for single examples averaged over 10 noise runs, and as "the average effects across 200 samples". Equation (2) averages Γ over all layer–token pairs as a function of ν. No intervals are given. **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- Nikankin et al.: faithfulness is $\frac{1}{|T|}\sum$ of per-example normalized logit differences (a mean of ratios). Attribution scores are averaged across prompts. Faithfulness is evaluated on a held-out 25% of prompts, with the other 75% used for discovery. Back-patching significance uses "bootstrap resampling with 1000 iterations": the lower bound of the patched accuracy must exceed the baseline. **[verified in source text, via HTML]** — [arXiv HTML 2506.09047](https://arxiv.org/html/2506.09047)
- Stöhr et al. 2026: faithfulness is a ratio of means of $(F_H - F_\emptyset)$ over $(F_M - F_\emptyset)$. Recovery is averaged over datasets per model, task and axis. No intervals are reported for patching; five seeds are used only for steering. **[verified in source text, via HTML]** — [arXiv HTML 2611.38708](https://arxiv.org/html/2611.38708v1)
- Golovanevsky et al. use 500 samples per task, balanced 250/250 between correct-option-first and correct-option-second. They report averages and pick "universal" heads at 2 SD above the average. They give no error bars and do not say whether normalized ratios are averaged per example. **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)
- Piórczyński et al. average the recovery ratio over 100 images per corruption, with no intervals or bootstrap. They warn of "noisier rows for corruptions with a small gap (brightness)". **[verified in source text, via HTML]** — [arXiv HTML 2610.19892](https://arxiv.org/html/2610.19892)
- Nooralahzadeh et al. report counts over 100 samples per model, with no intervals. Retention ratios above 100% are attributed to sampling variance. The authors note "extending to larger sample sizes would strengthen statistical confidence." **[verified in source text, via HTML]** — [arXiv HTML 2604.09364](https://arxiv.org/html/2604.09364v1)
- Neo et al., Zhang et al., Basu et al. and the AdaptVis paper report point estimates with no intervals. Zhang et al. do not state how per-example $pc\%$ is aggregated. **[verified in source text, via HTML]** — [Neo](https://arxiv.org/html/2410.07149), [Zhang](https://arxiv.org/html/2411.18620), [Basu](https://arxiv.org/html/2406.04236), [AdaptVis](https://arxiv.org/html/2503.01773)
- Spectra reports a single image pair, so it does no aggregation. **[verified in source text]** — [ACL Anthology 2026.acl-demo.78](https://aclanthology.org/2026.acl-demo.78.pdf)

### Inferences
- The small-gap instability that Piórczyński et al. report is the failure mode a ratio of sums avoids. A mean of per-example ratios lets examples with $|g_i| \approx 0$ dominate; a ratio of sums weights each example by $|g_i|$. Our $\operatorname{sign}(g_i)$ orientation is a further step with no precedent I found. It counts an example whose geometry hurts ($g_i < 0$) as recovered when patching moves the margin back down.
- Filtering to examples answered correctly on both runs (Stöhr) or to correctly predicted samples (Zhang, Golovanevsky) is the common alternative to handling small or negative gaps. We do not filter; we orient by sign.
- A bootstrap over examples, resampling questions or scenes, would go beyond every VLM precedent found. Nikankin's prompt-level bootstrap is the closest.

### Gaps
- For Palit, Golovanevsky and Zhang, the source text does not make explicit whether the per-example ratio or difference is averaged, or whether a ratio of averages is taken.
- I found no VLM paper that clusters its resampling unit by image or scene when several questions share an image.

## Q3. What reasons do they give for their choice of metric?

### Takeaway
VLM papers give little justification. Most adopt the metric of Meng et al. (ROME), Geva et al. 2023, or "the most common ways". The substantive reasoning in the VLM papers concerns the *corruption*: Gaussian noise is off-distribution and unreliable for images. Arguments for logit difference over probability come from LLM methodology papers, which these VLM papers cite.

### Cited Findings
- Palit: Γ is normalized so that "0 represents no improvement from complete corruption and 1 represents perfect recovery of the original answer probability". ν is chosen to avoid noise so small "that patching becomes trivial" or so large that "restoration becomes impossible". **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- Golovanevsky: "The most common ways of measuring patching effect are restoration probability and logit difference." The main methodological argument is against Gaussian noise; the paper cites Zhang & Nanda for "illusory" results. **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)
- Basu: they follow Meng et al. Gaussian corruption failed in MLLMs because too many token embeddings must be perturbed, which motivated token-ID replacement. **[verified in source text, via HTML]** — [arXiv HTML 2406.04236](https://arxiv.org/html/2406.04236)
- Zhang: a large drop after blocking an edge "suggests that there exists functionally important information transfer". The method is adapted from Geva et al. (2023). **[verified in source text, via HTML]** — [arXiv HTML 2411.18620](https://arxiv.org/html/2411.18620)
- Neo: mean ablation is used "to preserve the norm of the image token and keep them in-distribution". **[verified in source text, via HTML]** — [arXiv HTML 2410.07149](https://arxiv.org/html/2410.07149)
- Piórczyński: the clean activation is the best possible correction, so the recovery share is an upper bound for adaptation confined to that sub-module. They also caution that a sub-module carrying most of a block's output norm can appear to restore the whole gap without being specifically responsible. **[verified in source text, via HTML]** — [arXiv HTML 2610.19892](https://arxiv.org/html/2610.19892)
- Nooralahzadeh: full-sequence patching is used because "visual information spreads across many image tokens instead of being focused at a single position". **[verified in source text, via HTML]** — [arXiv HTML 2604.09364](https://arxiv.org/html/2604.09364v1)
- Spectra: patching the last 16 or 32 image tokens has a near-zero effect, "suggesting the count signal is distributed broadly across image tokens". **[verified in source text]** — [ACL Anthology 2026.acl-demo.78](https://aclanthology.org/2026.acl-demo.78.pdf)

### Inferences
- A justification for a log-odds or logit-difference metric in our setting would have to rest on the LLM methodology literature, not on VLM precedent. Zhang & Nanda 2024, "Towards Best Practices of Activation Patching" ([arXiv 2309.16042](https://arxiv.org/abs/2309.16042)), and Heimersheim & Nanda 2024, "How to use and interpret activation patching" ([arXiv 2404.15255](https://arxiv.org/abs/2404.15255)), are the usual sources. **[content not re-fetched in this session; my recollection is that both recommend logit difference over probability because probability saturates and hides negative contributions. Verify before citing.]**

### Gaps
- No VLM paper I read argues for logit-based over probability-based recovery specifically in the multimodal setting.

## Q4. Which papers patch visual tokens versus text tokens layer by layer, closest in design to ours?

### Takeaway
The closest designs patch groups of positions (image tokens versus text tokens) at each layer and read out a normalized logit metric: **Spectra (Neo et al. 2026)**, with image-only versus text-only residual patching per layer and normalized logit difference. Zhang et al. use attention knockout by position group and layer window, with a probability metric. Nikankin et al. split positions into data (image), query (text) and generation (last token), and sum attribution per position group and layer. That three-way split is very close to our visual / text / answer groups.

### Cited Findings
- **Spectra:** residual stream patched at each of 36 layers independently. The conditions are image-only, text-only, and last-k image tokens, scored by normalized logit difference. There is a crossover at layers 15–25. **[verified in source text]** — [ACL Anthology 2026.acl-demo.78](https://aclanthology.org/2026.acl-demo.78.pdf)
- **Nikankin et al.:** positions are "data (image tokens for visual prompts…), query (the task question), and generation (the last token)". Figure 3 sums the patching effect over components per position and layer. **[verified in source text, via HTML]** — [arXiv HTML 2506.09047](https://arxiv.org/html/2506.09047)
- **Zhang et al.:** knockout by position group (image, question, last) in 9-layer windows. They find image→question flow in lower layers and question→last flow in middle layers. Scored by relative change in probability. **[verified in source text, via HTML (mechanism); the layer finding is from the paper's framing as fetched]** — [arXiv HTML 2411.18620](https://arxiv.org/html/2411.18620)
- **Basu et al.:** restoration at all positions, visual and text, per layer with windows of 1 to 10. **[verified in source text, via HTML]** — [arXiv HTML 2406.04236](https://arxiv.org/html/2406.04236)
- **Palit et al.:** per (layer, token) over question-text tokens in BLIP's encoder and decoder. It does not patch image-patch tokens inside the LM. **[verified in source text]** — [arXiv PDF 2308.14179](https://arxiv.org/pdf/2308.14179)
- **Golovanevsky et al.:** a token × layer × module grid over text positions; they do not patch individual image-patch tokens. **[verified in source text, via HTML]** — [arXiv HTML 2406.16320](https://arxiv.org/html/2406.16320)
- **Nooralahzadeh et al.:** full-sequence, image-only, text-only and last-token patching, but at a single layer per model, not swept. **[verified in source text, via HTML]** — [arXiv HTML 2604.09364](https://arxiv.org/html/2604.09364v1)
- **Neo et al.:** knockout from object tokens, non-object visual tokens and the last visual row to the last token, in 10-layer windows. **[verified in source text, via HTML]** — [arXiv HTML 2410.07149](https://arxiv.org/html/2410.07149)
- **Spatial work:**
  - Stöhr et al. 2026 patch attention heads (all positions) for left/right and above/below.
  - Cui et al. 2026 mirror ViT position codes versus LLM position IDs for left/right.
  - Du et al. 2026 separate input visual tokens from DeepStack deeper-layer visual tokens in Qwen3-VL.

  None of these is a layer-by-layer token-group sweep with a margin metric. **[verified via HTML / abstract only, as marked above]** — [Stöhr](https://arxiv.org/html/2611.38708v1), [Cui](https://arxiv.org/abs/2611.14060), [Du](https://arxiv.org/abs/2611.25713)

### Inferences
- The visual-versus-text crossover across depth (Spectra; Zhang et al.'s image→question then question→last flow) is the established qualitative pattern against which our per-layer visual / text / answer-token curves can be compared.
- Both Spectra and Nooralahzadeh et al. found that patching a few positions (the last token, or the last k image tokens) has little effect. Group-level patching of all visual tokens, as we do, is consistent with that literature.
- I found no VLM paper that patches a *fused geometry stream* (3D features) as the intervention variable. Our on/off contrast is novel; the nearest analogues are clean/corrupted image pairs.

### Gaps
- I searched but did not find a VLM patching paper on egocentric versus allocentric or perspective-taking representations. "Seeing from Another Perspective" (All-Angles Bench) appears to be a benchmark, not an interpretability paper. **[not verified; not fetched]**
- The "Investigating Spatial Attention Bias in VLMs" paper ([arXiv 2512.18231](https://arxiv.org/html/2512.18231v1)) appeared in search results only as *proposing* activation patching as future work. **[search snippet only]**
