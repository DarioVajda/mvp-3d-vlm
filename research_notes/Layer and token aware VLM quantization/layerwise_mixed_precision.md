# Layer-wise / mixed-precision quantization of VLMs (and the LLM-only and hybrid-recurrent precedents)

Scope note. Research done 2026-11-26 with about 18 search/fetch calls. "Verified" below means the claim was read on the arXiv abstract page or in a search-result excerpt from the primary source during this session. Abstract pages often lack bit-width tables, hardware and the prefill/decode split, so many numeric details are listed as gaps. Items marked **[not verified this session]** come from prior knowledge or secondary summaries and must be checked before citing. Many 2026 preprints have no peer-reviewed venue yet. Model names such as "Qwen3.8-27B" and "Qwen3.6-35B" are copied exactly from the papers.

Target context for relevance: a ~2B hybrid VLM (24 layers, Gated DeltaNet with full attention every 4th layer), ~9,600 visual tokens out of ~9,800 per prompt, short answers. Prefill dominates the cost.

---

## Q1. Which papers give VLM/MLLM decoders layer-dependent or sensitivity-dependent bit widths, and which LLM-only methods are the standard precedents?

### Takeaway
Only a few VLM papers allocate bits **per layer**. The clearest is LUQ (TMLR 2026), which ranks layers by activation entropy and pushes the low-entropy layers below 4 bits. Q-VLM (NeurIPS 2024) uses entropy to partition blocks for a cross-layer-aware rounding search, but it does not assign a different bit width to each layer. Most other VLM PTQ methods (MBQ, VLMQ, the CVPR 2026 token-level method) use one bit width everywhere and spend their sensitivity budget on **re-weighting tokens or modalities inside the calibration loss**. The LLM-only precedents are gradient/Taylor layer allocation (LLM-MQ), group-level salience allocation (SliM-LLM), sensitivity-weighted non-uniform quantization (SqueezeLLM), and layer ordering by how much a layer changes its input (Layer-Wise Quantization, arXiv 2406.17415).

### Cited Findings
**VLM / MLLM methods with layer- or block-dependent precision**
- **LUQ: Layerwise Ultra-Low Bit Quantization for MLLMs** (Bhatnagar, Xu, Tan, Ahuja). arXiv 2509.23729, first posted Sep 2025, v3 Jun 2026, published in **TMLR 2026**. Argues that multimodal tokens and their intermediate activations have higher entropy than text tokens, so MLLMs tolerate ultra-low bits less well. Uses **each layer's output-activation entropy** as a proxy for that layer's "functional complexity" and applies sub-4-bit quantization only to the layers that "encode simpler, more compressible functions" (inter-layer mixed precision). Calibrates on mixed image and text tokens. Models: LLaVA-1.5 and Qwen-2.5-VL, evaluated on 9 VQA benchmarks. **40% less memory than 4-bit for LLaVA-1.5 and 31% less for Qwen-2.5-VL, with <10% degradation on MME.** — [arXiv 2509.23729](https://arxiv.org/abs/2509.23729)
- **Q-VLM: Post-training Quantization for Large VLMs** (Changyuan Wang et al.). **NeurIPS 2024**, arXiv 2410.08119. Uses **activation entropy as a proxy to partition blocks**, which captures cross-layer dependency in the rounding search instead of minimizing each layer's error on its own. Reports W4A4 results and, for a **4-bit LLaVA 13B, 2.78x memory compression and 1.44x faster generation**. — [arXiv 2410.08119](https://arxiv.org/abs/2410.08119); [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/cffbaf4f47546ece96bb42c0edda40ee-Paper-Conference.pdf)
- **MODE: Modality-Decomposed Expert-Level Mixed-Precision Quantization for MoE MLLMs.** arXiv 2606.17118 (2026). Allocates mixed precision per **expert**, not per layer. Only the title and search snippet were seen. — [arXiv 2606.17118](https://arxiv.org/html/2606.17118v1)
- **VEQ: Modality-Adaptive Quantization for MoE VLMs.** arXiv 2602.01037 (2026). Only the title was seen. — [arXiv 2602.01037](https://arxiv.org/pdf/2602.01037)
- **Bi-VLM: Pushing Ultra-Low Precision PTQ Boundaries in VLMs.** arXiv 2509.18763. Only the title was seen; component-level details were not extracted. — [arXiv 2509.18763](https://arxiv.org/pdf/2509.18763)
- **MoPEQ** (mixed-precision quantized experts for VLM MoE, arXiv 2509.02512) **[not verified this session]**.

**VLM methods that use sensitivity to re-weight the calibration loss rather than change bit widths**
- **MBQ: Modality-Balanced Quantization for Large VLMs** (Shiyao Li et al., Tsinghua NICS). **CVPR 2025**, arXiv 2412.19509. Uses **gradients of the SFT loss with respect to vision and language tokens** as sensitivity indicators and weights the reconstruction loss by modality during calibration. Reports accuracy gains of up to **4.4% (W3) and 11.6% (W4A8)** over SOTA baselines on 7B to 70B VLMs. The paper analyses layer 13 of LLaVA-onevision-7B and finds that language tokens are more sensitive than vision tokens. Code: github.com/thu-nics/MBQ. — [arXiv 2412.19509](https://arxiv.org/abs/2412.19509v2); [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Li_MBQ_Modality-Balanced_Quantization_for_Large_Vision-Language_Models_CVPR_2025_paper.html)
- **VLMQ: Efficient PTQ for Large VLMs via Hessian Augmentation** (Xue et al.). Weights the reconstruction error with a **gradient-based token-importance factor** (a Hessian augmentation). Reports that text tokens usually have much larger gradients and that randomly down-weighting half of the vision tokens *improved* quantization. Reports up to +1.01% over baselines at INT3 on Qwen2.5-VL-7B. **ID conflict:** one search result labels arXiv 2508.03351 as "SalQ-VLM: Fine-Grained Saliency-Guided Quantization for VLMs", while a reference list attaches the VLMQ title to the same ID. Check before citing. — [arXiv 2508.03351](https://arxiv.org/pdf/2508.03351); [Lacuna index entry](https://lacuna.tiptreesystems.com/work/vlmq-efficient-post-training-quantization-for-large-vision-language-models-via/wrk_d911c79d592fd3febd69dbe6b1976f99)
- **Fine-Grained PTQ for Large VLMs with Quantization-Aware Integrated Gradients** (Xiang et al.). **CVPR 2026**, arXiv 2603.17809. Argues that earlier methods treat all tokens of a modality as equally sensitive. Scores individual tokens with quantization-aware integrated gradients and shows token sensitivity differing between layer 1 and layer 16. — [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiang_Fine-Grained_Post-Training_Quantization_for_Large_Vision_Language_Models_with_Quantization-Aware_CVPR_2026_paper.pdf); [arXiv 2603.17809](https://arxiv.org/pdf/2603.17809)

**LLM-only precedents**
- **LLM-MQ: Mixed-precision Quantization for Efficient LLM Deployment** (Li, Ning et al., Tsinghua NICS). NeurIPS 2023 workshop **[venue not verified this session]**. Uses a **first-order Taylor approximation of the output loss (gradient-based sensitivity)** to choose **2, 3 or 4 bits per layer** under a memory budget, solved as an integer program. It also keeps a small fraction of sensitive weights in full precision. — [Semantic Scholar](https://www.semanticscholar.org/paper/LLM-MQ:-Mixed-precision-Quantization-for-Ef%EF%AC%81cient-Li-Ning/60a6600258b48c07d60dce4e630dfa9f3cf3b3f7); [PDF](https://nicsefc.ee.tsinghua.edu.cn//nics_file/pdf/5c805adc-b555-499f-9882-5ca35ce674b5.pdf)
- **SliM-LLM** (arXiv 2405.14917; ICML 2025 **[venue not verified this session]**). Mixed precision at **group level**. Salience comes from weight magnitude times input activation, bits are allocated to minimize the KL divergence between full-precision and quantized layer outputs, and GPTQ (inverse-Hessian) error compensation runs underneath. A survey instead describes its sensitivity as Hessian-based; the two descriptions conflict. — [Mixed-precision survey, arXiv 2510.16805 / ACM CSUR](https://arxiv.org/pdf/2510.16805)
- **SqueezeLLM** (arXiv 2306.07629; ICML 2024 **[not verified this session]**). Sensitivity-weighted k-means non-uniform quantization that minimizes perturbation of the final loss, plus a dense-and-sparse split. The Fisher-information weighting comes from prior knowledge and was **not confirmed** this session. — [survey arXiv 2510.16805](https://arxiv.org/pdf/2510.16805)
- **Layer-Wise Quantization: A Pragmatic and Effective Method for Quantizing LLMs Beyond Integer Bit-Levels** (Dumitru, Yadav, Maheshwary, Clotan, Madhusudhan, Surdeanu). arXiv 2406.17415 (2024). Gives different layers different bit levels using two orderings: (1) **how much a layer's output embedding differs from its input** (more change means more important; the cosine-similarity form is from prior knowledge and not on the abstract page), and (2) **the number of outlier weights**. Performance stays close to the original until **25–50% of layers** are moved to the lower precision with this ordering, against **5–10%** with no ordering. Works better on larger, deeper models. Code: github.com/RazvanDu/LayerwiseQuant. — [arXiv 2406.17415](https://arxiv.org/abs/2406.17415)
- Other layer- or channel-level allocators seen in search results only: **APTQ** (Hessian-trace-based layer allocation), **MixLLM** (arXiv 2412.14590, allocates per output channel), **CoopQ** (arXiv 2509.15455, layer-wise), **MixQuant** (arXiv 2607.23047, argues that a layer's sensitivity depends on the bit widths chosen for upstream layers), the **data-free dual-sensitivity layer-wise MPQ** (arXiv 2603.17354), **SFMP** (arXiv 2602.01027), and **Channel-wise MPQ** (arXiv 2410.13056). — [search result list: arXiv 2607.23047](https://arxiv.org/html/2607.23047v1); [arXiv 2603.17354](https://arxiv.org/pdf/2603.17354); [arXiv 2412.14590](https://arxiv.org/html/2412.14590); [arXiv 2602.01027](https://arxiv.org/html/2602.01027v1); [arXiv 2410.13056](https://arxiv.org/pdf/2410.13056)
- Survey: **"Mixed-Precision Quantization for Language Models: Techniques and Prospects"**, ACM Computing Surveys (DOI 10.1145/3848510), arXiv 2510.16805. — [ACM](https://dl.acm.org/doi/10.1145/3848510)

### Inferences
- In the VLM literature, sensitivity mostly sets **calibration-loss weights** (by modality or token), not bit widths. Layer-wise bit allocation for VLMs is still thin: LUQ is the main example, with Q-VLM partly there.
- The LLM-only results (Layer-Wise Quantization: 25–50% of layers can drop precision when chosen by an importance ordering; MixQuant: sensitivity depends on upstream bit choices) suggest that a simple layer ranking captures most of the gain, but a greedy search that accounts for upstream choices is more robust than scoring each layer once.

### Gaps
- LUQ's exact entropy metric, bit-width map, whether activations are quantized, and its baselines are not on the abstract page. The full paper is needed.
- No VLM paper found that tests layer-wise mixed precision on a **hybrid recurrent** decoder.
- SqueezeLLM's Fisher basis, SliM-LLM's exact sensitivity measure, and the venues of LLM-MQ and SliM-LLM were not confirmed against primary sources.
- QSLAW (quantization-aware scale learning for MLLMs, ACM MM 2024, arXiv 2408.03735) **[not verified this session]**. Its components and results were not checked.

---

## Q2. Do any methods treat the vision encoder, projector and language decoder at different precisions, and what do they report on accuracy and speed?

### Takeaway
None of the verified sources documents a clean per-component precision map (for example, ViT at W8 and LLM at W4). MQuant and MBQ separate the two **modalities of tokens inside the LLM** (separate scales or separate loss weights), not the model's components. P4Q co-designs token pruning with quantization and reports the largest end-to-end speedup (2.8x on LLaVA-NeXT), most of which likely comes from pruning visual tokens.

### Cited Findings
- **MQuant: Full Static Quantization of MLLMs** (Yu, Zhou, Yang et al.). **ACM MM 2025**, arXiv 2502.00425. Its techniques:
  - **Modality-Specific Static Quantization**: separate static activation scales for visual and text tokens.
  - **Attention-Invariant Flexible Switching**: reorders tokens so that per-token dynamic scales are not needed while causal attention is preserved.
  - **Rotation Magnitude Suppression**: reduces the weight outliers that online Hadamard rotations introduce.

  At **W4A8** it reports **<1% accuracy degradation** on five MLLMs (including Qwen-VL, MiniCPM-V and CogVLM2) and **up to 30% lower inference latency**. The abstract does not split prefill from decode, give hardware, or say whether the ViT is quantized. — [arXiv 2502.00425](https://arxiv.org/abs/2502.00425)
- **MBQ** separates vision and language tokens only through loss weights. It uses existing open-source kernels for W4A16, W4A8 and W8A8 and its own **fused W3A16 dequant+GEMV kernel**, which gives a **1.4x decoding speedup** over FP16 on LLaVA-onevision-7B on an **RTX 4090**. — [arXiv 2412.19509](https://arxiv.org/abs/2412.19509v2)
- **P4Q: Co-designing Token Pruning and Quantization for VLM Acceleration** (Jing, Shang, Zhang, Xiao, Wang). arXiv 2609.34867, Sep 2026, preprint. It has two parts:
  - **Quantization-aware visual token selection**: fake-quantizes copies of the projector outputs and selects tokens from statistics of those low-bit features.
  - **Pruning-aware calibration**: calibrates on the distribution of the retained tokens, because calibrating on dense sequences mismatches the shorter sequences the pruned model actually runs.

  Reports an average **2.8x end-to-end speedup on LLaVA-NeXT** across eight test sets, with accuracy "comparable" to the unpruned model. The abstract gives no bit widths, per-component precision or hardware. — [arXiv 2609.34867](https://arxiv.org/abs/2609.34867)
- **Q-VLM**: 1.44x faster generation and 2.78x memory compression at 4 bits on LLaVA-13B (see Q1). — [arXiv 2410.08119](https://arxiv.org/abs/2410.08119)
- **LUQ**: calibrating on mixed multimodal data matters at ultra-low bits. It reports memory savings only, no latency. — [arXiv 2509.23729](https://arxiv.org/abs/2509.23729)

### Inferences
- For a prompt with ~9,600 visual tokens, P4Q's result suggests that **token reduction combined with quantization calibrated on the pruned token stream** gives far more speed than precision changes alone. Its observation that calibrating on dense sequences mismatches a pruned model applies directly if visual tokens are pruned in later layers.
- MQuant's separate static scales per modality matter for prefill-heavy inputs: per-token dynamic activation scaling over about 10k tokens is overhead, and static W4A8 avoids it.

### Gaps
- The precision of the ViT and projector in MQuant, MBQ, Q-VLM, P4Q and QSLAW (most of these papers appear to quantize only the LLM, but this was not verified).
- Prefill versus decode breakdown and hardware for MQuant's 30% and P4Q's 2.8x.
- **No video-LLM-specific PTQ paper** with layer- or frame-aware sensitivity was found. The search turned up only image-VLM methods and a token-dropping (not quantization) video method, ESSENCE (arXiv 2611.26933), which drops visual tokens after layer $\ell^* = \mathrm{round}(2L/3)$. — [arXiv 2611.26933](https://arxiv.org/html/2611.26933)

---

## Q3. Does any method choose precision using interpretability or causal importance (activation patching, attention flow) rather than reconstruction error?

### Takeaway
Only for LLMs, and only at weight granularity: **Task-Circuit Quantization (TaCQ, COLM 2025)** adapts edge attribution patching to weights and keeps the task "circuit" in 16-bit. No VLM paper and no **per-layer** bit allocator driven by activation patching or attention flow was found. Gradient-based token sensitivity (MBQ, VLMQ, the integrated-gradients method in CVPR 2026) is the closest thing on the VLM side, but it re-weights calibration rather than assigning bits.

### Cited Findings
- **TaCQ: Task-Circuit Quantization: Leveraging Knowledge Localization and Interpretability for Compression** (Xiao, Sung, Stengel-Eskin, Bansal). **COLM 2025**, arXiv 2504.07389. Adapts **edge attribution patching**: activations are replaced by weights, and the "corrupted" model is a simulated uniformly quantized one. Gradient information then predicts each weight's effect on the task, and the selected weights stay in 16-bit. Results:
  - At **3.1 average bits** it recovers 96% of Llama-3-8B-Instruct's MMLU score, 5.25 points above SpQR.
  - At **2 bits** it averages **+14.74% over SliM-LLM**.
  - Without task conditioning it still gains +7.20%.

  Models: Llama-3 and Qwen2.5. — [arXiv 2504.07389](https://arxiv.org/abs/2504.07389)
- **PAHQ** (arXiv 2510.23264) works in the opposite direction: it uses per-attention-head mixed-precision quantization to make automated circuit discovery cheaper. It does not produce a deployable quantized model. — [arXiv 2510.23264](https://arxiv.org/html/2510.23264)
- **Finite Interaction Lens: Structured Precision Sharing for VLMs** (Fujisawa). arXiv 2610.25577, Oct 2026. Uses higher-precision (BF16 multi-product) arithmetic for the single-intervention terms when evaluating families of **interpretability interventions** on Qwen3-VL-4B. It is a precision scheme *for interpretability experiments*, not model compression. — [arXiv 2610.25577](https://arxiv.org/abs/2610.25577)
- Attribution patching, the gradient approximation TaCQ builds on, can be unreliable. A 2026 paper diagnoses its failures and proposes a second-order correction. — [arXiv 2606.09899](https://arxiv.org/html/2606.09899)
- **CVPR 2026 quantization-aware integrated gradients** for per-token sensitivity in VLMs is an attribution-based measure, but it sets calibration weights, not bits. — [arXiv 2603.17809](https://arxiv.org/pdf/2603.17809)

### Inferences
- Using causal or patching scores (for example, layer-ablation effects on spatial-reasoning benchmarks) to choose which decoder layers keep higher precision appears to be **unexplored for VLMs**. The closest template is TaCQ's "simulate quantization as the corruption, attribute, keep the top items at high precision", lifted from weights to layers.
- First-order attribution may misrank components (arXiv 2606.09899), so a layer-level version should check its attributions with real patching (actually quantizing one layer at a time) on a small set.

### Gaps
- No source found that uses attention flow or rollout to set bit widths.
- No study comparing interpretability-based rankings with Hessian or reconstruction-error rankings on the same VLM.

---

## Q4. What quantization work exists on hybrid linear-attention / state-space LLMs, and what is special about recurrent states?

### Takeaway
There is a sizeable, very recent (mostly Aug–Nov 2026) literature. The Mamba line (Quamba at ICLR 2025, MambaQuant at ICLR 2025, Quamba2 at ICML 2025) shows that 8-bit is safe once the sensitive selective-scan inputs and outputs are handled. Rotations are needed for 4-bit. Gated DeltaNet hybrids turn out to be **more robust than expected**: NVFP4 W4A4 works on the GDN layers of a 27B Qwen hybrid, and the delta-rule overwrite keeps noise from accumulating. The **recurrent state** itself is the fragile part: uniform INT8/FP8 state storage hurts reasoning, INT4/NVFP4 collapses it, and decay-aware per-channel mixed precision (DAMP) fixes this. For prefill, LinQuant and SSDi8 quantize the **chunkwise-parallel matmuls** of the recurrence itself.

### Cited Findings
- **Quamba: A PTQ Recipe for Selective SSMs**. arXiv 2410.13229, **ICLR 2025** (OpenReview PDF header). An 8-bit recipe that handles **sensitive feature maps in the selective scan**. Reports a **1.72x generation-latency (TPOT) speedup** for the 8-bit 2.8B model on an **Orin Nano 8G**. — [arXiv 2410.13229](https://arxiv.org/html/2410.13229); [OpenReview PDF](https://openreview.net/pdf/0c4ea9cb96dd9e16a33f3931fb1a1347d00b5817.pdf)
- **MambaQuant**: variance-aligned rotations for Mamba-specific activation distributions (arXiv 2501.13484, ICLR 2025 **[ID and venue not verified this session]**). Quamba2 reports beating it at W4A8 on Mamba1 and delivering real speedups. — [Quamba2 arXiv 2503.22879](https://arxiv.org/html/2503.22879v4)
- **Quamba2: A Robust and Scalable PTQ Framework for Selective SSMs**. arXiv 2503.22879 (ICML 2025 **[venue not verified this session]**). Supports W8A8, W4A8 and W4A16, and **quantizes the cached recurrent states with grouped quantization**. Results for Mamba2-8B on an **A5000**:
  - **W4A8**: **3.89x less memory, 1.39x faster prefill, 3.05x faster generation**.
  - **W8A8** (v1 numbers): 1.80x better TPOT, 12.61 ms against 22.73 ms; Quamba gets 1.61x.
  - **W4A8 and W4A16 have slower time-to-first-token than W8A8 and FP16 because of dequantization overhead.** Numbers differ across arXiv versions.

  — [arXiv 2503.22879](https://arxiv.org/html/2503.22879v4)
- **SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality**. arXiv 2608.21952 (2026). An INT8 pipeline for Mamba-2's SSD (chunked) computation, compared with Quamba2 on an Orin NX 16G. The figures were not extracted. — [arXiv 2608.21952](https://arxiv.org/pdf/2608.21952)
- **LinQuant: Functional Invariances for Low-Precision Linear Recurrences** (Tumma, Nazari, Cherukuri, Rus, Rusch). arXiv 2610.39418, Oct/Nov 2026, preprint. Quantizes the dense matmuls of **chunkwise-parallel prefill** for linear, gated and delta-rule recurrences to **INT8 and INT4**. Proposes **seven functional invariances** (rotations, diagonal rescalings, alternative placements of the decay and write factors) that leave the FP computation unchanged and make operands easier to quantize. Recovers "most of the accuracy lost to quantization", and gives better perplexity than SSDi8 at matched prefill latency on Mamba-2 and Nemotron-H. Models: Nemotron-H, **Qwen3.5** and Kimi Linear. The abstract gives no speedup numbers or hardware. — [arXiv 2610.39418](https://arxiv.org/abs/2610.39418)
- **Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM** (Kozyrev, Maiboroda). arXiv 2609.04098, Sep 2026, preprint. Setup and results:
  - Model: **Qwen3.8-27B** (48 GDN layers and 16 softmax-attention layers).
  - Quantization: **NVFP4 W4A4 on all 496 linear layers, GDN included**, plus calibrated FP8 KV scales.
  - Context: public community recipes kept the GDN block (especially the decay and write-strength gates) at 8 or 16 bits.
  - Accuracy: matches BF16 within seed noise, a 5-task average delta of −0.52.
  - Size and speed: **17.5 GiB**, with **14–19% faster prefill than the compared recipes** (no hardware or decode numbers on the abstract page).

  The paper gives four reasons GDN survives 4-bit:
  1. NVFP4's 16-element block scales confine residual-stream outliers.
  2. The gate projections are the *least* sensitive: their softplus/exp and sigmoid parameterizations reduce ~11% GEMM error to ~2% output error.
  3. The delta-rule write overwrites the state along the current key, so injected noise stays on a flat plateau over 32K tokens and a state impulse is forgotten within hundreds of steps.
  4. Per-token quantization cost washes out with context rather than compounding.

  It also fixes a global-scale mismatch that appears when per-module NVFP4 checkpoints are served by fused-GEMM kernels. — [arXiv 2609.04098](https://arxiv.org/abs/2609.04098)
- **DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization** (Zhang, Tan, Sun et al.). arXiv 2608.27513, Aug/Sep 2026, preprint. Targets PTQ of the **fixed-size recurrent state** in GDN and KDA hybrids.
  - **Uniform INT8 or FP8 state degrades complex reasoning, and INT4 or NVFP4 collapses it to near zero.**
  - Method: scores key channels by quantization error times **how much of that error the learned decay retains**, keeps the high-risk channels in FP16 and stores the rest in INT8, averaging **9.9 bits per state value**.
  - The same slow-decay GDN heads and KDA channels recur across tasks.
  - Results: accuracy close to FP32 on six reasoning and code benchmarks; in **SGLang, 69.1% less state storage, up to 2.59x faster state-update kernel and up to 19.0% lower time per output token**. Models: Qwen3.6-35B, Kimi-Linear-48B and Kimi-K3. Hardware not stated.

  — [arXiv 2608.27513](https://arxiv.org/abs/2608.27513)
- Found but not read: "Quantizing Recurrent Language Models Is Easier Than You Think" (arXiv 2611.01864, on repeated state quantization during decoding). — [arXiv 2611.01864](https://arxiv.org/pdf/2611.01864)

### Inferences
- **What is special about recurrent states:**
  - A KV cache is written once per token and read; a recurrent state is **re-quantized at every step** and fed back, so error can compound. Delta-rule overwriting and decay limit this (2609.04098), but slowly decaying channels and heads retain error (DAMP).
  - For mixed precision, the natural unit in GDN is the **head or channel ranked by its decay rate**, not the layer.
- For a prefill-dominated 2B GDN hybrid with short answers, **state-storage quantization (DAMP) barely matters**: the state is fixed-size and small compared with prefill compute. What matters is (a) **W8A8, FP8 or NVFP4 GEMMs** in all linear layers and (b) **quantizing the chunkwise recurrence matmuls** (LinQuant, SSDi8). Evidence from the 27B Qwen hybrid suggests the GDN projections and gates need **not** be kept at higher precision, contrary to the community recipes.
- With full attention in only every 4th layer (6 of 24), the six attention layers hold all the KV cache and the quadratic prefill cost over ~9.8k tokens. They are therefore the natural place to test whether FP8 attention or KV is safe, and possibly the layers to keep at higher precision if precision is allocated by layer type.

### Gaps
- No quantization study on a **small (~2B) GDN hybrid or a hybrid VLM**. All GDN results are on LLMs of 27B and larger.
- LinQuant's actual prefill speedups and hardware are not on its abstract page.
- MambaQuant's arXiv ID and venue were not re-verified.

---

## Q5. What wall-clock speedups do these methods report, on which hardware, and do they separate prefill from decoding?

### Takeaway
Most VLM PTQ papers report **decode or "generation" speedups from weight-only or low-bit kernels** at small batch, which is the memory-bound regime: MBQ 1.4x (W3A16, RTX 4090), Q-VLM 1.44x (4-bit, LLaVA-13B), MQuant up to 30% latency reduction (W4A8). Prefill-specific numbers are rare. The clearest evidence that weight-only quantization does **not** help prefill comes from Quamba2: W4A8 and W4A16 have *slower* TTFT than W8A8 or FP16. FP8 or NVFP4 activation quantization is what speeds up prefill: 14–19% for the NVFP4 GDN hybrid, and BF16 46 ms against FP8 27 ms for a 2k-token prefill on H100 in FuTransformer.

### Cited Findings
- **MBQ**: 1.4x **decoding** speedup with a fused W3A16 dequant+GEMV kernel on an **RTX 4090** (LLaVA-onevision-7B). Other formats use existing kernels. — [arXiv 2412.19509](https://arxiv.org/abs/2412.19509v2)
- **Q-VLM**: 1.44x faster **generation** and 2.78x memory compression at 4 bits on LLaVA-13B. Hardware not seen. — [arXiv 2410.08119](https://arxiv.org/abs/2410.08119)
- **MQuant**: up to **30% lower latency** at W4A8. Prefill/decode split and hardware not on the abstract page. — [arXiv 2502.00425](https://arxiv.org/abs/2502.00425)
- **P4Q**: **2.8x end-to-end** on LLaVA-NeXT (pruning combined with quantization). — [arXiv 2609.34867](https://arxiv.org/abs/2609.34867)
- **LUQ**: memory only (31–40% less than 4-bit). — [arXiv 2509.23729](https://arxiv.org/abs/2509.23729)
- **Quamba2 (A5000, Mamba2-8B)**: W4A8 gives **1.39x prefill and 3.05x generation**; **W4A8 and W4A16 have slower TTFT than W8A8 and FP16 because of dequantization overhead**. — [arXiv 2503.22879](https://arxiv.org/html/2503.22879v4)
- **Quamba (Orin Nano 8G)**: 1.72x TPOT at 8-bit on 2.8B. — [arXiv 2410.13229](https://arxiv.org/html/2410.13229)
- **NVFP4 GDN hybrid (27B)**: **14–19% faster prefill** than the compared quantization recipes (hardware not on the abstract page; NVFP4 implies Blackwell). — [arXiv 2609.04098](https://arxiv.org/abs/2609.04098)
- **DAMP**: up to 19.0% lower TPOT and a 2.59x faster state-update kernel (decode only). — [arXiv 2608.27513](https://arxiv.org/abs/2608.27513)
- **FuTransformer: FP8 prefill and INT4 decode on Hopper** (arXiv 2610.23796; own kernels, not vLLM). On one H100, a **2048-token prefill takes 46 ms in BF16 and 27 ms in FP8**, against 52 ms for compiled PyTorch. The INT4 model decodes **2.0–2.2x faster** than its BF16 model at batch ≤8. — [arXiv 2610.23796](https://arxiv.org/pdf/2610.23796)
- **"Give Me BF16 or Give Me Death"** (ACL 2025, arXiv 2411.02355): **FP8 W8A8 is effectively lossless at all scales**. W4A16 is the most cost-efficient for synchronous (latency-bound) serving; W8A8 dominates in asynchronous continuous batching. — [arXiv 2411.02355](https://arxiv.org/html/2411.02355v3)
- **"Twice as Fast, Until It Isn't"** (arXiv 2611.04380, vLLM on mid-size models): on Ampere, FP8 checkpoints run as weight-only, so gains look like GPTQ-Int8 (~1.52x) rather than INT4. On H20, FP8 beats AWQ on long prompts, 1.68x against 1.42x (one model, one GPU). — [arXiv 2611.04380](https://arxiv.org/pdf/2611.04380)
- **Disaggregated Quantization: Specializing LLM Prefill and Decode** (arXiv 2609.26333) uses different quantization for the prefill and decode phases. Found but not read. — [arXiv 2609.26333](https://arxiv.org/pdf/2609.26333)
- An explanatory blog (opinion, not measurement): W4A16 dequantizes to FP16 and runs the same tensor-core MMA, so it cuts bytes moved but not FLOPs. It therefore helps memory-bound decode, not compute-bound prefill. — [DEV Community](https://dev.to/ji_ai/why-int4-weight-only-quantization-doesnt-speed-up-prefill-1b45)

### Inferences
- With ~9.8k-token prompts and short answers, prefill is compute-bound. **Weight-only layer-wise mixed precision (LUQ-, LLM-MQ- or SliM-style) mainly saves memory and will not speed up the target model much; Quamba2 shows it can even slow TTFT.** The prefill levers are:
  1. FP8 or NVFP4 (or INT8) **activation** quantization of the linear layers, which needs H100, B200 or B300 for native FP8, and B200 or B300 for NVFP4. On A100 FP8 runs as weight-only.
  2. Low-precision chunkwise GDN kernels (LinQuant, SSDi8).
  3. Visual-token reduction, which P4Q shows compounds with quantization.
- A layer-wise scheme for this target is therefore most useful as "**which layers can run W8A8, FP8 or NVFP4 activations and which must stay BF16**", not as a weight bit-width schedule. The 6 full-attention layers and the first and last layers are the obvious candidates to protect; this is an inference, not tested in any source.
- At 2B parameters the weights (~4 GB in BF16) are small compared with activation compute for 10k tokens. Memory savings from weight quantization matter much less here than in the 7B–72B VLM papers.

### Gaps
- No source reports **prefill-specific** speedups for any VLM PTQ method on prompts of ~10k visual tokens.
- Official vLLM and TensorRT-LLM FP8 prefill benchmarks were not fetched; the evidence above comes from papers and blogs.
- Hardware for MQuant, Q-VLM, P4Q, LinQuant and the NVFP4 GDN paper is not on their abstract pages.
