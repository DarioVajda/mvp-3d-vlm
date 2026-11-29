# Token-type-aware and modality-aware quantization in vision-language models (2023 to November 2026)

Scope: methods that quantize visual tokens differently from text tokens, in the KV cache or in activations, or that pick precision by token importance or layer depth. Each entry gives what is quantized, the bit widths, the models, and the reported accuracy, memory and speed.

How the sources were checked: arXiv abstracts and metadata (dates, venue comments) came from the arXiv API. Five papers were read in full HTML: MBQ, AKVQ-VL, CalibQuant, MQuant and VidKV. Numbers from those five come from the papers themselves. Other entries rest on the abstract only and are marked "(abstract only)". Anything that rests on a search snippet or on memory is marked UNVERIFIED.

Relevance context: the target model is a ~2B hybrid (Gated DeltaNet + full attention). About 9,600 of the ~9,800 tokens in a prompt are visual. Answers are short, so prefill dominates the cost, and only every 4th layer keeps a KV cache.

## Q1. Which papers quantize the KV cache of multimodal or video LLMs with lower precision for visual tokens, or by token importance?

### Takeaway
About ten VLM-specific KV-quantization papers exist (2025–2026). They fall into three groups:
- Visual-only cache quantization: CalibQuant, 1-bit.
- Attention or saliency-driven mixed precision: AKVQ-VL, VidKV, WindowQuant.
- Modality-specific rotations or ranges: OmniKVQuant.

All of them target decode memory and throughput. None reports a meaningful prefill speedup from KV quantization. Text-LLM methods (KIVI, KVQuant, ZipCache, MiKV, QAQ, WKVQuant, KVTuner, KVmix, SemKV, MultiAlloc) supply the building blocks:
- per-channel keys;
- importance-based mixed precision;
- layer-wise bit allocation.

### Cited Findings

**VLM / video-LLM KV-cache quantization (modality- or importance-aware)**

- **AKVQ-VL** (arXiv 2501.15021, Jan 2025, preprint; no venue found).
  - Pattern-based scheme. Layers with "Text-Salient Attention" (TSA) treat text tokens as salient. Layers with "Pivot-Token-Salient Attention" (PSA) treat pivot tokens (found via massive activations, which can sit inside the visual span) and recent tokens as salient.
  - Precision:
    - recent and pivot tokens stay at 16-bit;
    - text tokens are stored at 4-bit;
    - all remaining tokens (mostly visual) are stored at 2-bit.
  - Recent window 128, 15 pivot tokens. Keys and values get the same bit widths.
  - Walsh–Hadamard transform: keys online after RoPE, values folded into W_V/W_O.
  - Per-token dynamic asymmetric quantization with clipping (0.8 at 2-bit).
  - Models: LLaVA-v1.5-7B/13B, LLaVA-v1.6-vicuna-7B, LLaVA-v1.6-mistral-7B. Qwen2-VL-7B appears only in the attention-pattern analysis.
  - Accuracy on MileBench (12 tasks), 2-bit:
    - LLaVA-v1.5-7B Scene Transition: FP16 73.0, AKVQ-VL 78.0, KIVI 16.0.
    - Space Understanding: 64.5 / 66.5 / 25.0.
    - Webpage QA: 59.0 / 57.0 / 13.0.
    - For LLaVA-v1.5-13B, some tasks drop (Textbook QA 55.0 → 51.0).
  - Efficiency, 4×V100, about 500-token inputs: batch 40 → 130, throughput 1028 → 2526 tokens/s.
  - The claimed 2.13× peak-memory reduction is not visible in the table (63.08 vs 62.57 GB at different batch sizes). Prefill time is not reported separately.
  - [arXiv abs](https://arxiv.org/abs/2501.15021); [HTML](https://arxiv.org/html/2501.15021v1)

- **VidKV**, "Plug-and-Play 1.x-Bit KV Cache Quantization for Video LLMs" (arXiv 2503.16257, Mar 2025; v2 Sep 2025; no venue stated).
  - Keys: mixed precision across channels. High-range ("anomalous") channels get 2-bit; the rest get 1-bit plus FFT. The key cache is tested at 1.25–2 bits.
  - Values: quantized per-channel, not per-token as in KIVI. "Semantic Token Protection" uses cross-modal attention between visual tokens and the text query to keep the top 20% of visual tokens at 2-bit and the other 80% at 1.58-bit (ternary).
  - Residual full-precision window R=128, group size 32.
  - Models: LLaVA-OneVision-7B, Qwen2.5-VL-7B. Benchmarks: VideoDC, VideoChatGPT, MovieChat, TempCompass, WorldQA, VATEX.
  - VideoDC GPT score:
    - LLaVA-OV-7B: FP16 3.01, KIVI-2bit 3.00, VidKV-2bit 3.03, K1.5/V1.58 2.79.
    - Qwen2.5-VL-7B: FP16 2.93, K1.5/V1.58 2.68.
  - VidKV is not uniformly better than KIVI at 2-bit: Qwen2.5-VL average 55.39 vs KIVI 55.63.
  - The authors' own finding: 2-bit KV quantization barely hurts video LLMs.
  - No measured memory, latency or prefill numbers. "80% KV size reduction" is a size estimate only.
  - [arXiv abs](https://arxiv.org/abs/2503.16257); [HTML](https://arxiv.org/html/2503.16257v2)

- **CalibQuant**, "1-Bit KV Cache Quantization for Multimodal LLMs" (arXiv 2502.14882, Feb 2025; no venue stated).
  - Quantizes only the visual KV cache, channel-wise for both keys and values, at 8, 4, 2 and 1 bits. The paper implies text KV stays at full precision but does not state it.
  - "Post-scaling" defers dequantization into the query side. "Calibration" linearly shifts the pre-softmax score range, with τ grid-searched once.
  - Models: LLaVA-1.5-7B/13B, InternVL-2.5-8B/26B.
  - COCO CIDEr, 1-bit:
    - InternVL-8B: 1.257 → 1.231 (KIVI-1bit 1.194, VLCache 1.236).
    - InternVL-26B: 1.321 → 1.280.
  - DocVQA ANLS, InternVL-8B: 0.9135 → 0.8455.
  - Claims about 10× decode throughput on H100 with 3,328–8,192 visual tokens (e.g., 126.6 vs 11.6 tokens/s at a 5 GB budget).
  - The paper's text has internal inconsistencies in model attribution and in the speedup range ("9.88–11.24×").
  - [arXiv abs](https://arxiv.org/abs/2502.14882); [HTML](https://arxiv.org/html/2502.14882v2)

- **WindowQuant** (arXiv 2605.02262, May 2026; accepted to ACM TACO) (abstract only).
  - Window-level mixed-precision KV quantization for video VLMs. The bit width of each visual-token window comes from its similarity to the text prompt.
  - Windows are reordered before quantization, which avoids hardware inefficiency from token-granular mixed precision.
  - No numbers in the abstract.
  - [arXiv](https://arxiv.org/abs/2605.02262)

- **OmniKVQuant** (arXiv 2609.11582, Sep 2026, preprint) (abstract only).
  - Starts from TurboQuant (rotation-based KV quantization) and identifies two problems in multimodal caches: "temporal key drift" and "heterogeneous value geometry".
  - Fixes: key quantization ranges set per short window of the stream; values rotated separately per modality.
  - Reaches 2-bit KV on Qwen2.5-Omni and Qwen3-Omni across seven audio-visual benchmarks, with a fused Triton decode kernel.
  - [arXiv](https://arxiv.org/abs/2609.11582)

- **StreamingTOM** (arXiv 2510.18269; CVPR 2026) (abstract only).
  - Streaming video. Causal temporal token reduction before the LLM, plus "Online Quantized Memory" that stores the KV cache in 4-bit and dequantizes retrieved groups.
  - 15.7× KV compression; versus LiveVLM, 1.2× lower peak memory and 2× faster TTFT. The TTFT gain comes from the token reduction, not from quantization.
  - A third-party summary says the INT4 groups are per frame (UNVERIFIED).
  - [arXiv](https://arxiv.org/abs/2510.18269)

- **Towards Joint Quantization and Token Pruning of VLMs (QUOTA)** (arXiv 2604.17320, Apr 2026) (abstract only).
  - W4A4 with a quantized KV cache. Builds a layer-wise visual-token allocation schedule from activation magnitude, attention cues and a low-bit risk signal.
  - 95.65% average retention while keeping 30% of visual tokens, vs about 94.3% for stage-wise combinations.
  - [arXiv](https://arxiv.org/abs/2604.17320)

**Modality-aware KV compression by eviction (not quantization, but the same scoring ideas)**

- **VL-Cache** (arXiv 2410.23317, Oct 2024; venue not verified).
  - Separates visual and text tokens in prefill and decode attention. Uses layer-adaptive, sparsity-aware budgets and modality-aware token scoring.
  - Keeping 10% of the KV cache gives accuracy comparable to the full cache. Up to 2.33× end-to-end latency for 100 generated tokens, 7.08× decode speedup, 90% less KV memory.
  - [arXiv](https://arxiv.org/abs/2410.23317)

- **MadaKV** (arXiv 2506.15724; ACL 2025).
  - Per-head modality-preference eviction, with 1.3–1.5× decode latency improvement on MileBench.
  - [arXiv](https://arxiv.org/abs/2506.15724); [ACL Anthology PDF](https://aclanthology.org/2025.acl-long.652.pdf)

- **Inf-MLLM** (arXiv 2409.09086, Sep 2024).
  - Eviction based on "attention saddles" plus an attention bias, for streaming. Stable over 4M-token text and 1-hour video on a single GPU; 2× faster than H2O.
  - No quantization.
  - [arXiv](https://arxiv.org/abs/2409.09086)

- **Reducing Peak Memory for MLLM pipelines** (arXiv 2604.16734; ACL 2026) (abstract only).
  - Structure-aware KV compression during prefill, which caps peak memory under a fixed budget.
  - [arXiv](https://arxiv.org/abs/2604.16734)

- **MuKV** (arXiv 2605.22269; CVPR 2026) (abstract only).
  - Multi-grained (patch, frame, segment) KV compression with retrieval, for streaming VideoQA. No quantization.
  - [arXiv](https://arxiv.org/abs/2605.22269)

- **FastCache** (arXiv 2503.08461) (abstract only).
  - A serving framework (dynamic batching plus a KV memory pool) for MLLMs that use KV compression: up to 19.3× lower TTFT and 12.1× higher throughput vs baselines.
  - A search snippet described it as "modality-specific compression networks". The abstract does not say this, so treat that description as UNVERIFIED.
  - [arXiv](https://arxiv.org/abs/2503.08461)

**Text-LLM KV quantization baselines (the building blocks used by the VLM methods)**

- **KIVI** (arXiv 2402.02750; ICML 2024).
  - Tuning-free asymmetric 2-bit KV: keys per-channel, values per-token.
  - 2.6× lower peak memory, up to 4× larger batch, 2.35–3.47× throughput.
  - [arXiv](https://arxiv.org/abs/2402.02750)

- **KVQuant** (arXiv 2401.18079; NeurIPS 2024).
  - Per-channel keys, pre-RoPE key quantization, per-layer sensitivity-weighted non-uniform datatypes, dense-and-sparse outliers.
  - <0.1 perplexity loss at 3-bit; about 1.7× kernel speedup.
  - [arXiv](https://arxiv.org/abs/2401.18079)

- **ZipCache** (arXiv 2405.14256, May 2024; NeurIPS 2024 from memory, UNVERIFIED).
  - Salient tokens are picked by normalized attention score, with an approximation that works with FlashAttention, and kept at higher precision. Channel-separable token-wise quantization.
  - Mistral-7B/GSM8k: 4.98× compression, −0.38% accuracy.
  - LLaMA3-8B at 4,096 input tokens: 37.3% lower prefill latency, 56.9% lower decode latency, 19.8% less GPU memory.
  - [arXiv](https://arxiv.org/abs/2405.14256)

- **MiKV**, "No Token Left Behind" (arXiv 2402.18096, Feb 2024).
  - Keeps tokens that would be evicted in low precision and important tokens in high precision. Shows that eviction causes hallucination, safety failures and context loss, and that low-bit retention recovers most of it.
  - [arXiv](https://arxiv.org/abs/2402.18096)

- **QAQ** (arXiv 2403.04643, Mar 2024).
  - Separate non-uniform strategies for keys and values, outlier handling, attention-aware precision. Up to 10× KV compression.
  - [arXiv](https://arxiv.org/abs/2403.04643)

- **WKVQuant** (arXiv 2402.12065, Feb 2024).
  - Weights plus KV only, with "past-only quantization" (the current token stays full precision in attention) and 2D KV quantization.
  - [arXiv](https://arxiv.org/abs/2402.12065)

- **PQCache** (arXiv 2407.12820, 2024).
  - Product quantization of keys, used to retrieve the important tokens. Latency is low in both prefill and decode.
  - [arXiv](https://arxiv.org/abs/2407.12820)

- **KVTuner** (arXiv 2502.04420; ICML 2025).
  - Offline search for layer-wise (key, value) precision pairs. Nearly lossless at 3.25-bit (Llama-3.1-8B) and 4.0-bit (Qwen2.5-7B) on math reasoning.
  - Explains why keys matter more than values.
  - [arXiv](https://arxiv.org/abs/2502.04420)

- **KVmix** (arXiv 2506.08018; AAAI 2026 Oral).
  - Gradient-based importance of each layer's K/V projections sets per-layer bit widths. Recent pivotal tokens stay at full precision.
  - [arXiv](https://arxiv.org/abs/2506.08018)

- **SemKV** (arXiv 2608.28911, Aug 2026) (abstract only).
  - Finds a "quality cliff": Llama-3.1-8B KV is indistinguishable from FP16 down to 2.322 bits per value and collapses at 2.0.
  - Above the cliff, eight importance indicators perform interchangeably, so mixing precisions mainly helps by reaching average bit widths between the grid points.
  - 6.0× storage reduction with no detectable loss; 7.9× with a TurboQuant-MSE base.
  - [arXiv](https://arxiv.org/abs/2608.28911)

- **MultiAlloc** (arXiv 2610.18642, Oct 2026) (abstract only).
  - Uses offline profiling to split a fixed memory budget between layer-wise precision and token-wise preservation.
  - [arXiv](https://arxiv.org/abs/2610.18642)

### Inferences
- The VLM-specific KV papers agree that visual-token KV tolerates very low precision (1–2 bits) when outlier channels are handled and a small salient set (text, pivot or recent tokens, or query-relevant visual tokens) is protected. Every one of them evaluates 7B–26B transformer-only VLMs, none hybrid or ~2B.
- Two different saliency signals are in use:
  - query-to-visual cross-attention (VidKV, WindowQuant);
  - attention-pattern or massive-activation pivots (AKVQ-VL).
  - CalibQuant is the simplest option: quantize every visual token, keep text intact.
- For the target model (KV in only every 4th layer, short answers), KV quantization would shrink a cache that is already only a quarter of a transformer's. It would mainly raise batch size or context length, not single-request speed.

### Gaps
- No VLM KV-quantization paper evaluates a hybrid linear-attention + full-attention model, or a ~2B model.
- Venues for AKVQ-VL, VidKV, CalibQuant and VL-Cache could not be confirmed. As far as I could find, they are arXiv preprints.
- A search snippet mentioned an unnamed "dynamic KV cache quantization for efficient multimodal LLMs" paper that appears only in reference lists; I could not identify it.
- WindowQuant, OmniKVQuant and QUOTA were checked at abstract level only, so their accuracy and speed numbers are not given here.

## Q2. Which papers quantize activations per token type (separate visual and text scales, visual outlier handling)?

### Takeaway
Two papers apply different activation quantizers to visual and text tokens at inference time:
- MQuant (ACM MM 2025): separate static per-tensor scales for visual and text tokens.
- SplitQ (2026): decouples channels that carry outliers of only one modality.

The others (MBQ, SalQ-VLM, TLQ, VEQ, RGSQ, Quant Experts) are modality-aware only at calibration time, through per-modality loss weights, Hessians, Fisher metrics or routed low-rank compensation. RRQ (Nov 2026) argues that a better representation (Hadamard plus group quantization) matters more than modality-aware calibration.

### Cited Findings

- **MQuant** (arXiv 2502.00425; ACM MM 2025).
  - Modality-Specific Static Quantization (MSQ): two sets of static per-tensor activation scales, s_v for the visual span and s_t for text, applied in the LLM. The vision encoder and projector use per-tensor static quantization.
  - Attention-Invariant Flexible Switching (AIFS): reorders the sequence to visual-first then text, adjusting the causal mask and positions so attention is unchanged. Visual start and end indices are passed to FlashAttention. This removes the need for per-token dynamic scales.
  - Rotation Magnitude Suppression: handles weight outliers created by online Hadamard rotation.
  - Bit widths: W8A8 and W4A8 main; W4A4 only on LLaVA-1.5-13B ScienceQA (87.18 vs BF16 90.00); weight-only W4 g128. The pages read did not say whether the KV cache is quantized.
  - Models: InternVL2-8B, Qwen-VL-Chat-9.6B, MiniCPM-V 2.6-8B, Qwen2-VL-7B, GLM-4V-9B, some Qwen2-VL-72B.
  - Qwen2-VL-7B at W4A8 vs BF16:
    - TextVQA 84.32 vs 84.43;
    - DocVQA 93.58 vs 93.87;
    - OCRBench 824 vs 842;
    - MME 2255 vs 2319.
  - Speed:
    - prefill 23% faster than per-token dynamic quantization (1690 → 1017);
    - decode "+100%";
    - Qwen2-VL-7B at 840×840: latency 0.261 → 0.210 s and memory 16.45 → 6.50 GB vs BF16;
    - +31.6% prefill at 2240×2240.
  - The abstract's "up to 30%" does not match any single table exactly.
  - [arXiv abs](https://arxiv.org/abs/2502.00425); [HTML](https://arxiv.org/html/2502.00425v2)

- **MBQ**, Modality-Balanced Quantization (arXiv 2412.19509; CVPR 2025).
  - Finding: language tokens are far more sensitive than vision tokens. In LLaVA-OV-7B block 13, the mean absolute loss gradient of language tokens is over 10× that of vision tokens.
  - Method: weights the reconstruction loss by modality during calibration.
  - Quantizes linear-layer weights and activations only, not KV:
    - W3A16 / W4A16 (group 128);
    - W4A8 / W8A8 (per-token activations, per-channel weights).
  - Models: LLaVA-OV-7B/72B, InternVL2-8B/26B, Qwen2-VL-7B/72B.
  - Accuracy:
    - LLaVA-OV-7B W3A16 average: MBQ 65.3 vs AWQ 60.6.
    - LLaVA-OV-7B W4A8: MBQ 63.1 vs SmoothQuant 51.1.
    - Qwen2-VL-72B W4A8: MBQ 75.8 vs SmoothQuant 72.2.
  - Latency on RTX 4090, LLaVA-OV-7B:
    - LLM prefill (1,024 tokens): FP16 109.0 ms vs W4A8 92.7 ms (1.18×); at 512 tokens 1.16×;
    - ViT (729 tokens): 1.15×;
    - decode: FP16 29.6 ms, W3A16 21.1 ms, W4A8 26.3 ms.
  - The authors conclude weight-only quantization suits VLMs better, because decode dominates their workload.
  - [arXiv](https://arxiv.org/abs/2412.19509); [HTML](https://arxiv.org/html/2412.19509v2); [CVPR 2025 open access](https://openaccess.thecvf.com/content/CVPR2025/html/Li_MBQ_Modality-Balanced_Quantization_for_Large_Vision-Language_Models_CVPR_2025_paper.html)

- **SplitQ**, "Breaking Modality Heterogeneity in Low-Bit Quantization for LVLMs" (arXiv 2605.19929, May 2026) (abstract only).
  - Finds that a small subset of channels carries most of the modality-specific outliers, and that these are different channels for vision and text.
  - Modality-specific Outlier Channel Decoupling, plus Adaptive Cross-Modal Calibration (two lightweight learnable branches).
  - Settings: W4A8, W4A4, W3A3, W3A2. Keeps 93.5% of FP16 at W3A3 (69.5 vs 74.3).
  - [arXiv](https://arxiv.org/abs/2605.19929)

- **SalQ-VLM** (arXiv 2508.03351, Aug 2025) (abstract only).
  - Names "visual over-representation" (redundant visual tokens) and the modality gap.
  - A gradient-derived token-level importance factor weights the layer-wise reconstruction, down-weighting redundant visual tokens. Calibration-only, so no inference cost.
  - +16.45% MME-RealWorld at INT2 g128.
  - [arXiv](https://arxiv.org/abs/2508.03351)

- **TLQ**, Token-level Importance-aware Layer-wise Quantization (arXiv 2602.07899, Feb 2026) (abstract only).
  - Gradient-guided token-level importance builds the calibration set. Layer-wise calibration that follows the true quantized inference path.
  - [arXiv](https://arxiv.org/abs/2602.07899)

- **Quant Experts** (arXiv 2602.24059; CVPR 2026) (abstract only).
  - Important channels vary across modalities and across tokens. Error is compensated by a shared low-rank expert plus routed, token-dependent low-rank experts. Tested at 2B–70B.
  - [arXiv](https://arxiv.org/abs/2602.24059)

- **VEQ** (arXiv 2602.01037, Feb 2026) (abstract only).
  - MoE VLMs: a Hessian that combines modality and expert affinity.
  - W3A16 average gains: +2.04% on Kimi-VL and +3.09% on Qwen3-VL over the previous state of the art.
  - [arXiv](https://arxiv.org/abs/2602.01037)

- **RGSQ** (arXiv 2609.25492, Sep 2026) (abstract only).
  - Fisher–Riemannian metric built from modality-partitioned Fisher factors, geometry-aligned rotations and whitening.
  - W2A8 / W3A8: up to 5.9% better than MBQ and MQuant.
  - [arXiv](https://arxiv.org/abs/2609.25492)

- **RRQ**, "Rethinking PTQ for LVLMs" (arXiv 2611.32096, 24 Nov 2026) (abstract only).
  - A few outliers dominate per-channel weight and per-token activation ranges. Local Hadamard plus group quantization, with no modality-specific calibration.
  - W4A4 retains >96% of FP performance on 8B and >99% on 32B models, vs <8% for baselines. Reduces inference time and memory.
  - [arXiv](https://arxiv.org/abs/2611.32096)

- **Q-VLM** (arXiv 2410.08119, Oct 2024; NeurIPS 2024 from memory, UNVERIFIED).
  - Cross-layer dependency, with activation entropy used as a proxy for block partitioning. Not token-type-aware.
  - LLaVA-13B: 2.78× memory reduction, 1.44× generation speed.
  - [arXiv](https://arxiv.org/abs/2410.08119)

- **Microscaling benchmark** (arXiv 2601.09555, Jan 2026).
  - In multimodal LLMs, quantization sensitivity is dominated by the language model rather than the vision encoder. MXFP8 is near-lossless; MXFP4 loses accuracy.
  - A search snippet said visual tokens are more robust under MXFP than INT. This is not in the abstract, so treat it as UNVERIFIED.
  - [arXiv](https://arxiv.org/abs/2601.09555)

- **SPEED-Q** (arXiv 2511.08914, Nov 2025).
  - Low-bit weight-only quantization of 1–2B on-device VLMs. Addresses the different sensitivity of the ViT and the LLM with staged sensitivity adaptation and distillation.
  - [arXiv](https://arxiv.org/abs/2511.08914)

### Inferences
- MQuant's MSQ + AIFS is the only inference-time "separate scales per token type" design found. It suits a ~9,600-visual-token prompt well, because one visual span can share a static scale and skip per-token dynamic-scale overhead in prefill.
- MBQ's 10× lower gradient sensitivity of vision tokens is the main published evidence that visual-token activations or KV can get fewer bits than text. This holds for general VQA, not for spatial tasks.
- Measured W4A8 prefill gains on a 7B VLM are modest (MBQ 1.18× on an RTX 4090; MQuant about 23–32%). Large prefill gains on real hardware need W4A4/FP4-class kernels (RRQ, P4Q) or fewer tokens.

### Gaps
- SplitQ, RGSQ, TLQ, Quant Experts, VEQ and RRQ were checked at abstract level only. Their per-benchmark tables and latency setups were not verified.
- No paper found applies separate visual and text activation scales inside linear-attention or Gated DeltaNet layers.

## Q3. Does any paper make precision depend on layer depth for visual tokens?

### Takeaway
Only AKVQ-VL ties precision to layer depth for visual tokens. Its depth dependence is in which tokens count as salient, not in giving early layers full precision:
- early layers (0–1): text tokens are salient (4-bit) and visual tokens get 2-bit;
- later layers: pivot and recent tokens stay at FP16 and most visual tokens get 2-bit.

Otherwise, depth dependence appears in:
- layer-wise KV budgets or bits that are not specific to visual tokens (VL-Cache budgets; KVTuner, KVmix, MultiAlloc bits);
- visual-token pruning or skipping that grows with depth (QUOTA's layer-wise schedule, AdaVSkip, ST³, LaCo).

I found no paper with an explicit "full precision early, low bits later" rule for visual tokens.

### Cited Findings
- **AKVQ-VL** layer map:
  - LLaVA-v1.5-7B/13B and LLaVA-v1.6-vicuna-7B: TSA at layers 0–1, PSA at layers 2–31.
  - Qwen2-VL-7B: TSA at layers 0–1, PSA at layers 2–27.
  - LLaVA-v1.6-mistral-7B: PSA in all layers.
  - [AKVQ-VL HTML](https://arxiv.org/html/2501.15021v1)
- **VL-Cache**: layer-adaptive, sparsity-aware budget allocation across layers, based on visual/text attention sparsity measured in prefill. This is eviction, not bits. [arXiv](https://arxiv.org/abs/2410.23317)
- **QUOTA**: turns low-bit calibration signals (under W4A4 with a quantized KV cache) into a layer-wise schedule for how many visual tokens to keep. [arXiv](https://arxiv.org/abs/2604.17320)
- **AdaVSkip** (arXiv 2609.15131, Sep 2026): per-layer routers decide whether visual tokens skip self-attention or the MLP. Trained routers (supervised, then RL); backbone frozen. [arXiv](https://arxiv.org/abs/2609.15131)
  - A search snippet reported 2.09× prefill and 1.78× end-to-end speedup (UNVERIFIED; not in the abstract).
- **KVTuner** / **KVmix** / **MultiAlloc**: layer-wise KV bit widths for text LLMs, from offline search, gradient importance or profiling. [KVTuner](https://arxiv.org/abs/2502.04420); [KVmix](https://arxiv.org/abs/2506.08018); [MultiAlloc](https://arxiv.org/abs/2610.18642)
- **KVQuant**: per-layer, sensitivity-weighted non-uniform datatypes. [arXiv](https://arxiv.org/abs/2401.18079)
- **Recurrent-state quantization in linear-attention and SSM LLMs** (arXiv 2610.15139; NeurIPS 2026 workshop).
  - Per-step INT4 on the state destroys recall after about 1,000 steps because of scale–state feedback.
  - When bits are allocated across layers, a learned allocation collapses onto protecting the first few layers.
  - Text-only, not visual. [arXiv](https://arxiv.org/abs/2610.15139)
- A 2026 survey of efficient LVLM inference (arXiv 2604.05546; ACL 2026 Findings) lists "hybrid compression based on functional unit sensitivity" as a future direction. A search snippet attributed to it the idea of sub-2-bit visual tokens with higher-precision text (UNVERIFIED; not in the abstract). [arXiv](https://arxiv.org/abs/2604.05546)

### Inferences
- Pruning (FastV-style) and attention-pattern studies show that visual tokens become more redundant in deeper layers. AKVQ-VL's PSA layers protect only a handful of pivot tokens. Together these suggest a depth schedule for visual tokens (higher precision early, lower or dropped later) is plausible but has not been tested as a quantization rule. This is open ground.
- The early-layer-protection result for recurrent states (2610.15139) and AKVQ-VL's text-salient early layers both point the same way: if any layers get extra bits, the first few are the natural choice.

### Gaps
- I found no paper that quantizes visual-token activations (rather than KV) with a depth-dependent bit width.
- I found no study of how visual tokens should be quantized inside recurrent (Gated DeltaNet) layers. Visual tokens there are written into the state rather than cached.

## Q4. What accuracy changes and speed/memory savings are reported, and do papers measure prefill time?

### Takeaway
- KV-quantization papers report KV size, batch size and decode throughput. AKVQ-VL: 2.46× throughput, 3.25× batch. CalibQuant: about 10× decode throughput. VidKV: no measurements at all. ZipCache (text) is the only one in this list that reports a prefill-latency reduction (37.3%).
- Activation-quantization papers measure prefill:
  - MBQ W4A8: 1.18×;
  - MQuant: 23% vs dynamic quantization, up to 31.6% at high resolution;
  - Minima (NVFP4, Gated DeltaNet hybrid): +14–19% prefill.
- The largest prefill gains come from combining low-bit quantization with fewer tokens: StreamingTOM 2× TTFT; P4Q a reported 3.33× prefill (UNVERIFIED snippet).
- Accuracy at 2-bit KV or W4A8 is typically within about 1 point of FP16 on general VQA and video captioning. 1-bit KV and W3A3/W4A4 cost more.

### Cited Findings
- AKVQ-VL, 2-bit:
  - per-task MileBench changes from about −2 to +5 points (LLaVA-1.5-7B), some larger drops on 13B;
  - 2.46× throughput, 3.25× batch, about 500-token inputs on V100;
  - prefill not isolated.
  - [HTML](https://arxiv.org/html/2501.15021v1)
- CalibQuant, 1-bit:
  - CIDEr −2% to −3% on InternVL, DocVQA −7.4% ANLS (InternVL-8B);
  - about 10× decode throughput at a fixed memory budget;
  - prefill speed is reported separately in tables, but the units look inconsistent.
  - [HTML](https://arxiv.org/html/2502.14882v2)
- VidKV: about 0.1–0.3 GPT-score drop at 1.5/1.58 bits; no runtime measurements. [HTML](https://arxiv.org/html/2503.16257v2)
- MQuant: W4A8 within about 1% of BF16 on most tasks; prefill +23% vs dynamic per-token quantization; memory 16.45 → 6.50 GB. [HTML](https://arxiv.org/html/2502.00425v2)
- MBQ: prefill 1.18× (W4A8), decode 1.40× (W3A16 vs FP16). [HTML](https://arxiv.org/html/2412.19509v2)
- ZipCache (text LLM): 37.3% prefill and 56.9% decode latency reduction on LLaMA3-8B at 4K tokens. [arXiv](https://arxiv.org/abs/2405.14256)
- StreamingTOM: 15.7× KV compression; 2× faster TTFT than LiveVLM, from token reduction plus 4-bit memory. [arXiv](https://arxiv.org/abs/2510.18269)
- P4Q (arXiv 2609.34867, Sep 2026):
  - quantization-aware visual-token selection before the LLM, plus pruning-aware calibration at W4A4;
  - a search snippet reported a 3.33× average prefill speedup over FP16 on LLaVA-NeXT-7B, with the vision tower kept full precision (UNVERIFIED; the abstract was truncated).
  - [arXiv](https://arxiv.org/abs/2609.34867)
- RRQ: W4A4 reduces inference time and memory (abstract only; numbers not checked). [arXiv](https://arxiv.org/abs/2611.32096)
- **Minima** (arXiv 2609.04098, Sep 2026). Hybrid with 48 Gated DeltaNet layers and 16 attention layers ("Qwen3.8-27B").
  - NVFP4 W4A4 on all 496 linear layers, Gated DeltaNet layers included. Matches BF16 within seed noise (5-task average −0.52) and is the fastest-prefill recipe compared (+14–19%).
  - Gate projections are the least sensitive part. The delta-rule recurrence holds injected noise at a flat plateau over 32K tokens.
  - [arXiv](https://arxiv.org/abs/2609.04098)

### Inferences
- For a prefill-dominated, short-answer workload with ~9,600 visual tokens and KV in only 1/4 of layers, the published evidence says the lever is low-bit weight-activation GEMMs, with modality-aware scales for visual tokens (MQuant-style MSQ) and FP4/NVFP4 block scaling (Minima). KV-cache quantization is not the lever. Minima is direct evidence that W4A4 works in Gated DeltaNet layers of a hybrid.
- KV quantization adds quantize/pack work during prefill, which is presumably why most KV papers report only decode. For short answers its benefit is memory (bigger batches), not latency.

### Gaps
- No VLM KV-quantization paper reports isolated prefill latency on modern hardware (H100/B200) for an approximately 10K-visual-token prompt.
- P4Q's and AdaVSkip's speedup numbers were not verified beyond snippets.

## Q5. Does any work target 3D/spatial VLMs or video spatial-reasoning benchmarks (VSI-Bench etc.)?

### Takeaway
I found no quantization paper (KV or activation, token-type-aware or not) that evaluates on VSI-Bench or another 3D spatial benchmark, or that quantizes a 3D or geometry-augmented VLM. The nearest evidence:
- AKVQ-VL's MileBench "Space Understanding" subtask: 64.5 → 66.5 at 2-bit on LLaVA-1.5-7B; KIVI 25.0.
- Video-LLM KV papers on temporal benchmarks: VidKV on TempCompass and others; OmniKVQuant on audio-visual benchmarks.

### Cited Findings
- AKVQ-VL reports MileBench Space Understanding and Scene Transition subtasks at 2-bit (numbers above). [HTML](https://arxiv.org/html/2501.15021v1)
- VidKV evaluates on VideoDC, VideoChatGPT, MovieChat, TempCompass and WorldQA, not VSI-Bench or VideoMME. [HTML](https://arxiv.org/html/2503.16257v2)
- SPEED-Q (low-bit on-device VLMs, 1–2B) evaluates general benchmarks, not VSI-Bench. A snippet reported 2-bit RTN collapsing to 0.12 on MMBench (UNVERIFIED). [arXiv](https://arxiv.org/abs/2511.08914)
- Spatial VLMs evaluated on VSI-Bench are reported only at full precision: VLM-3R (2505.20279), SpatialStack (2603.27437), DK-VLM (2610.22356). [VLM-3R](https://arxiv.org/abs/2505.20279); [SpatialStack](https://arxiv.org/abs/2603.27437); [DK-VLM](https://arxiv.org/abs/2610.22356)

### Inferences
- Spatial and metric tasks (distance, size, counting, relative direction) may depend on fine visual detail and positional precision more than captioning or general VQA do. Published "near-lossless" claims for visual tokens at 1–2-bit KV or W4A8 should not be assumed to carry over to VSI-Bench without testing. This is an inference, not a published result.
- Low-bit quantization of a spatial VLM evaluated on VSI-Bench appears to be an unoccupied niche as of November 2026.

### Gaps
- No source found on quantization robustness of 3D or geometry tokens (e.g., VGGT or point features fused into a VLM).
- No source found on how quantization affects metric-estimation subtasks specifically.
