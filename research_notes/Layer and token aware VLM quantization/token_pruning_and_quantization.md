# Layer-dependent visual-token compression in VLMs, and its combination with quantization (2024 to Nov 2026)

Notation used throughout: "cut layer $L$" = the decoder layer after which visual tokens are dropped, merged, frozen or exited. "Pre-LLM" = the method reduces tokens before the first decoder layer (not layer-dependent). Claims marked **[unverified]** come from prior knowledge and were not checked against the paper during this session; arXiv ids for those are given so they can be checked.

## Q1. Which methods drop or merge visual tokens inside the decoder after layer L, at which layer, with what savings, and on which video/spatial benchmarks?

### Takeaway
In-decoder methods form a clear family: one-shot drop at a shallow layer (FastV, layer 2), staged drops (PyramidDrop, SparseVLM, FrameFusion), full withdrawal of all visual tokens at a mid layer (VTW, DyVTE), and per-layer skipping or freezing (ShortV, Skip-Vision, YOPO, AdaVSkip). They typically report 40 to 65% FLOP cuts with small losses on image benchmarks. Video methods report 1.6 to 4x end-to-end speedups. Hardly any evaluate a layer-dependent cut on spatial or 3D benchmarks (VSI-Bench, ScanQA): the 3D pruning papers found (CoverPrune, EgoPrune, Merge3D) all work before the LLM or on the token set the LLM receives.

### Cited Findings

**Image-domain, in-decoder (layer-dependent)**
- FastV, "An image is worth 1/2 tokens after layer 2" (Chen et al., ECCV 2024, arXiv 2403.06764). It ranks visual tokens by text-to-vision attention at a shallow layer and drops them — [Stateful Token Reduction related work](https://arxiv.org/html/2603.00198v2); [P4Q discussion of FastV](https://arxiv.org/html/2609.34867). Default setting $K=2$, $R=50\%$, about 45% FLOP reduction on LLaVA-1.5-13B **[unverified numbers]** — [arXiv 2403.06764](https://arxiv.org/abs/2403.06764). A video follow-up uses FastV as a baseline with layer 3 and ratio 0.3 — [SharpV, arXiv 2511.08003](https://arxiv.org/pdf/2511.08003).
- PyramidDrop (Xing et al., CVPR 2025, arXiv 2410.17247). It splits the LVLM into stages and drops part of the image tokens "at the end of each stage" with a fixed ratio, motivated by the finding that "token redundancy progressively increases in the deeper layers". It reports 40% faster training and 55% fewer inference FLOPs on LLaVA-NeXT with "comparable performance" — [arXiv 2410.17247](https://arxiv.org/abs/2410.17247). Stage boundaries at layers 8/16/24 of a 32-layer LLM with $\lambda=0.5$ **[unverified]**.
- VTW, "Boosting Multimodal Large Language Models with Visual Tokens Withdrawal for Rapid Inference" (Lin, Lin, Lin, Ji; arXiv 2405.05803, v3 Jan 2025). It withdraws all visual tokens at one layer, so that "only text tokens … engage in subsequent layers". The layer is the first that meets a KL-divergence criterion on small held-out sets, and the paper claims over 40% less compute with performance maintained — [arXiv 2405.05803](https://arxiv.org/abs/2405.05803). AAAI 2025 venue **[unverified]**.
- DyVTE, "Accelerating MLLMs via Dynamic Visual-Token Exit and the Empirical Findings" (Wu et al., arXiv 2411.19628, v2 Jul 2025). Lightweight hyper-networks read the text-token state and "decide the removal of all visual tokens after a certain layer". Tested on LLaVA, VILA, Eagle and InternVL — [arXiv 2411.19628](https://arxiv.org/abs/2411.19628). A secondary summary says the removal happens around layer 17 with about a 0.5% drop — [search summary of 2411.19628](https://arxiv.org/pdf/2411.19628) **[layer/number unverified]**.
- ShortV (Yuan et al., ICCV 2025, arXiv 2504.00502). A "Layer Contribution" metric (output divergence when a layer's update to the visual or text tokens is removed) finds layers that are ineffective for visual tokens. Visual-token updates are frozen in about 60% of layers, giving 50% fewer FLOPs on LLaVA-NeXT-13B, training-free — [arXiv 2504.00502](https://arxiv.org/abs/2504.00502).
- HiMAP, "Lifting the Veil on Visual Information Flow in MLLMs" (Yin, Si, Wang; arXiv 2503.13108, Mar 2025). It prunes image tokens dynamically "at specific layers", motivated by an information-flow analysis, and reports about 65% less compute without performance loss — [arXiv 2503.13108](https://arxiv.org/abs/2503.13108).
- SparseVLM (arXiv 2410.04417) is a text-guided progressive sparsification inside the decoder — [listed in Stateful Token Reduction related work](https://arxiv.org/html/2603.00198v2). ICML 2025; about 61 to 67% FLOP cut at a 78% compression ratio with about 93% accuracy retained on LLaVA **[unverified]**.
- FitPrune (arXiv 2409.10197, AAAI 2025) fits a per-layer pruning recipe from attention statistics; about 54.9% FLOP cut on LLaVA-NeXT with about 0.5% accuracy loss **[unverified]** — [arXiv 2409.10197](https://arxiv.org/abs/2409.10197).
- LLaVolta (arXiv 2406.15473, NeurIPS 2024) applies stage-wise visual-token compression during training **[unverified details]** — [arXiv 2406.15473](https://arxiv.org/abs/2406.15473).
- YOPO, "Treat Visual Tokens as Text? But Your MLLM Only Needs Fewer Efforts to See" (arXiv 2410.06169) disables or thins visual computation (neighbour-aware attention, head pruning, visual-layer skipping) — [arXiv 2410.06169](https://arxiv.org/pdf/2410.06169). About 88% compute reduction on LLaVA **[unverified]**.
- Skip-Vision (arXiv 2503.21817) lets redundant visual tokens bypass FFN layers in training and drops them from the KV cache at inference — [arXiv 2503.21817](https://arxiv.org/html/2503.21817).
- AdaVSkip (arXiv 2609.15131, Sep 2026) argues that "important visual computation is not confined to early layers", so skipping is decided per input and per layer — [arXiv 2609.15131](https://arxiv.org/pdf/2609.15131).
- "Attend, Transform, or Silence" (arXiv 2606.31903, Jun 2026) skips at the operator level (attention vs FFN, separately per layer). It notes that whole-layer skipping can discard fine-grained evidence — [arXiv 2606.31903](https://arxiv.org/abs/2606.31903).
- ViCA (arXiv 2602.07574) lets visual tokens bypass self-attention and FFN entirely, with sparse vision-only cross-attention at selected layers (an architectural change) — [arXiv 2602.07574](https://arxiv.org/html/2602.07574v1).
- ParVTS (arXiv 2511.18875) uses early-layer migration of non-subject semantics with parallel execution — [arXiv 2511.18875](https://arxiv.org/html/2511.18875).

**Video, in-decoder**
- FrameFusion (Fu et al., ICCV 2025, arXiv 2501.01986) "applies token merging at initial successive layers followed by pruning in deeper layers". It cuts visual tokens by 70% for 1.6 to 3.6x end-to-end speedups and under 3% average performance impact, across six LVLMs (2B to 72B) and five video benchmarks, including spatial-temporal understanding — [arXiv 2501.01986](https://arxiv.org/abs/2501.01986).
- DyCoke (arXiv 2411.15024, CVPR 2025) combines temporal token merging before the LLM with dynamic pruning of KV-cache visual tokens during decoding; about 1.5x speedup and 1.4x memory saving **[unverified]** — [arXiv 2411.15024](https://arxiv.org/abs/2411.15024).
- Stateful Token Reduction (NVIDIA; arXiv 2603.00198, v2 Jul 2026) uses a progressive "low-to-high" in-decoder schedule (keep more tokens early, prune later) on Nemotron-Nano-V2-VL-12B and Qwen3-VL-8B. It reports a 3.8 to 4.2x prefill (TTFT) speedup at a 25% token budget and 5.567 s to 2.125 s (2.62x) end-to-end at 256 frames. Benchmarks: VideoMME, LongVideoBench, LVBench — [arXiv 2603.00198](https://arxiv.org/html/2603.00198v2). See Q4 for the hybrid-specific findings.
- FastVID (2503.11187), FlexSelect (2506.00993), METok (2506.02850), DynTok (2506.03990) and CDPruner (2506.10967) are related video token-reduction work, mostly pre-LLM or selection-based — [Stateful Token Reduction related work](https://arxiv.org/html/2603.00198v2).

**Spatial / 3D benchmarks**
- CoverPrune (Ling et al., arXiv 2608.13226, Aug 2026) is training-free and optimal-transport-based. It is inserted "immediately before the LLM prefill stage" (pre-LLM, not layer-dependent). On VSI-Bench with GS-Reasoner (full 64.70) it scores 59.76/58.27/56.83/52.66 at 20/15/10/5% retention, and with VLM-3R (full 60.90) 54.69 at 10%. On Scan2Cap, ScanQA and SQA3D it keeps about 99% at 10% retention. Tokens fall 6272 → 628, memory 33.5 → 23.8 GB; no end-to-end speedup is reported. Baselines: VisionZip, FastVID, DTC, EgoPrune — [arXiv 2608.13226](https://arxiv.org/html/2608.13226v1).
- EgoPrune (arXiv 2507.15428) is training-free pruning for egomotion video, evaluated on VSI-Bench at 70/50/30% retention — [arXiv 2507.15428](https://arxiv.org/pdf/2507.15428).
- EventPrune (arXiv 2605.19506) does cascaded event-assisted pruning for first-person dynamic spatial reasoning — [arXiv 2605.19506](https://arxiv.org/pdf/2605.19506).
- Cambrian-BEV (arXiv 2610.22700) replaces frame tokens with bird's-eye-view tokens and reports higher VSI-Bench scores with about 12.6x fewer LLM-side visual tokens (a redesign, not pruning) — [arXiv 2610.22700](https://arxiv.org/html/2610.22700v1).

### Inferences
- Reported cut layers cluster into "very shallow" (layer 2 to 3, FastV) and "about the middle" (VTW/DyVTE-style full exit; ShortV freezes about 60% of layers, which are mostly the later ones). This matches the interpretability picture in Q2.
- No paper found applies a VTW/DyVTE-style full exit or a ShortV-style freeze and then reports VSI-Bench or ScanQA. Spatial tasks (distances, counts, relative direction) plausibly need fine visual detail later in the network, so whether mid-layer exit transfers to them is an open, testable question.
- Several 2026 papers (AdaVSkip, operator-level skipping, Stateful) push back on "one fixed cut layer for all inputs". That suggests input-adaptive or per-operator cuts are now the state of the art.

### Gaps
- Exact layer indices and per-benchmark numbers for VTW, HiMAP, DyVTE and SparseVLM were not visible in the abstracts read; they need the full papers.
- The papers did not say whether FrameFusion's "spatial-temporal understanding" benchmark is a 3D/spatial benchmark like VSI-Bench.
- "Feather the Throttle" (arXiv 2412.13180) is believed to show that FastV-style shallow-layer attention ranking fails on localization tasks **[unverified]**; this matters for spatial benchmarks but was not checked.

## Q2. Interpretability evidence that visual information migrates to text tokens in middle layers, and whether it was turned into a measured speedup

### Takeaway
Several attention-knockout and information-flow studies agree that visual information is moved into question/text tokens in early-to-middle layers, and that later layers use visual tokens little. The pure interpretability papers (Zhang et al., Kaduri et al.) stop short of a measured wall-clock speedup; Kaduri et al. only shows a context-compression application. Efficiency papers (VTW, HiMAP, DyVTE, ShortV) cite this kind of evidence and do measure FLOP savings, choosing the cut layer with interpretability-style probes (KL divergence, layer ablation, flow analysis).

### Cited Findings
- Zhang, Yadav, Han, Shutova, "Cross-modal Information Flow in Multimodal Large Language Models" (CVPR 2025, arXiv 2411.18620) studies the LLaVA family on VQA with attention knockout. In lower layers the model "transfers the more general visual features of the whole image" into question tokens. In middle layers it moves question-relevant object information to the matching question-token positions. In higher layers the multimodal representation "is propagated to the last position". The abstract proposes no speedup; it frames the result as useful for "multimodal information localization and editing" — [arXiv 2411.18620](https://arxiv.org/abs/2411.18620).
- Kaduri, Bagon, Dekel, "What's in the Image? A Deep-Dive into the Vision of VLMs" (CVPR 2025, arXiv 2411.17491) uses attention knockout on InternVL2-76B, validated on LLaVA-1.5-7B. Query tokens act as global image descriptors, and blocking image-to-query attention collapses performance. Allowing image access only in the middle layers (about 25% of layers) causes only minor degradation — [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/html/Kaduri_Whats_in_the_Image_A_Deep-Dive_into_the_Vision_of_CVPR_2025_paper.html); [project page](https://vision-of-vlm.github.io). An "image re-prompting" application compresses context; secondary summaries say $K=5\%$ keeps 96% of performance with 12x fewer tokens **[unverified, project-page/secondary figure]** — [arXiv 2411.17491](https://arxiv.org/html/2411.17491v1).
- VTW (arXiv 2405.05803) is motivated by attention sinks in MLLMs: deep layers attend little to middle visual tokens, and visual information "migrates" into text tokens within the first few layers. The paper turns this into a measured compute reduction of over 40%, with the layer chosen by a KL criterion — [arXiv 2405.05803](https://arxiv.org/abs/2405.05803).
- HiMAP (arXiv 2503.13108): in shallow layers, image tokens inject most visual information into instruction tokens; in deeper layers they mainly interact among themselves. This is turned into layer-specific pruning with about 65% compute reduction — [arXiv 2503.13108](https://arxiv.org/abs/2503.13108).
- DyVTE (arXiv 2411.19628) describes three stages (early fusion, intra-modality modelling, multimodal reasoning) and finds that "visual tokens will stop contributing to reasoning when the text tokens receive enough image information". The exit point is learned per input — [arXiv 2411.19628](https://arxiv.org/abs/2411.19628).
- ShortV (arXiv 2504.00502) uses a layer-ablation metric ("Layer Contribution") to choose where visual tokens are frozen: about 60% of layers, 50% fewer FLOPs — [arXiv 2504.00502](https://arxiv.org/abs/2504.00502).
- Neo et al., "Towards Interpreting Visual Information Processing in VLMs" (arXiv 2410.07149, ICLR 2025) **[unverified details]**: object-token ablation, logit lens showing visual tokens aligning with vocabulary in later layers, and attention knockout showing that object information is extracted in middle-to-late layers — [arXiv 2410.07149](https://arxiv.org/abs/2410.07149).
- Golovanevsky et al., "What do VLMs NOTICE?" (arXiv 2406.16320, NAACL 2025) is a corruption and activation-patching pipeline for VLMs **[unverified details; no efficiency claim known]** — [arXiv 2406.16320](https://arxiv.org/abs/2406.16320).
- A counterpoint is AdaVSkip (arXiv 2609.15131): important visual computation is not confined to early layers — [arXiv 2609.15131](https://arxiv.org/pdf/2609.15131).

### Inferences
- The step from "information migrates by the middle layers" to "drop all visual tokens after layer $L$" is VTW's and DyVTE's design. Zhang et al. and Kaduri et al. give the causal (knockout) evidence, but neither publishes a wall-clock benchmark. A project that picks $L$ from activation patching or knockout and then measures real latency would fill a gap between the two literatures.
- Zhang et al.'s middle-layer "object-specific" transfer suggests that cutting too early (FastV-style layer 2 full drop) loses question-specific detail. That may matter more for spatial questions about particular objects.

### Gaps
- The checked sources did not show whether Zhang et al. or Neo et al. include any efficiency experiment in their appendices.
- Kaduri et al.'s quantitative compression result comes from secondary sources only.

## Q3. Work combining token removal/merging with quantization; are the savings additive?

### Takeaway
A small 2025 to 2026 literature exists: P4Q, QUOTA, QAPruner, Bi-VLM and SQAP-VLA. Its main finding is that naive stacking (quantize, then prune) is brittle, because quantization perturbs the attention scores used for in-decoder pruning, more so at deeper layers. Co-designed methods recover accuracy and give combined end-to-end speedups larger than either technique alone. No paper found isolates whether the speedups are exactly additive or multiplicative.

### Cited Findings
- P4Q (Jing, Shang, Zhang, Wang, Xiao; arXiv 2609.34867, 28 Sep 2026, preprint) — [arXiv 2609.34867](https://arxiv.org/html/2609.34867):
  - Pruning is pre-LLM, with selection on fake-quantized projector features. W4A4 PTQ of the decoder; the KV cache stays FP16 and the vision tower stays full precision. Calibration uses pruned sequences.
  - On LLaVA-NeXT-7B at 88.9% pruning (320 of 2880 tokens): 95.5% accuracy retention, 2.80x end-to-end speedup, 51.3% peak memory, 3.33x prefill speedup. Compared with FlatQuant W4A4 alone (95.3%, 1.83x, 70.8% memory), QuaRot (87.8%, 1.45x) and pruning-only methods (92.7 to 95.1%, 1.62 to 1.95x).
  - LLaVA-1.5-7B: 96.1%, 2.49x. Qwen2.5-VL-7B: 96.8% at 192 tokens.
  - Ablation (average retention): naive W4A4 + pruning 92.1%; + quantization-aware selection 92.5%; + pruned calibration 93.2%; full method 95.5%.
  - Key evidence for in-decoder cuts: on LLaVA-NeXT-7B, W4A4 changes FastV-style top-K rankings when selection happens at decoder layers 2/4/8/16. Mean absolute rank shifts are 7.7/9.4/12.4/21.6%, and 10.0/28.1/33.1/53.1% of the FP16 top-K set is replaced. The deeper the cut layer, the more quantization corrupts the selection.
  - Speedup is not decomposed by technique.
- QUOTA, "Towards Joint Quantization and Token Pruning of VLMs" (Li, He, Zhang, Cheng, Zhang, Liu; arXiv 2604.17320, Apr 2026) turns low-bit calibration signals into a layer-wise token-allocation schedule under W4A4 operators with a quantized KV cache. It reports 95.65% average retention keeping 30% of visual tokens, against about 94.3% for stage-wise combinations, and states that "naive stage-wise combinations are often brittle" — [arXiv 2604.17320](https://arxiv.org/abs/2604.17320). Models and speedups were not in the abstract.
- QAPruner (arXiv 2604.02816) adds a quantization-sensitivity term to pruning scores and finds that semantic-only pruning can make low-bit quantization error worse. It reports +2.24% over baseline at 12.5% retention — [arXiv 2604.02816](https://arxiv.org/pdf/2604.02816).
- Bi-VLM (arXiv 2509.18763) does ultra-low-bit PTQ and finds 90 to 99% image-token redundancy even in quantized models, which it uses to prune further — [arXiv 2509.18763](https://arxiv.org/pdf/2509.18763).
- SalQ-VLM (arXiv 2508.03351) is saliency-guided quantization that treats token pruning as orthogonal, with combination experiments in its Section 6 — [arXiv 2508.03351](https://arxiv.org/pdf/2508.03351).
- SQAP-VLA (arXiv 2509.09090) applies quantization-aware pruning to vision-language-action models — [P4Q related work](https://arxiv.org/html/2609.34867).
- KV-cache side:
  - CalibQuant (arXiv 2502.14882) quantizes the visual KV cache to 1 bit with channel-wise keys and keeps all tokens. It positions itself against token-dropping work — [arXiv 2502.14882](https://arxiv.org/html/2502.14882).
  - LOOK-M (arXiv 2406.18139) prunes or merges image-token KV entries — [arXiv 2406.18139](https://arxiv.org/pdf/2406.18139).
  - HAE (arXiv 2602.02197) reports 41% less KV memory through prefill and decode visual eviction — [arXiv 2602.02197](https://arxiv.org/pdf/2602.02197).
  - MadaKV (arXiv 2506.15724) argues against always evicting visual tokens first — [arXiv 2506.15724](https://arxiv.org/pdf/2506.15724).
  - No paper found evaluates KV quantization and visual eviction jointly (based on search results only).
- A 2026 survey of compression interactions in multimodal edge models (arXiv 2607.20981) says the effects of token compression, KV management and quantization "are coupled". It states that the interaction "has not been directly measured" and offers only a bound/hypothesis, no joint experiment — [arXiv 2607.20981](https://arxiv.org/html/2607.20981v1).
- MBQ, modality-balanced quantization (arXiv 2412.19509, CVPR 2025), weights calibration loss by modality sensitivity, but involves no pruning **[unverified]** — [arXiv 2412.19509](https://arxiv.org/abs/2412.19509).

### Inferences
- Speedups compound rather than simply add. In P4Q, pruning-only gives about 1.6 to 1.95x and W4A4-only about 1.83x, while the co-design gives 2.80x. That is above either alone but below their product (about 3.0 to 3.6x), which suggests the effect is sub-multiplicative. This is computed from P4Q's own table entries for different baselines, not from a controlled decomposition.
- For a layer-$L$ cut chosen from interpretability on the FP16 model, P4Q's rank-shift data predicts that the cut point and the token ranking may not transfer to a W4A4 model, especially for $L \geq 8$. A full-exit cut (VTW-style, all visual tokens dropped, no ranking) avoids the ranking problem, but the best $L$ may still move under quantization. No paper tests this.
- None of the joint papers prunes inside the decoder at a mid layer together with quantization; P4Q is pre-LLM, and QUOTA's insertion point is unclear.

### Gaps
- Whether QUOTA's schedule prunes inside the decoder (layer-wise) or before it, and which models it uses, was not visible in the abstract.
- No study found measures additivity with a 2x2 design (none / prune / quantize / both) for latency and accuracy.
- No work found combines a full visual-token exit (VTW/DyVTE) with weight or KV quantization.

## Q4. Token removal in hybrid linear-attention / state-space (Mamba-based) VLMs

### Takeaway
One directly relevant paper exists: NVIDIA's "Stateful Token Reduction" on a hybrid Mamba-Transformer VLM. It finds that removing tokens after Mamba layers is "more like compression than dropping", because the recurrent state already holds information from the dropped tokens. Hybrids tolerate later-layer reduction better than pure Transformers, but aggressive early pruning is unreliable. The pure Vision-Mamba (not VLM) pruning work deals with order and state disruption.

### Cited Findings
- Stateful Token Reduction for Long-Video Hybrid VLMs (Jiang et al., NVIDIA; arXiv 2603.00198, v2 Jul 2026) — [arXiv 2603.00198](https://arxiv.org/html/2603.00198v2):
  - Model: Nemotron-Nano-V2-VL-12B, with 62 layers (28 Mamba-2, 28 FFN, 6 attention), compared with Qwen3-VL-8B.
  - Mamba layers keep a recurrent state, so dropped-token information persists. A probe shows more absorbed information in the hybrid (45.2° vs 22.2° angular distance at 41% depth).
  - Token importance is sparse within a layer but unstable across layers, which makes aggressive early pruning unreliable.
  - Reduction is applied at attention layers, optionally at some Mamba layers. Mamba-layer scores use only the content-alignment term of the selective-scan recurrence, dropping the decay term.
  - Test-time average 61.88 vs 61.97 baseline. With training, 63.34 (+1.37). Qwen3-VL loses 2.43 and 3.75 points at 35% and 25% budgets.
  - 3.8 to 4.2x TTFT at a 25% budget.
- Pure Vision Mamba (classification and detection, not VLM) — [arXiv 2409.18962](https://arxiv.org/pdf/2409.18962); [MTR, arXiv 2507.14042](https://arxiv.org/pdf/2507.14042); [Dynamic Vision Mamba summary](https://www.swiftscholar.net/paper/69ce44e0b03fbbc8eb025f5a):
  - "Exploring Token Pruning in Vision State Space Models" (arXiv 2409.18962) finds that ViT-style in-place masking breaks Mamba's state propagation.
  - MTR (arXiv 2507.14042) is a training-free Mamba-aware importance score.
  - Dynamic Vision Mamba rearranges the sequence before each block.
- Vision SmolMamba (arXiv 2604.25570) does spike-guided pruning in spiking SSM vision models — [arXiv 2604.25570](https://arxiv.org/html/2604.25570).
- LinMU, "Multimodal Understanding Made Linear" (arXiv 2601.01322), appeared in a search on pruning plus quantization; its content was not checked — [arXiv 2601.01322](https://arxiv.org/pdf/2601.01322).

### Inferences
- In a hybrid or linear-attention model, a "cut after layer $L$" does not fully remove visual information from later layers. The recurrent state carries a compressed summary, so the interpretability rationale ("text tokens already hold the visual information") is reinforced by architecture. The saving is also smaller, because state-update cost is linear and only the attention layers get the quadratic saving.

### Gaps
- No token-pruning study was found for the early pure-Mamba VLMs Cobra (arXiv 2403.14520 **[id unverified]**) or VL-Mamba (arXiv 2403.13600 **[id unverified]**).
- No work found combines quantization with token reduction in hybrid or SSM VLMs.

## Q5. Efficient inference for 3D/spatial VLMs with geometry encoders (VGGT, CUT3R, Spatial-MLLM, VG-LLM, VLM-3R)

### Takeaway
Efficiency work on geometry-encoder VLMs is emerging but sparse, and all of it acts before the LLM: token merging (Merge3D on VG-LLM: 2.5x end-to-end), token pruning (CoverPrune on VLM-3R/GS-Reasoner), and built-in 2D-branch downsampling (Spatial-MLLM). None of it applies layer-dependent in-decoder cuts or quantization to these models.

### Cited Findings
- Merge3D (Pan et al., CVPR 2026) adds geometry-aware joint 2D-3D token merging to VG-LLM. Tokens fall from 1,623 to 564 (−65%) and end-to-end time from 10.58 s to 4.14 s (2.5x) — [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Pan_Merge3D_Efficient_3D_Multimodal_LLMs_via_Joint_2D-3D_Token_Merging_CVPR_2026_paper.pdf) (numbers from a search excerpt **[not read in full]**).
- Spatial-MLLM (NeurIPS 2025, arXiv 2505.23747) uses a VGGT-initialized 3D encoder. Its 2D branch merges 2x2 spatial and 2-frame temporal tokens, giving one-eighth the tokens of the 3D branch — [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/142b166c8b18b43774c4f0e0c1e9948e-Paper-Conference.pdf); [arXiv 2505.23747](https://arxiv.org/html/2505.23747).
- VLM-3R (arXiv 2505.20279, CVPR 2026) uses a geometry encoder that produces spatial and view tokens. It does not focus on token reduction, and lighter view-token encodings are listed as future work by a third-party note — [arXiv 2505.20279](https://arxiv.org/html/2505.20279); [paper note](https://en.papernotes.org/CVPR2026/multimodal_vlm/vlm-3r_vision-language_models_augmented_with_instruction-aligned_3d_reconstructi/).
- CoverPrune (arXiv 2608.13226) is pre-LLM pruning on GS-Reasoner and VLM-3R; VSI-Bench numbers are in Q1. Related: DTC (voxel token compression for 3D QA), ToSA (spatially aware token merging), SR-3D (2509.13317), GS-Reasoner (2510.13800) — [arXiv 2608.13226](https://arxiv.org/html/2608.13226v1).
- ViPS (arXiv 2607.15054) distils several visual priors into lightweight branches to keep single-encoder cost, evaluated on VSI-Bench — [arXiv 2607.15054](https://arxiv.org/pdf/2607.15054).
- Geometry-encoder-side acceleration of VGGT itself exists, e.g. FastVGGT (arXiv 2509.02560) with token merging in VGGT global attention and block-sparse global attention for VGGT (arXiv 2509.07120) **[both unverified this session]** — [arXiv 2509.02560](https://arxiv.org/abs/2509.02560); [arXiv 2509.07120](https://arxiv.org/abs/2509.07120).

### Inferences
- For a VGGT-style spatial VLM, nobody appears to have tested a layer-$L$ visual-token exit (VTW/ShortV-style) together with quantization on VSI-Bench. Merge3D, CoverPrune and P4Q each cover one piece: 3D token merging, pre-LLM 3D pruning, and pruning plus W4A4 on 2D benchmarks.
- On GS-Reasoner, VSI-Bench is much more sensitive to pruning than ScanQA/SQA3D under CoverPrune: about 92% kept at 20% retention, against about 99% at 10% on the general 3D tasks. Spatial benchmarks are therefore the stricter test for any cut-layer method.

### Gaps
- Not found: quantization studies of Spatial-MLLM, VG-LLM, VLM-3R or CUT3R-based VLMs; or any end-to-end latency breakdown separating geometry encoder vs LLM cost for these models.
- Merge3D's exact numbers and benchmarks came from a search excerpt; the full paper was not read.
