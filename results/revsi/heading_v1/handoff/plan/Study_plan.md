# How SpaceTime-VLM uses geometry to answer relative direction questions

Final study plan   /   VSI-Bench and ReVSI   /   23 November 2026

Our primary question is whether SpaceTime-VLM represents an object’s left or right position relative to the observer named in the question. We will change which way that observer faces while keeping the room, the observer’s standing point and the target object fixed.

### The decisive comparison

In a confirmation video, imagine standing by the printer. The refrigerator is front-left when you face the TV and front-right when you face the microwave. Both questions show exactly the same refrigerator pixels. At decoder layer 9, we will copy the learned left/right component of the hidden states at the word “refrigerator” between the two runs, then measure which answer Qwen favours.

| Question | Evidence we will use |
| --- | --- |
| Does the target state depend on the observer? | The primary test uses 20 heading pairs where only left/right changes. Another 26 pairs change front/back while keeping the correct side fixed. |
| Does a shortcut explain the answer? | Cross the two headings with original and reflected videos. Test wording, screen position and answer letters separately. |
| What does adding VGGT change? | Compare SpaceTime-VLM with the separately trained LoRA-only baseline at the option lines. In SpaceTime-VLM, also bypass fusion during inference. |

### Current status and next action

The VSI-Bench maps and ReVSI subspace results nominate the sites. The room split, 46 heading pairs and 184 original or reflected inputs are prepared. The heading-pair patches and shortcut outcomes are upcoming. First verify the token spans in the actual checkpoints and rerun the frozen layer-9 edit by segment on the existing mirror pairs.

Pages 2–3 give the evidence behind these choices. Pages 4–7 specify the evaluation, causal interventions, shortcut tests and reporting. Page 8 covers the related component and encoder studies. Page 9 gives the run order and links to the frozen inputs. Page 10 specifies the paired colour and direction study.

## What the VSI studies establish

VSI-Bench provides the starting evidence for where to intervene. The model sees 32 sampled frames. Each relative-direction question names an anchor where the observer stands, a facing object that sets the observer’s heading, and a target whose direction the model must report.

### Geometric encoder analysis

Across 31 videos, we measured the variation of VGGT patch features before merging or projection. At the three encoder layers used for fusion, the effective ranks were 55.6, 8.4 and 5.2. The video mean accounted for 30.4%, 42.2% and 63.1% of feature energy, respectively. These statistics describe variation across patches. Establishing which dimensions affect an answer requires an intervention.

### Layer level analysis

With fusion on, the visual state at cell n receives a learned update, h⁺ = h + cₙ. Fusion off bypasses that addition. A donor supplies VGGT features from another scene while the original RGB stays fixed. Geometry-only reflection computes VGGT on reflected frames and maps those features back to the original cells. Whole-video reflection changes both RGB and geometry.

| Intervention | Completed observation |
| --- | --- |
| Geometry input | On 211 questions from 92 videos, seed-0 SpaceTime-VLM scored 91.0% with matching geometry, 69.2% with fusion off and 53.1% with donor geometry. With RGB held fixed, geometry-only reflection shifted the mean margin by −0.17 logits, with a 95% interval of [−0.41, 0.08]. |
| Hidden states | In separate on-to-off patches, visual states at decoder layer 3 recovered about 98% of the margin gap. Post-video text excluding the final prompt position recovered about 89% at layer 11. The final position alone recovered about 78% at layer 19. |
| Fusion updates | For 55 discovery questions, restoring the individual updates from VGGT layers 11, 17 and 23 at decoder layers 0, 1 and 2 recovered +0.31, +2.42 and +2.03 logits. Each number is a separate edit in the trained model. |
| Decoder components | Restoring the softmax self-attention output at post-video text positions recovered +2.45 logits at layer 7 and +2.63 at layer 11. Restoring it at the final prompt position recovered +2.36 at layer 15. |

### Attention to objects and individual heads

The target’s attention-to-area ratio compares its share of visual attention with its share of visual area. SpaceTime-VLM exceeded LoRA-only at softmax layers 7, 19 and 23 in both seeds. Target attention measures selectivity. The separate object-mask patch and individual-head studies test contributions to the answer. Their remaining steps are listed on page 8.

## What the ReVSI studies establish

The same video can support different correct quadrants when the observer changes heading. The existing mirror studies establish where left/right can be decoded and transferred as the whole video changes. The new experiment keeps the target physically fixed.

| Site and method | Observed result | Implication for the next run |
| --- | --- | --- |
| Layer 7 target word, linear readout | Left/right balanced accuracy was 0.42–0.52 across four runs. | This particular word, layer and readout gave little evidence for linearly readable side. Other positions remain plausible. |
| Layer 9 question tokens, SpaceTime-VLM | On mirror pairs, patching all question tokens in the frozen subspace transferred side in 92% / 90% of cases at seeds 0 / 1. Whole-state transfer was 88% / 86%. | Patch the target-word span separately. Whole-state edits of the target alone moved 21% / 23%, so distributed effects are plausible. |
| Option lines, both models | With text-aligned source and recipient lines, learned subspace edits transferred side across different questions in 86–97% of cases across checkpoints. | Use this shared site for the model comparison and align lines by quadrant text. |
| Layer 15 attention output at the final prompt position | SpaceTime-VLM’s left/right readout reached 0.93 / 0.94 balanced accuracy and agreed with the model’s chosen side 98% at both seeds. | Use as an answer-selection comparison. Earlier option reorderings left letters tied to line position. A label-only permutation can distinguish the two. |

### Frozen sites and ranks

At the layer-9 question residual in SpaceTime-VLM, use rank 16 for seed 0 and rank 1 for seed 1. At option lines use layer 13, rank 1, in both SpaceTime-VLM seeds and layer 12, rank 4, in both LoRA-only seeds. The question-site subspace was fitted only in SpaceTime-VLM. All four runs use their own basis.

These ranks were chosen on discovery rooms by cross-validation. Earlier confirmation maps informed the candidate layer ranges, and the rooms have contributed pooled behavioural and readout results. The heading outcomes are new tests with fixed sites; the study has prior exposure to these rooms.

## Which questions enter confirmation

Use the frozen ReVSI physical-room split and 32-frame videos. The published toward four-option questions comprise 195 discovery questions in 56 rooms and 123 confirmation questions in 46 rooms. The split records 64 confirmation rooms in total, including rooms with no published toward question.

### Generate questions without manual annotation

Use ReVSI 3D box centres to define the observer origin at the anchor and the forward axis toward the facing landmark. The signs of the target displacement along the observer’s right and forward axes determine the quadrant. Require unique object names, 32-frame visibility, the released size and corner rules, and at least 35° to the nearest quadrant boundary. Our conservative clearance rule requires 1.5 m between projected box footprints. The labels agree for all 318 published four-option toward questions.

A heading pair keeps the anchor and target fixed and changes the facing landmark. A VSI-Bench swap pair exchanges the anchor and facing roles. The published ReVSI toward set contains just one heading pair that flips side. Generated items form a separate evaluation and retain their own denominators.

| Frozen selection | Left/right changes | Front/back changes | Either |
| --- | --- | --- | --- |
| In confirmation rooms | 104 pairs / 9 rooms | 82 pairs / 8 rooms | 186 / 11 rooms |
| Token spans aligned | 28 / 6 rooms | 29 / 6 rooms | 57 / 7 rooms |
| After cap per room | 20 / 6 rooms | 26 / 6 rooms | 46 / 7 rooms |

### Selection and limits

Keep a common tokenised anchor prefix, equal-length facing spans and identical target and suffix IDs at the same positions. Cap each axis at eight pairs per physical room, alternate the two unchanged-coordinate strata and use a fixed hash order. Verify the saved spans with each checkpoint’s rendered multimodal prompt. The preparation used the public Qwen3.5-2B tokenizer.

Sixteen of the 20 left/right pairs come from two rooms. All four pairs with back answers come from one room. The 26 front/back pairs keep left fixed in 12 cases and right fixed in 14. The older 92-set pilot spans five rooms, four used for fitting. Use that file for illustration and the 46-pair manifest for inference.

## How to test the target word

The primary intervention transfers the frozen left/right subspace only at the aligned target-word tokens after decoder layer 9. It runs in both directions within each original-video heading pair, separately for SpaceTime-VLM seeds 0 and 1. The remainder of the decoder then computes the answer.

### First verify the edit on the original mirror pairs

Repeat the joint question-token edit, then patch anchor, facing, target and the remaining question tokens separately. Separate any post-target span from pre-target text. Record side transfer and front/back preservation against the original report. A weak target-only result on this calibration limits what a subsequent null on heading pairs can establish.

### Read the unedited target state

At the last target subtoken, project each unedited state onto the discovery-frozen basis. For a one-dimensional basis, orient its sign using discovery labels. For a higher-dimensional basis, fit a signed linear readout within that basis on discovery rooms and lock it before scoring. Compare the projected change under a side flip with the change when side is fixed. Score against both ground-truth side and the model’s unpatched choice, and display cases where they disagree. This separates evidence about the room from evidence about the answer Qwen is preparing.

### Intervene in the same checkpoint

For each aligned position p, let hᵣ be the recipient state, hₛ the source state and Q the frozen orthonormal basis. Replace the recipient state with the following value.

h′ᵣ = hᵣ + Q Qᵀ (hₛ − hᵣ)

Run target tokens alone as primary. Run the facing tokens, matched post-target question tokens and identical anchor prefix separately. Use identity, equal-rank random and discovery-fitted principal-component subspaces as controls. Check the identity and anchor patches against repeated unpatched runs. Any excess discrepancy calls for a hook or span audit before interpretation.

### Compare the two models and test acute VGGT input

At the option lines, compare SpaceTime-VLM and LoRA-only on the same questions and seeds using each checkpoint’s frozen basis. Align lines by quadrant text. In a secondary within-checkpoint analysis, repeat the SpaceTime-VLM edits with fusion off and record the unpatched margins, accuracy, projection scale and eligible counts. Fusion off bypasses the learned VGGT updates. LoRA-only was trained without those updates and still receives RGB video.

## Which shortcuts could explain the answers

Run unpatched behaviour first on all 184 prepared inputs per checkpoint. Then reuse the frozen readouts and edits to locate a candidate cue. Preserve option order within each four-condition set. For whole-video reflection, flip every RGB frame and recompute VGGT from the reflected frames in SpaceTime-VLM.

| Observer standing by the printer | Facing the TV | Facing the microwave |
| --- | --- | --- |
| Original video | Refrigerator is front-left | Refrigerator is front-right |
| Whole video reflected | Refrigerator is front-right | Refrigerator is front-left |

Reading across a row changes the instructed heading while keeping every pixel fixed. Reading down a column changes the video while keeping every word fixed. The 20 side-changing pairs give this crossed pattern. For each of the 26 front/back-changing pairs the four conditions span all four quadrants.

### Wording as a front or back cue

On 232 published confirmation questions, guessing front for “facing” and back for “facing in the opposite direction” gives 209 correct axis labels (90.1%). The exceptions are 15 toward questions with back answers and eight away questions with front answers. Compare the model’s signed front/back preference on these 23 exceptions and the 209 agreements, separately by wording. Retain the existing 39 matched toward/away pairs as a behavioural diagnostic. SpaceTime-VLM seed 0 repeated its toward answer on 33 pairs.

### Screen position as a left or right cue

Measure the target’s horizontal centre in the frames Qwen actually receives. Use verified per-frame masks or project the 3D boxes with matched camera poses and intrinsics, then account for preprocessing. A 32-frame visibility flag alone supplies no pixel coordinates. For this secondary diagnostic, use the median of the per-frame horizontal centres scaled to [0, 1], weighting each visible frame equally. Require at least three usable frames. Call medians below 0.45 left and above 0.55 right. Report central or missing cases and how often the target crosses the centre. These are proposed analysis cutoffs, fixed before scoring.

On screen/observer disagreements, compare screen side, correct side, layer-9 readout and predicted side. A same-video heading patch tests observer sensitivity at fixed pixels. A complementary cue-specific test shifts framing left or right while preserving the prompt, target visibility and physical layout. Equalise scale and padding, include a centred control, and recompute VGGT. Report framing-induced shifts separately. Agreement on conflict items identifies a candidate shortcut; a controlled intervention tests whether changing the cue moves the answer.

### Letters and line position

Relabel the four option lines while keeping their direction text and order fixed, then remap the expected answer letter. Report semantic quadrant, displayed letter and physical line on trials where they imply different outcomes.

## How to score and interpret the experiment

Resolve each option letter to its printed quadrant before scoring. Save all four logits. A correct answer can already lead the alternatives by several logits, so a continuous signed score is the primary endpoint.

### Primary effect and specificity

Let p(FR), p(BR), p(FL) and p(BL) be probabilities normalised across the four displayed options. Define the model’s preference for right and for front as follows.

S = log[(p(FR) + p(BR)) / (p(FL) + p(BL))]

F = log[(p(FR) + p(FL)) / (p(BR) + p(BL))]

On a side-changing pair, score S after patching minus S before patching, multiplied by +1 for a right source and −1 for a left source. Positive values favour the source’s correct side. Also report side-switch rate, front/back preservation, quadrant accuracy and the change in F. On front/back-only pairs report the magnitude of the unintended shift in S and side preservation. A causal front/back subspace would require its own fit and test.

### Unit of analysis

Use every eligible pair, including unpatched errors. Report jointly correct pairs as a sensitivity analysis with their denominator. Average the two transfer directions within each pair, the pairs within each physical room, and rooms equally. Show per-room estimates, leave-one-room-out results and each seed separately. Mark uncertainty from six primary rooms as limited. Treat reflected versions, transfer directions and seeds as repeated evaluations. On the 184 inputs, report side and front/back separately, the correct quadrant, and how many heading pairs are correct in all four conditions. Show front and back denominators.

| Observed pattern | Supported interpretation |
| --- | --- |
| Target edit favours source side at both seeds, exceeds controls and largely preserves front/back | The edited target-token component can causally shift the answer toward the side appropriate for the other heading in these rooms. Landmark identity is another possible contributor. |
| Unpatched projection follows heading, but the target edit has little effect | Side is readable there. This intervention gives limited evidence for a causal contribution from the isolated target span. |
| Transfer appears at option lines or the late answer site only | The evidence supports a change in answer selection. An earlier observer-relative representation remains open. |
| Screen position predicts errors and a controlled framing change shifts the answer toward screen side | Screen position contributes to the model’s judgement under that manipulation. Report the effect alongside the observer-heading result. |

## Component and encoder follow ups

The following studies test visual patches, individual heads, observer heading and encoder features. Each has its own controls and denominator.

### Do the visual patches covering the target carry the answer change

For the VSI-Bench whole-video mirror contrast, transfer component outputs at target-covered patches, an equal count of non-target patches in the same frames, the remaining visual patches, and the full mirror-matched visual grid. Reflect the grid column when matching patches. At each site compare target minus size-matched random within question. Check disjointness, per-frame counts and reproduction of the stored full-grid row. Both smoke tests passed for job 230712. Reconcile its full aggregate for both models before citing a target effect.

The attention-to-area measurement remains a separate forward study. A donor extension asks whether changing only the VGGT scene changes target selectivity. Run matching, fusion-off and donor geometry with the same RGB frames and object masks, and report raw target attention alongside the ratio. Label this as a secondary extension.

### Which individual heads contribute

Use the existing discovery maps to nominate object words near layer 7, option lines near layers 10–13 and the final prompt position at layer 15. Check the discovery manifests before repeating compute. Screen post-gate softmax self-attention head outputs and Gated DeltaNet head outputs at visual tokens, post-video text and the final prompt position. Run both patch directions and keep recovery and disruption separate. An all-heads patch must reproduce the corresponding whole-component output patch.

Freeze the selected heads and token masks before confirmation. Patch sets jointly, compare with distinct random sets matched by layer and set size, and measure leave-one-out effects. Enumerate all alternatives when fewer than 32 exist. Report a fully selected layer as having no same-layer alternative. Test the proposed object-word → option-line → final-position path and the final MLP by blocking the candidate intermediate site during restoration. Verify on the 37 VSI confirmation videos and disclose that 35 appeared as donors. A final held-out head-set estimate is unverified in the available record.

### Can a heading transfer across targets

Move the same pre-target facing-phrase activation into questions about two different targets. The geometric prediction must change left/right for one and front/back for the other. Only two aligned combinations remain in two rooms; their option orders differ across targets. Standardise option order across targets in a separately labelled exploratory run. Demonstrating transfer across different landmark identities would further distinguish a heading code from a representation of the named object.

### Which encoder features make spatial layout readable

Regress each object’s horizontal-plane coordinates from aligned, pooled VGGT features at layers 11, 17 and 23 in a common, well-defined coordinate frame. Derive quadrants from the three predicted positions. Compare Qwen’s RGB encoder and post-resampler features under identical alignment and discovery-only fitting. Earlier VGGT layers 6–7 are a layer-choice ablation. A coordinate probe alone cannot establish decoder use.

## Run order and study record

| Order | Work and saved output |
| --- | --- |
| 1  Verify and calibrate | Verify manifest hashes, room keys, span offsets after video-token expansion, labels and repeat-run tolerance. Run joint and per-segment mirror calibration. Save numerical differences and unpatched logits. |
| 2  Score behaviour | Run original and reflected heading questions in both models and both seeds. Save four logits, chosen quadrant, seed, checkpoint, room, pair, heading, video transform and option mapping per input. Score the published wording exceptions separately. Run the paired colour and direction attention measurements separately (page 10). |
| 3  Test the frozen subspaces | Read the target projections. Run two-way target, facing, anchor and post-target edits on original heading pairs, then the option-line comparison. Save site, rank, basis identifier, source/recipient, control, edited logits and deltas. |
| 4  Evaluate alternatives | Run label-only permutations and fusion off. Evaluate screen-side disagreements once target tracks are available. Report any framing intervention as an additional test. |
| 5  Report | Produce the per-room effects for both seeds, unchanged-axis controls, four-condition accuracy table and a continuous-score plot. Record exclusions, exact input hashes, source revision, frame IDs, tokenizer revision and runtime tolerances. |

### What the study can support

The primary figure should pair the signed shift in side preference with preservation of front/back, showing each room and both seeds. A consistent target-word effect under controls supports an observer-dependent side signal at layer 9. The two-target test, front/back subspace fitting and the causal role of specific visual cues require their own evidence.

### Study files and methods

[Frozen confirmation pairs](../inputs/revsi_heading_confirmation.csv)   ·   [Room and selection audit](../inputs/revsi_heading_confirmation_audit.json)   ·   [Four-condition evaluation inputs](../inputs/revsi_heading_mirror_shortcut_test.csv)

[ReVSI paper](https://arxiv.org/abs/2604.24300)   ·   [ReVSI annotations](https://huggingface.co/datasets/3dlg-hcvc/ReVSI/tree/main/metadata)   ·   [Activation patching (Zhang and Nanda)](https://arxiv.org/abs/2309.16042)   ·   [Distributed alignment search (Geiger et al.)](https://arxiv.org/abs/2303.02536)

## How the question changes attention to the same patches

Does asking about a target’s colour change which patches Qwen attends to compared with asking where the target is relative to the observer? Compare two instructions on identical frames, with identical object names and heading. This is a secondary appearance-versus-geometry test.

### Use a matched prompt for each task

“If I am standing by the printer and facing the TV, consider the refrigerator.” Follow this shared prefix with “What is its colour?” or “What is its direction?” and the same “Answer:” suffix. Measure attention at the final colon, before options or an answer. Use the 86 distinct scene–anchor–facing–target contexts from the 46 frozen pairs. They cover 26 scene–target instances across seven rooms before mask checks.

### Measure patch attention and hidden states separately

The video tokens precede the question in the causal decoder. With identical prefix tokens, position IDs and frames, the visual hidden states through the video prefix should match to repeat-run tolerance. The later text query can still give those same patches different attention weights. Verify this invariant on a smoke batch. Save the final text hidden state and self-attention output along with the patch weights.

At softmax self-attention layers 3, 7, 11, 15, 19 and 23, retain the row from the colon to visual keys, per query head. Average the eight heads for the primary summaries. Measure raw attention, share of attention within the object’s visible frames and attention-to-area ratio for the target, anchor and facing object. Reuse identical fractional masks across prompts. Plot the signed colour-minus-direction attention difference on identical frame grids.

### Compare models and test the prediction

Use SpaceTime-VLM and LoRA-only, seeds 0 and 1, on the same eligible contexts. The primary descriptive contrast is colour minus direction in target enrichment at layer 7. Show all six layers, both prompt conditions and all three object roles. The hypothesis is that colour increases selectivity for the target and direction increases selectivity for the reference objects. Estimate two-sided effects and report nulls and reversals. Average contexts within scene–target, targets within room, then rooms equally.

Attention maps require no colour labels. For the optional causal test, first obtain independently verified colours and defensible answer choices. Reduce the final text position’s attention to the target-covered visual patches within one task at a time and compare the correct-answer margin with a per-frame size-matched control. Save colour-label provenance and mask coverage. Report colour accuracy only for verified items.

Handoff files: inputs/revsi_colour_direction_contexts.csv and agent/COLOUR_DIRECTION.md. Generated prompts and any later colour labels are separate from the published ReVSI benchmark.

