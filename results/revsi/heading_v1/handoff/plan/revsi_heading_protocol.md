# Does the decoder represent the target's side relative to the instructed observer?

## Question and scope

Keep the video, anchor and target fixed. Change only the facing landmark. Does transferring part of the decoder state at the same target-word tokens move the answer to the side appropriate for the other heading? Evaluate generated ReVSI questions as a separate experiment. The original benchmark accuracy comes from published questions.

## Build the evaluation set before running the models

The candidate CSV has one unordered pair per dataset, scene, anchor, target and pair of facing IDs. It includes both prompts, their common option order, both correct answers, angular margins and any matching published object-role triples. Object IDs used as landmarks can differ in token length. The CSV is an inventory before split and tokenizer filtering.

The inventory covers the 381 scenes with released annotations. It uses the four-option toward template, unique object names, the 32-frame visibility flag, and the published object-size, angular and corner rules. The clearance check uses the minimum distance between the exact horizontal box footprints, requiring at least 1.5 m for every object pair in each prompt. This conservative version also guarantees the 3D distance threshold. The benchmark generator uses sampled surfaces. The labels agree on all 318 published four-option toward items. The CSV includes 695 side-only pairs across 33 scene IDs and 318 front/back-only pairs across 26, spanning 38 scene IDs together. Each pair can run independently of whether a second target is available.

1. Join by dataset and scene ID to the original frozen physical-room mapping in results/revsi/split.json. Keep only confirmation rooms. Record the split hash and counts of matched, unmatched and ineligible scenes. Pool visits and rescans by the frozen room key.
2. Before scoring, form the strict position-aligned set. Require identical tokenized prefixes through the anchor, equal-length facing spans and identical input IDs and positions for the shared suffix, including the target. Retain the full prompt and span indices. Give exclusions by axis and room.
3. Proposed cap per physical room is eight distinct pairs per axis. Within the left/right group alternate front and back strata while available, and within the front/back group alternate left and right strata. Start with the smaller nonempty stratum. Break ties using a fixed SHA-256 ordering over the dataset, scene and role IDs. Apply to the common eligible set across the checkpoints before viewing logits. Record paired sets with a second target separately.
4. Report counts before and after filtering and capping, including independent rooms, back cases and repeated individual prompts. For the primary estimate, average the two transfer directions within a pair, pairs within each room, then rooms equally. Show per-room effects and leave-one-room-out sensitivity. Estimate uncertainty by resampling rooms only when coverage supports it. Report seeds separately. The frozen rooms have already contributed pooled behaviour and earlier readout summaries.

## Tests in order

| Stage | Intervention or measurement | Interpretation |
|---|---|---|
| 1. Segment check on existing mirrors | In SpaceTime-VLM, apply the frozen layer-9 left/right subspace separately to the anchor, facing span, target span and remaining question tokens. Repeat the joint edit as a reference and split pre-target and post-target tokens explicitly for any later-token analysis. | Shows which edits have measurable transfer under the original contrast. If an isolated segment is weak even on mirrors, a weak heading edit there has limited diagnostic value. |
| 2. Heading readout | On unedited heading pairs, extract the frozen projection at the final subtoken of the target. For rank one, orient its sign on discovery data. For higher rank, fit a signed scalar readout within the frozen subspace on discovery only and lock it before scoring. Compare changes in the expected direction on side-only pairs with changes on side-preserving pairs. | Tests whether the signal changes with the observer while the target and its scene position are constant. |
| 3. Heading patch | Patch the frozen subspace at target-word tokens alone as primary. Run facing only and the identical anchor prefix as controls. Run matched post-target question tokens separately. At each aligned position use h_recipient + QQᵀ(h_source − h_recipient). Run both directions and both seeds. | Target-only transfer supports use of heading-conditioned information at the target. A heading-sensitive activation can also retain the facing landmark's identity. |
| 4. Model comparison | Patch text-aligned option lines in both separately trained models using their own frozen subspaces. SpaceTime-VLM uses decoder layer 13 and LoRA-only uses layer 12. Run the same paired items. | Compares the use of directional information at the answer options across models. Attribute immediate VGGT-input effects using fusion on/off within SpaceTime-VLM as a secondary analysis. |
| 5. Specificity and scope | Run label-only relabelling with direction texts and line positions fixed. Follow with fusion off and report unpatched behaviour in each condition. If warranted, measure 3D position recoverability in VGGT, the Qwen RGB encoder and the resampled visual features. | Tests letter versus line position, the contribution of the learned updates during inference, and which encoder stages make spatial layout readable. |

Use the original discovery-frozen ranks. The layer-9 question site uses rank 16 at seed 0 and rank 1 at seed 1. SpaceTime-VLM uses rank 1 at both option-line sites and LoRA-only uses rank 4. Include random and discovery-fitted PCA subspaces of matching rank, an identity patch and the shared anchor-prefix check. Confirm that the two unpatched anchor-prefix states agree to repeat-run tolerance. Patching that shared prefix should leave each recipient’s output logits at its own unpatched values.

## Decision and outcomes

For side-only pairs, sum the option probabilities within right and left and take the log of their ratio, resolving letters to their displayed quadrant on each prompt. The primary effect is the patched-minus-original log odds, signed toward the source's correct side. Score all eligible pairs, record unpatched accuracy and report both the side change and front/back preservation. Show the paired subset with both original predictions correct as a sensitivity analysis. Report the same side metric on front/back-only pairs, where the correct side stays fixed, and compare the magnitudes of unintended side changes with the controls. These pairs test specificity of the existing side subspace. They do not establish a front/back subspace.

A positive target-token result under controls supports a causal, heading-dependent side signal in the decoder. Stronger evidence for a reusable heading requires transferring the same pre-target state into questions about two targets whose predicted changes differ. If testing that stronger claim, report the number of distinct shared prefixes and independent rooms as well as target count. To isolate geometric heading from landmark identity, test transfer across landmark identities or scenes with matched geometry. Freeze this extension separately when room coverage is known.

Source data and benchmark generation rules are available here. [ReVSI annotations](https://huggingface.co/datasets/3dlg-hcvc/ReVSI/tree/main/metadata) · [Official question generator](https://github.com/3dlg-hcvc/revsi/blob/main/qa_generation/obj_rel_dir_qa.py).

Candidate CSV SHA-256 `8495a8aaf43645cf613a3e360e5bdc172a6ab7d48fc2eac87851f12a1476897e`

Released 3D annotations SHA-256 `8f20c44a115e72e393bc71d31a1512696f88bd9d592c9e9bc6740d6bd7fc1377`

Released visibility flags SHA-256 `633ebabc421872e3e43215064f8b9ce991162b7cdd5a0776e733e6213d6e4748`
