# Input catalogue

Paths are relative to the extracted package.

| File | Unit | Use |
|---|---|---|
| `inputs/split.json` | 135 video IDs mapped into 134 physical-room keys | Authoritative discovery and confirmation partition. Reuse room IDs across all analyses. |
| `inputs/revsi_heading_confirmation.csv` | 46 unique unordered pairs | Original-video heading test. Includes both prompts, one common option order, role IDs, two expected quadrants, zero-based half-open role spans relative to the question text. Add actual processor prefix offsets in the runner. |
| `inputs/revsi_heading_confirmation_audit.json` | Full selection audit | Source hashes, pinned public tokenizer, inclusion reasons, counts, strata and room concentration. |
| `inputs/revsi_heading_mirror_shortcut_test.csv` | 184 inputs, four per pair | Two headings × original/reflected whole video; each row has the expected quadrant and letter. Generate reflected input during inference from the same 32 underlying frames. |
| `inputs/revsi_colour_direction_contexts.csv` | 86 distinct contexts with two prompts each | Original-video, option-free attention study. Blank colour labels are intentional. The direction label gives geometric provenance. Query and answer-token locations must be resolved on the new prompt text. |
| `inputs/published_direction_index.csv` | 607 published question IDs | Join to ReVSI-32 or saved logits by published ID. Includes 318 four-option toward and 289 away items, room split, role IDs, labelled semantic answer, wording prior and 39 matched toward/away pairs. Here “correct” is the benchmark label, never a model prediction. The wording analysis uses the 232 confirmation items only. |
| `reference/selection/revsi_heading_candidates.csv` | 1,013 distinct pre-split pairs | Inventory and provenance. Do not score this file as confirmation. |
| `reference/selection/revsi_viewpoint_pilot.csv` | 92 four-question sets | Historical two-target illustration, mostly discovery rooms. Two-target confirmation coverage is in the audit. |
| `reference/ReVSI_report_interchange.txt` and `reference/ReVSI_report_upstream.txt` | Prior run reports | Completed maps, chosen layers and discovery-frozen ranks. Reports describe earlier slot/letter tests; label-only relabelling is a separate control. |
| `reference/vsi/` | Historical VSI-Bench protocol, prior swap-pair review and decoder diagram | Original component/head study. The provisional review is not the final aligned pair manifest. Resolve its successor in the research repository for any VSI analysis. |

The published direction index was reconstructed from the public ReVSI 32-frame test parquet, dataset revision `345a811321e2c9ec2b91a2e8df13e3a124584fa8`, file SHA-256 `86c70c4c52d9d0d8ed6dd5cb619ea61359d2be17a83f3a0a0fd2e843846dffdf`. Source: https://huggingface.co/datasets/3dlg-hcvc/ReVSI/tree/345a811321e2c9ec2b91a2e8df13e3a124584fa8/32_frame . Opposite-wording partners have the same scene, anchor, facing and target IDs. To compare their logits, align letters by quadrant or rerun with identical option order.

Expected populations: 46 selected heading pairs span seven rooms. The 20 side-only pairs cover six rooms, including four back pairs in one room; 16 of 20 are in two rooms. The 26 front/back-only pairs cover six rooms. Two aligned two-target combinations span two rooms without constant option order across their targets. Existing benchmark and discovery results have already informed the design. New model inference on the supplied heading and colour manifests is pending.
