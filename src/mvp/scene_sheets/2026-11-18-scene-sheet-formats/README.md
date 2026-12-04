---
id: 2026-11-18-scene-sheet-formats    # also the folder name: experiments/<id>/
title: Which scene-sheet format helps Qwen3.5-2B most on VSI-Bench, against video alone, with pipeline and gold sheets
owner: Tamara Grujičić, Nicolás Ramos Fernandez
created: 2026-11-18
status: planned              # draft | planned | running | analysing | done | abandoned
tags: [scene-sheet, prompting, format]
varies: [scene_sheet.source, scene_sheet.format]  # keys that differ between conditions
depends_on: [scene sheets of the 75 exported scenes (docs/scene_sheets_75.md, src/mvp/openvocab_adapter/hpc/run_sheets.sh)]
---

<!--
How to use this template
- Copy it to experiments/<id>/README.md, where <id> is YYYY-MM-DD-<short-kebab-slug> with the day it was written, as
  for tasks. Code that only this experiment uses (a sheet renderer, a prompt file, an analysis script) goes in the
  same folder.
- Keep every section and every Configuration key, so that all experiments record the same fields. Write n/a where one
  doesn't apply.
- Settle the question, hypothesis, conditions, comparisons and primary metric before the first run. Any later change
  goes in the Log, with the reason.
- Runs on the cluster are tasks for Dario (tasks/README.md): one task per run or group of runs, listed under Runs.
- Comments like this one are guidance. They don't show when the file is rendered, so deleting them is optional.
-->

# Which scene-sheet format helps Qwen3.5-2B most on VSI-Bench

**Outcome:** no format helps. Pipeline sheets lower the overall from 43.2 (video only) to 25.5–35.1, whatever the
format. Gold sheets raise it to 48.4–49.4, but only because they give away the counting answers; without counting
they are slightly below video only. The five formats are within 1 point of each other with gold sheets.

## Question

<!-- What we want to learn, in one or two sentences. -->

Which way of writing the scene sheet in the prompt (csv, markdown_table, json, markdown_kv or text) improves
Qwen3.5-2B's VSI-Bench score the most over the video alone? The sheet's content is the same in every format; only
how it is written changes. Each format is run with the pipeline's sheet and with the gold sheet, so that the effect of
the format can be told apart from the quality of the sheet's content.

## Hypothesis and what would change our mind

- **Expected result:** with gold sheets (G–K), every format beats video only (A), with the largest gains on the
  distance, direction and size questions (absolute distance, relative distance, relative direction, object size), and
  the differences between formats are clearer than with pipeline sheets. With pipeline sheets (B–F), the gains over A
  may be small or absent: `sheet_quality.md` finds that only 49% of questions have every named object in the pipeline
  sheet, and that 40% of the objects VSI-Bench treats as unique have several rows. In both sources, the differences
  between formats are smaller than the gain from adding a sheet at all.
- **Result that would prove the hypothesis wrong:**
  - no gold format beats A overall, or the gold formats help only on question types other than distance, direction
    and size; or
  - the spread between the best and the worst format is as large as, or larger than, the best format's gain over A
    (format matters as much as the sheet itself).
- **What we do next in each case:**
  - *Supported:* use the best format in the next scene-sheet experiments (e.g. `src/mvp/scene_sheets/scene_sheet_vs_video.md`).
    If several formats are within the smallest difference that matters of the best, take the one with the fewest
    tokens (csv, see the token table).
  - *No pipeline format helps, but gold formats do:* the problem is the sheet's content, not its format; improve
    the pipeline (re-identification, missed small objects; `sheet_quality.md`) before changing the format.
  - *No format helps even with gold sheets:* the model doesn't use the sheet as written; try reasoning before the
    answer or a different placement before more format variants.
  - *Format matters as much as the sheet:* keep the best format, and add a second model or seed before building on
    the result, since a format effect that large may not transfer.

## Background

<!-- What is already known: the results this builds on (numbers and paths, e.g. the README's tables), design notes in
docs/, earlier experiments, and papers in papers/ (file, page and verbatim quote). Mark anything that no result or
paper backs as an assumption. -->

- **Baseline model.** Qwen3.5-2B, thinking off, 16 frames: **43.5** overall on the full VSI-Bench (README, "Qwen3.5
  (VSI-Bench, 16 uniform frames)"; `experiments/results/zeroshot/vsibench/qwen3_5/qwen3_5_2B_f16.jsonl`). That run used
  `sampling: qwen` (16 frames over the whole video, per its `_summary.json`), not the sheets' frames, so it is not
  reused as condition A.
- **The sheets.** One pipeline sheet (VGGT + SAM 3 + tracking on the 16 `uniform128` frames) for each of the 2,728
  questions of the 75 exported scenes; all were made and passed their checks (`docs/scene_sheets_75.md`). Their
  quality is limited: on the 223 counting questions, the sheet has the right number of rows of the asked class for 38,
  too many for 97, too few for 52 and none for 36, because one object is often split into several rows (same doc).
  208 of the 2,728 pipeline sheets have no objects. The full comparison with the gold sheets is in
  [`sheet_quality.md`](sheet_quality.md) (made by `sheet_quality.py`): 73% of the objects the questions name have a
  pipeline row (97% in gold), 69% of pipeline rows are seen in only one of the 16 frames, and counts match gold in
  28% of (question, class) pairs.
- **Units.** Pipeline positions and sizes are in VGGT's relative units, not metres, with the origin at the first
  frame's camera (x right, y down, z forward); which way is up in the room can't be read from the sheet
  (`docs/scene_sheet_plan.md`, "Units and scale"; checked in `src/mvp/benchmarks/scene_sheet.py`). So the metric
  questions (absolute distance, object size, room size) can't be answered from the sheet's numbers alone.
- **Format choice.** The five formats come from work on how the way structured data is written in a prompt
  affects LLMs:
  - **Prompt format matters:** LLM accuracy is sensitive to prompt formatting (Sclar et al. 2024, ICLR; He et al.
    2024, arXiv 2411.10541).
  - **Table formats:** CSV is the most token-efficient, while Markdown and HTML are often more accurate (Sui et al.
    2024, WSDM, "Table Meets LLM"; Qiu et al. 2024, TQA-Bench, arXiv 2411.19504). These give csv and markdown_table.
  - **Markdown key-value records:** from the Improving Agents benchmark (blog, 2025). This gives markdown_kv.
  - **Natural-language templates:** from TabLLM (Hegselmann et al. 2023). This gives text.
  - **3D objects as text on VSI-Bench:** MLLMs have been given 3D object information as text on VSI-Bench (Yuan et
    al. 2026, GR3D, arXiv 2603.08592; Zhu et al. 2025, Struct2D).

  None of these tested the formats on a small VLM with 3D scene sheets, which is what this experiment does. TODO,
  not blocking the runs: add the PDFs to `papers/`, with page and verbatim quote for each claim.
- **Tokens.** The formats differ a lot in length; see the token table under Metrics.

## Design

### Conditions

<!-- One row per condition, and one column per key in `varies`. Every other setting is in Configuration.
Role: baseline, control, treatment, upper bound (e.g. a perfect sheet) or lower bound (e.g. neither video nor sheet,
which shows what the question text alone gives). Existing run: an earlier .jsonl reused as this condition, only if it
was run with exactly this configuration; compare on the questions both runs share.

Example, from docs/scene_sheet_plan.md (varies: [visual.video, scene_sheet.source]):
| ID | Condition | `visual.video` | `scene_sheet.source` | Role | Existing run |
|---|---|---|---|---|---|
| A | Video only | true | none | baseline | experiments/results/zeroshot/vsibench/spatial_mllm_sampling/4B_uniform16.jsonl |
| B | Sheet only | false | pipeline | treatment | |
| C | Video + sheet | true | pipeline | treatment | |
| D | Video + perfect sheet | true | oracle | upper bound | |
-->

A has no sheet; B–F have the pipeline sheet, G–K the gold sheet, in the same five formats.

| ID | Condition | `scene_sheet.source` | `scene_sheet.format` | Role | Existing run |
|---|---|---|---|---|---|
| A | Video only | none | none | baseline | none: a new run (the existing Qwen3.5-2B run used `sampling: qwen`) |
| B | Video + pipeline sheet, csv | pipeline | csv | treatment | |
| C | Video + pipeline sheet, markdown table | pipeline | markdown_table | treatment | |
| D | Video + pipeline sheet, json | pipeline | json | treatment | |
| E | Video + pipeline sheet, markdown key-value | pipeline | markdown_kv | treatment | |
| F | Video + pipeline sheet, text | pipeline | text | treatment | |
| G | Video + gold sheet, csv | gold | csv | upper bound for content | |
| H | Video + gold sheet, markdown table | gold | markdown_table | upper bound for content | |
| I | Video + gold sheet, json | gold | json | upper bound for content | |
| J | Video + gold sheet, markdown key-value | gold | markdown_kv | upper bound for content | |
| K | Video + gold sheet, text | gold | text | upper bound for content | |

The same question rendered in every format and source is in `examples/` (question 706:
`706_<source>_<format>.txt`).

### Comparisons

<!-- The differences between conditions that answer the question, fixed before the first run, e.g. "C − A: does the
sheet add anything to the video?", "D − C: how much do segmentation and VGGT errors cost?" -->

- **B − A, C − A, D − A, E − A, F − A:** how much each format of the pipeline sheet adds to the video. The best
  format is the one with the largest gain; this answers the question for the sheets we can actually build.
- **G − A, H − A, I − A, J − A, K − A:** the same with gold sheets: how much each format can add when the content is
  right, and which format is best without pipeline errors in the way.
- **B − G, C − H, D − I, E − J, F − K:** pipeline − gold per format, the cost of pipeline errors in each format.
- **Tables vs key-value vs text:** {B, C} (csv, markdown_table) vs {D, E} (json, markdown_kv) vs F (text), each
  group's per-question score being the mean over its formats; the same for G–K.
- Per question type for all of the above, to test the hypothesis that the gain is largest on distance, direction and
  size questions.

### Decisions

<!-- Choices the configuration alone doesn't explain (subset, frame count, model), each with its reason or source, as
in docs/idea.md. -->

| Decision | Choice | Why |
|---|---|---|
| One experiment, eleven conditions | A plus one condition per format and source, all on the same questions | the formats are compared with each other and with A question by question; separate experiments would let settings drift |
| Model | Qwen/Qwen3.5-2B, thinking off | the team's evaluation model; thinking is turned off by `QwenVL` for any Qwen3.5 model id (`src/mvp/models/qwen_vl.py`) |
| Frames | 16, `--sampling uniform128` | the sheets are built on exactly these frames (`adapter_report.json`: frames 0, 8, …, 127 of the 128); the eval refuses sheets with other sampling |
| Questions | the 2,728 questions of the 75 exported scenes, empty sheets included | the only questions with sheets; dropping empty sheets would make the formats' question sets depend on the pipeline |
| Sheet source | pipeline and gold | `sheet_quality.md` shows the pipeline sheets are noisy enough to hide a format effect; gold sheets (G–K) show the format effect on correct content, and pipeline − gold per format the cost of pipeline errors |
| Empty sheet | "The detector did not find the objects named in the question. This does not mean they are absent from the room." in every format | 208 pipeline sheets are empty, 205 of them where gold has the objects (`sheet_quality.md`); the earlier "No objects were found." read as if the objects weren't there |
| Same content in every format | one canonical object list, five renderers; checked by round trip on every question | so the format is the only difference (`src/mvp/benchmarks/tests/test_scene_sheet.py`) |
| Fields | id (`chair_1`, spaces as `_`), label, x, y, z, size_x, size_y, size_z, first_seen, num_frames; no volume, no cameras | the sheet's per-object content; `size` (volume) is off, behind a flag (`load_objects(volume=...)`) |
| Rounding | 3 decimals, no negative zero | pipeline extents have a median of 0.245 units, so 2 decimals lost about 2% at the median and turned 471 values into 0.00 |
| first_seen | the timestamp the video input shows for that frame, in seconds | the model sees `<t seconds>` labels, not frame numbers; one label per pair of frames, as Qwen's processor computes it (`frame_timestamps`, checked against transformers 5.20.1 on all 75 scenes) |
| Placement | after "These are frames of a video." and before the question | `build_prompt` in `src/mvp/benchmarks/vsibench.py`; without a sheet the prompt is unchanged |

## Configuration

<!-- The settings every condition shares. A key in `varies` has the value `varies` here, and its values in the
Conditions table. The values filled in are the code's defaults and the scene-sheet baseline (docs/scene_sheet_plan.md,
condition A: Qwen3-VL-4B, 16 frames uniform over the 128 VGGT frames, 51.9 on VSI-Bench): change them to what was
actually run. When an experiment changes something that has no key, add the key here and to experiments/TEMPLATE.md,
so that later experiments record it too. -->

```yaml
data:
  benchmark: vsibench
  split: full
  subset: src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/question_ids.txt  # the 2,728 ids of index.csv
  scenes: tasks/vggt_data/scenes.csv  # 75 exported scenes
  question_types: all          # all 10
  n_questions: 2728            # empty sheets included; the same questions in every condition

visual:
  video: true
  model: Qwen/Qwen3.5-2B       # revision: the cluster's cached snapshot, recorded by the smoke test (Runs) in model_revision.txt
  protocol: video
  nframes: 16
  sampling: uniform128
  layout: sit
  resolution: default

scene_sheet:                   # A has none; B–K as below
  source: varies               # pipeline in B–F, gold in G–K, none in A
  geometry: saved VGGT         # data/vggt, 128 frames
  frames: subset:uniform16
  sam3_prompts: full           # prompt_mode "full" in all 2,728 question.json files
  sam3: {backend: transformers, model: facebook/sam3@3c879f3, min_score: 0.5}
  tracking: {reid: true, conf_percentile: 55, min_points: 300}  # question.json of the sheets
  content: [position, size, first_seen, num_frames]
  units: varies                # pipeline (B–F): VGGT's relative units; gold (G–K): metres. Said in each source's preamble
  format: varies
  renderer: src/mvp/benchmarks/scene_sheet.py:render_sheet
  placement: between video and question  # after "These are frames of a video.", before the question

prompt:
  system: You are a helpful assistant.
  template: lmms-eval          # build_prompt in src/mvp/benchmarks/vsibench.py, with the sheet inserted
  reasoning: direct
  thinking: off                # enable_thinking=False
  max_new_tokens: 2048         # --max-new-tokens 2048; 16 cuts Qwen3.5's replies off before the answer (Log, 2026-11-19)
  decoding: greedy
  answer_extraction: final     # --final-answer: the letter or number the reply ends on (score_final); lmms-eval's first-word score kept as score_first

training: none
```

## Metrics and analysis

- **Primary metric:** VSI-Bench overall (lmms-eval's macro average over the 8 tasks: accuracy for multiple choice,
  mean relative accuracy for numeric answers) on the 2,728 questions, for each condition.
- **Secondary metrics:** score per question type; parse rate, the share of answers the extraction rule could read
  (an option letter for multiple choice, a number for numeric questions; `parsed` in `src/mvp/benchmarks/vsibench.py`,
  printed per run by `src/mvp/eval/compare_runs.py`); input tokens per question (`n_input_tokens` in each
  `.jsonl`); the debiased overall on the **1,249** of the 2,728 questions that are in VSI-Bench's debiased split
  (`test_debiased.parquet`, 2,362 questions; counted 2026-11-18), computed as in `src/mvp/reporting/tables.py` (no longer in the repository)
  (`summarize` on the debiased ids). Per type, the 1,249 are: appearance order 255, absolute distance 224, object
  size 165, relative direction easy 152 / medium 36 / hard 80, relative distance 147, counting 102, room size 54,
  route planning 34. Sheet tokens per format, with the Qwen3.5-2B tokenizer (`python -m mvp.benchmarks.scene_sheet --tokens Qwen/Qwen3.5-2B`, run
  2026-11-18):

  | format | mean | median | max |
  |---|---|---|---|
  | csv | 468 | 390 | 2,202 |
  | markdown_table | 562 | 466 | 2,620 |
  | json | 766 | 607 | 4,075 |
  | markdown_kv | 691 | 547 | 3,637 |
  | text | 707 | 560 | 3,731 |

- **Pipeline metrics:** the sheets are the same in B–F, so these are reported once, in `sheet_quality.md`: named
  objects found per question type, the 208 empty sheets, counts and relative sizes against gold. Also: objects per
  sheet (median 5, max 41); `prompt_mode` is `full` for all 2,728. The answer a fixed rule reads off the sheet alone:
  TODO, not blocking the runs.
- **Breakdowns:** question type, always. Also: dataset (ScanNet 1,177, ScanNet++ 882, ARKitScenes 669 questions);
  metric tasks (absolute distance, object size, room size) vs the rest, since the units are relative; relative
  direction easy, medium and hard; empty vs non-empty sheets.
- **Statistics:** every condition on the same 2,728 questions, compared question by question with A: how many get
  better and worse, with an exact two-sided sign test (ties left out), as in the README's space-aware vs uniform
  table. The ten condition − A comparisons are corrected together with Holm's method, at α = 0.05; the five
  pipeline − gold comparisons are a second family, also Holm-corrected. The tests are `sign_test` and `holm` in
  `src/mvp/eval/compare_runs.py` (they reproduce the README's 4B 16-frame row, 941 better / 888 worse,
  p = 0.22); `make_table.py` runs them all and writes the Results table. The table vs key-value vs text comparison is
  descriptive (no test).
- **Smallest difference that matters:** 2 points on the overall, 5 points on a single question type. A format "helps"
  if it beats A by at least that much and its Holm-corrected p is below 0.05; two formats closer than that are treated
  as equal, and the one with fewer tokens is preferred.

## Threats to validity and checks

<!-- Keep the rows that apply and add this experiment's own. Problems with running (memory, time limits) go in the
task files. -->

| Risk | How we'd notice | What to do |
|---|---|---|
| The 75-scene subset: 2,728 questions, chosen for many question types, so it leans towards larger scenes (`tasks/vggt_data/README.md`); some types are small (route planning 58, room size 75) | wide intervals for the small types | report per-type counts next to scores; read the small types as indicative only |
| One seed and one model: greedy decoding has no sampling noise, but a format effect may not transfer to another model | n/a within this experiment | state it as a caveat; repeat the best and worst format on a second model before building on a small format effect |
| Timestamps in the sheet don't match the video's: the sheet uses the VGGT export's fps (decord's average fps), while the eval reads the video with torchcodec if installed, else decord, else torchvision | the `<t seconds>` labels in a printed prompt differ from the sheet's `first_seen` values | run the fps check under Runs before the full runs |
| Empty sheets (208) dilute the format effect | empty-sheet questions score the same in B–F | report the breakdown by empty vs non-empty sheets |
| Pipeline vs gold differs in units as well as content: gold sheets are in metres (z up), pipeline sheets in VGGT's relative units (camera axes) | gold's gain over pipeline is largest on the metric questions (absolute distance, object size, room size) | read pipeline − gold on the metric questions as content plus units; the other question types compare content only |
| Noisy pipeline content hides the format effect: 51% of questions miss a named object, 40% of unique objects have several rows (`sheet_quality.md`) | B–F all close to each other and to A | compare formats on G–K too |
| Split objects: the sheet often lists one object several times | low counting scores in B–F | read counting separately; the pipeline metrics show how often |
| Format effect is confounded with length: json, markdown_kv and text are about 1.5–1.6× longer than csv on average | gains that track token counts | report tokens with each score |
| Linear-attention kernels: Qwen3.5 gives slightly different predictions with and without them (README: 89.6% identical) | n/a | run all eleven conditions in the same environment, with the kernels |

## Runs and cost

<!-- One row per run. A run can serve several conditions (one sheet job for B and C, say). Output: the folder with the
predictions (.jsonl), the summaries and the run's freeze.txt or environment.txt. -->

All commands run from the repository root on the cluster, at a commit with this folder, in the project's environment
(`.venv`, with the linear-attention kernels). The sheets of `run_sheets.sh` are in `tasks/openvocab_adapter/out/`.

**Checklist, before the runs:**

1. **meta.json exists.** Every scene needs `data/vggt/<dataset>/<scene>/meta.json` with `video_fps`, because
   `render_sheet` reads it for `first_seen`. This prints the number of scenes and any without `video_fps`, and stops
   with an error if a file is missing:

   ```bash
   python -c "import csv, json; s = {r['scene'] for r in csv.DictReader(open('tasks/openvocab_adapter/out/index.csv'))}; print(len(s), 'scenes; without video_fps:', [x for x in s if 'video_fps' not in json.load(open(f'data/vggt/{x}/meta.json'))])"
   ```

2. **Timestamp check with `--print-prompt`.** This prints the full prompts of `prompt_check_ids.txt` without loading
   the weights: 706 and 680 (ARKitScenes, 30 fps; 680's scene has a pair at exactly 139.65 s, where rounding is most
   fragile), 4853 (ScanNet, 24 fps) and 1776 (ScanNet++). The check then confirms three things: the video's
   `<t seconds>` labels are the sheet's timestamps, every `first_seen` is one of them, and each prompt is exactly
   `build_sheet_prompt`'s. This is also the first run of `QwenVL.render_prompt`.

   ```bash
   python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --sheet-source pipeline \
       --sheet-format csv --sheets-root tasks/openvocab_adapter/out \
       --ids src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/prompt_check_ids.txt --print-prompt 4 > prompts.txt
   python src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/cluster_checks.py prompts prompts.txt \
       --sheets-root tasks/openvocab_adapter/out
   ```

3. **20-question smoke test.** This runs A and B on `smoke_ids.txt` (2 per question type). It passes if both answer
   all 20, at least 90% of answers parse, and B's prompts are longer than A's. It then records the model's cached
   revision next to the outputs.

   ```bash
   python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --max-new-tokens 2048 \
       --final-answer --ids src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/smoke_ids.txt --out experiments/results/_scratch/ssf_smoke/A.jsonl
   python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --max-new-tokens 2048 \
       --final-answer --ids src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/smoke_ids.txt --out experiments/results/_scratch/ssf_smoke/B.jsonl \
       --sheet-source pipeline --sheet-format csv --sheets-root tasks/openvocab_adapter/out
   python src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/cluster_checks.py smoke experiments/results/_scratch/ssf_smoke/A.jsonl \
       experiments/results/_scratch/ssf_smoke/B.jsonl --n 20
   python src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/cluster_checks.py revision Qwen/Qwen3.5-2B \
       experiments/results/zeroshot/vsibench/scene_sheet_formats/model_revision.txt
   ```

**The 11 runs**, one command per condition. They are independent, so they can run in parallel, and each resumes
from its `--out` file if stopped:

```bash
COMMON="--model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --max-new-tokens 2048 --final-answer --ids src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/question_ids.txt"
OUT=experiments/results/zeroshot/vsibench/scene_sheet_formats
SHEETS=tasks/openvocab_adapter/out
python -m mvp.eval.vsibench $COMMON --out $OUT/qwen3_5_2B_A_video.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source pipeline --sheet-format csv            --sheets-root $SHEETS --out $OUT/qwen3_5_2B_B_csv.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source pipeline --sheet-format markdown_table --sheets-root $SHEETS --out $OUT/qwen3_5_2B_C_markdown_table.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source pipeline --sheet-format json           --sheets-root $SHEETS --out $OUT/qwen3_5_2B_D_json.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source pipeline --sheet-format markdown_kv    --sheets-root $SHEETS --out $OUT/qwen3_5_2B_E_markdown_kv.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source pipeline --sheet-format text           --sheets-root $SHEETS --out $OUT/qwen3_5_2B_F_text.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source gold     --sheet-format csv            --sheets-root $SHEETS --out $OUT/qwen3_5_2B_G_gold_csv.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source gold     --sheet-format markdown_table --sheets-root $SHEETS --out $OUT/qwen3_5_2B_H_gold_markdown_table.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source gold     --sheet-format json           --sheets-root $SHEETS --out $OUT/qwen3_5_2B_I_gold_json.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source gold     --sheet-format markdown_kv    --sheets-root $SHEETS --out $OUT/qwen3_5_2B_J_gold_markdown_kv.jsonl
python -m mvp.eval.vsibench $COMMON --sheet-source gold     --sheet-format text           --sheets-root $SHEETS --out $OUT/qwen3_5_2B_K_gold_text.jsonl
```

Record the commit each run was made at (`git rev-parse HEAD`) in the Log.

**Afterwards**, `PYTHONPATH=src python src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/make_table.py` does the rest. It
checks that the 11 files answer the same 2,728 questions, then writes the Results table below, `results.csv`, and
the LaTeX tables `results_pipeline.tex` (`tab:sheet-format`) and `results_gold.tex` (`tab:sheet-format-gold`).

**To see a prompt** without the cluster, use the exact text input the eval sends for one question, with each frame
pair's video tokens as one `<|video_pad|>`:
`python -m mvp.benchmarks.scene_sheet --question 706 --source pipeline --format csv --prompt` (`--source gold`, or
`none` for A; `build_sheet_prompt` in `src/mvp/benchmarks/scene_sheet.py`).

**Cost:** 0.5 GPU hours in all, measured: one B200 ran the checks and then the eleven runs side by side, in 31 minutes
(job 228061, 2026-11-19). The estimate before the runs was 2–2.5 GPU hours:
- **Basis:** the repository README times Qwen3.5-4B, 16 frames, on the full VSI-Bench (5,130 questions) at about 18
  min on one H100 with the kernels. There is no timing for the 2B.
- **Per run:** scaled to 2,728 questions, that is about 10 min per run as an upper bound for the 2B, before the
  sheet's tokens.
- **Sheet tokens:** the median is 390–607 per question for pipeline sheets, and gold sheets are about half as long.

The checks add a few minutes. No sheets are built (they exist) and nothing is trained.

## Results

<!-- make_table:start -->
Written by `make_table.py` from `experiments/results/zeroshot/vsibench/scene_sheet_formats` (2,728 questions per condition; scores ×100).

| ID | Sheet | Format | Overall | Count | Abs. dist. | Obj. size | Room size | Rel. dist. | Rel. dir. | Route | Order | Parsed | Sheet tokens | vs A: better / worse | p | Holm p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | none | 43.2 | 39.6 | 37.2 | 59.4 | 44.8 | 47.5 | 45.6 | 27.6 | 44.1 | 100.0% | – | – | – | – |
| B | pipeline | csv | 34.9 | 35.9 | 20.3 | 18.2 | 38.3 | 42.0 | 46.2 | 39.7 | 38.8 | 100.0% | 469 | 382 / 815 | 1.48e-36 | 1.04e-35 |
| C | pipeline | markdown_table | 35.1 | 36.4 | 22.4 | 16.7 | 45.3 | 38.5 | 47.1 | 34.5 | 39.8 | 100.0% | 563 | 387 / 814 | 1.87e-35 | 1.12e-34 |
| D | pipeline | json | 31.3 | 33.6 | 21.7 | 22.0 | 16.7 | 38.8 | 47.0 | 29.3 | 41.7 | 100.0% | 767 | 367 / 828 | 2.06e-41 | 1.65e-40 |
| E | pipeline | markdown_kv | 25.5 | 30.6 | 14.6 | 21.0 | 1.7 | 29.6 | 40.7 | 31.0 | 34.7 | 100.0% | 693 | 370 / 1012 | 3.66e-69 | 3.66e-68 |
| F | pipeline | text | 29.0 | 34.5 | 18.7 | 23.4 | 16.4 | 30.9 | 38.2 | 36.2 | 34.1 | 100.0% | 708 | 394 / 975 | 4.2e-57 | 3.78e-56 |
| G | gold | csv | 49.4 | 98.3 | 30.9 | 55.8 | 49.3 | 47.5 | 46.6 | 32.8 | 34.1 | 100.0% | 215 | 668 / 611 | 0.117 | 0.352 |
| H | gold | markdown_table | 49.4 | 98.1 | 32.7 | 60.6 | 49.7 | 41.7 | 47.6 | 31.0 | 34.1 | 100.0% | 269 | 691 / 602 | 0.0144 | 0.0718 |
| I | gold | json | 49.4 | 98.3 | 26.4 | 62.0 | 50.4 | 45.9 | 44.7 | 29.3 | 38.6 | 100.0% | 341 | 668 / 597 | 0.049 | 0.196 |
| J | gold | markdown_kv | 48.4 | 98.3 | 28.7 | 61.0 | 49.2 | 38.5 | 45.6 | 36.2 | 29.6 | 100.0% | 305 | 731 / 700 | 0.428 | 0.856 |
| K | gold | text | 48.7 | 98.3 | 30.1 | 62.0 | 49.2 | 40.6 | 42.1 | 36.2 | 31.0 | 100.0% | 281 | 725 / 708 | 0.673 | 0.856 |

Pipeline − gold, per format (better / worse: questions where the pipeline sheet scores higher / lower; Holm over the five formats):

| Format | Conditions | Overall difference | Better / worse / same | p | Holm p |
|---|---|---:|---:|---:|---:|
| csv | B − G | -14.5 | 372 / 858 / 1498 | 1.21e-44 | 1.21e-44 |
| markdown_table | C − H | -14.3 | 330 / 856 / 1542 | 2.88e-54 | 8.64e-54 |
| json | D − I | -18.1 | 361 / 872 / 1495 | 3.36e-49 | 6.72e-49 |
| markdown_kv | E − J | -22.9 | 244 / 893 / 1591 | 2.48e-87 | 1.24e-86 |
| text | F − K | -19.6 | 241 / 824 / 1663 | 4.53e-75 | 1.81e-74 |
<!-- make_table:end -->

### Examples

None picked yet; each condition's answers are in its `.jsonl` (Runs).

### What the results show

All 11 runs answered all 2,728 questions, and every answer could be read (parse rate 100%). The replies are a bare
letter or number (median length one character), so the first-word and the final-answer scores are identical in
every run: the 2,048-token limit changed nothing here.

- **Pipeline sheets make every format worse than video only.** The overall falls by 8 to 18 points, and each of the
  five drops has Holm p < 1e-34. Most of the loss is on the three questions that need real sizes and distances:
  on those the score falls by 26–31 points on average per question, against 2–10 points on the other question types
  (counting left out). Object size goes from 59.4 to 17–23 and absolute distance from 37.2 to 15–22. The pipeline
  sheets are in VGGT's own units, not metres, and the model reads those numbers as if they were metres: on the
  absolute-distance questions its median answer is 1.0–1.1, against 2.1 with video only (true median 2.0 m).
- **Gold sheets seem to help, but only on counting.** The overall rises by 5–6 points, but counting alone goes from
  39.6 to 98.1–98.3, because a gold sheet lists every labelled object of the asked class and the model just counts
  the rows. Without counting, the gold-sheet overall is 41.3–42.5 against 43.8 for video only. None of the gold
  overall gains passes the planned test (Holm p ≥ 0.07). A check that was not in the plan, leaving counting out,
  finds more questions made worse than better for every gold format (e.g. csv 511 better / 610 worse, p = 0.003,
  uncorrected).
- **Even correct coordinates in metres don't help on distances.** With gold sheets, absolute distance falls from
  37.2 to 26.4–32.7, relative distance stays the same or falls (38.5–47.5 against 47.5), and relative direction
  barely moves (42.1–47.6 against 45.6). The 2B model does not compute distances or directions from the coordinates
  it is given.
- **The format matters little.** With gold sheets the five formats are within 1.0 point overall. With pipeline
  sheets the spread is 9.6 points, and the tables (csv 34.9, markdown table 35.1) lose least, followed by json
  (31.3), sentences (29.0) and key-value lists (25.5). The two tables are also among the shortest formats.
- **Pipeline − gold** is 14–23 points against the pipeline for every format (all Holm p < 1e-43). Part of this is
  units rather than content (Threats), so it overstates what better detection alone would gain.

## Conclusion

- **Answer to the question:** no format improves Qwen3.5-2B's VSI-Bench score over the video alone. With pipeline
  sheets every format hurts, and the tables (csv, markdown table) hurt least. With gold sheets the only gain is on
  counting, where the sheet contains the answer, and the formats are equal within 1 point.
- **Hypothesis:** rejected. Gold sheets were expected to help most on distance, direction and size, and they don't
  help there at all; the gain over video only comes from counting alone. Format differences are not clearer with gold
  sheets but smaller. The case that applies is *"no format helps even with gold sheets"*.
- **Caveats:**
  - One model (the 2B), one seed and greedy decoding, on the 75-scene subset (2,728 questions; room size 75 and route
    planning 58).
  - The model answered in one word or number every time, so these results say nothing about a model that reasons
    over the sheet before answering.
  - The pipeline sheets differ from gold in units as well as content, so pipeline − gold mixes the two on the metric
    questions.
  - The format is compared on the same questions it would be chosen on; there is no held-out set. With no format
    helping, this does not change the conclusion.
- **Next:**
  - Leave counting out (or report it apart) whenever a gold sheet is compared with video only, since the gold sheet
    contains the counting answer.
  - Before trying more formats, fix what the pipeline sheet says: put it in metres (or leave sizes and distances
    out), and merge the objects split over several rows (`sheet_quality.md`).
  - Try the sheet with a model that reasons before answering (thinking on, or a larger model), since the 2B does not
    use coordinates even when they are right.
  - If a format is needed now, use csv: it is the shortest and among the best with both kinds of sheet.

## Running the pipeline (pipeline_v3 to pipeline_v4)

The follow-up tests of the pipeline sheet are written up in `pipeline_tests.md`. In short, none of them improved on
video only, and the sheet made distance answers significantly worse. The steps below make pipeline_v4's sheets for a
new set of scenes and test them, as was done for batch2_A (`prereg_batch2_A.md`, "How batch2_A's sheets are made").
Nothing under `data/` is in git: each step says what it reads and writes. "Local" means a CPU with numpy only; model
work (SAM 3, the tracker, Qwen) runs on Colab or the cluster.

| # | Where | Step | Reads | Writes |
|---|---|---|---|---|
| 1 | local | `batch_inputs.py geometry --export <vggt zip> --depth <depth zip> --scenes <scene list> --dense-root data/vggt --out <inputs>` | a VGGT export and its dense-depth add-on (`vggt_vsibench_batch2.zip`, `depth_vsibench_batch2.zip`) | `data/vggt/<dataset>/<scene>/depth.npy`, `depth_conf.npy`, `frame_indices.npy`; `<inputs>/<dataset>__<scene>/subset-uniform16/scene/` (adapted cameras, frames, depth) and `questions.jsonl`; zipped as `rerun_inputs_<set>_geometry.zip` |
| 2 | Colab CPU | `batch2_A_inputs.ipynb` (`batch_inputs.py questions`: the SAM 3 prompts, which need spaCy) | the code zip (`mvp-3d-vlm-rerun-batch2.zip`) and step 1's zip | `rerun_inputs_<set>.zip` |
| 3 | Colab GPU | `rerun_detection_batch2_A.ipynb` (`rerun_detection.py` with `track_many.py`: SAM 3 at `3c879f3` and the tracker, settings `rerun_detection.RUNS["pipeline_v3"]`) | the code zip and step 2's zip | `runs/pipeline_v3/` on Drive, one `DONE.json` per finished scene (it resumes after a disconnect); unzip to `data/rerun/pipeline_v3_<set>` |
| 4 | local | `pipeline_v3.py --run data/rerun/pipeline_v3_<set> --out data/rerun_sheets/pipeline_v3_<set> --scenes <scene list>` (settings `rerun_detection.FROZEN`) | step 3's tracks, `data/vggt`, VSI-Bench's gold metadata (downloaded if missing); without `--code` it builds the `src/` tree of the sizing commit `50fe543` itself | the sheets, and `<out>_unmerged` |
| 5 | local | `dedup_sheets.py --sheets data/rerun_sheets/pipeline_v3_<set> --runs data/rerun/pipeline_v3_<set> --out data/rerun_sheets/pipeline_v3_dedup2_<set>` | step 4's sheets, step 3's track scores | the deduplicated sheets |
| 6 | local | `trimmed_sheets.py --run data/rerun/pipeline_v3_<set> --unmerged data/rerun_sheets/pipeline_v3_<set>_unmerged --scenes <scene list> --code <src tree at 50fe543> --out data/rerun_sheets/pipeline_v3_trim10_<set>` | steps 3 and 4, `data/vggt` | the same rows with 10th–90th percentile boxes |
| 7 | local | `relations_v4.py --sheets data/rerun_sheets/pipeline_v3_dedup2_<set> --trimmed data/rerun_sheets/pipeline_v3_trim10_<set> --runs data/rerun/pipeline_v3_<set> --scenes <scene list> --out data/rerun_sheets/pipeline_v4_<set>` | steps 3, 5 and 6, `data/vggt` | pipeline_v4's sheets in metres, `relations_v4.json`, `scales_v4.json`; zipped as `scene_sheets_pipeline_v4_<set>.zip` |
| 8 | Colab GPU | `final_test2.ipynb` (A_video and pipeline_v4; it checks its inputs' hashes before running) | `mvp-3d-vlm.zip` (`git archive b381205`), the question ids, `explore_sheets.py`, `src/mvp/benchmarks/scene_scale.py`, step 7's zip; VSI-Bench's videos from Hugging Face | `ssf_final2_results/` (predictions, summaries, `preregistered_test.csv`) |
| 9 | local | `analyses/analyse_final2.py <results> <this folder> data/rerun_sheets/pipeline_v4_<set>` | step 8's results, step 7's sheets | the registered results recomputed, and the exploratory analyses |

Run every local step from the repository root with `PYTHONPATH=src`. The notebooks are written for batch2_A; for
another set, change the scene list, the ids file and the zip names in their first code cell. They also pin the
registered hashes, so a changed input stops them on purpose. `batch2_B_scenes.txt` is reserved for replicating
pipeline_v4 unchanged (`prereg_batch2_A.md`, "Replication and pooling"). The earlier sheets (pipeline_v3,
pipeline_v3_dedup, pipeline_v3_dedup_relations) are steps 3–5 alone, used with `confirm_v3.ipynb`, `final_test.ipynb`
and the dev200 notebooks.

## v5 on the dev scenes (revamped tracker with pipeline_v4's prompts and post-processing)

v5 combines the revamped tracker (`revamped-pipeline` at `119e603`: SAM 3 on all 128 VGGT frames, tracks joined by 3D
voxel overlap, the mask depth rule, tracks kept from 4 of 128 frames, sheets in upright axes) with pipeline_v4's
prompts (`fixed_v2`, synonyms pooled) and post-processing (point merge, question-conditioned dedup, median scale,
trimmed-box relations). The plan, what the smoke scene showed and the dev comparison are in `v5_dev_plan.md`. Every
step is on the 50 dev scenes, to choose one of four tracking configurations; nothing here is a test.

| Config | Detection score | `min_points` (mask rule) |
|---|---|---|
| `v5-his` | 0.55 | 50 |
| `v5-det` | 0.4 | 50 |
| `v5-pts` | 0.55 | 300 |
| `v5-ours` | 0.4 | 300 |

**1. GPU (the cluster): `v5_dev.py`, in two stages.** The revamped code is `119e603`'s, merged into this branch on
2026-11-25 (`6ead380`); `v5_dev.py` checks its files' SHA-256 before anything runs. Per scene, once: the 128-frame
geometry (the branch's `ensure_geometry`) and its upright frame, SAM 3 on every `fixed_v2` prompt and synonym of the
scene's questions with each detection kept from 0.2, and the pooled masks. Then the four configurations' tracks on
those masks, with a copy of the branch's tracker given `--det-score` and per-track scores (`v5_dev.patch_tracker`),
and one sheet folder per question with its `question.json`. A finished (configuration, scene) has a `DONE.json`; a
scene finished in all four is skipped entirely (no geometry, SAM 3 or pooling), so the same command continues after a
stop, and stage 2, with the same `--work` and `--out`, runs only the scenes stage 1 has not.

| Stage | Scenes (`--scenes`) | New scenes | `question.json` folders per configuration | SAM 3 prompts |
|---|---|---:|---:|---:|
| 1 (now) | `dev_scenes_stage1.txt`: the smoke scene + `dev_scenes_15.txt` | 16 | 593 | 214 |
| 2 (only when asked) | `dev_scenes.txt`: the 50 dev scenes | 34 (16 skipped) | 1,813 in all | 465 |

**Stage 1** (the smoke scene first, as a check; then the smoke scene and the 15 tuning scenes into `v5_dev`):

```bash
git fetch origin && git checkout scene_sheet_formats && git pull
E=src/mvp/scene_sheets/2026-11-18-scene-sheet-formats

# checks (CPU): 19 tests, 1 skipped (the smoke test needs the smoke run)
PYTHONPATH=src .venv/bin/python -m unittest discover -s $E -p "test_v5.py"

# smoke: one scene, all four configurations
echo scannet/scene0025_01 > /tmp/v5_smoke_scene.txt
PYTHONPATH=src .venv-ov4d/bin/python $E/v5_dev.py --scenes /tmp/v5_smoke_scene.txt \
    --work tasks/openvocab_adapter/v5_work --out tasks/openvocab_adapter/v5_dev_smoke

# stage 1: 16 scenes (the smoke scene's SAM 3 run is reused from --work)
PYTHONPATH=src .venv-ov4d/bin/python $E/v5_dev.py --scenes $E/dev_scenes_stage1.txt \
    --work tasks/openvocab_adapter/v5_work --out tasks/openvocab_adapter/v5_dev
cd tasks/openvocab_adapter && zip -r v5_dev_stage1.zip v5_dev
```

The smoke scene must end with `finished: {'v5-his': 1, 'v5-det': 1, 'v5-pts': 1, 'v5-ours': 1}` and, in each
configuration's `scannet__scene0025_01/all/`: `DONE.json`; `scene/tracks/summary.json` with `"association": {"rule":
"overlap", ...}`, `"min_track_frames": 4` and the configuration's `det_score`; a `tracks/<name>.scores.json` per
tracked name; 38 folders `sheets/q<id>/` with a `question.json`. In `--work`, `masks/sam3_raw/manifest.json` lists 128
frames and `"min_score": 0.2`. Stage 1 must end with `finished: {'v5-his': 16, 'v5-det': 16, 'v5-pts': 16,
'v5-ours': 16} of 16 scenes per config; failed: none`, and each configuration's folder in `v5_dev` must hold 593
`sheets/q<id>/question.json` (`find tasks/openvocab_adapter/v5_dev/v5-his -name question.json | wc -l`).
`v5_dev_stage1.zip` holds the tracks, cameras, adapter reports, upright frames and question records of the 16 scenes
(`--out` has no masks, frames or depth): about 70 MB (the smoke scene's four configurations are 4.3 MB).

**Stage 1's cost on the cluster:** about 1–1.5 hours on one B200/B300, 2 at most. SAM 3: 214 prompts on 128 frames
each, 30–50 minutes (8–13 s a prompt, the estimate the 50-scene plan used; Colab's L4 took 22.5 s a prompt on the
smoke scene, 270 s for 12, which would make it 80 minutes); tracking: about 30 s per configuration and scene on the
L4, 16 x 4 runs, about 30 minutes; the geometry conversion and pooling of 16 scenes, an estimated 10–20 minutes (not
yet measured on the cluster). The smoke scene adds about 10 minutes.

**Stage 2** (only when asked, after stage 1's go / no-go below): the same command on all 50 dev scenes, the same
`--work` and `--out`; it prints `50 scenes in ...: 16 already finished in every config (skipped), 34 to run` and must
end with `finished: {'v5-his': 50, ...} of 50 scenes per config; failed: none`, 1,813 `question.json` per
configuration. About 2.5–3.5 hours on a B200/B300 (465 SAM 3 prompts, 34 x 4 trackings).

```bash
PYTHONPATH=src .venv-ov4d/bin/python $E/v5_dev.py --scenes $E/dev_scenes.txt \
    --work tasks/openvocab_adapter/v5_work --out tasks/openvocab_adapter/v5_dev
cd tasks/openvocab_adapter && zip -r v5_dev_stage2.zip v5_dev
```

**2. Local (CPU): `v5_postprocess.py` and the stage-1 analysis.** For each configuration, with the dense depth in
`data/vggt`, which every dev scene has (the run's `depth.npz` is made again from it); `v5_dev_stage1.zip` unpacked
into `data/rerun/`:

```bash
for c in v5-his v5-det v5-pts v5-ours; do
  PYTHONPATH=src python $E/v5_postprocess.py --run data/rerun/v5_dev/$c --questions data/raw/VSI-Bench/test.jsonl \
      --gold-root tasks/openvocab_adapter/out_full --dense-root data/vggt --out data/rerun_sheets/v5_stage1/$c
done
PYTHONPATH=src python $E/v5_stage1_analysis.py --v4 data/rerun_sheets/pipeline_v4_dev50 \
    --v5-root data/rerun_sheets/v5_stage1 --out $E/analyses/v5_stage1.md
```

`v5_stage1_analysis.py` compares pipeline_v4's dev sheets (`pipeline_v4_dev50`, `index.csv` sha256 `a1ecafc0…`) and
the four configurations on the 15 scenes of `dev_scenes_15.txt` (the smoke scene is left out: it shaped the
configurations):

- **sheet quality:** named objects found; rows per real object (pipeline rows of a named class with one gold object,
  mean; 1 is right); count = gold; the box's longest side over gold's (median) and the share over 1.5x; the
  closest-point gap error between such boxes; the position error after one similarity alignment per scene
  (`explore_sheets.align`, median metres, and the scenes it fits);
- **relations against VSI-Bench's answers** (the relation text the prompt states): absolute distance, MRA and the
  median relation / truth; relative distance, the share whose stated closest object is the answer; each with the
  share of questions that have a relation, and paired with pipeline_v4 on the questions both have a relation for;
- **a simulated distance score against video only:** the relation's answer where there is one (the model copies
  relations), video only's otherwise, on the distance questions with a video-only answer
  (`results/dev200/A_video.jsonl`: 5 absolute and 10 relative-distance questions on these scenes). When the
  gold-sheet run's video-only answers for all 5,130 questions are in, `--video <its A_video.jsonl>` covers all 150.

**Exploratory.** These are tuning scenes: the configuration is chosen on them, and no difference here is a test.

pipeline_v4 on the 15 scenes, for reference (computed 2026-11-25, before any v5 result): named objects found 77.6%,
rows per real object 1.53, count = gold 49.6%, box side / gold 0.79 with 5.1% over 1.5x, gap error 0.60 m, aligned
position error 0.38 m (10 of 15 scenes aligned); absolute distance: a relation for 46 of 85, MRA 30.0, relation /
truth 1.03; relative distance: a relation for 24 of 65, closest right 70.8%; simulated distance score 39.3 against
video only's 44.0 (15 questions).

**Go / no-go for stage 2** (fixed 2026-11-25, before stage 1's results; `v5_stage1_analysis.go_no_go` applies it).
The best v5 configuration is the one with the highest simulated distance score (ties: fewer boxes over 1.5x, then
v5-his, v5-det, v5-pts, v5-ours). Stage 2 runs if it, against pipeline_v4 on the 15 scenes:

1. has a simulated distance score at least pipeline_v4's;
2. has an absolute-distance MRA and a relative-distance accuracy at least pipeline_v4's, each on the questions both
   have a relation for (a criterion with no such question fails);
3. has a median box side / gold at least as close to 1 as pipeline_v4's (in log ratio), with at most 5 points more
   boxes over 1.5x;
4. loses at most 2 points of named objects found.

Otherwise no stage 2: the box sizes or scale are fixed on the 15 scenes first (`v5_dev_plan.md`, open decisions), and
stage 1's analysis is run again. Stage 2 then checks the chosen configuration unchanged on the other 35 scenes.

**Model runs on the 15 scenes only.** The scenes have 555 questions: object counting 46, absolute distance 85, object
size 78, room size 15, relative distance 65, relative direction 137 (27 easy, 50 medium, 60 hard), route planning
12, appearance order 117. Of dev200, 63 are on these scenes (`dev200_stage1_ids.txt`): counting 3, absolute
distance 5, object size 10, room size 8, relative distance 10, relative direction 6 (1, 3, 2), route planning 11,
appearance order 10. dev200's video-only answers cover those 63; any other of the 555 needs a video-only run too.
Step C of `v5_dev_plan.md` (dev200 with the VLM) needs all 50 scenes.

**Agent prompt** for whoever runs step 1:

> Pull `scene_sheet_formats` to `86a54bd` (or later) and follow `src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/README.md`,
> section "v5 on the dev scenes", step 1, **stage 1 only**, on one GPU. (1) Run `test_v5.py` (19 tests, 1 skipped;
> any failure stops); `v5_dev.py` itself stops if the revamped code's files are not `119e603`'s. (2) Run the smoke
> scene and check what the README lists for it: 1 of 1 scenes for each of the four configurations, `DONE.json`,
> `summary.json` with association overlap, `min_track_frames` 4 and the configuration's `det_score`, a `scores.json`
> per tracked name, 38 `question.json` folders, and the SAM 3 manifest with 128 frames and `min_score` 0.2. (3) Run
> stage 1 (`--scenes $E/dev_scenes_stage1.txt`, 16 scenes: the smoke scene and the 15 of `dev_scenes_15.txt`); if it
> stops, run the same command again (finished scenes are skipped). It must end with 16 of 16 scenes for every
> configuration and no failed scene, and each configuration's folder must hold 593 `question.json`. (4) Zip
> `tasks/openvocab_adapter/v5_dev` as `v5_dev_stage1.zip`, as the README shows (no masks, frames or depth), and put it
> on the shared Drive folder; report the zip's size, the SAM 3 and tracking times from `DONE.json`, and the commit you
> ran at. Keep `tasks/openvocab_adapter/v5_work` and `v5_dev`: stage 2 reuses them. Do not run stage 2 until asked.
> Don't commit the outputs. Stop and report without changing anything if the code check, a test or a smoke check
> fails, or any scene fails. Don't edit code or settings.

## Log

<!-- Dated changes to the plan, reruns and bugs found, each with its reason. -->

- 2026-11-18: wrote the renderers (`src/mvp/benchmarks/scene_sheet.py`: csv, json, markdown_kv, markdown_table, text;
  3 decimals, `first_seen` timestamps), their checks (`src/mvp/benchmarks/tests/test_scene_sheet.py`, all passing),
  the eval options (`--sheet-source`, `--sheet-format`, `--sheets-root` in `src/mvp/eval/vsibench.py`), the token
  table and this plan. Added markdown_kv and markdown_table to the template's format values and first_seen to its
  content options. Fixed before the first run: Holm over the five format − A comparisons; smallest difference that
  matters 2 points overall, 5 per question type. Added `--print-prompt` to the eval, the sign test, Holm and parse
  rate to `compare_runs.py` (with tests), and counted the debiased questions (1,249 of 2,728). Open TODOs, none of
  which blocks the runs: (1) the revision of the cluster's cached Qwen/Qwen3.5-2B snapshot (Configuration,
  `visual.model`); (2) sources for the choice of formats (Background); (3) the pipeline metrics not computed yet
  (Metrics); (4) the Commit column under Runs, filled in when the runs are submitted.

- 2026-11-18: the pipeline sheets were compared with the gold sheets (`sheet_quality.md`, written by
  `sheet_quality.py`). 73.4% of the objects the questions name have a pipeline row, against 97.4% in gold, and only
  48.8% of questions have every one. 69% of pipeline rows are seen in a single frame, so large objects are split into
  several rows, and counts match gold in 28% of (question, class) pairs. 205 of the 208 empty pipeline sheets have
  gold objects, and 122 of them are object-size questions. Relative sizes are roughly right: the same largest object
  in 68% of questions, against 38% by chance. Gold misses only prompts matched to no class (route-planning
  landmarks, plus the `ceiling` + `light` and `shoe` extraction bugs). These changes follow, all before the first run:
  - Gold-sheet conditions G–K were added (upper bound for content), with `varies` now
    `[scene_sheet.source, scene_sheet.format]`. Noise at this level could hide a format effect in B–F; the same formats
    with gold content show the format effect on correct content, and pipeline − gold per format gives the cost of
    pipeline errors. Holm is applied to the ten comparisons with A as one family and to the five pipeline − gold
    comparisons as another.
  - The hypothesis now expects clearer format differences with gold sheets and possibly small gains with pipeline
    sheets, given the coverage and split objects above.
  - Threats now cover the units (gold in metres, pipeline in relative units), which make pipeline − gold a difference
    in units as well as content on the metric questions, and the noisy pipeline content.
  - The empty-sheet line changed from "No objects were found." to "The detector did not find the objects named in the
    question. This does not mean they are absent from the room.". In 205 of the 208 empty sheets the objects are in
    the room, and the old line read as if they weren't.
  - `make_table.py` (Results table, `results.csv`, LaTeX tables) and `cluster_checks.py` (prompt and timestamp check,
    smoke-test check, model revision) were added, both tested in `test_make_table.py`, so the analysis and the checks
    before the runs are scripted rather than done by hand.
  - `build_sheet_prompt(question_id, source, fmt)` was added to `src/mvp/benchmarks/scene_sheet.py`, with the CLI
    `python -m mvp.benchmarks.scene_sheet --question <id> --source pipeline|gold|none --format <fmt> --prompt`. It
    returns the exact text input the eval sends: the chat template with thinking off, the 8 `<t seconds>` labels
    with a `<|video_pad|>` per frame pair, the sheet and the question. Any condition's prompt can then be read without
    a GPU. It is tested against the Qwen3.5-2B tokenizer's chat template and against VSI-Bench's `test.jsonl` for all
    2,728 questions, and the `--print-prompt` check compares each whole prompt with it.
  - Runs lists a checklist and one command per condition, without job-system wrappers, so that each condition's
    settings are visible in the plan and the runs can be scheduled with whatever the cluster uses.

  TODO (1), the model revision, is now recorded by the smoke-test step (`model_revision.txt`), and TODO (4), the
  commit of each run, goes in this Log when the runs are made. TODO (3) is mostly resolved, since the pipeline
  metrics are in `sheet_quality.md`, but the answer a fixed rule reads off the sheet alone isn't computed yet. That
  part and TODO (2), the sources for the choice of formats, are still open, and neither blocks the runs.
- 2026-11-18: three fixes to the plan:
  - The cost estimate now covers the eleven runs only (about 2–2.5 GPU hours). The six-run figure from before G–K
    was removed.
  - `scene_sheet.units` is now `varies`, because pipeline sheets are in VGGT's relative units and gold sheets in
    metres.
  - The format choice now cites its sources instead of being marked an assumption. TODO (2) is reduced to adding the
    PDFs to `papers/` with page and verbatim quote.
- 2026-11-19, before the first run: answers may now be up to 2,048 tokens long and are scored on the answer the reply
  ends on (`--max-new-tokens 2048 --final-answer`, `score_final` in `src/mvp/benchmarks/vsibench.py`), instead of 16
  tokens scored on the first word. Qwen3.5 often reasons before answering even with thinking off, and 16 tokens cut it
  off before the letter: on the full VSI-Bench this lifts zero-shot Qwen3.5-2B (32 frames as images) from 36.6 to
  45.7 (repository README, "Decoding"). With 16 tokens a format that makes the model talk more would also be cut off
  more, and score lower for that reason alone. The parse rate now uses the same final-answer rule (`parsed(...,
  final=True)`, chosen by `compare_runs.parse_rate` and `cluster_checks.py smoke` when a run has `score_first`); the
  lmms-eval first-word score stays in each record as `score_first`.
- 2026-11-19, the runs: Slurm job 228061, one B200 (ixb3), 31 minutes, at commit 07bad18 plus the uncommitted
  2,048-token fix (its diff is saved as `uncommitted.diff` next to the outputs). The checks passed: the prompts and
  timestamps matched, and the smoke test answered and parsed 20 of 20 for A and B (mean input 2,599 and 3,076
  tokens). The eleven runs ran side by side on the one GPU, then `make_table.py` wrote the Results. Results,
  conclusion and the measured cost were written up the same day.
- 2026-11-20, a metric scale without gold (`metric_scale.md`, written by `metric_scale.py`): on the 34 scenes with a
  reliable oracle fit, one sheet unit is 2.34 m (median; IQR 1.91–2.74, range 0.62–5.12) and differs by dataset
  (ARKitScenes 2.88, ScanNet 2.03, ScanNet++ 2.34; Kruskal–Wallis p = 0.005). In 5-fold cross-validation by scene, a
  scale from typical object sizes times one calibration constant puts it within 30% of the true one in 82% of scenes
  (median error 16%; one constant: 68%), with centre distances 20% off against the oracle's 14% and no conversion's
  57%. With 34 scenes the gold-free conversions' intervals overlap; the clear gap is between any of them and no
  conversion. That conversion is now `--metric-scale priors` for pipeline sheets (`src/mvp/benchmarks/scene_scale.py`,
  applied at render time; tables only). Its calibration constant (0.8417) and fallback (2.293 m per unit) are fitted
  on the 24 reliable scenes outside `explore200_ids.txt`'s scenes (`metric_scale.py --fit`), and an object-size
  question leaves its own class out of the scale, so its answer does not come from the prior.
- 2026-11-24: the pipeline work after the format experiment is now in the repository: the code that makes
  pipeline_v3 and pipeline_v4 (byte for byte as `prereg_full_method.md` and `prereg_batch2_A.md` pin it), the
  notebooks as they ran, the pre-registration of the relative-direction test (`prereg_v3_relative_direction.md`,
  written before its run and not committed until now), each run's predictions (`experiments/results/`) and the analyses
  (`analyses/`). Three pre-registered tests were run, and none confirmed its hypothesis (`pipeline_tests.md`). The
  analysis scripts read the predictions from `experiments/results/` instead of the folders they were first run from, and
  `explore200_v3.ipynb` is the version that ran, not a later local edit of it.
- 2026-11-24: `pipeline_scorecard.py` changes, so that it can compare sheets made on all 128 frames (the pipeline's
  new default, `tasks/2026-11-24-dense-tracking.md`) with 16-frame ones:
  - "rows seen in only one frame" now counts the VLM's 16 frames as the prompt counts them (`mvp.benchmarks.scene_sheet`,
    visibility `auto`), and on 16-frame sheets every number is unchanged (checked against the script at `87f3685` on
    the 50 dev scenes)
  - new measures: rows per unique object, and the share of unique objects with two or more rows
  - new option `--scale oracle`: the priors scale's calibration was fitted on fragmented 16-frame rows, so it does not
    hold for whole-object rows

  Nothing registered here changes. `milestone4_video.py` keeps the original tracking as its default, and
  `rerun_detection.patch_tracker` still applies to it (`tests/test_openvocab_adapter.py`).
- 2026-11-25: v5 on the dev scenes, prepared (section "v5 on the dev scenes"). `v5_postprocess.py` ports pipeline_v4's
  post-processing to the revamped tracker's 128-frame tracks and upright axes: it reproduces the branch's own sheets
  of the smoke scene (scannet/scene0025_01) exactly before post-processing, and on its question 3139 the relation line
  names the right answer, where pipeline_v4's sheet has no row for the fan and gives none. The point merge joined
  nothing, the priors scale fails on the larger boxes (0.57 m per unit against 2.53 from the room and 1.91 from the
  door), and the boxes are about twice gold's size error, so the scorecard now leads with box-size measures (pipeline_v4
  and v5's sheets, already in metres, used as they are under the priors scale). `v5_dev.py` runs SAM 3 once with the `fixed_v2` prompts on all 128 frames and the
  branch's tracker four ways (`--det-score` and per-track scores patched in); `test_v5.py` tests what needs no GPU.
- 2026-11-25: v5's smoke scene on Colab (`v5_smoke.ipynb`, L4, code `f54ad23`; `v5_dev.py` uses a converted scene
  folder as it is, `geometry_ready`). Every smoke check passes: 1 of 1 scenes per configuration, overlap association,
  `min_track_frames` 4, each configuration's `det_score` and `min_points`, a `scores.json` per name, 38 question
  folders, SAM 3 on 12 prompts x 128 frames from 0.2 (270 s). Scene scannet/scene0025_01 only, so exploratory. On
  question 3139 all four have one row each of chair, pillow, keyboard, door and fan and their relation line names the
  door (the ground truth, D), where pipeline_v4 has no fan. Box sizes against gold (longest side / gold, median, over
  5 single-gold objects): v5-his and v5-det 1.03 with 40% over 1.5x, v5-pts and v5-ours 1.01 with 20% (pipeline_v4:
  0.85, 0%, over 4 objects); the 300-point rule brings the keyboard to gold's 0.49 m (2.35 m in v5-his, 1.22 in
  v5-det); the telephone is 1.34 m against 0.27 in all four. The 0.4 detection score adds rows (122 and 120 against
  112) that gold does not have (18 and 16 unmatched against 9). On this scene `v5-pts` leads; the dev run decides.
- 2026-11-25: the v5 dev run in two stages (section "v5 on the dev scenes"): stage 1 is the smoke scene and the 15
  tuning scenes (`dev_scenes_stage1.txt`), stage 2 the other 34, only after stage 1's go / no-go, which was written
  before any stage-1 result. `v5_dev.py` skips a scene finished in every configuration, so stage 2 reuses stage 1;
  `v5_stage1_analysis.py` compares pipeline_v4 and the four configurations on the 15 scenes (sheet quality, relations
  against the truth, a simulated distance score against video only) and applies the criteria; pipeline_v4's side is
  in the section. `dev200_stage1_ids.txt`: dev200's 63 questions on the 15 scenes.
