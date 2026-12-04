# Definitive experiments: overview and common methodology

Written 2026-11-27. This folder will hold the experiment files sent to the cluster to gather the data for the final
report: one file per experiment, each a clean version (Results, Conclusion and Log empty). This file comes first:

1. what each experiment does and what it seeks to show;
2. the methodology they share;
3. what each experiment changes;
4. the runs they share;
5. what must exist before any run, and the code that does it;
6. how to run the experiments on the cluster.

Where an experiment's own README (`experiments/<id>/README.md`) disagrees with this file, this file wins. The README
stays the record of what was run before. Experiment 2 is the exception: it is done, and `2_gold_sheet_relations.md`
describes it as registered and run.

## What to run now (for the cluster)

- **Done, don't rerun:** experiment 2 (gold sheet and relations), experiment 7 (sheet statistics, apart from the
  287-scene rerun below), and experiment 1 (formats), whose runs already exist.
- **First:** the 287-scene pipeline_v4 rebuild and `drop_excluded.py`, as in 6.9, then experiment 7 again on the new
  build.
- **Then, in this order:**
  1. experiment 3, pipeline vs video (`run_3_pipeline_vs_video.sh`, 3.3);
  2. experiment 4, camera path (`run_4_camera_path.sh`, 3.4);
  3. experiment 5, concise CoT (F1, R17) only. The full-scale structured CoT runs are dropped: `run_5_cot.sh` runs
     only R1, R3, R5 and R17 (3.5).
- **If compute allows:** experiment 6, model size: the 4B and 9B with the gold sheet (R20, R22; `run_6_model_size.sh`,
  3.6, 6.5). Appreciated, but optional.
- **If `definitive.py env` stops** because the code changed since experiment 1's runs, stop and tell us; don't edit
  anything.

## 1. The experiments

| # | Experiment | Source | Varies | What it seeks to show |
|---|---|---|---|---|
| 1 | Scene-sheet formats | `2026-11-18-scene-sheet-formats`, as redesigned on 2026-11-25 | sheet format | which way of writing the gold sheet helps most over the video alone |
| 2 | Gold sheet and relations (done) | `2026-11-19-gold-sheet-relations` | sheet source, video | whether a correct sheet helps, whether precomputed relations help beyond it, and how much is left without the video |
| 3 | Pipeline sheet vs video | `scene_sheet_vs_video.md`, as redesigned on 2026-11-25 | sheet source, video | the same as 2 with the sheet we can build, and what the pipeline's errors cost against gold |
| 4 | Camera path | `2026-11-20-camera`, as redesigned on 2026-11-25 | cameras, format | whether the camera's path adds anything to the pipeline's objects, and in which form |
| 5 | Structured and concise CoT | `2026-11-19-structured-cot`, `2026-11-25-concise-math-cot` | reasoning, sheet source | whether a concise CoT (F1) answers the computing tasks better from the gold sheet than answering directly, and how far it stays from the given relations |
| 6 | Model size (new) | none | model | whether a larger model uses the gold sheet better, answering directly |
| 7 | Sheet statistics (new, no model) | none | – | how far pipeline_v4's sheets are from gold's: what they find, count, size and place, and what their relations and simple rules give |

The 2026-11-25 redesigns are in the shared document "Scene-sheet final experiments: cluster run prompts" (prompts 2–4). The
`varies` keys are TEMPLATE.md's, as follows:

- sheet source: `scene_sheet.source`
- sheet format: `scene_sheet.format`
- video: `visual.video`
- cameras: `scene_sheet.cameras`
- reasoning: `prompt.reasoning`
- model: `visual.model`

How each one works:

1. **Formats.** Video only, and the video with the gold sheet written as csv, a markdown table, json or text; the
   sheet's content is identical in every format. With correct content, a difference between conditions comes from how
   the sheet is written, not from the pipeline's errors.
2. **Gold sheet and relations (done).** Five conditions:
   - video only;
   - video + gold sheet;
   - video + gold sheet + the closest-point distances between the objects the question names;
   - the two sheets without the video.

   It separates two effects: what a correct sheet gives (almost only counting) and what stated distances give (the
   distance questions, where they state the answer). It also measures the token cost of frames only, sheet only and
   both.
3. **Pipeline vs video.** Experiment 2's five conditions, with pipeline_v4's sheet and relations in place of gold's.
   Each condition has a gold twin on the same questions, so pipeline − gold is the cost of the pipeline's errors.
4. **Camera path.** Video only, then the pipeline's objects with and without the camera's path. The path comes in three
   forms: a camera table, a compass path in text, and one narrative of the walk. Each camera form has an objects-only
   control in the same format.
5. **Structured and concise CoT.** A concise CoT, F1, with the gold sheet on the three computing tasks (absolute
   distance, relative distance, object size), against direct answers with the video alone and with the gold sheet,
   and the gold sheet with relations answered directly (the upper reference), all on the same questions. Structured
   CoT is not rerun: its pilot did not help (3.5).
6. **Model size.** Qwen3.5-2B, 4B and 9B, each with the video and the gold sheet, answering directly.
7. **Sheet statistics.** No model: pipeline_v4's sheets measured against their gold counterparts on every question
   (counts, misses and duplicates, box sizes, positions after a per-scene alignment, the scale, the relations, fixed
   rules reading only the sheet). It says which of the pipeline's errors lie behind experiments 3 and 4.

## 2. Common methodology

Every experiment uses these settings unless section 3 says otherwise. They also replace the defaults in
`experiments/TEMPLATE.md`, several of which are stale: relative units, `subset:uniform16`, `first_seen`, 16 new
tokens, the first-word answer.

### 2.1 Model and decoding

- **Model:** `Qwen/Qwen3.5-2B` (experiment 6 adds `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B`). Thinking is off: `QwenVL`
  turns it off for every Qwen3.5 id.
- **Prompt:** the system prompt "You are a helpful assistant.", lmms-eval's template (`build_prompt` in
  `src/mvp/benchmarks/vsibench.py`), and the layout `sit` (video, then question).
- **Decoding:** greedy, up to 2,048 new tokens in every condition, direct and CoT alike.
- **Answer rule:** `--final-answer` (`score_final`): the last "Answer: X", else the last lone letter or the last
  number. lmms-eval's first-word score stays in each record as `score_first`.
- **Batches:** the eval's defaults (`--batch-size 8 --token-budget 120000`, up to 8 questions of one video), the same
  for every run of a model.
- **One environment:** every run of every experiment at one commit, in one environment, with the linear-attention
  kernels. Qwen3.5's answers differ with and without them (repository README: 89.6% identical). Each model's revision is
  the cached snapshot, recorded by the smoke test in
  `experiments/results/zeroshot/vsibench/definitive/model_revision_<model>.txt` (e.g. `model_revision_qwen3_5_2B.txt`).

### 2.2 Video

- **Frames:** 16, with `--sampling uniform128`. These are frames `np.linspace(0, 127, 16, dtype=int)` of the 128 VGGT
  frames, the same 16 the pipeline's sheets are built on. Qwen merges the frames in pairs and shows one timestamp per
  pair.
- **Sheet-only conditions** use `--no-video`: the same prompt without the video and without its sentence ("These are
  frames of a video."), so it starts with the sheet.

### 2.3 Questions

- **Questions:** VSI-Bench's questions on 287 of its 288 scenes: 5,125 of its 5,130 questions, all 10 question types
  (8 tasks), the same questions in every experiment and condition (`analysed_ids.txt`, which every run passes to the
  eval as `--ids`).
  - `data/raw/VSI-Bench/test.jsonl` must have SHA-256 `aa3ff8cc2010e555f4f865ff96483812ec0b275005b68562f53bb114ad4db9db`.
  - Questions with an empty sheet stay in.
  - Experiment 5's concise CoT (F1) keeps the three computing tasks: 2,494 questions (`computing_ids.txt`).
- **One scene left out** (`excluded_scenes.json`):

  > We exclude 1 of the 288 scenes (5 of 5,130 questions) from every condition, gold included, so all comparisons
  > share the same 5,125 questions. VGGT misreconstructs the first frame of arkitscenes/42897550, so it fails the
  > pipeline's input checks.

  - The check is `adapt_vggt.py`'s "world frame is frame 0's camera": the scene's first camera is 24° from where VGGT
    puts the first frame, and its depth disagrees with the other 127 frames.
  - The questions left out: 253, 254, 568, 746 and 5132 (object size 2, room size, absolute distance, route planning).
  - scannetpp/7831862f02 stays in. It had failed the adapter's patch check on frame 125 alone, which no sheet uses; the
    check now reads only the frames a scene uses (2.5).
  - `definitive.py inputs` checks the lists against `test.jsonl`. Runs made before the exclusion (experiment 1's, and
    experiment 2's five) answered all 5,130 questions: `drop_excluded.py` (6.9) moves the 5 out of them and
    recalculates the analyses.
- **Datasets**, the only split of the scenes that the analyses report (the analysed scenes):

  | Dataset | Scenes | Questions |
  |---|---:|---:|
  | ScanNet | 88 | 2,071 |
  | ScanNet++ | 50 | 1,458 |
  | ARKitScenes | 149 | 1,596 |

### 2.4 Gold sheets

- **The build:** `tasks/openvocab_adapter/out_full`, built by
  `src/mvp/scene_sheets/2026-11-19-gold-sheet-relations/build_gold_sheets.py` from `prompts_full.jsonl`.
  - Hashes: index.csv `22e0ee1e…`, objects.csv `bc0214c9…` (that README's Runs, step 1); `check_sheets.py` must end
    with OK.
  - The boxes are VSI-Bench's labelled boxes, each turned to fit its object (since `980cf00`).
- **Units and fields:** metres, in the dataset's frame, z up. Fields: `id, label, x, y, z, size_x, size_y, size_z`. Gold
  sheets have no per-frame field, so appearance order cannot be read from them.
- **Axes:** z points up, as in the pipeline's sheets. The horizontal axes and the origin are the dataset's, not the
  first camera's. No VSI-Bench answer depends on them:
  - distances, sizes and areas don't change under a horizontal rotation or a shift;
  - relative direction is posed from objects, not from the frame.

  So gold sheets stay in their own frame.
- **Relations (`--sheet-source gold_relations`):** the closest-point distances between boxes (`scene_sheet.box_gap`).
  - A distance table for every question with at least two named classes in the sheet: 3,210 of the 5,130.
  - An answer line for absolute- and relative-distance questions: their distance, or each option's distance to the
    reference object.

### 2.5 Pipeline sheets: pipeline_v4

The pipeline is pipeline_v4 as registered (`src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/prereg_batch2_A.md`), with its
own detection, tracking and post-processing, at 16 frames. Only how its sheet is written changes:

- upright axes, in place of the first camera's;
- `visible` ranges, in place of `first_seen` and `num_frames`;
- a preamble that says how the metres were estimated.

| Stage | pipeline_v4 here | The registered run, where different |
|---|---|---|
| Frames | the VLM's 16 (`subset:uniform16`) | |
| Geometry | the saved 128-frame VGGT run's cameras and **dense depth** (`depth.npy`, `depth_conf.npy`, `frame_indices.npy` in `data/vggt/<dataset>/<scene>/`), cut to the 16 frames; never the patch-point fallback (`--patch-depth-fallback`): a scene without dense depth stops the build | |
| Prompts | each question's extracted prompts (`prompts_full.jsonl`) under the `fixed_v2` set: multi-word names kept together, plural names, synonyms (`rerun_detection.SYNONYMS_V2`). A name's prompts are pooled (`rerun_detection.pool_masks`), and of two detections from different prompts at IoU ≥ 0.5 the lower is dropped. "room" is kept as it is | |
| SAM 3 | `facebook/sam3` at `3c879f3`, transformers backend, detections kept from score 0.2, tracked from 0.4 | |
| Tracking | the registered tracker (`rerun_detection.RUNS["pipeline_v3"]`, through `track_many.py`; `milestone4_video.py` unchanged): centroid association (within 5% of the first frame's diagonal), the global depth filter (the sequence's 55th percentile of confidence, at least 300 points), re-identification on (`reid_sim` 0.6, `reid_radius_frac` 0.15), a track kept if seen in 1 of the 16 frames | |
| Rows | rows of tracks seen in one frame dropped below score 0.5; the point merge at 0.5 m (`rerun_detection.FROZEN`) | |
| Sizes | full-extent boxes by v4's sizing rule (`scene_sheet_creator.py` at `50fe543`), along the upright axes | along the first camera's axes |
| Dedup | for distance and direction questions, one row per named object (`dedup_sheets.py`'s rule) | |
| Axes | upright (`src/mvp/openvocab_adapter/upright.py`): z up from the fitted floor, the floor at z = 0, the origin on the floor below the first camera, y the way that camera faces. A scene without a floor plane falls back to the cameras' up; the build lists those scenes | the first camera's: x right, y down, z forward |
| Scale | metres. Per scene, the median of three estimates (`relations_v4.py`): the priors scale (`scene_scale.py`), the room-height scale (2.5 m) and the door-height scale (2.0 m), with heights measured along z. Every sheet and camera of the scene is multiplied by it. Nothing is fitted to gold | heights along the cameras' mean down axis |
| Relations (`pipeline_relations` only) | `relations_v4.py`'s, appended after the sheet, only when the sheet has a row for every named object. Absolute and relative distance: the closest-point distances between the trimmed (10th–90th percentile) boxes, and for relative distance the closest option. Relative direction: the direction the rows imply, on the floor plane | direction in camera 0's x–z plane |
| Fields | `id, label, x, y, z, size_x, size_y, size_z, visible`. `visible` gives the stretches of the 16 frames the object is seen in, in seconds, with bridged visibility: one missed frame between two sightings counts as seen | `first_seen`, `num_frames` |
| Preamble | in metres, said to be estimated from the scene (object sizes, the room's height and doors), with the upright sentence (`scene_sheet.UPRIGHT_AXES`) | "estimated from typical object sizes", the first camera's axes |
| Empty sheet | `scene_sheet.EMPTY` ("The detector did not find the objects named in the question. …") | |

- **One build, one sheets root:** the 287 analysed scenes and their 5,125 questions (2.3). Experiments 3, 4 and 7 read
  the same files. The build reports:
  - index.csv's SHA-256;
  - the number of empty sheets;
  - the scenes without a floor plane;
  - each scene's three scale estimates and their median.
- **Registered files stay as they are.** The files hash-registered in `prereg_batch2_A.md` are not edited; the upright
  axes, the `visible` field and the new preamble go in new files. To run v4's registered code at HEAD, pass a `--code`
  tree made from `git archive b4135e7 src` plus `50fe543`'s `scene_sheet_creator.py`. `pipeline_v3.py`'s default tree
  crashes since the revamp (`72b9a2d`).
- **One registered file changed: the adapter's patch check** (2026-11-29, `src/mvp/openvocab_adapter/adapt_vggt.py`,
  `7342060c…` as registered, `f6159f0f…` now; `build_pipeline_v4.REGISTERED` has the new hash). The check that each
  patch point projects into its own patch now reads the frames the adapter writes (a scene's 16) instead of all 128.
  - It is a convention test. On the 77 exports measured, the errors it catches (inverted poses, intrinsics for another
    image size, another frame's camera) leave at most 0.4% of the patch points in their patch in a scene's worst frame,
    and at most 14% on average over its frames; correct cameras leave at least 98.9% in every frame. A patch point on a
    depth edge, the median of points on both sides of it, can land just outside its patch in any one frame.
  - scannetpp/7831862f02 failed at 98.9% (minimum 99%) on frame 125 alone, which none of its 16 frames is; its worst
    used frame is at 99.7%, and the scene is analysed (2.3).
  - The check only decides whether the adapter writes a scene; what it writes is unchanged. Every scene that passed
    before passes now, with the same outputs. Like the frame-0 tolerance of `prereg_batch2_A.md`'s Addendum 1, this
    changes no other scene's inputs.

### 2.6 Prompt layout

- **Placement:** the sheet goes after "These are frames of a video." and before the question; relations follow the
  sheet.
- **Format:** csv, unless the experiment compares formats. Numbers have 3 decimals, with no negative zero. Ids are the
  label with spaces as `_`, numbered (`trash_bin_1`).
- **Direct answers:** lmms-eval's last line, "Answer with the option's letter from the given choices directly." or
  "Please answer the question using a single word or phrase.".
- **CoT:** the CoT instructions replace that line. They keep the same 2,048-token limit and the same answer rule, with
  thinking off: the reasoning comes from the prompt only (structured-cot Log, 2026-11-20). The CoT prompt is F1's,
  `--reasoning cot_f1` (`mvp.benchmarks.cot_variants`, `PROMPT_VERSION` 2026-11-25.1), on the computing tasks only.
  Structured CoT (`--reasoning cot`) is not rerun (3.5).

### 2.7 Analysis and statistics

- **Primary metric:** VSI-Bench's overall, the mean of the 8 task scores on the experiment's questions. Multiple-choice
  tasks score accuracy and numeric tasks mean relative accuracy; relative direction's three types form one task.
- **Paired tests:** every comparison is paired question by question.
  - Count the questions helped and hurt, and run an exact two-sided sign test with ties left out
    (`mvp.reporting.compare_runs.sign_test`).
  - Apply Holm at 0.05 within each family that section 3 names (`compare_runs.holm`).
  - Give every difference a paired bootstrap 95% interval: 10,000 resamples of the questions within each question
    type, seed 0.
- **Smallest difference that matters:** 2 points overall, 5 points on a task.
  - A condition helps or hurts only if it differs by at least that much and its Holm p is below 0.05.
  - Two conditions closer than that count as equal; between equal sheets, the one with fewer tokens is preferred.
- **Always reported:**
  - scores per task and question type, and per dataset (ScanNet, ScanNet++, ARKitScenes);
  - with counting left out, wherever a gold sheet is in the prompt, since it contains the counting answer;
  - the debiased overall, on the analysed questions among those in `test_debiased.parquet` (2,362 there);
  - the parse rate under the final-answer rule (`compare_runs.parse_rate`);
  - input tokens per condition (mean, median) from `n_prompt_tokens`, not `n_input_tokens`, which is the batch's
    padded length;
  - reply length (median, 90th percentile) and the share of replies that reach 2,048 tokens;
  - on multiple choice, the share of each answer letter and the accuracy where the true answer is not B. The camera
    pilot's sheets pushed answers to B.
- **CoT conditions also report:**
  - the share of cut-off replies that loop: 10 or more mm:ss times, or a last 2,000 characters that zlib compresses
    below a quarter of their size;
  - the score with cut-off replies counted wrong;
  - the reasoning check: the share of replies that name a sheet row (an id such as `chair_2`) or copy one of its
    numbers.
- **Earlier runs.** No earlier run is reused for experiments 1 and 3–6. Every earlier run differs from these settings
  in at least one way: relative units or first-camera axes, `first_seen` fields, 256 tokens, a subset of the questions,
  or another commit and environment. Earlier results are background only. Experiment 2 has its own runs (2B, `0f7c5f2`,
  `experiments/results/zeroshot/vsibench/gold_sheet_relations_full/`); experiment 3 reads them as its gold twins.

### 2.8 Running

- **Runs sections:** each experiment file's Runs section follows the gold-sheet-relations README's:
  - the inputs, with their hashes and counts;
  - the tests;
  - a render check of the experiment's conditions for all its questions;
  - the prompt check (`--print-prompt` on `prompt_check_ids.txt`, then `definitive.py prompt-check`, which extends
    `cluster_checks.py prompts` to every source, `--metric-scale sheet`, the cameras, `--no-video` and CoT);
  - a 20-question smoke test (`smoke_ids.txt`, 2 per question type): every question answered and at least 90% of
    answers parsed. It also records the model's revision.
  - then one command per condition, each resuming from its `--out` file and reporting how many questions it answered.
- **On one GPU, with no time or GPU-type estimates.** The final cluster is not the one used so far, so the person
  running reports measured times.
- **Data on the final cluster:** it needs its own copies of VSI-Bench's videos and `test.jsonl`, every scene's VGGT
  outputs with their dense depth, the gold and pipeline sheet roots (checked by hash), and the model snapshots.
- **Outputs:** every run goes to `experiments/results/zeroshot/vsibench/definitive/`, named by its run (section 4), so that a
  shared run exists once and every experiment's analysis reads it there. Commit only that folder, with the commit the
  runs were made at.
- **Stops:** stop and report on any failed hash, count, test or check. Don't edit code, settings or the experiment file
  during the runs.
- **Experiment files:** each keeps TEMPLATE.md's sections but holds only what is its own. Its Configuration lists the
  keys that differ from this section; everything shared is cited here, not repeated. Results, Examples, Conclusion and
  Log stay empty. Condition letters are each experiment's own; section 4 maps them to runs.

## 3. What each experiment modifies

Each subsection lists the conditions (with their runs from section 4), the comparisons and their Holm families, and the
hypothesis.

### 3.1 Scene-sheet formats

| ID | Condition | Sheet | Format | Run |
|---|---|---|---|---|
| A | Video only | none | – | R1 |
| B | Video + gold sheet | gold | csv | R3 |
| C | Video + gold sheet | gold | markdown_table | R6 |
| D | Video + gold sheet | gold | json | R7 |
| E | Video + gold sheet | gold | text | R8 |

- **Question:** which way of writing the gold sheet helps Qwen3.5-2B most over the video alone?
- **Comparisons:** B − A, C − A, D − A and E − A form one family (primary). The six pairs of formats form a second.
- **Expected** (the README's hypothesis for gold sheets, with what its 2026-11-19 gold runs found): every format beats
  A overall, almost all of it on counting. The differences between formats are smaller than the gain from adding the
  sheet.
- **Would prove it wrong:** the spread between the best and the worst format is at least the best format's gain over
  A. That would mean the format matters as much as the sheet itself.

### 3.2 Gold sheet and relations (done)

Registered in `src/mvp/scene_sheets/2026-11-19-gold-sheet-relations/README.md` and run with Qwen3.5-2B at `0f7c5f2`, on all
5,130 questions. `2_gold_sheet_relations.md` holds its design, results and conclusion, and wins over this file where
they differ. Like every experiment, it is analysed on the 5,125 analysed questions (2.3): `drop_excluded.py` writes
that analysis to `experiments/results/zeroshot/vsibench/definitive/analysis/2.md`; the one on all 5,130 stays in its README. Its
five conditions (A video only, B + gold sheet, C + gold sheet + relations, D and E the two sheets without the video)
are the gold twins of experiment 3, on the same 5,125 questions.

### 3.3 Pipeline sheet vs video

| ID | Condition | Sheet | Video | Run | Gold twin (experiment 2) |
|---|---|---|---|---|---|
| A | Video only | none | yes | R1 | A |
| B | Video + pipeline sheet | pipeline | yes | R9 | B |
| C | Video + pipeline sheet + relations | pipeline_relations | yes | R11 | C |
| D | Pipeline sheet only | pipeline | no | R12 | D |
| E | Pipeline sheet + relations only | pipeline_relations | no | R13 | E |

- **Question:** does pipeline_v4's sheet, and its relations, help Qwen3.5-2B over the video alone? How much is left
  without the video, and how far is each condition from its gold twin?
- **Comparisons:**
  - First family: B − A and C − B.
  - Second family: B − D, E − C and D − A.
  - Third family: pipeline − gold for each of B, C, D and E, against experiment 2's runs, broken down by question type.
- **The full method:** pipeline_v4's routing takes C's answer for absolute distance, relative distance, relative
  direction and route planning, and A's for the rest. It is computed from A's and C's answers and compared with A, with
  its interval, as a secondary result. It needs no extra run.
- **Expected** (the newest pipeline hypotheses, `prereg_batch2_A.md`'s H1–H3, carried over):
  - with relations (C), the distance questions score higher than with the video alone (H1), and so does relative
    direction (H2);
  - the full method raises the overall (H3).
- **Would prove it wrong:** C − A ≤ 0 on the distance questions. That is what registered pipeline_v4 gave on batch2_A,
  with first-camera axes: 53 questions helped against 89 hurt, p = 0.0032.
- **The gold twins' runs** come from another commit and environment (`0f7c5f2`); their prompts are the same as at later
  commits (experiment 2's Conclusion). Stated as a caveat on pipeline − gold.

### 3.4 Camera path

| ID | Condition | Objects | Cameras | Run |
|---|---|---|---|---|
| A | Video only | none | none | R1 |
| B | `obj_csv` | csv | none | R9 |
| C | `cam_csv` | csv | csv table | R14 |
| D | `obj_text` | sentences | none | R10 |
| E | `cam_text` | sentences | compass path, a separate block | R15 |
| F | `narrative` | in the walk | in the walk | R16 |

- **Question:** does the camera's path add to the pipeline's objects for Qwen3.5-2B, as a table, as a compass path in
  text, or merged with the objects into one narrative?
- **Comparisons:** C − B, E − D and F − D form the primary family. F − E and every condition − A form a secondary one.
- **Settings:**
  - the cameras in the objects' format (the code's rule since `080acf4`);
  - camera positions and move lengths in metres, on the sheet's own scale;
  - upright axes ("up is perpendicular to the floor");
  - timestamps in seconds, bridged visibility, move-then-turn steps, object directions along the floor;
  - video in every condition, direct answers, no relations. Relations are left out because pipeline_v4's direction
    relation would state the answer to the questions the cameras could help with.
- **Expected** (camera run 2, the newest): no camera form beats its objects-only control on direction and route by 5
  points, and the cameras push multiple-choice answers to B.
- **Would prove it wrong:** a camera form beats its control on direction and route (relative direction and route
  planning together) by at least 5 points, with Holm p < 0.05. The gain must hold on the questions whose answer is not
  B.

### 3.5 Structured and concise CoT

| ID | Condition | Reasoning | Sheet | Run |
|---|---|---|---|---|
| A | Video only, direct | direct | none | R1 |
| C | Video + gold sheet, direct | direct | gold | R3 |
| E | Video + gold sheet + relations, direct | direct | gold_relations | R5 |
| F1 | Video + gold sheet, concise CoT | `cot_f1` | gold | R17, computing questions |

All four are read on the 2,494 analysed computing questions (`computing_ids.txt`, 2.3), the questions F1 answers.

- **Structured CoT (B, D) is not rerun.** Its pilot (`5_structured_cot.md`; explore200, 200 questions) gave D − C
  −3.3 overall (Holm p 0.27), +9.5 on the computing tasks (p 0.30), and B − A −13.3 (Holm p 0.004); 11.5% of D's
  replies and 28% of B's ran to the token limit, 51 of B's 56 narrating frames or repeating. F1 is the variant made
  from that pilot's failures, so the full-benchmark runs go to it, on the tasks it is for.
- **Question:** does a concise CoT (F1) make Qwen3.5-2B answer the computing tasks better from the gold sheet than
  answering directly (C)? How far does it stay from the given relations (E), and does it beat the video alone (A)?
- **Comparisons**, on the computing score (the mean of the three tasks' scores) and per task:
  - Primary, one test: F1 − C.
  - One family (Holm): E − F1 and F1 − A.
  - Per task: the same three comparisons, descriptive.
  - Each F1 reply also gets the concise-math-cot README's automatic error flags in `errors.csv`, and the reasoning
    check: the share of replies that name a sheet row or copy one of its numbers.
- **Expected:**
  - F1 − C > 0 on the computing score: the reasoning uses the sheet's coordinates and sizes, which direct answers
    mostly do not (the pilot's computing score: D 58.0, C 48.5);
  - E − F1 > 0: computing from the sheet does not reach being given the distances;
  - F1 − A > 0.

  The exploratory runs (30 computing questions) gave F1 − C +12.7 (Holm p 0.85), F1 − E −20.7 and F1 − A +7.7.
- **Would prove it wrong:** F1 − C ≤ 0 on the computing score, or F1 ≥ E.

### 3.6 Model size (new)

| ID | Model | Reasoning | Run |
|---|---|---|---|
| S2D | Qwen3.5-2B | direct | R3 |
| S4D | Qwen3.5-4B | direct | R20 |
| S9D | Qwen3.5-9B | direct | R22 |

All three have the video and the gold sheet (csv), answered directly, on the 5,125 analysed questions.

- **Question:** does a larger Qwen3.5 use the gold sheet better, answering directly?
- **Comparisons:**
  - One family, between sizes: S4D − S2D, S9D − S4D and S9D − S2D.
  - Everything also without counting and on the computing tasks.
- **Expected:** direct answering with the sheet improves with size. The basis is concise-math-cot's model-size section.
- **Would prove it wrong:** S9D − S2D ≤ 0, so a larger model does not use the gold sheet better, at least at this
  scale.
- **Loading the 9B:** `--device-map auto`. `QwenVL` stops if any weight would go to the CPU or disk.

### 3.7 Sheet statistics (new, no model)

`7_sheet_statistics.md` holds the design; `sheet_statistics.py` computes it from the same pipeline_v4 root as
experiments 3 and 4 (checked by its hashes) and the gold sheets beside each pipeline sheet in it.

- **Question:** how close are pipeline_v4's sheets to gold's on the 287 analysed scenes: what they find, how they count, size
  and place objects, and how good the relations and the simplest answers they support are?
- **Measures** (each with n, mean, std, median, 10th and 90th percentile): rows per sheet against gold; named objects
  found; counts against gold; gold objects missed and split, false rows, merges; box sizes against gold (height,
  sorted horizontal sides, longest side, volume; full-extent and trimmed boxes); position errors after a per-scene
  alignment (rigid fits held out by class), and pair distances without one; the scale against the one gold implies, and
  each of v4's three estimates; the tilt between the ups and the camera height; the relations against VSI-Bench's
  answers and gold's; fixed rules on pipeline and gold sheets; all by dataset, object size and frames detected.
- **Expected:** as the earlier measurements of the same pipeline (75 and 15 scenes): about three quarters of the
  named objects found, about half the counts right, boxes too large (most for small objects), a few tenths of a metre
  of position error.
- **No runs** of section 4, and no GPU unless pipeline_v4 has to be built first.

## 4. Shared runs

A run with the same flags serves every condition it matches, so it is made once. All on the 5,125 analysed questions
(2.3) with Qwen3.5-2B unless the row says otherwise. Every row also has the common flags: `--nframes 16 --sampling uniform128
--max-new-tokens 2048 --final-answer`. Experiment 2 is not here: it has its own runs (2.7).

| Run | Sheet source and format | Video | Reasoning | Used by |
|---|---|---|---|---|
| R1 | none | yes | direct | 1A, 3A, 4A, 5A |
| R3 | gold, csv | yes | direct | 1B, 5C, S2D |
| R5 | gold_relations, csv | yes | direct | 5E |
| R6 | gold, markdown_table | yes | direct | 1C |
| R7 | gold, json | yes | direct | 1D |
| R8 | gold, text | yes | direct | 1E |
| R9 | pipeline, csv | yes | direct | 3B, 4B |
| R10 | pipeline, text | yes | direct | 4D |
| R11 | pipeline_relations, csv | yes | direct | 3C |
| R12 | pipeline, csv | no | direct | 3D |
| R13 | pipeline_relations, csv | no | direct | 3E |
| R14 | pipeline, csv, `--cameras` | yes | direct | 4C |
| R15 | pipeline, text, `--cameras` | yes | direct | 4E |
| R16 | pipeline, narrative | yes | direct | 4F |
| R17 | gold, csv; the 2,494 computing questions | yes | `cot_f1` | 5F1 |
| R20 | gold, csv; Qwen3.5-4B | yes | direct | S4D |
| R22 | gold, csv; Qwen3.5-9B | yes | direct | S9D |

That is 17 runs; R2 and R4 (structured CoT, 3.5) were dropped on 2026-11-29. Each writes
`experiments/results/zeroshot/vsibench/definitive/<model>_<run>.jsonl`: `qwen3_5_2B_R1.jsonl` to `qwen3_5_2B_R17.jsonl`, then
`qwen3_5_4B_R20.jsonl` and `qwen3_5_9B_R22.jsonl`. A run another experiment has already made is skipped (`definitive.py`, section 6). The pipeline rows (R9–R16) all read pipeline_v4's sheets with
`--metric-scale sheet` (`--sheets-root tasks/openvocab_adapter/out_v4`); `python
src/mvp/scene_sheets/definitive_experiments/definitive.py list` prints every run's full command.
Experiments 3 and 4 also wait on the pipeline_v4 build; experiments 1, 5 and 6 do not. Experiment 7 has no runs: it
reads the build alone.

## 5. Needed before the runs, and open questions

### Needed (done)

1. **Exports for the 287 analysed scenes:** not needed here: the cluster has the scenes (each scene's 16 adapted frames, or the
   128-frame export they are adapted from, and VGGT's outputs with the dense depth). `build_pipeline_v4.py inputs`
   checks every scene before anything runs (section 6.1).
2. **The pipeline_v4 build:** `build_pipeline_v4.py` (run by `build_pipeline_v4.sh`), on any scene list, the 287
   analysed scenes by default (2.3):
   - SAM 3 and the registered tracking on one GPU: `rerun_detection.py`'s frozen run `pipeline_v3` through
     `track_many.py`, with the tracker as registered (`git archive b4135e7`: `milestone4_video.py` has changed since),
     as `rerun_detection_batch2_A.ipynb` ran them on Colab;
   - the upright frame of each scene (`upright.py` on its 16 frames' cameras and dense depth) and a copy of the run
     with every camera in that frame. Tracking is per pixel, so it is unchanged, and every row, box and camera the
     sheets compute from those cameras comes out in upright axes;
   - the registered post-processing on that copy, unchanged: `pipeline_v3.py` with a `b4135e7` + `50fe543` `--code`
     tree, `dedup_sheets.py`, `trimmed_sheets.py`; then `relations_v4.py`'s build with the two substitutions of 2.5:
     heights along z for the room- and door-height scales, and the relative direction on the (x, y) floor;
   - the sheet folders no question points to (each of their questions got a deduplicated copy) scaled to metres with
     `write_sheets`' own operation, which only scales the folders index.csv names; no question reads them, and
     experiment 7 reads them as the undeduplicated sheets;
   - one sheets root, `tasks/openvocab_adapter/out_v4`: index.csv of the 5,125 analysed questions, `relations_v4.json`,
     `scales_v4.json`, every sheet's question.json with `"axes": "upright"` and `"units": "metres"`, and
     `build_report.md` with index.csv's SHA-256, the empty sheets, the scenes without a floor plane and each scene's
     three scale estimates and their median;
   - finished scenes are skipped when it runs again, and a finished root is never replaced without `--force`;
   - the registered files are not edited, and their SHA-256 (`prereg_batch2_A.md`, Files) is checked first.

   Checked on two local scenes (arkitscenes/42897528, scannet/scene0149_00; SAM 3, tracking and the sheets): with
   `--axes camera0` (no upright frame, no substitutions) the sheets, relations and scales are byte-identical to
   running the registered scripts by hand.
3. **Eval support** (`src/mvp/benchmarks/scene_sheet.py`, `src/mvp/eval/vsibench.py`; tests in
   `test_scene_sheet.SheetInMetres`):
   - `--metric-scale sheet`: a pipeline sheet in metres already. The preamble, the camera table, the compass path and
     the narrative say metres "estimated from typical object sizes, the room's height and its doors", with the upright
     sentence, and nothing is rescaled. A sheet whose question.json says metres refuses any other `--metric-scale`,
     and `sheet` refuses a sheet in relative units;
   - `--sheet-source pipeline_relations`: the pipeline sheet, then the question's relations from the root's
     `relations_v4.json`, in every table format and with `--no-video` (a root without the file is an error); its
     sheets get the eval's video-frame check;
   - every format renders pipeline_v4's sheets, with `visible` ranges from their frame flags.
4. **A render check:** `definitive.py render-check` renders every run's prompt text for all its questions as the eval
   does (`mvp.eval.vsibench.prompt_parts`), without a model. For pipeline sheets it also checks their frames against
   the video's, their visible times against the video's labels, that they say metres, and the cameras or narrative.
5. **Analysis scripts:** `analysis.py <n>` reads the shared runs and writes experiment n's Results block (the measures
   of 2.7 and the comparisons of section 3) to `experiments/results/zeroshot/vsibench/definitive/analysis/<n>.md`; `--write-file`
   also puts it in the experiment file.

### TODO (experiment 6 only)

- **C5, the 9B's batch size (experiment 6):** the same batches as the 2B and 4B (8) if memory allows? Otherwise one
  smaller batch size for all three models, or for the 9B alone, as a stated deviation. The exploratory 9B plan answered
  one question at a time.
  - **Measured so far** (exploratory; `6_model_size.md`, Runs and cost): at `--batch-size 1` and `--device-map auto`
    on one L4 (23.7 GB), the 9B loaded entirely on the GPU (18.8 GB of weights) and peaked at 19.5 GB. 8 questions at
    a time has not been tried.
  - **The scripts** use 8 (`BATCH_9B`, section 6.5). The 9B's smoke run measures its peak memory; if it does not fit,
    the person running stops and reports it.

## 6. Running on the cluster

For the person running the experiments. Each experiment has a script that does everything it needs on one GPU, checks
first; they all live in this folder and share their code (`definitive.py`, `common.sh`).

| Script | Experiment | Its runs (section 4) | Also needs |
|---|---|---|---|
| `run_1_formats.sh` | 1, scene-sheet formats | R1, R3, R6, R7, R8 | the gold sheets |
| `run_3_pipeline_vs_video.sh` | 3, pipeline sheet vs video | R1, R9, R11, R12, R13 | pipeline_v4's sheets; experiment 2's runs (in git) |
| `run_4_camera_path.sh` | 4, camera path | R1, R9, R14, R10, R15, R16 | pipeline_v4's sheets |
| `run_5_cot.sh` | 5, structured and concise CoT | R1, R3, R5, R17 | the gold sheets |
| `run_6_model_size.sh` | 6, model size | R3, R20, R22 | the gold sheets; the 4B and 9B |
| `run_7_sheet_statistics.sh` | 7, sheet statistics | none: no model, CPU only | pipeline_v4's sheets (with their gold sheets) |

The scripts are independent: run them in any order, one after the other or at the same time on different GPUs. A run
that experiments share (R1: 1, 3, 4, 5; R3: 1, 5, 6; R9: 3, 4) is made once, by whichever script reaches it first;
the others skip it, or wait for it while it runs (6.3). Experiment 2 is done and has no script. Experiment 7 runs no
model: its script needs a GPU only if it has to build pipeline_v4's sheets first, and can run on a CPU node once they
are built (6.4).

### 6.1 Once, before the first job

1. **The code.** Check out `scene_sheet_formats` at the commit to run and note it. Change nothing in `src/` until every
   run is done: the first job records git's tree id of that folder and the Python packages in
   `experiments/results/zeroshot/vsibench/definitive/environment.json`, and every later job stops if they differ or if the folder
   has uncommitted changes. Committing results does not change them.
2. **The environments.**
   - `.venv`, the project's (`slurm/setup/setup_venv.sh`), with Qwen3.5's linear-attention kernels
     (`slurm/setup/install_linear_attn_kernels.sh`). Every job checks that transformers finds `causal-conv1d` and
     `flash-linear-attention`, and stops if not.
   - `.venv-ov4d`, for experiments 3 and 4 only: SAM 3 and the tracker (`src/mvp/openvocab_adapter/hpc/setup_env.sh`,
     which also clones VGGT and SAM 3 at OpenVocab-4D's commits). Only the build's GPU stage uses it.
3. **The data**, at these paths in the repository (6.7 to point elsewhere):
   - `data/raw/VSI-Bench/`: `test.jsonl` (its SHA-256 is checked), the 288 videos as `<dataset>/<scene>.mp4`,
     `test_debiased.parquet`, and `meta_info/` (VSI-Bench's labels, which the gold sheets are built from);
   - `data/vggt/<dataset>/<scene>/` for every scene: `frame_indices.npy` and `meta.json` (with `video_fps`); for
     experiments 3 and 4 also the dense depth, `depth.npy` and `depth_conf.npy`;
   - for experiments 3 and 4, each scene's 16 frames at `subset:uniform16` as the adapter wrote them
     (`tasks/openvocab_adapter/out/<dataset>__<scene>/subset-uniform16/scene/`: `frames/`, `cameras.npz`,
     `adapter_report.json`), or the 128-frame export to adapt them from (`tasks/vggt_data/out/scenes/<dataset>/<scene>/`).
     The build checks every scene and lists the ones it cannot use;
   - the gold sheets (`tasks/openvocab_adapter/out_full`) need nothing: the first script that uses them builds them on
     the CPU and checks their registered SHA-256.
4. **The models**, in the Hugging Face cache: the jobs run offline (`HF_HUB_OFFLINE=1`) and the inputs step checks
   each snapshot.
   - `hf download Qwen/Qwen3.5-2B` for every experiment; `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` for experiment 6.
   - Experiments 3 and 4: `facebook/sam3` at revision `3c879f39826c281e95690f02c7821c4de09afae7`, which is gated
     (accept the licence on https://huggingface.co/facebook/sam3 with the account whose token you use); and the
     tracker's DINOv2, which torch keeps in `~/.cache/torch/hub`: run `.venv-ov4d/bin/python -c "import torch;
     torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"` once where there is network.
5. **Experiments 3 and 4:** run `bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh trees` on the login node.
   It needs git, which the job containers may lack, and makes the two code trees the build runs: the registered
   tracker (`b4135e7`) and the registered sizing (`50fe543`).

### 6.2 Running an experiment

Submit the experiment's script as a job with one GPU, from the repository root, with the cluster's scheduler
(`slurm/submit.sh` was written for the earlier cluster, its partition and account):

```bash
bash src/mvp/scene_sheets/definitive_experiments/run_1_formats.sh
```

If the job's time limit ends first, submit the same command again: it continues where it stopped. The script runs
these steps in order; `run_1_formats.sh runs analysis` runs only the steps named.

| Step | What it does | It stops if |
|---|---|---|
| `env` | the code, the packages, the kernels and the GPU, against `environment.json` | anything differs, the code has uncommitted changes, the kernels or the GPU are missing |
| `inputs` | `test.jsonl`'s SHA-256, 5,130 questions on 288 scenes, the excluded scenes and the analysed questions (2.3), the analysed scenes' videos and `data/vggt`, `test_debiased.parquet`, the id lists' SHA-256, the gold sheets (built if missing) and pipeline_v4's root by their hashes, the model snapshots | a hash, a count or a file is wrong or missing |
| `tests` | the unit tests of the code its runs use, each suite in a process of its own | a test fails or is skipped (only `RealSheets` may skip: it reads the 75-scene sheets, which these runs don't use) |
| `render` | every run's prompt text for all its questions, without a model (section 5, item 4) | a question does not render, or a pipeline sheet's frames, times or units are wrong |
| `prompts` | `--print-prompt 4` on `prompt_check_ids.txt` (no weights loaded), checked against the renderer and the video's frames and labels | a prompt differs |
| `smoke` | each smoke run on 20 questions (2 per question type; F1 on its 6 computing questions, every prompt and reply printed), then each model's revision in `model_revision_<model>.txt` | an answer is missing, under 90% parse, a sheet adds no tokens, a `--no-video` answer has frames, an F1 reply has no "Answer:" line, a revision differs from the one recorded |
| `runs` | the experiment's runs, each made once (6.3) | a run does not finish |
| `analysis` | `analysis.py <n>`: the Results tables in `experiments/results/zeroshot/vsibench/definitive/analysis/<n>.md` | a run is missing or incomplete |

Experiments 3 and 4 first build pipeline_v4's sheets unless they are built (6.4). Everything a script prints also goes
to `experiments/results/zeroshot/vsibench/definitive/logs/`.

**On any failure, stop and report** (2.8) with the end of the log. Don't edit code, settings, id lists or experiment
files to get past a check.

### 6.3 Shared runs, resuming, and two jobs at once

- Before a run starts, its prediction file is read. If it answers every question once, the run is skipped without
  loading the model; if it answers some, the eval resumes after them. A last line cut off by a kill is first moved to
  `<file>.cut-<time>`.
- A run is made under a lock: a folder `experiments/results/zeroshot/vsibench/definitive/locks/<model>_<run>.lock/` with its
  owner's host, process and Slurm job. A job that finds a run locked does its other runs first, then waits for it.
- A lock whose owner is gone is taken over when the job can tell: the same host and the process is dead, or a Slurm job
  that `squeue` no longer lists. Otherwise the job waits and prints the owner every 10 minutes; if that job is no
  longer running, delete the lock folder.
- `.venv/bin/python src/mvp/scene_sheets/definitive_experiments/definitive.py status`, on any node, lists every run: questions
  answered, done or running, and the measured wall time, GPU and peak GPU memory of each part of it.

### 6.4 pipeline_v4's sheets (experiments 3, 4 and 7)

`run_3_pipeline_vs_video.sh`, `run_4_camera_path.sh` and `run_7_sheet_statistics.sh` call `build_pipeline_v4.sh` when
`tasks/openvocab_adapter/out_v4` has no finished build. It can also run first, on its own, as a one-GPU job:

```bash
bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh            # inputs (CPU), gpu, sheets (CPU)
bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh status
```

- Each stage skips what is done: after a stop, run the same command again. Only one build runs at a time; a second
  waits for it.
- A scene that fails is listed with the reason, the other scenes go on, and the stage ends with an error: report it.
- At the end, `tasks/openvocab_adapter/out_v4/build_report.md` has index.csv's and the relations' SHA-256, the empty
  sheets, the scenes without a floor plane and every scene's scales. The first experiment job that reads the sheets
  records these hashes (its inputs step: `pipeline_v4_root.json`, and a copy of the report next to the runs) and every
  later job checks them, so the sheets cannot change between runs. A finished build is never replaced unless `--force`
  is passed (`build_pipeline_v4.sh sheets --force`).
- A root built before 2026-11-29 (286 scenes, without scannetpp/7831862f02) has to be built again: 6.9.
- `tasks/openvocab_adapter/out_v4_work/` keeps the SAM 3 masks and tracks: keep it until the experiments are done.

### 6.5 Experiment 6's 9B

It loads with `--device-map auto` (the eval stops if any weight would go to the CPU) and `--batch-size 8`, as the 2B
and 4B (TODO C5). Its smoke run records its peak GPU memory. If it runs out of memory, stop and report the GPU and the
peak; don't change the batch size yourself.

### 6.6 What to send back, and what to commit

- **Report:** the output of `definitive.py status` (each run's measured time, GPU and peak memory: report measured
  times, there are no estimates for this cluster), `experiments/results/zeroshot/vsibench/definitive/pipeline_v4_build_report.md`,
  and the log of any step that failed.
- **Commit** only `experiments/results/zeroshot/vsibench/definitive/`: the predictions and their summaries, `run_log.jsonl`,
  `environment.json`, `packages.txt`, `model_revision_*.txt`, `pipeline_v4_root.json` and the build report, `logs/`,
  `analysis/` and `sheet_statistics/`. Name the code commit the runs were made at in the commit message (`environment.json` has it). Not
  `experiments/results/_scratch/` (smoke runs and printed prompts) or `tasks/`.

### 6.7 Settings

The scripts read these environment variables (`common.sh`). Set them the same way for every job, or not at all.

| Variable | Default | What |
|---|---|---|
| `PY` | `.venv/bin/python` | the eval's Python |
| `OV_PY` | `.venv-ov4d/bin/python` | SAM 3 and the tracker's Python |
| `VGGT_ROOT` | `data/vggt` | VGGT's outputs: frame indices, `meta.json`, dense depth |
| `ADAPTED` | `tasks/openvocab_adapter/out` | the 16-frame adapted scenes |
| `EXPORT` | `tasks/vggt_data/out` | the 128-frame export, `scenes/<dataset>/<scene>/` |
| `GOLD_ROOT` | `tasks/openvocab_adapter/out_full` | the gold sheets |
| `PIPE_ROOT` | `tasks/openvocab_adapter/out_v4` | pipeline_v4's sheets |
| `PIPE_WORK` | `tasks/openvocab_adapter/out_v4_work` | the build's work folder |
| `DEF_OUT` | `experiments/results/zeroshot/vsibench/definitive` | the runs and everything recorded with them |
| `DEF_GOLD_TWINS` | `experiments/results/zeroshot/vsibench/gold_sheet_relations_full` | experiment 2's five runs (experiment 3's gold twins) |
| `BATCH_9B` | `8` | the 9B's `--batch-size` |
| `HF_HUB_OFFLINE` | `1` | models from the cache only |

### 6.8 The files

| File | What |
|---|---|
| `run_<n>_*.sh` | one script per experiment (the table above) |
| `common.sh` | the scripts' shared steps and settings |
| `definitive.py` | the shared code: the runs of section 4, the checks, the smoke tests, each run made once, `status`, `list` (every run's full command) |
| `build_pipeline_v4.py`, `build_pipeline_v4.sh` | pipeline_v4's sheets (section 5, item 2) |
| `analysis.py` | each experiment's Results (section 5, item 5) |
| `sheet_statistics.py` | experiment 7: the sheet statistics, and its Results |
| `latex_table.py` | the report's LaTeX table of experiments 1–6's conditions, from `analysis/<n>_conditions.csv` (`latex_table.py 1 2 3 4 5 6`) |
| `excluded_scenes.json`, `analysed_ids.txt` | the scene left out and why, and the 5,125 questions every run answers (2.3) |
| `computing_ids.txt`, `computing_smoke_ids.txt` | R17's analysed computing questions, and its 6 smoke questions |
| `drop_excluded.py` | takes the excluded questions out of runs made before the exclusion, then recalculates the analyses (6.9) |
| `test_definitive.py`, `test_sheet_statistics.py`, `test_latex_table.py` | tests of the above |

### 6.9 Runs and the build made before the question set of 2.3

**The runs.** Experiment 1's runs (R1, R3, R6, R7, R8) and experiment 2's five were made on all 5,130 questions, before
arkitscenes/42897550 was left out. Until its 5 questions are taken out of them, `definitive.py run` will not resume or
reuse them, `status` marks them, and the analyses stop on them; each says to run, once, from the repository root:

```bash
PYTHONPATH=src .venv/bin/python src/mvp/scene_sheets/definitive_experiments/drop_excluded.py --dry-run   # what would change
PYTHONPATH=src .venv/bin/python src/mvp/scene_sheets/definitive_experiments/drop_excluded.py --write-file
```

- Each run's file keeps its other answers byte for byte; the 5 move to `excluded/<file>` next to it (kept, not
  deleted), and its `_summary.json` is the eval's on the 5,125, with the scores before under `"excluded"`.
- Then every analysis whose runs are complete is made again: `analysis.py` for experiments 1, 3, 4, 5 and 6, and
  experiment 2's `make_table.py` into `analysis/2.md`. It also checks that experiment 7's statistics cover exactly the
  analysed questions. `--write-file` also puts each Results block into its experiment file.
- Running it again changes nothing. A run whose lock is held is left alone.
- Commit `experiments/results/zeroshot/vsibench/definitive/` and `experiments/results/zeroshot/vsibench/gold_sheet_relations_full/` (both get
  an `excluded/` folder), and the experiment files if `--write-file` changed them.

**The build.** The pipeline_v4 root built before 2026-11-29 has 286 scenes: scannetpp/7831862f02, now analysed, failed
the adapter's patch check then (2.5). Experiments 3, 4 and 7 refuse that root (its index is not the 5,125 analysed
questions). No experiment's runs have used it yet, so build it again with the scene, as a one-GPU job:

```bash
bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh inputs gpu    # the new scene: adapter, SAM 3, tracking
bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh sheets --force
bash src/mvp/scene_sheets/definitive_experiments/run_7_sheet_statistics.sh          # experiment 7 again, on the 287 scenes
```

- `inputs` and `gpu` skip the 286 scenes they have done; `sheets --force` makes the sheets of all 287 again (the
  post-processing, the scales and the relations are per scene, so the other 286 come out as before: compare the
  per-scene scales of the new `build_report.md` with the committed `pipeline_v4_build_report.md`).
- Experiment 7 was first run on the 286-scene root; its statistics are replaced by the new run's. Commit them.
