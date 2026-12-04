---
id: definitive-ablation-positions-vs-sizes
title: Whether pipeline_v4's positions or its sizes cost Qwen3.5-2B more against gold, and what its repeated objects cost, on the questions where it finds every named object
owner: Nicolás Ramos Fernandez
created: 2026-11-30
status: planned              # draft | planned | running | analysing | done | abandoned
tags: [scene-sheet, pipeline, gold-sheet, ablation, definitive]
varies: [scene_sheet.repeats, scene_sheet.positions, scene_sheet.sizes]   # new keys (Configuration)
depends_on: [README.md section 5, item 2 (pipeline_v4's build), definitive-3 (R9), definitive-1 (R3), definitive-7 (the alignment)]
---

# Ablation: pipeline positions vs pipeline sizes

**Outcome:**

Everything not stated here is `../README.md` section 2 (the definitive experiments' README). The sheet is R9's:
pipeline_v4, csv, with the video, answered directly, without relations or cameras. Only its rows' numbers change,
and in B–E its repeated rows are removed. `run_positions_vs_sizes.sh` (this folder) builds the subset and the sheets,
runs the checks and the runs, and writes the Results (Runs and cost).

## Question

pipeline_v4's sheets place and size objects less accurately than the gold sheets, and list some objects more than
once. On the questions where the pipeline finds every object the question names:

- **Main question:** which costs Qwen3.5-2B more, the wrong positions or the wrong sizes? Each is tested by giving the
  pipeline's own rows, repeats removed, gold's values for it, the rest of the sheet unchanged.
- **Also:** what do the repeated rows cost?

## Hypothesis and what would change our mind

- **Expected:** gold sizes help more than gold positions: D − C > 0 on the primary score.
  - Object size reads the sizes directly, and it is the largest task in the subset (Background).
  - The 2B model barely computes from coordinates: with gold sheets, absolute distance, relative distance and relative
    direction were no better than with the video alone (Background).
  - So C − B is small on every task, D − B is largest on object size, and E is close to D.
- **Would prove it wrong:** D − C ≤ 0: gold positions help at least as much as gold sizes. If D − C is below 2 points
  or its p is 0.05 or more, the two count as equal (`../README.md` 2.7).
- **Repeats** (secondary): B − A > 0, mostly on counting. Removing the repeats leaves gold's count of every named
  class.
- **Next:**
  - supported: improve the pipeline's sizes first (the box rule, the trimming, the scale);
  - rejected: improve its positions first (tracking, merging, the scale);
  - equal: neither alone. E − B says whether fixing both is worth it, and F − E what remains with gold's geometry;
  - B − A large: merging repeated rows is worth doing before either.

## Background

- **The gap.** R3 − R9, the gold sheet against pipeline_v4's on the 5,125 analysed questions (experiments 1 and 3), is
  +11.4 overall (48.9 against 37.5), but +4.3 without counting.
  - Per task: counting +61.4, object size +19.4, room size +17.6, relative distance +3.8, relative direction +0.1,
    absolute distance −0.7, route planning −2.6, appearance order −7.4.
  - So outside counting, the gap is mostly object size, where only the sizes matter.
- **Gold coordinates barely help the 2B** (the 2026-11-18 formats run, 75 scenes, `src/mvp/scene_sheets/2026-11-18-scene-sheet-
  formats/README.md`): with the gold sheet, absolute distance fell from 37.2 (video only) to 30.9, relative distance
  stayed at 47.5 and relative direction moved from 45.6 to 46.6. Counting and object size were the only tasks to rise.
- **How far pipeline_v4 is from gold** (experiment 7 on the 287-scene root, 1,974 rows paired one to one with gold
  objects; `experiments/results/zeroshot/vsibench/definitive/sheet_statistics/7.md`):
  - sizes, pipeline over gold: longest side median 0.98 (10th–90th percentile 0.49–1.80), 15.1% over 1.5×; small
    objects (< 0.5 m) 1.33 on average;
  - positions: held-out error median 0.47 m (90th percentile 1.09 m), 0.33 m with the scale fitted;
  - scale: gold's metres per pipeline metre median 0.925 (0.64–1.23). v4's metres are about 8% too long, in positions
    and sizes alike;
  - detection: 78% of named objects found; counts equal to gold's in 33% of scene × class pairs; on average 0.25
    gold objects per scene × class with two rows or more; 211 of 287 scenes aligned.
- **Every gold row is its labelled box.** On the gold build (`tasks/openvocab_adapter/out_full`), all 20,552 rows of
  the 4,835 gold sheets match VSI-Bench's box of their class and number, centre and sides (checked 2026-11-30). The
  swap takes the boxes' axes from there.
- **The subset, roughly estimated** from experiment 7's per-class counts (the same on 286 and 287 scenes; the
  questions' prompts from `prompts_full.jsonl`).
  - The exact pairing needs each row's position and size, so the swap code counts it on each question's own sheet.
  - The low end needs every gold object of the named classes to have a row within 0.5 m (experiment 7's rule). The
    high end needs as many rows as gold objects in every named class.

  | Question type | Questions | In the subset (estimate) |
  |---|---:|---:|
  | Object size | 950 | 586–634 |
  | Absolute distance | 833 | 391–456 |
  | Relative direction (easy, medium, hard) | 968 | 372–459 |
  | Counting | 562 | 239–331 |
  | Appearance order | 618 | 103–216 |
  | Relative distance | 710 | 8–62 |
  | Route planning | 193 | 6–8 |
  | Room size | 286 | 0 (names no object) |
  | **All** | 5,120 | about 1,750–2,100 |

## Design

### Conditions

| ID | Condition | Rows | `scene_sheet.repeats` | `scene_sheet.positions` | `scene_sheet.sizes` | Role | Run |
|---|---|---|---|---|---|---|---|
| A | Pipeline sheet as built | pipeline | kept | pipeline | pipeline | baseline (as built) | R9 (experiment 3, made at dcc25af), read on the subset |
| B | Pipeline sheet, repeats removed | pipeline | removed | pipeline | pipeline | baseline (the swaps' rows) | R23 |
| C | Gold positions | pipeline | removed | gold | pipeline | treatment | R24 |
| D | Gold sizes | pipeline | removed | pipeline | gold | treatment | R25 |
| E | Gold positions and sizes | pipeline | removed | gold | gold | treatment | R26 |
| F | Gold sheet | gold | – | gold | gold | upper bound | R3 (experiment 1, made at 3e8fe19), read on the subset |

B–E answer only the subset's questions. A and F are the full runs, read on the same questions.

### Pairing rows with gold objects

Per scene, experiment 7's alignment (`sheet_statistics.align_scene`: gold ≈ s R_z(yaw) p + t, by RANSAC over the
scene's rows and gold objects of the named classes, seed 0), computed on the root R9 reads. It is used to compare rows
with gold objects, and its scale makes v4's scale error, which every row of the scene shares, irrelevant to the pairing.

- **Dissimilarity** of a row and a gold object of its class, in metres: the position term plus the size term, weighed
  equally.
  - The position term is the distance from the row's centre under the alignment to the gold centre, ‖s R p + t − g‖.
  - The size term is the distance between their sides, ‖s σ(row) − σ(gold)‖, with σ = (longer horizontal side, shorter
    horizontal side, height). The horizontal sides are sorted because gold's boxes are turned to fit their objects
    and the pipeline's follow the axes.
- **Pairing,** per named class of the question's own sheet: the one-to-one pairing of rows and gold objects with the
  smallest total dissimilarity (the Hungarian algorithm, `positions_vs_sizes.assign`: scipy is not in the eval's
  environment), at any distance. The own sheet is the one R9 shows, deduplicated for distance and direction questions.
  - **Missing:** the class has fewer rows than gold objects, or none of either. The question is out.
  - **Repeats:** the rows left out of the pairing. B–E remove them. A gold object with several rows keeps the one most
    like it.

### The subset

A question is in the subset when:

1. its scene is aligned;
2. it names an object (room size names none, so it is out);
3. no named class of its own sheet is missing.

Room rows (`room`, `wall`, `floor`, `ceiling`) take no part: gold has none. They stay in the sheet with the pipeline's
numbers in every condition.

Before any run, the build writes the subset's ids (`subset_ids.txt`, a subset of `analysed_ids.txt`), the smoke
questions and a record (`build.json`) into `experiments/results/zeroshot/vsibench/definitive/ablation_positions_vs_sizes/`. The
record holds the SHA-256 of the subset and of each root, the counts per question type and dataset, the repeats removed,
and the tasks with at least 30 of the subset's questions (Metrics). From then on the list is fixed: a build that would
change it stops. It is built on the cluster, which has pipeline_v4's root, so it goes with the results rather than in
this folder (a file added here would change the code's tree between the ablation's jobs).

### The swap

- **Repeats (B–E):** each repeat's row is removed from objects.csv. The other rows keep their ids, so a gap in an id's
  numbers can remain, as in R9's sheets.
- **Positions (C, E):** a paired row's x, y, z become its gold object's centre, moved into the pipeline's upright
  frame: p = Rᵀ(g − t).
  - (R, t) is the scene's rigid fit, experiment 7's `rigid_fit` on the alignment's matches: a rotation about z and a
    shift, with no scale.
  - Distances between swapped rows are gold's, in true metres. The axes are the pipeline's (z up, the floor at 0), as
    its preamble says.
- **Sizes (D, E):** a paired row's size_x, size_y, size_z become its gold object's box sides (VSI-Bench's
  `axesLengths` along `normalizedAxes`).
  - The box is turned by the same Rᵀ, and its sides go to the nearest pipeline axes by the gold build's rule
    (`scene_sheet_creator.match_world_axes`).
  - These are the gold sheet's three numbers, with x and y exchanged where the turn requires it. `size`, the volume,
    is recomputed (the prompt does not show it).
- **Unchanged:**
  - the kept rows' labels, ids and order;
  - the `visible` field and the room rows;
  - the preamble ("metres estimated from the scene", upright axes) and every file but objects.csv.

  Each condition is its own sheets root (`tasks/openvocab_adapter/out_v4_ablation/<condition>/`), read with R9's
  flags. It holds the subset's rows of pipeline_v4's index.csv, each subset question's pipeline sheet folder (only
  objects.csv rewritten, every other file copied) and gold sheet folder, and each scene's frames record.

### Comparisons

- **Primary (one test):** D − C, gold sizes against gold positions. Both are subset runs, so they share their
  questions, rows and batches.
- **First family (Holm), on the swaps' rows:**
  - C − B: what gold positions add;
  - D − B: what gold sizes add;
  - E − B: what both add;
  - F − E: what is left with gold's geometry (the room rows, the `visible` field, the preamble, the ids and the order).
- **Second family (Holm), against the sheet as built:** B − A (what the repeats cost), C − A, D − A and E − A.
- **Descriptive:**
  - the interaction E − C − D + B: whether the two effects add up (absolute distance needs both);
  - B − A on the questions where B removed a row, and on counting;
  - F − A on the subset, against R3 − R9 on the 5,125 (experiment 3): how much of the gap lies on questions where the
    pipeline finds every named object;
  - every comparison per question type and task, with its n.

### Decisions

| Decision | Choice | Why |
|---|---|---|
| Design | 2×2 (positions × sizes, pipeline or gold) on the pipeline's rows without repeats, plus the sheet as built and the gold sheet | without E, F − B cannot be split into geometry and the rest, and whether the effects add up cannot be read; A shows what the repeats cost |
| Which questions | aligned scenes, and every named class of the question's own sheet with at least as many rows as gold objects | a missing object cannot be given gold's values; a repeat can be removed |
| Pairing | one to one, the least total dissimilarity, at any distance | every gold object gets a row whenever its class has enough of them; a row is never left out for being far off |
| Dissimilarity | position term + size term, in metres, under the alignment's similarity | the same unit, so the two weigh equally; v4's scale error, common to the scene, does not decide |
| Which repeat stays | the pairing's: the most gold-like | B is then the best sheet the pipeline's rows allow, and B − A the most that removing repeats can gain (Threats) |
| Baselines | both A (R9 as built) and B (repeats removed) | C–E have B's rows, so their comparisons with B change only the numbers. B − A is what the repeats cost |
| Unaligned scenes | left out | gold positions cannot be put in the pipeline's frame without an alignment |
| Positions' frame and scale | rigid (no scale): gold's metres, the pipeline's axes | "gold positions" means gold's distances. v4's scale error, which positions and sizes share, is removed with whichever is swapped |
| Size axes | gold's rule, in the pipeline's frame | the gold sheet's own numbers, on the axes they lie along |
| Preamble | the pipeline's, unchanged | only the rows and numbers differ from A's prompt |
| A and F | R9 and R3 as made, read on the subset; not rerun | saves two runs. Their batches differ from the subset runs' (Threats), so the swap comparisons are among subset runs |
| Primary score | per-question mean, counting included | the subset's tasks differ greatly in size (route about 7 questions, object size about 600): VSI-Bench's mean of task scores would weigh them alike. Every question weighs the same. Since object size, a third of the subset, only responds to sizes, two more scores are reported: without object size, and VSI-Bench's overall over the tasks with 30 questions or more (Metrics) |
| Commit | later than R9's and R3's, with checks (Runs and cost) | the swap code changes `experiments/`; the eval (`src/`) does not change |

## Configuration

```yaml
# ../README.md section 2, except:
data:
  subset: experiments/results/zeroshot/vsibench/definitive/ablation_positions_vs_sizes/subset_ids.txt  # the build's (Design); A and F read on it
  n_questions:                 # fixed when the subset is built; estimated 1,750–2,100
scene_sheet:
  source: pipeline             # pipeline_v4's rows (README 2.5) in A–E; gold (2.4) in F
  repeats: varies              # new key. kept (A) | removed, the most gold-like row kept (B–E)
  positions: varies            # new key. pipeline (A, B, D) | gold (C, E): gold centres, moved rigidly into the upright frame
  sizes: varies                # new key. pipeline (A, B, C) | gold (D, E): gold box sides, on the nearest upright axes
  format: csv
  relations: none
  cameras: none
visual:
  video: true
prompt:
  reasoning: direct
```

## Metrics and analysis

- **Primary metric:** the per-question mean on the subset, counting included: each question's score (accuracy for
  multiple choice, MRA for numbers), with every question weighing the same.
- **Two more scores,** each with D − C and both families, its sign test and interval (not part of the primary test):
  - **without object size:** the per-question mean over the subset without object size, whose answer only the sizes
    can change. Counting is included;
  - **tasks with 30 questions or more:** VSI-Bench's overall (the mean of the task scores, relative direction's three
    types as one task) over the tasks with at least 30 subset questions. Counting is included. The tasks are fixed with
    the subset, before any run (expected: object size, absolute distance, relative direction, counting, appearance
    order, perhaps relative distance).
- **Also reported:**
  - the primary without counting;
  - scores per task and question type with their n, and per dataset;
  - the rest of `../README.md` 2.7's list: parse rate, input tokens, reply length, answer letters, the debiased
    questions in the subset.
- **What the ablation changed:**
  - the repeats removed: per question and type, and the questions with any;
  - per paired row: its dissimilarity and its two terms, how far C moved it (m), and its longest side and height
    before and after. These are the errors each swap removes on the subset, set against experiment 7's.
- **Statistics:** `../README.md` 2.7: paired by question, the sign test, Holm within each family, and bootstrap
  intervals (10,000 resamples within question type, seed 0). The interaction gets its bootstrap interval only.
- **Smallest difference that matters:** 2 points on the primary score, 5 on a task.

## Threats to validity and checks

| Risk | How we'd notice | What to do |
|---|---|---|
| Object size, about a third of the subset, can only change with the sizes, so the primary score leans towards D − C > 0 by the subset's mix | D − C mostly from object size | judge the hypothesis on the primary score, but read D − C without object size (Metrics) and C − B and D − B per task too. Absolute distance and relative direction are where positions can matter |
| The pairing and the repeat kept are chosen with gold. B is the best sheet the pipeline's rows allow, with gold's count of every named class | B − A large, most of it on counting | B − A is the most that removing repeats can gain, not what a gold-free merge would. The swaps' gains over B shrink, for positions and sizes alike, since the pick weighs both equally |
| With no distance limit, a row can be paired with a gold object it does not show (a duplicate of chair A paired with chair B) | the pairs' position term: the share over 1 m, by type | stated. In C and D such a row keeps a far-off pipeline value, which is still the pipeline's error |
| The subset is the questions where the pipeline finds every named object, in aligned scenes: little relative distance or route planning, no room size | the subset's counts per type (Background) | the answer holds for these questions. It says nothing about missed objects |
| A and F are full runs; B–E answer the subset alone, in other batches and at a later commit. Batches alone can change answers | on the subset's questions without repeats, A's and B's prompts are identical: the share of their answers that differ, and the score difference there, measure this noise | the swap comparisons (primary, first family) are among subset runs. Comparisons with A and F are read against that noise |
| The later commit | the environment check (Runs and cost) | it stops unless the eval's code, the packages and the GPU type are R9's. Stated as a deviation from `../README.md` 2.1 |
| R3 was made at 3e8fe19, before `run_log.jsonl` and `environment.json` existed, so its GPU and packages are not recorded | – | stated. Its prompt text is the same at 3e8fe19 as at dcc25af on all 5,125 analysed questions (checked 2026-11-30, although `scene_sheet.py` and the eval changed between them); the render check repeats this on the subset |
| A wrong alignment pairs rows with the wrong objects, and places gold positions wrongly | per scene, the pairs' median position term; in E, the distances between paired rows must equal gold's (render check) | list the scenes whose median position term is over 1 m; read the results without them as a check |
| In C and E, the room rows keep pipeline positions while the named rows move to gold's, so they may no longer surround them | – | no subset question is about the room (room size is out) |
| The subset differs from the estimate (from per-class counts only) | the build's counts | the subset is built from the root R9 reads, before any run |

## Runs and cost

One script runs everything, as a one-GPU job from the repository root, in the style of `../README.md` section 6:

```bash
bash src/mvp/scene_sheets/definitive_experiments/ablations/run_positions_vs_sizes.sh               # every step
bash src/mvp/scene_sheets/definitive_experiments/ablations/run_positions_vs_sizes.sh runs analysis  # only some steps
```

| File (this folder) | What |
|---|---|
| `run_positions_vs_sizes.sh` | the steps below, in order; each can be run again (`../common.sh`'s logging and locks) |
| `positions_vs_sizes.py` | the subset, the pairing and the four roots; the checks; R23–R26, each made once by `definitive.py`'s own code (locks, resuming, `run_log.jsonl`) |
| `analysis_positions_vs_sizes.py` | the Results block, with `analysis.py`'s bootstrap, sign test, Holm and tables |
| `test_positions_vs_sizes.py` | its tests (CPU, made-up roots, boxes and runs) |
| `latex_table_positions_vs_sizes.py`, `test_latex_table_positions_vs_sizes.py` | the report's LaTeX table of the conditions (by default the per-question and tasks-with-30-or-more scores, every task, and each column's questions), from the analysis's conditions csv and `build.json`; its tests |

It needs what experiments 1 and 3 needed (`../README.md` 6.1), and R9, R3, `environment.json`, `run_log.jsonl` and
`pipeline_v4_root.json` as committed with them. The roots go to `tasks/openvocab_adapter/out_v4_ablation/` (`ABL_ROOT`).

| Step | What it does | It stops if |
|---|---|---|
| `env` | the job's environment against `environment.json`, R9's: `src/`'s and `openvocab-4D-main/`'s trees, Python, the packages, torch, transformers, the kernels and the GPU type. Only `experiments/` may differ. The first ablation job records its own environment, and every later one must match it whole | anything else differs, or the code has uncommitted changes |
| `inputs` | `definitive.py`'s inputs of these runs and of R9 and R3 (test.jsonl, the analysed questions, videos, VGGT frames, both sheet roots, the model); R9 and R3 answer the 5,125 once each; R9 was made at `environment.json`'s commit; VSI-Bench's labelled boxes by their SHA-256 | a hash, a count or a file is wrong or missing |
| `build` | the subset and the four roots on the CPU (Design), from pipeline_v4's root checked against `pipeline_v4_root.json`, with experiment 7's alignment and rigid fit imported, not copied; every gold row checked against its labelled box; the roots checked as in `render` before they are published. It writes `ablation_positions_vs_sizes/`: `subset_ids.txt`, `smoke_ids.txt`, `build.json`, `build_report.md` and `questions.csv`, `pairs.csv`, `scenes.csv` | a gold row is not its box, a root fails a check, or the build differs from a recorded one |
| `tests` | the unit tests of the scene sheets, `compare_runs`, the definitive experiments and this ablation | a test fails or is skipped |
| `render` | `definitive.py`'s render check of R23–R26 on every subset question; then: B has A's rows less the repeats, each untouched, and in every named class as many rows as gold objects; C and D differ from B only in the swapped columns; in E the distances between paired rows and the sorted sides are gold's; with nothing removed or swapped, the rewrite gives R9's prompt text byte for byte on every subset question; R9's and R3's prompts on the subset are the same as at the commits they were made at (the same `src/` tree, or rendered with that commit's `src/`) | any of these fails |
| `prompts` | `--print-prompt 4` on the smoke questions for R23–R26, checked as `definitive.py` checks its runs' | a prompt differs from the renderer's |
| `smoke` | R23–R26 on the smoke questions (up to 2 per question type): every question answered, at least 90% parsed; B's prompts as long as R9's where no repeat was removed and shorter where one was; the model's revision | any of these fails |
| `runs` | R23–R26 on the subset, each made once | a run does not finish |
| `analysis` | `analysis_positions_vs_sizes.py`: the Results block in `experiments/results/zeroshot/vsibench/definitive/analysis/ablation_positions_vs_sizes.md` (`--write-file`: also below) | a run is missing or incomplete, or the subset is not the recorded one |

**The runs**, each on the subset (`positions_vs_sizes.py list` prints the full commands):

```bash
OUT=experiments/results/zeroshot/vsibench/definitive
IDS=$OUT/ablation_positions_vs_sizes/subset_ids.txt
ROOTS=tasks/openvocab_adapter/out_v4_ablation
COMMON="--model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --max-new-tokens 2048 --final-answer"
PIPE="--sheet-source pipeline --sheet-format csv --metric-scale sheet"   # R9's flags; only --sheets-root differs
python -m mvp.eval.vsibench $COMMON $PIPE --sheets-root $ROOTS/repeats_removed --ids $IDS --out $OUT/qwen3_5_2B_R23.jsonl
python -m mvp.eval.vsibench $COMMON $PIPE --sheets-root $ROOTS/gold_positions  --ids $IDS --out $OUT/qwen3_5_2B_R24.jsonl
python -m mvp.eval.vsibench $COMMON $PIPE --sheets-root $ROOTS/gold_sizes      --ids $IDS --out $OUT/qwen3_5_2B_R25.jsonl
python -m mvp.eval.vsibench $COMMON $PIPE --sheets-root $ROOTS/gold_both       --ids $IDS --out $OUT/qwen3_5_2B_R26.jsonl
```

A (R9) and F (R3) are read from their files; nothing reruns them.

**On any failure, stop and report** with the end of the log (`experiments/results/zeroshot/vsibench/definitive/logs/`). Don't
edit code, settings or the subset to get past a check.

**What to commit:** `experiments/results/zeroshot/vsibench/definitive/` as for the other experiments: the four runs and their
summaries, `run_log.jsonl`, `logs/`, `analysis/` and `ablation_positions_vs_sizes/` (the subset, the build's record,
report and CSVs, and the ablation's `environment.json`). Not `tasks/`.

**Cost:**

- four runs, each of the subset (an estimated 34–41% of the 5,125 questions), about one and a half full runs in all;
- the build on a CPU;
- no SAM 3, no tracking, and no time estimate (`../README.md` 2.8: the cluster reports measured times).

## Results

<!-- make_table:start -->
Not run yet.
<!-- make_table:end -->

### Examples

### What the results show

## Conclusion

- **Answer to the question:**
- **Hypothesis:**
- **Caveats:**
- **Next:**

## Log

- 2026-11-30: planned and written, before any code. Two rules were replaced the same day, before any code or run:
  - The subset was first defined per scene (every named class of the scene paired one to one with gold within
    0.5 m). On experiment 7's data that leaves 1 scene and 4 questions.
  - It was then defined per question, on the sheet the model sees, under the same one-to-one rule: about 505–1,152
    questions.
  - Now, repeated rows no longer exclude a question. Rows are paired with gold objects by position and size at any
    distance, and only a missing object excludes it: about 1,750–2,100 questions.
  - This added the repeats-removed baseline (B, R23) beside R9 (A), to keep the swaps' rows fixed and to measure what
    the repeats cost.
- 2026-11-30: the code written (Runs and cost), before any run; nothing in the definitive experiments' own files
  changed. Three choices made while writing it:
  - The subset and the build's record go with the results (`ablation_positions_vs_sizes/`), not in this folder: they
    are built on the cluster, and a file added here would change the code's tree between the ablation's jobs.
  - The pairing uses a Hungarian algorithm of its own: scipy is not in the eval's environment, which must stay R9's.
  - R3's environment was never recorded (experiment 1 predates `run_log.jsonl`), so its prompts are checked instead:
    the same text at 3e8fe19 and now, on all 5,125 analysed questions.

  Checked here, not on the real root (which only the cluster has): the tests (11, on made-up roots built with the gold
  build's own code), every gold row of the gold build against its labelled box (20,552 rows), and the analysis on R9,
  R3 and made-up B–E runs.
