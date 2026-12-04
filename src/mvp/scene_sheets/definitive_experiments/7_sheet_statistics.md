---
id: definitive-7-sheet-statistics
title: How far pipeline_v4's scene sheets are from their gold counterparts on all of VSI-Bench, without a model
owner: Nicolás Ramos Fernandez
created: 2026-11-28
status: planned              # draft | planned | running | analysing | done | abandoned
tags: [scene-sheet, pipeline, gold-sheet, sheet-quality, definitive]
varies: []                   # no conditions: one sheet source measured against another
depends_on: [README.md section 5, item 2 (pipeline_v4's build, the same root as experiments 3 and 4)]
---

# Sheet statistics

**Outcome:**

Everything not stated here is `README.md` section 2 (this folder). Unlike the other experiments, this one runs no model:
it reads pipeline_v4's sheets (2.5), each beside its gold counterpart (2.4), and measures how they differ.
`run_7_sheet_statistics.sh` runs it (`README.md`, "Running on the cluster").

## Question

How close are pipeline_v4's sheets to the gold sheets, on the 287 analysed scenes (`README.md` 2.3): how many of the named objects they find, how
well they count them, how large they make them, where they put them, and how good the relations and the simple answers
they support are? The answers say what the pipeline's errors are behind experiments 3 and 4's results, and what each
task could gain from a better sheet.

## Hypothesis and what would change our mind

Descriptive; no condition is compared. The expectations are the earlier measurements of the same pipeline (Background),
which this replaces with the 287 analysed scenes and upright axes.

- **Expected:** about three quarters of the named objects found; about half of the scene's class counts equal to gold's;
  boxes too large, the more so the smaller the object; a held-out position error of a few tenths of a metre; the
  stated absolute distances' MRA well below gold's.
- **Would change our mind:** the measures far from these on the full benchmark, e.g. recall above 90% or the median box
  within 10% of gold's: then the pipeline's errors would not explain experiment 3's pipeline − gold gap, and the
  reason would lie in how the model reads the sheet.
- **Next:** the largest errors (by task, class, object size and dataset) are the pipeline's first targets; the fixed
  rules' scores (section 8 of the Results) bound what each task can gain from the sheet as it is.

## Background

- **The 2026-11-24 diagnosis** (75 scenes, the original pipeline at 128 frames, a fitted similarity per scene): 21% of
  gold objects missing, 5% duplicated, 32% of rows near no gold object of their class, a leave-one-class-out position
  error of median 0.24 m, and boxes too large for 85% of objects (longest side ×1.27 median, small objects ×1.8–2.5).
- **pipeline_v4 on the 15 tuning scenes** (v5 stage 1, 2026-11-25, first-camera axes): named objects found 77.6%,
  rows per real object 1.53, count equal to gold 49.6%, box side over gold 0.79, aligned position error 0.38 m,
  absolute-distance relations' MRA 30.
- **Its relations on the 50 dev scenes** (`prereg_batch2_A.md`, scored offline): absolute distance MRA 47.6 (median
  predicted over true 0.99), relative distance's closest object right in 63.3%.
- The measures follow `src/mvp/scene_sheets/2026-11-18-scene-sheet-formats/pipeline_scorecard.py` where they overlap (named
  classes, room fragments left out, the 1.5× box rule, the fixed rules), so the numbers compare with those tables.

## Design

### Conditions

None: pipeline_v4's sheets against gold's, on every question. Both come from the same root
(`tasks/openvocab_adapter/out_v4`, `build_pipeline_v4.py`): each question's pipeline sheet and its gold sheet, with the
same object names (the fixed prompts). Gold sheets are VSI-Bench's labelled boxes in the dataset's frame (z up, metres);
pipeline sheets are in upright axes, in metres by v4's scale.

### Units and rules

| Unit | What | Used for |
|---|---|---|
| question | the sheet the model sees (deduplicated for distance and direction questions) and its gold sheet | rows per sheet, empty and incomplete sheets, recall, relations, fixed rules |
| scene × class | a named class (the questions' prompts without `room`; room fragments left out) with its rows in the undeduplicated sheets and its gold objects | counts, misses, splits, merges, false rows |
| matched object | a pipeline row paired one to one with a gold object of its class | sizes and positions |
| pair | two classes with one gold object each (the rows seen in the most frames) | distances without an alignment |
| scene | its alignment, scale and upright frame | scale, tilt, camera height |

- **Alignment.** Per scene, gold ≈ s R_z(yaw) p + t (z up in both) from every row and gold object of the named
  classes: RANSAC over pairs of same-class (row, gold object) candidates from two classes at least 0.5 m apart, each
  scored by its one-to-one matches within 0.6 m, then refitted on those matches until they no longer change. A scene
  is aligned with 3 matches or more from two classes or more. The scale is fitted so that v4's own scale error does not
  break the match, and is itself a measure (gold's metres per pipeline metre); a full 3D similarity on the matches
  (4 or more) gives the tilt between the two ups.
- **Matching.** Under the alignment, a row is near a gold object of its class when its centre is within 0.5 m of the
  gold box, and goes to the nearest. A gold object with no row near is missed, with two or more split; a row near none
  is a false row; a row whose box holds two or more gold centres is a merge. One-to-one pairs, closest centres first
  among near pairs, give the size and position errors.
- **Position error** of a matched object: under a rigid least-squares fit (the sheet's own metres, so v4's scale
  error counts) on the alignment's matches of the other classes (held out), so that the object does not place itself;
  also on the matches of all classes, and held out with a scale fitted (the layout's error alone).
- **Sizes**, pipeline over gold: the height (z in both), the longer and shorter horizontal side sorted (gold boxes are
  turned to fit their objects, the pipeline's follow the axes), the longest side, the volume; the share over 1.5×. The
  same for the trimmed boxes (10th–90th percentile) the relations are measured between.
- **Summaries:** every measure's n, mean, std, median, 10th and 90th percentile; shares in %.

### Measures

| # | Measure | Unit |
|---|---|---|
| 1 | rows per sheet (all, and of the named objects), gold rows, their difference (signed, absolute) | question |
| 2 | sizes of matched objects against gold, full-extent and trimmed boxes; the share over 1.5× | matched object |
| 3 | named objects found; questions with every named object; misses where gold has the class or does not; the classes found least often | question, scene × class |
| 4 | rows − gold objects (signed, absolute), the share with equal counts; gold objects missed and split; false rows; merges; the centre spread across the scene's sheets | scene × class |
| 5 | scenes aligned; the fitted scale, and each of v4's three scale estimates (priors, room height, door height) and their median over the scale gold implies; the tilt between the ups; the floor normal against the cameras' up; the camera height above the floor; scenes without a floor plane | scene |
| 6 | position error (3D, horizontal, vertical), held out and not; pair distances' error without an alignment (centres, closest points) | matched object, pair |
| 7 | relations: the stated distance's MRA and relative error, against VSI-Bench's answer, and its difference from gold's closest-point distance; the stated closest object and direction, right and in agreement with gold's own rule | question |
| 8 | fixed rules reading only the sheet, pipeline and gold, scored like VSI-Bench (0 where a rule does not apply), with the share where it applies: counting, object size, absolute and relative distance, relative direction, and appearance order (pipeline only: each class's first detection) | question |
| 9 | the main measures by dataset, by the gold object's size (< 0.5, 0.5–1.5, ≥ 1.5 m) and by the frames the row was detected in (1, 2–3, 4–7, 8–16) | all |

## Configuration

```yaml
# README.md section 2, except:
data:
  questions: the 5,125 analysed questions (README.md 2.3)
visual: n/a                    # no model
scene_sheet:
  source: [pipeline, gold]     # pipeline_v4 (2.5) against its gold counterparts (2.4), in one root
prompt: n/a
training: none
```

## Metrics and analysis

`sheet_statistics.py` (this folder) writes the Results block and one CSV per unit (questions, classes, objects, pairs,
scenes, relations) into `experiments/results/zeroshot/vsibench/definitive/sheet_statistics/`; `--write-file` also puts the block
below.

## Threats to validity and checks

| Risk | How we'd notice | What to do |
|---|---|---|
| A wrong alignment makes matched positions and the match itself wrong | few scenes aligned, or large held-out errors in aligned scenes | positions only in aligned scenes; alignment-free pair distances alongside |
| Scenes with few objects found cannot be aligned | the share of scenes aligned, by dataset | stated; counts and pair distances need no alignment |
| The same row's centre moves a little between a scene's sheets (each sheet subsamples its points) | the centre spread across a scene's sheets | reported; the scene × class measures read one sheet |
| Gold names a class differently from the question | misses where gold lacks the class | counted apart from the pipeline's misses |
| Gold's boxes turn with their objects, the pipeline's don't | horizontal side ratios far from the height's | horizontal sides compared sorted, heights apart |
| The tilt from a 3D fit is noisy when the objects lie at similar heights | tilts of several degrees in scenes whose floor was found | read beside the floor normal against the cameras' up |
| A rule and the truth disagree on gold | gold rule scores below 100 | stated per task; the gold column is the rule's own ceiling |

## Runs and cost

No model and no GPU, except for pipeline_v4's build if it has not been made (`build_pipeline_v4.sh`).

```bash
bash src/mvp/scene_sheets/definitive_experiments/run_7_sheet_statistics.sh
# which runs, after the build:
PYTHONPATH=src .venv/bin/python src/mvp/scene_sheets/definitive_experiments/sheet_statistics.py
```

The root is checked against the hashes the first experiment job recorded (`pipeline_v4_root.json`), so experiments 3,
4 and 7 read the same sheets. The trimmed boxes come from the build's work folder (`tasks/openvocab_adapter/out_v4_work/v4/trimmed`);
without it, the trimmed-box measures are left out and the report says so.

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

- 2026-11-28: planned and written, with the code. Checked on 12 local scenes built with `build_pipeline_v4.py` (not
  results: the cluster's build of all 288 scenes is the run). Two changes came from that check, before any result:
  the alignment uses every row and gold object, not only the classes with one gold object (which aligned 6 of the 12
  scenes; this aligns 9), and the build now scales the sheet folders no question points to (before, they stayed in
  the reconstruction's units while saying metres).
