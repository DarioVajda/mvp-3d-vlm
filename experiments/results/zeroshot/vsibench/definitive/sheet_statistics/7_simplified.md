# Experiment 7: sheet statistics (simplified)

Written by `sheet_statistics.py` at `dcc25af722` (CSVs in `/shared/workspace/povejmo/math/projects/mvp/.worktrees/formats/results/zeroshot/vsibench/definitive/sheet_statistics`).

Sheets root `/shared/workspace/povejmo/math/projects/mvp/.worktrees/formats/tasks/openvocab_adapter/out_v4`: 287 scenes, 5125 questions, 1984 scene × class pairs, 1974 pipeline rows matched one to one to gold objects.

Simplified by `7_analysis_simplifyer.py` from `7.md`: the measures of little interest are taken out. A number taken out is written "-". Std is left out everywhere, shares (%) keep only the mean (the share), ratios lose their mean, and counts that are almost always 0 keep only the mean. A table whose rows all have the same n gives it above the table.

### 1. The sheets as the model sees them (per question)

n = 5125 for every row.

| Measure | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: |
| pipeline rows | 3.759 | 3 | 1 | 8 |
| pipeline rows of named objects | 3.337 | 2 | 0 | 7 |
| empty sheet (%) | 5.8 | - | - | - |
| with relations (%) | 23.3 | - | - | - |

### 2. Object sizes (matched objects; pipeline over gold)

Heights are along z in both sheets; the horizontal sides are sorted, since gold boxes are turned to fit their objects and the pipeline's follow the axes.

n = 1974 for every row.

| Measure | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: |
| longest side ratio | - | 0.983 | 0.486 | 1.795 |
| height ratio | - | 0.950 | 0.279 | 1.790 |
| shorter horizontal ratio | - | 1.173 | 0.401 | 3.242 |
| volume ratio | - | 1.188 | 0.059 | 7.061 |
| over 1.5x (longest side) (%) | 15.1 | - | - | - |

The relations' trimmed boxes (10th-90th percentile of each object's points) against gold:

n = 1974 for every row.

| Measure | median | p10 | p90 |
| --- | ---: | ---: | ---: |
| trimmed: longest side ratio | 0.626 | 0.281 | 1.105 |
| trimmed: height ratio | 0.544 | 0.058 | 1.094 |
| trimmed: shorter horizontal ratio | 0.647 | 0.167 | 1.779 |

### 3. Detection (per question and named class)

| Measure | n | mean |
| --- | ---: | ---: |
| every named object found (%) | 4838 | 59.2 |

Named objects found: 78.1% of 12837 (question, named class) pairs.

The classes found least often (scenes with the class in gold, at least 10):

| Class | Scenes | Found in (%) |
| --- | ---: | ---: |
| ceiling light | 29 | 10.3 |
| stove | 28 | 46.4 |
| computer mouse | 16 | 50.0 |
| telephone | 23 | 56.5 |
| cup | 10 | 60.0 |

### 4. Counts and matching (per scene × named class with gold objects)

Counts are the undeduplicated sheets' rows. Matching needs the scene's alignment (section 5): a row is near a gold object of its class when its centre is within 0.5 m of the gold box.

| Measure | n | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| rows − gold (signed) | 1528 | 0.297 | 0 | -1 | 3 |
| \|rows − gold\| | 1528 | 1.457 | 1 | 0 | 3 |
| count equal (%) | 1528 | 33.2 | - | - | - |
| gold missed | 1352 | 0.791 | - | - | - |
| gold split | 1352 | 0.251 | - | - | - |
| false rows | 1352 | 0.745 | - | - | - |
| merged rows | 1352 | 0.087 | - | - | - |

Rows of named classes gold has no object of: 1081.

### 5. Alignment, scale and the upright frame (per scene)

Yaw, translation and scale (z up in both), from every row and gold object of the named classes (RANSAC, one-to-one matches within 0.6 m); 211 of 287 scenes aligned (at least 3 matches from two classes or more). Its scale is gold's metres per pipeline metre (1: right); each of v4's estimates is over the scale gold implies.

| Measure | n | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| median (used) estimate / gold-fitted | 211 | - | 1.081 | 0.812 | 1.560 |
| priors estimate / gold-fitted | 211 | - | 0.922 | 0.644 | 1.507 |
| room height estimate / gold-fitted | 211 | - | 1.101 | 0.830 | 1.722 |
| door height estimate / gold-fitted | 121 | - | 1.218 | 0.940 | 2.022 |
| floor found (%) | 287 | 97.9 | - | - | - |

### 6. Positions

Matched objects, under a rigid least-squares fit (the sheet's own metres) on the alignment's matches of the other classes (held out), or held out with a scale fitted too (the layout's error alone):

n = 1950 for every row.

| Measure | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: |
| held out: position error (m) | 0.590 | 0.467 | 0.184 | 1.094 |
| held out: horizontal error (m) | 0.523 | 0.387 | 0.121 | 1.041 |
| held out: vertical error (m) | 0.195 | 0.155 | 0.030 | 0.425 |
| held out, scale fitted: position error (m) | 0.369 | 0.327 | 0.132 | 0.661 |

Without any alignment: distances between pairs of classes with one gold object (the rows seen in the most frames), pipeline against gold:

n = 1064 for every row.

| Measure | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: |
| centre distance relative error | 0.456 | 0.233 | 0.037 | 0.947 |
| closest-point gap error (m) | 0.906 | 0.460 | 0.037 | 2.367 |

### 7. The relations (questions that get them)

| Measure | n | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MRA of the stated distance (%) | 507 | 37.1 | - | - | - |
| stated − gold closest-point (m) | 507 | 0.033 | 0.165 | -1.768 | 1.408 |
| closest object right (%) | 198 | 49.5 | - | - | - |
| direction right (%) | 491 | 79.8 | - | - | - |

### 8. Fixed rules reading only the sheet (VSI-Bench's score ×100; 0 where the rule does not apply)

counting: the asked class's rows; object size: its largest row's longest side; absolute distance: the smallest closest-point gap between the two classes; relative distance: the candidate closest to the target; relative direction: the direction the rows imply (each object once); appearance order: the order of each class's first detection (pipeline only).

| Question type | n | Pipeline: applies | Pipeline: score | Gold: score |
| --- | ---: | ---: | ---: | ---: |
| obj_appearance_order | 618 | 47.7 | 31.2 | – |
| object_abs_distance | 833 | 60.9 | 22.3 | 91.5 |
| object_counting | 565 | 89.4 | 31.0 | 99.0 |
| object_rel_direction_easy | 217 | 50.7 | 41.5 | 97.2 |
| object_rel_direction_hard | 373 | 49.3 | 37.5 | 98.1 |
| object_rel_direction_medium | 378 | 52.1 | 42.9 | 98.4 |
| object_rel_distance | 710 | 66.9 | 33.9 | 98.3 |
| object_size_estimation | 951 | 78.9 | 40.8 | 100.0 |

### 9. Breakdowns

Mean (n), by dataset:

| Measure | all | arkitscenes | scannet | scannetpp |
| --- | ---: | ---: | ---: | ---: |
| every named object found (%) | 59.2 (4838) | 56.8 (1447) | 74.3 (1983) | 40.3 (1408) |
| empty sheet (%) | 5.8 (5125) | 7.0 (1596) | 2.9 (2071) | 8.6 (1458) |

| Measure | all | arkitscenes | scannet | scannetpp |
| --- | ---: | ---: | ---: | ---: |
| \|rows − gold\| | 1.457 (1528) | 1.004 (528) | 1.508 (585) | 1.961 (415) |
| count equal (%) | 33.2 (1528) | 37.5 (528) | 34.7 (585) | 25.8 (415) |
| gold missed | 0.791 (1352) | 0.513 (386) | 0.495 (572) | 1.495 (394) |
| gold split | 0.251 (1352) | 0.241 (386) | 0.318 (572) | 0.165 (394) |
| false rows | 0.745 (1352) | 0.505 (386) | 0.939 (572) | 0.698 (394) |

| Measure | all | arkitscenes | scannet | scannetpp |
| --- | ---: | ---: | ---: | ---: |
| over 1.5x (longest side) (%) | 15.1 (1974) | 5.2 (480) | 24.7 (961) | 6.8 (533) |
| held out: position error (m) | 0.590 (1950) | 0.558 (459) | 0.624 (961) | 0.556 (530) |

By the gold object's size:

| Measure | all | small (< 0.5 m) | medium (0.5-1.5 m) | large (>= 1.5 m) |
| --- | ---: | ---: | ---: | ---: |
| over 1.5x (longest side) (%) | 15.1 (1974) | 26.2 (263) | 17.6 (1240) | 2.3 (471) |
| held out: position error (m) | 0.590 (1950) | 0.418 (263) | 0.585 (1224) | 0.700 (463) |

By the frames the row was detected in:

| Measure | all | 1 frame | 2-3 frames | 4-7 frames |
| --- | ---: | ---: | ---: | ---: |
| over 1.5x (longest side) (%) | 15.1 (1974) | 5.7 (717) | 17.4 (806) | 25.7 (409) |
| held out: position error (m) | 0.590 (1950) | 0.638 (706) | 0.569 (800) | 0.558 (402) |

Problems found while reading the sheets (`7.md` lists each): 24.

- 24 × a sheet folder that has other tracks or frames than another folder
