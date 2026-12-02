# Ablation: pipeline positions vs pipeline sizes

Written by `ablations/analysis_positions_vs_sizes.py` from results/zeroshot/vsibench/definitive (A R9, B–E R23–R26, F R3) on the subset (results/zeroshot/vsibench/definitive/ablation_positions_vs_sizes/subset_ids.txt, SHA-256 `70902174ec8a…`).

The scores (×100) on the 2112 subset questions; the tasks with 30 questions or more: Order, Abs. dist., Count, Rel. dir., Obj. size.

| ID | Condition | per question (primary) | per question, without object size | per question, without counting | tasks with 30 questions or more |
|---|---|---:|---:|---:|---:|
| A | pipeline sheet as built (R9) | 39.2 | 41.7 | 38.1 | 40.3 |
| B | repeats removed | 46.9 | 51.7 | 39.3 | 50.2 |
| C | gold positions | 47.2 | 52.3 | 39.6 | 50.3 |
| D | gold sizes | 50.8 | 52.3 | 43.9 | 52.7 |
| E | gold positions and sizes | 50.6 | 51.8 | 43.6 | 52.3 |
| F | gold sheet (R3) | 52.6 | 51.7 | 43.9 | 53.1 |

D − C, gold sizes against gold positions: the primary test on the per-question score (first row); on each other score a test of its own, not part of the primary.

| Comparison | Scope | n | Difference | 95% interval | Better | Worse | Same | p | Holm p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D − C | per question (primary) | 2112 | +3.5 | [+2.1, +5.0] | 474 | 360 | 1278 | 8.91e-05 | 8.91e-05 | helps |
| D − C | per question, without object size | 1478 | -0.0 | [-1.3, +1.4] | 182 | 174 | 1122 | 0.711 | 0.711 | equal |
| D − C | per question, without counting | 1781 | +4.3 | [+2.7, +6.0] | 468 | 352 | 961 | 5.77e-05 | 5.77e-05 | helps |
| D − C | tasks with 30 questions or more | 2096 | +2.5 | [+1.2, +3.7] | 474 | 360 | 1262 | 8.91e-05 | 8.91e-05 | helps |

First family (Holm over C − B, D − B, E − B and F − E, on each score):

| Comparison | Scope | n | Difference | 95% interval | Better | Worse | Same | p | Holm p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C − B | per question (primary) | 2112 | +0.3 | [-0.7, +1.4] | 237 | 229 | 1646 | 0.746 | 0.746 | equal |
| D − B | per question (primary) | 2112 | +3.9 | [+2.6, +5.1] | 366 | 252 | 1494 | 5.17e-06 | 2.07e-05 | helps |
| E − B | per question (primary) | 2112 | +3.7 | [+2.2, +5.2] | 467 | 371 | 1274 | 0.00102 | 0.00306 | helps |
| F − E | per question (primary) | 2112 | +2.0 | [+0.3, +3.7] | 441 | 365 | 1306 | 0.00821 | 0.0164 | helps |
| C − B | per question, without object size | 1478 | +0.6 | [-0.7, +1.9] | 175 | 169 | 1134 | 0.788 | 1 | equal |
| D − B | per question, without object size | 1478 | +0.6 | [-0.3, +1.5] | 86 | 70 | 1322 | 0.23 | 0.919 | equal |
| E − B | per question, without object size | 1478 | +0.1 | [-1.2, +1.5] | 179 | 178 | 1121 | 1 | 1 | equal |
| F − E | per question, without object size | 1478 | -0.1 | [-2.0, +1.8] | 268 | 241 | 969 | 0.249 | 0.919 | equal |
| C − B | per question, without counting | 1781 | +0.3 | [-0.9, +1.6] | 232 | 225 | 1324 | 0.779 | 1 | equal |
| D − B | per question, without counting | 1781 | +4.7 | [+3.2, +6.1] | 362 | 247 | 1172 | 3.61e-06 | 1.44e-05 | helps |
| E − B | per question, without counting | 1781 | +4.4 | [+2.6, +6.1] | 460 | 364 | 957 | 0.000924 | 0.00277 | helps |
| F − E | per question, without counting | 1781 | +0.3 | [-1.6, +2.2] | 376 | 365 | 1040 | 0.713 | 1 | equal |
| C − B | tasks with 30 questions or more | 2096 | +0.1 | [-1.0, +1.1] | 236 | 229 | 1631 | 0.781 | 0.781 | equal |
| D − B | tasks with 30 questions or more | 2096 | +2.5 | [+1.5, +3.5] | 365 | 252 | 1479 | 6.16e-06 | 2.46e-05 | helps |
| E − B | tasks with 30 questions or more | 2096 | +2.1 | [+0.8, +3.3] | 467 | 371 | 1258 | 0.00102 | 0.00306 | helps |
| F − E | tasks with 30 questions or more | 2096 | +0.7 | [-1.1, +2.6] | 441 | 365 | 1290 | 0.00821 | 0.0164 | equal |

Second family (Holm over B − A, C − A, D − A and E − A, on each score; A is R9 as made, in other batches and at another commit):

| Comparison | Scope | n | Difference | 95% interval | Better | Worse | Same | p | Holm p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B − A | per question (primary) | 2112 | +7.7 | [+6.6, +8.9] | 278 | 89 | 1745 | 9.27e-24 | 2.78e-23 | helps |
| C − A | per question (primary) | 2112 | +8.1 | [+6.6, +9.5] | 477 | 275 | 1360 | 1.66e-13 | 1.66e-13 | helps |
| D − A | per question (primary) | 2112 | +11.6 | [+10.1, +13.2] | 551 | 255 | 1306 | 7.62e-26 | 3.05e-25 | helps |
| E − A | per question (primary) | 2112 | +11.4 | [+9.7, +13.1] | 655 | 367 | 1090 | 1.6e-19 | 3.21e-19 | helps |
| B − A | per question, without object size | 1478 | +10.0 | [+8.7, +11.4] | 195 | 33 | 1250 | 3.64e-29 | 1.46e-28 | helps |
| C − A | per question, without object size | 1478 | +10.6 | [+8.8, +12.5] | 351 | 179 | 948 | 6.7e-14 | 1.34e-13 | helps |
| D − A | per question, without object size | 1478 | +10.6 | [+9.1, +12.2] | 257 | 80 | 1141 | 8.56e-23 | 2.57e-22 | helps |
| E − A | per question, without object size | 1478 | +10.2 | [+8.4, +12.0] | 349 | 183 | 946 | 5.52e-13 | 5.52e-13 | helps |
| B − A | per question, without counting | 1781 | +1.2 | [+0.2, +2.2] | 112 | 85 | 1584 | 0.0637 | 0.127 | equal |
| C − A | per question, without counting | 1781 | +1.5 | [+0.1, +3.0] | 310 | 271 | 1200 | 0.115 | 0.127 | equal |
| D − A | per question, without counting | 1781 | +5.9 | [+4.3, +7.4] | 383 | 248 | 1150 | 8.6e-08 | 3.44e-07 | helps |
| E − A | per question, without counting | 1781 | +5.6 | [+3.7, +7.4] | 489 | 362 | 930 | 1.51e-05 | 4.54e-05 | helps |
| B − A | tasks with 30 questions or more | 2096 | +9.9 | [+8.5, +11.3] | 278 | 89 | 1729 | 9.27e-24 | 2.78e-23 | helps |
| C − A | tasks with 30 questions or more | 2096 | +9.9 | [+8.3, +11.6] | 476 | 275 | 1345 | 2.11e-13 | 2.11e-13 | helps |
| D − A | tasks with 30 questions or more | 2096 | +12.4 | [+10.8, +14.0] | 550 | 255 | 1291 | 1.04e-25 | 4.17e-25 | helps |
| E − A | tasks with 30 questions or more | 2096 | +12.0 | [+10.2, +13.8] | 655 | 367 | 1074 | 1.6e-19 | 3.21e-19 | helps |

The interaction E − C − D + B (0: the two effects add up), with its bootstrap interval and p:

| Comparison | Scope | Difference | 95% interval | p |
|---|---|---:|---:|---:|
| E − C − D + B | per question (primary) | -0.5 | [-1.7, +0.7] | 0.4 |
| E − C − D + B | per question, without object size | -1.0 | [-2.3, +0.2] | 0.0908 |
| E − C − D + B | per question, without counting | -0.6 | [-2.0, +0.7] | 0.386 |
| E − C − D + B | tasks with 30 questions or more | -0.5 | [-1.6, +0.6] | 0.363 |

Every comparison per task (the mean score of its questions; descriptive):

| Task | n | D − C | C − B | D − B | E − B | F − E | B − A | C − A | D − A | E − A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Count | 331 | -0.7 | +0.3 | -0.4 | -0.0 | +11.2 | +42.9 | +43.2 | +42.5 | +42.9 |
| Abs. dist. | 456 | -1.5 | +3.4 | +2.0 | +2.0 | -2.2 | -0.6 | +2.8 | +1.3 | +1.4 |
| Obj. size | 634 | +11.8 | -0.3 | +11.5 | +12.0 | +7.0 | +2.4 | +2.1 | +13.9 | +14.3 |
| Rel. dist. | 8 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| Rel. dir. | 459 | +1.5 | -0.7 | +0.9 | +0.0 | -0.9 | -0.7 | -1.3 | +0.2 | -0.7 |
| Route | 8 | +0.0 | +12.5 | +12.5 | +0.0 | +0.0 | +0.0 | +12.5 | +12.5 | +0.0 |
| Order | 216 | +0.9 | -2.8 | -1.9 | -3.2 | -11.6 | +5.6 | +2.8 | +3.7 | +2.3 |

Descriptive: B − A where repeats were removed and on counting; D − C without the scenes whose pairs' median position term is over 1 m (arkitscenes/42897647, arkitscenes/42897688, arkitscenes/42899696, scannet/scene0496_00, scannet/scene0696_01, scannetpp/27dd4da69e, scannetpp/3db0a1c8f3, scannetpp/7831862f02, scannetpp/f3d64c30f8).

| Comparison | Scope | n | Difference | 95% interval | Better | Worse | Same | p | Holm p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B − A | questions with repeats removed | 744 | +22.7 | [+20.0, +25.3] | 263 | 64 | 417 | 8.74e-30 | – |  |
| B − A | counting | 331 | +42.9 | [+37.8, +47.9] | 166 | 4 | 161 | 4.6e-44 | – |  |
| D − C | without the 9 scenes far off | 2032 | +3.3 | [+1.9, +4.8] | 449 | 343 | 1240 | 0.000187 | – |  |

A and B on the 1368 subset questions without repeats, whose prompts are the same: 100.0% have the same prompt tokens, 6.0% another reply; B − A -0.4 (15 better, 25 worse, p 0.154). This is what other batches and another commit change by themselves.

The gap: F − A on the subset against R3 − R9 on every analysed question (experiment 3's runs):

| Comparison | Scope | per question | VSI-Bench overall |
|---|---|---:|---:|
| F − A | the subset | +13.4 | +9.1 |
| R3 − R9 | the 5,125 analysed questions | +10.8 | +11.4 |

The conditions as analysis.py reports them (overall: the mean of the tasks present, however few their questions):

Scores ×100 on each condition's 2112 questions; overall: the mean of the tasks present (relative direction's three types one task); debiased: test_debiased.parquet's questions.

| ID | Condition | Overall | Without counting | Debiased | Count | Abs. dist. | Obj. size | Rel. dist. | Rel. dir. | Route | Order | Parsed % | Input tokens, mean | Input tokens, median | Reply tokens, median | Reply tokens, p90 | At the limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | pipeline sheet as built (R9) | 36.0 | 34.4 | 32.3 | 45.1 | 32.3 | 33.3 | 25.0 | 49.7 | 25.0 | 41.2 | 100.0 | 3001 | 2932 | 2 | 5 | 0.0 |
| B | repeats removed | 43.0 | 35.5 | 38.0 | 88.0 | 31.7 | 35.7 | 25.0 | 48.8 | 25.0 | 46.8 | 100.0 | 2924 | 2885 | 2 | 5 | 0.0 |
| C | gold positions | 44.8 | 37.6 | 41.2 | 88.3 | 35.2 | 35.4 | 25.0 | 48.4 | 37.5 | 44.0 | 100.0 | 2924 | 2885 | 2 | 5 | 0.0 |
| D | gold sizes | 46.6 | 39.8 | 44.6 | 87.6 | 33.7 | 47.2 | 25.0 | 50.2 | 37.5 | 44.9 | 100.0 | 2924 | 2885 | 2 | 5 | 0.0 |
| E | gold positions and sizes | 44.5 | 37.3 | 40.6 | 88.0 | 33.7 | 47.7 | 25.0 | 48.6 | 25.0 | 43.5 | 100.0 | 2924 | 2885 | 2 | 5 | 0.0 |
| F | gold sheet (R3) | 45.0 | 36.0 | 42.2 | 99.2 | 31.6 | 54.7 | 25.0 | 47.9 | 25.0 | 31.9 | 100.0 | 2715 | 2684 | 2 | 5 | 0.0 |

Per question type:

| Question type | n | A | B | C | D | E | F |
|---|---|---:|---:|---:|---:|---:|---:|
| obj_appearance_order | 216 | 41.2 | 46.8 | 44.0 | 44.9 | 43.5 | 31.9 |
| object_abs_distance | 456 | 32.3 | 31.7 | 35.2 | 33.7 | 33.7 | 31.6 |
| object_counting | 331 | 45.1 | 88.0 | 88.3 | 87.6 | 88.0 | 99.2 |
| object_rel_direction_easy | 95 | 52.6 | 50.5 | 51.6 | 54.7 | 49.5 | 49.5 |
| object_rel_direction_hard | 178 | 41.6 | 41.0 | 42.1 | 41.0 | 41.6 | 42.7 |
| object_rel_direction_medium | 186 | 54.8 | 54.8 | 51.6 | 54.8 | 54.8 | 51.6 |
| object_rel_distance | 8 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 |
| object_size_estimation | 634 | 33.3 | 35.7 | 35.4 | 47.2 | 47.7 | 54.7 |
| route_planning | 8 | 25.0 | 25.0 | 37.5 | 37.5 | 25.0 | 25.0 |

Per dataset (the overall on each dataset's questions):

| Dataset | n | A | B | C | D | E | F |
|---|---|---:|---:|---:|---:|---:|---:|
| arkitscenes | 562 | 39.5 | 48.3 | 54.6 | 57.6 | 50.1 | 54.1 |
| scannet | 1155 | 34.5 | 42.2 | 42.6 | 43.9 | 43.9 | 44.1 |
| scannetpp | 395 | 42.4 | 50.6 | 50.2 | 53.6 | 53.0 | 53.0 |

Multiple choice: the share of each letter answered, and the accuracy by truth:

| ID | A % | B % | C % | D % | right where truth B % | right where truth not B % |
|---|---|---:|---:|---:|---:|---:|
| A | 33.3 | 45.9 | 17.7 | 3.2 | 67.3 | 36.9 |
| B | 35.0 | 44.1 | 17.5 | 3.3 | 65.9 | 39.4 |
| C | 33.7 | 45.2 | 17.5 | 3.6 | 66.4 | 37.5 |
| D | 35.5 | 44.0 | 17.5 | 3.0 | 66.4 | 39.4 |
| E | 33.7 | 45.3 | 17.4 | 3.6 | 66.8 | 37.5 |
| F | 36.3 | 43.3 | 15.1 | 5.4 | 62.1 | 33.5 |

The subset and what the ablation changed, per question type (pairs: a subset question's paired rows; apart: the position term):

| Question type | Questions | In the subset | With repeats removed | Repeats removed | Pairs | Pairs over 1 m apart |
|---|---|---:|---:|---:|---:|---:|
| obj_appearance_order | 618 | 216 | 216 | 1564 | 1186 | 136 |
| object_abs_distance | 833 | 456 | 0 | 0 | 912 | 205 |
| object_counting | 565 | 331 | 210 | 501 | 956 | 142 |
| object_rel_direction_easy | 217 | 95 | 0 | 0 | 285 | 65 |
| object_rel_direction_hard | 373 | 178 | 0 | 0 | 534 | 79 |
| object_rel_direction_medium | 378 | 186 | 0 | 0 | 558 | 104 |
| object_rel_distance | 710 | 8 | 0 | 0 | 40 | 4 |
| object_size_estimation | 951 | 634 | 313 | 667 | 638 | 52 |
| room_size_estimation | 287 | 0 | 0 | 0 | 0 | 0 |
| route_planning | 193 | 8 | 5 | 13 | 25 | 2 |

The pairs, and what gold's values replace (the size ratios are the pipeline's over gold's):

| Measure | n | mean | std | median | p10 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| dissimilarity (m) | 5134 | 1.252 | 1.271 | 0.846 | 0.289 | 2.746 |
| position term (m) | 5134 | 0.666 | 1.069 | 0.290 | 0.106 | 1.751 |
| size term (m) | 5134 | 0.586 | 0.473 | 0.477 | 0.114 | 1.170 |
| moved by gold positions (m) | 5134 | 0.868 | 1.145 | 0.458 | 0.163 | 2.176 |
| longest side ratio | 5134 | 1.081 | 0.683 | 0.993 | 0.480 | 1.705 |
| height ratio | 5134 | 1.335 | 3.972 | 0.980 | 0.333 | 1.825 |
| over 1.5x (longest side) (%) | 5134 | 15.6 | 36.3 | 0.0 | 0.0 | 100.0 |
