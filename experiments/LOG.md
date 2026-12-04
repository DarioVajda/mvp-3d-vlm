# Experiment log

One entry per study (a group of runs that answers one question), in the order they were run. Entries are not
rewritten: a correction is a new dated line under the entry. Failed and neutral studies stay. The scene sheet
experiments' full write-ups are in `src/mvp/scene_sheets/`.

## Index

Training runs are Qwen3.5-2B unless the row says otherwise. `Result` is VSI-Bench overall (5,130 questions, 32
frames) at the step-5,750 decay branch, ± the standard deviation over seeds; n is the number of seeds. Details links
to the study's launch script or results folder. An empty cell has not been filled in yet.

| Dates | Question | Changed | Runs | Result | Decision | Details |
|---|---|---|---|---|---|---|
| Oct 20–24 | How good are plain Qwen3-VL and Qwen3.5, and do released 3D-aware models reproduce their reported scores? | model, frames, frame sampling | many | see results | baseline set | [`zeroshot/`](results/zeroshot/), [`baselines/`](results/baselines/) |
| Oct 21–24 | Do Qwen3.5's linear-attention kernels change speed or scores? | kernels on/off | 4 GPU types | 1.8–8.8× faster; VSI 48.4 vs 48.3 | adopt | [`linear_attn_kernels/`](../src/mvp/models/linear_attn_kernels/) |
| Oct 24–28 | Pilot (v1, v2): does any arm train at all? | arm; 3 → 10 epochs | 6, 1 seed | | | |
| Oct 28 | v3: shorter schedule, larger data cap, first 4B | epochs, cap | | | | |
| Oct 28 | v4: add VSI-590K appearance order; fusion lr 1e-5 vs 3e-5; cross-attention at 2 vs 8 layers | data, fusion lr, layers | 7, 1 seed | | | [`launch_v4.sh`](../slurm/experiment_launchers/launch_v4.sh) |
| Oct 28–31 | v5/v6: aligned cross-attention, RoPE × locality bias (2 × 2), then both made 3D from VGGT's points | RoPE, bias, 3D signals | 4 + 3, + 2 second seeds | | | [`launch_xa.sh`](../slurm/experiment_launchers/launch_xa.sh), [`launch_xa3.sh`](../slurm/experiment_launchers/launch_xa3.sh) |
| Nov 1–2 | v7: how long to train, under a warmup-stable-decay schedule with VSI-590K data | training length; arm | 4 arms × 2 | at step 5,750: LoRA 65.3 ± 0.1, additive 68.8 ± 0.7, cross-attention 68.7 ± 0.5, hybrid 67.8 ± 0.9 | | [`launch_v7.sh`](../slurm/experiment_launchers/launch_v7.sh), [`launch_v7_hybrid.sh`](../slurm/experiment_launchers/launch_v7_hybrid.sh) |
| Nov 2 | v8: where the geometry enters (deep vs late layers) | injection points | 2 × 2 | deep 68.5 ± 0.0, late 67.6 ± 0.4 | | [`launch_v8_placement.sh`](../slurm/experiment_launchers/launch_v8_placement.sh) |
| Nov 3 | v9: train on 8/16/32 frames (60/30/10 % of steps) | frames per step | 3 arms × 3 | LoRA 67.0 ± 0.7, additive 69.8 ± 0.2, cross-attention 69.3 ± 0.5 | | [`launch_v9_frames.sh`](../slurm/experiment_launchers/launch_v9_frames.sh) |
| Nov 5 | v10: can cross-attention learn where to look? W_q, W_k lr × spread of the distance slopes ν (2 × 2) | qk lr, ν init | 3 variants × 2–3; additive with its own lr × 2 | ν spread 70.1 ± 0.8 (n=3), both 70.4 ± 0.5, qk lr 69.3 ± 0.7; additive 67.1 ± 0.7 | ν spread became the ablation's base | [`launch_v10_xa_lr.sh`](../slurm/experiment_launchers/launch_v10_xa_lr.sh), [`launch_v10_xa_nu.sh`](../slurm/experiment_launchers/launch_v10_xa_nu.sh) |
| Nov | v11: text tokens as queries | queries | 3 | 70.0 ± 0.4 | | |
| Nov 4–14 | How far do test frames extrapolate: v7 and v9 checkpoints at 128 frames | test frames | 8 evals | see entry | | [`launch_eval_f128.sh`](../slurm/experiment_launchers/launch_eval_f128.sh) |
| Nov 14–21 | Final ablation: what each part of the v10 recipe adds | one part removed per row | 7 rows × 3 | see entry | | [`ablation.sh`](../slurm/experiment_launchers/ablation.sh) |
| Nov 14–21 | Does the gain over LoRA hold at 4B and 9B? | model size | 4, 1 seed | 4B 72.5 vs 69.6; 9B 73.9 vs 71.2 | | [`ablation.sh`](../slurm/experiment_launchers/ablation.sh) |
| Nov 20–29 | One pass over a larger mix (~450k, then 500k), 2B to 35B-A3B | data size, model size | 10, 1 seed | see entry | | [`extended.sh`](../slurm/experiment_launchers/extended.sh) |
| Nov 26–29 | How much do the visual tokens matter after layer L? (dropped from the decoder) | L | | | | [`drop_visual.sh`](../slurm/experiment_launchers/drop_visual.sh) |
| Dec 1–3 | Cosine attention and pooling variants | attention / pooling variant | 3 + 4 × 1 | cosine 70.2 ± 0.8; entropy penalty 70.1, DropKey 69.0, early pooling 66.8, early + cosine 67.0 | | branch `extra-training-tests` (not on main) |
| Oct 26–Dec 1 | Scene sheets, no training: formats, gold vs pipeline, relations, camera path, chain of thought, sheet errors | see each | R1–R26 | video only 43.3; + gold sheet and relations 61.3 | done | [`scene_sheets/`](../src/mvp/scene_sheets/) |
| Nov 1–14 | Explainability, first wave: saliency, J-lens readouts, object words, swaps | | | | | [`explain_v7/`](results/explainability/explain_v7/), [`jspace_v7/`](results/explainability/jspace_v7/), [`objwords_v7/`](results/explainability/objwords_v7/) |
| Nov 15–30 | Mechanistic: forward conditions, activation patching, attention tests | | | | | [`mechanistic_interpretability/`](../src/mvp/mechanistic_interpretability/) |
| Nov 15–30 | ReVSI: mirror interchange, DAS subspace, RGB × geometry, heading swaps | | | | | [`revsi/`](results/explainability/revsi/) |
| Dec 4 | Which VGGT layers carry 3D and object structure? (SpatialStack Fig. 2) | VGGT layer | | | | [`vggt_similarity/`](results/explainability/vggt_similarity/) |

## Entries

Each entry has the same five parts:

```
### <title> (<dates>)
- **Question:** what we want to know, and what result would change our mind.
- **Set-up:** Changed: ... Held fixed: ... Baseline: ... Seeds: ...
- **Runs:** experiments/results/train/<run>, job ids, code commit (+ diff if uncommitted), GPU type, GPU hours.
- **Result:** the numbers, ± over seeds, per task where it matters.
- **Decision:** adopt / reject / keep as control / open, why, and what comes next.
```

### 128 test frames (Nov 4–14)

- **Question:** do checkpoints trained on 8 frames (v7) or on the 8/16/32 mix (v9) gain from 128 frames at test
  time?
- **Set-up:** Changed: test frames, 32 → 128. Held fixed: the checkpoints (step-5,750 branches) and the rest of the
  eval. Seeds: 0 and 1.
- **Runs:** `experiments/results/train/<run>/branches/step5750/eval/vsi_f128_full_summary.json`; `slurm/experiment_launchers/launch_eval_f128.sh`.
- **Result (VSI):**

  | Arm | 32 frames | 128 frames |
  |---|---|---|
  | v7 additive (8-frame training) | 68.8 ± 0.7 | 68.6 ± 0.7 |
  | v9 LoRA only | 67.0 ± 0.7 (n=3) | 67.7 ± 0.4 |
  | v9 additive | 69.8 ± 0.2 (n=3) | 70.3 ± 0.3 |
  | v9 cross-attention | 69.3 ± 0.5 (n=3) | 69.8 ± 0.1 |

  The 128-frame column has seeds 0 and 1 only; the v9 32-frame column has seeds 0–2.
- **Decision:** to fill in.

### Final ablation of the v10 recipe (Nov 14–21)

- **Question:** which parts of the v10 cross-attention recipe matter? A part matters if removing it costs more than
  the seed spread (about 0.8 points).
- **Set-up:** Changed: one part per row: no RoPE, no locality bias, no 3D positions, grid positions, late placement,
  early + late placement, a Flamingo-style block. Held fixed: Qwen3.5-2B, VSI-590K, frame mix, lr 5e-5 / fusion lr
  5e-6, warmup-stable-decay schedule, LoRA r64. Baseline: v10 ν spread (`2B_v10_xa3_nu_s{0,1,2}`). Seeds: 0–2 for
  every row. Scored at the step-5,750 branch.
- **Runs:** `experiments/results/train/2B_abl_*_s{0,1,2}`, `slurm/experiment_launchers/ablation.sh`. `2B_abl_late_s1_branch_crashed_222925` is a
  crashed branch that was run again.
- **Result (VSI, mean ± sd over 3 seeds):**

  | Row | VSI | Change |
  |---|---|---|
  | Baseline (v10 ν spread) | 70.1 ± 0.8 | |
  | No RoPE | 69.8 ± 0.7 | −0.3 |
  | Grid positions | 69.9 ± 0.4 | −0.2 |
  | Late placement | 69.9 ± 0.8 | −0.2 |
  | Early + late placement | 70.0 ± 1.2 | −0.1 |
  | Cosine attention (added Dec 1) | 70.2 ± 0.8 | +0.1 |
  | No locality bias | 69.1 ± 0.9 | −1.0 |
  | No 3D positions | 66.8 ± 0.7 | −3.3 |
  | Flamingo-style block | 66.7 ± 0.8 | −3.4 |

- **Decision:** to fill in. A first reading: the 3D positions and the block design matter; the locality bias is
  borderline; the other rows are within seed noise.

### One pass over a larger mix (Nov 20–29)

- **Question:** does the cross-attention arm keep its lead over LoRA with much more data, and across model sizes?
- **Set-up:** Changed: data (one pass over the ~450k mix, then the 500k mix) and model size (2B, 4B, 9B, 35B-A3B).
  Held fixed: the ablation recipe (lr, frame mix, LoRA r64), with one decay branch at the end of the pass. Baseline:
  LoRA only at the same size. Seeds: 0 only.
- **Runs:** `experiments/results/train/{2B_ext,*_ext500}_{lora,xa3_nu}_s0`, `slurm/experiment_launchers/extended.sh`.
- **Result (VSI, one seed):**

  | Model | Data | LoRA only | Cross-attention | Gap |
  |---|---|---|---|---|
  | Qwen3.5-2B | ~450k | 66.8 | 69.1 | +2.3 |
  | Qwen3.5-2B | 500k | 67.0 | 69.2 | +2.2 |
  | Qwen3.5-4B | 500k | 69.2 | 72.0 | +2.8 |
  | Qwen3.5-9B | 500k | 71.3 | 73.3 | +2.0 |
  | Qwen3.5-35B-A3B | 500k | 72.3 | 73.2 | +0.9 |

- **Decision:** to fill in. One seed each, so a gap under about 1.5 points (twice the 2B seed spread) is not
  distinguishable from noise.

## Log

- 2026-12-04: log started. The index reconstructed from git history, the headers of the `slurm/` scripts and
  `experiments/results/train/*/branches.json`. Scores are VSI at the comparison point, recomputed from those files.
