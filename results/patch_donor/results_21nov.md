# Seed-0 discovery results, 21 Nov 2026

Jobs 230125 and 230135 (B200 only). Every integrity check passed: pilot, broad map (55 questions per checkpoint),
fine maps (C 55, A 42, B reflections 55 per checkpoint). Discovery data only: nothing here is a confirmed result.

## 1. Behavioural report (forward passes, no patching)

Files: `results/forward_conditions/report_s0_final.json`, `report_s1_final.json`. 211 questions on 92 videos;
95% bootstrap intervals over videos.

### Test 1: accuracy, clean

| Model | Seed 0 | Seed 1 |
|---|---|---|
| SpaceTime-VLM | 192/211 = 91.0% [85.3, 95.7] | 192/211 = 91.0% [85.4, 95.7] |
| Additive | 182/211 = 86.3% [79.2, 92.5] | 186/211 = 88.2% [82.3, 93.5] |
| LoRA-only | 171/211 = 81.0% [75.0, 86.9] | 167/211 = 79.1% [71.7, 86.2] |
| SpaceTime-VLM − LoRA-only | +10.0 [+4.0, +16.1] | +11.8 [+4.9, +19.3] |
| Additive − LoRA-only | +5.2 [−1.8, +12.0] | +9.0 [+2.5, +15.9] |
| SpaceTime-VLM − additive | +4.7 [−1.9, +11.7] | +2.8 [−1.1, +7.1] |

### Test 2: geometry conditions, margin change against clean (logits)

| | SpaceTime-VLM s0 | SpaceTime-VLM s1 | Additive s0 | Additive s1 |
|---|---|---|---|---|
| Fusion off | −3.07 [−3.61, −2.52]; acc 69.2% | −2.95; acc 62.1% | −3.08; acc 67.8% | −3.04; acc 65.4% |
| Mirrored geometry | −0.17 [−0.41, +0.08]; acc 95.3% | −0.11; acc 93.4% | −0.23; acc 88.6% | +0.11; acc 91.9% |
| Donor geometry (mean of 3 draws) | −4.01 [−4.65, −3.40]; acc 53.1% | −3.47; acc 53.4% | −3.77; acc 53.6% | −3.63; acc 52.4% |
| Donors − off, margin | −0.94 [−1.39, −0.50] | −0.52 [−0.89, −0.15] | −0.69 [−1.14, −0.25] | −0.60 [−0.96, −0.24] |

Donor geometry hurts more than no geometry in both seeds of both models (intervals exclude 0).

### Test 3: anchor/facing swap pairs, both questions correct

| Model | Original order, 105 pairs (s0) | Common option order, 105 pairs (s0) | Common option order (s1) |
|---|---|---|---|
| SpaceTime-VLM | 94/105 | 93/105 = 88.6% [82.0, 94.5] | 93/105 = 88.6% [81.3, 94.9] |
| Additive | 89/105 | 89/105 = 84.8% [76.8, 91.7] | 91/105 = 86.7% [79.0, 93.3] |
| LoRA-only | 75/105 | 76/105 = 72.4% [61.9, 82.5] | 73/105 = 69.5% [58.0, 80.2] |

Common option order: the 80 reordered partner questions were rerun with question 1's option list; all 240 rerun
records per seed passed validation (prompt hash, letter-to-direction mapping, same video, frames and token count), so
`pairs_sheet_aligned_v1.csv` was written (identical for both seeds). By difficulty (s0, SpaceTime-VLM): easy 35/37,
medium 32/38, hard 26/30. Reordering changed almost nothing (SpaceTime-VLM: one pair lost). LoRA-only answers both
questions of a pair with the same letter in 14 pairs (s0) and 17 (s1); the geometry models in 0–4.
SpaceTime-VLM − LoRA-only: +16.2 [+5.5, +27.5] (s0), +19.0 [+10.2, +28.1] (s1).

## 2. Broad module map (contrast C: clean vs donor VGGT)

Figures: `results/figures/module_maps/broad_module_map.{pdf,png}`, `residual_state_scan.{pdf,png}`.
55 discovery questions, three donors, both directions. Clean − donor margin gap: 3.85 (SpaceTime-VLM), 3.36 (additive).

- **Fusion updates:** replacing the update after layer 1 or 2 restores most of the gap (SpaceTime-VLM R: layer 1 +2.42,
  layer 2 +2.03; layer 0 +0.31). Additive: layer 1 +2.66, layer 2 +1.52.
- **Residual state:** the effect sits on V at layer 3 (R +3.88 of 3.85), moves to the post-video text by layer 7–13
  (R up to +3.46 at layer 11), and to t from layer 15 on (R +2.73 at 15, +3.20 at 19). Same pattern in additive.
- **Modules:** the transfer is carried by the mixer outputs, mostly the softmax-attention layers: mixer at text
  positions in layers 7 and 11–13 (R +2.45 at 7, +2.63 at 11), mixer at t in layer 15 (R +2.36), and the Gated DeltaNet
  mixer of layer 10 (L +3.52 at text, +1.62 at V). MLP outputs carry little, except layer 13 at the text (R +1.22).
  The last MLP at t (layer 23) has the opposite sign in both directions (R −1.71, L −0.91).
- After layer 10 nothing patched at V changes the answer (all cells 0 to two decimals).

## 3. Fine module × token × layer maps (A, B, C)

Figures: `results/figures/module_maps/fine_{C,A,B_reflection}_{2B_v10_xa3_qknu_s0,2B_v9_fmix_additive_s0}.{pdf,png}`.
Rows are the disjoint prompt partition, then the two overlapping aggregates below a dashed line; one colour scale per
contrast (C ±4, A ±10, B ±8 logits). The two checkpoints look alike in all three contrasts.

| Contrast | Largest cells (SpaceTime-VLM, mean [95% CI over videos]) |
|---|---|
| C, donor VGGT (55 questions) | L: mixer@15 at t +2.49 [1.91, 3.07]; mixer@10 at the benchmark-answer option line +2.13; mixer@7 at the facing object +1.86; mixer@10 at V +1.62. R: fusion@1 +2.42, mixer@15 at t +2.36 |
| A, text swap (42 pairs) | mixer@15 at t +6.5; mixer@0 at the facing/anchor words +5.2/+4.4 (the swapped words themselves); mixer@7 at facing +4.1; mixer@10–11 at the option lines of both answers +4.1 to +4.7 |
| B, mirrored video (54 changed-label questions) | mixer@15 at t +6.3; fusion@1 at V +3.2; mixer@7 at the target object +2.9; mixer@10 at V +2.7 to +3.1 |

Shared across all three contrasts: a route from the question words (layer 7, softmax attention) through the option
lines (layers 10–13) to t (layer 15, softmax attention); the final MLP at t has the opposite sign throughout.
In B the visual row matched by grid index and the mirror-matched row give nearly the same effect (mixer@10: +3.09 vs
+3.02), so the layer-10 visual effect does not depend on matching the location.

Coverage and exclusions: A: in 6 of 42 pairs the object names differ in token count (anchor, facing and whole-question
rows n/a there); 14 easy pairs have no "other option" line. B: one invariant question (answer "back") excluded from the
changed-label maps; 18 easy questions have no "other option" line. Natural video pairs: not run (review pending).
The broad map and the fine C map agree to 4e-16 on the cells they share.

## Not yet done

Head screen (all families), joint sets and matched random sets, roles and pathway tests, natural video pairs, and
confirmation on the 37 held-out videos.
