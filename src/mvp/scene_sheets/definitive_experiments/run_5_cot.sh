#!/usr/bin/env bash
# Experiment 5, concise CoT (the planned full-benchmark rerun: F1 on the 2,494 analysed computing questions, README.md 2.3,
# against A, C and E on the same questions; structured CoT, R2 and R4, is not rerun: README.md 3.5).
# File: src/mvp/scene_sheets/definitive_experiments/5_structured_cot.md. Runs: R1, R3, R5, R17 (README.md section 4); a run another experiment has
# made already is not made again.
#
#   bash src/mvp/scene_sheets/definitive_experiments/run_5_cot.sh            # every step, as a one-GPU job
#   bash src/mvp/scene_sheets/definitive_experiments/run_5_cot.sh runs analysis   # only some steps
#
# Steps: env inputs tests render prompts smoke runs analysis (README.md, "Running on the cluster").
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_experiment 5 "$@"
