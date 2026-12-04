#!/usr/bin/env bash
# Experiment 6, model size (Qwen3.5-2B, 4B and 9B with the gold sheet, answering directly; the planned full-benchmark rerun).
# File: src/mvp/scene_sheets/definitive_experiments/6_model_size.md. Runs: R3, R20, R22 (README.md section 4); a run another experiment has
# made already is not made again.
# The 9B loads with --device-map auto and --batch-size $BATCH_9B (default 8, as the 2B and 4B: README.md, TODO C5);
# its smoke test reports its peak GPU memory. If it does not fit, stop and report (don't change the batch size).
#
#   bash src/mvp/scene_sheets/definitive_experiments/run_6_model_size.sh            # every step, as a one-GPU job
#   bash src/mvp/scene_sheets/definitive_experiments/run_6_model_size.sh runs analysis   # only some steps
#
# Steps: env inputs tests render prompts smoke runs analysis (README.md, "Running on the cluster").
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_experiment 6 "$@"
