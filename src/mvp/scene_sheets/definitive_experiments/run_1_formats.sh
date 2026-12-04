#!/usr/bin/env bash
# Experiment 1, scene-sheet formats (gold sheet in csv, markdown table, json, text against video only).
# File: src/mvp/scene_sheets/definitive_experiments/1_scene_sheet_formats.md. Runs: R1, R3, R6, R7, R8 (README.md section 4); a run another experiment has
# made already is not made again.
#
#   bash src/mvp/scene_sheets/definitive_experiments/run_1_formats.sh            # every step, as a one-GPU job
#   bash src/mvp/scene_sheets/definitive_experiments/run_1_formats.sh runs analysis   # only some steps
#
# Steps: env inputs tests render prompts smoke runs analysis (README.md, "Running on the cluster").
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_experiment 1 "$@"
