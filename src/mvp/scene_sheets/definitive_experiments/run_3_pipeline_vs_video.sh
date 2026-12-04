#!/usr/bin/env bash
# Experiment 3, pipeline sheet vs video (pipeline_v4's sheet and relations, with and without the video; gold twins from experiment 2).
# File: src/mvp/scene_sheets/definitive_experiments/3_pipeline_sheet_vs_video.md. Runs: R1, R9, R11, R12, R13 (README.md section 4); a run another experiment has
# made already is not made again.
# pipeline_v4's sheets come first: built here (build_pipeline_v4.sh, one GPU) unless $PIPE_ROOT has them.
#
#   bash src/mvp/scene_sheets/definitive_experiments/run_3_pipeline_vs_video.sh            # every step, as a one-GPU job
#   bash src/mvp/scene_sheets/definitive_experiments/run_3_pipeline_vs_video.sh runs analysis   # only some steps
#
# Steps: env inputs tests render prompts smoke runs analysis (README.md, "Running on the cluster").
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_experiment 3 "$@"
