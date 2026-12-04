#!/usr/bin/env bash
# Experiment 4, camera path (pipeline_v4's objects with and without the camera's path, as a table, as text, as one narrative).
# File: src/mvp/scene_sheets/definitive_experiments/4_camera_path.md. Runs: R1, R9, R14, R10, R15, R16 (README.md section 4); a run another experiment has
# made already is not made again.
# pipeline_v4's sheets come first: built here (build_pipeline_v4.sh, one GPU) unless $PIPE_ROOT has them.
#
#   bash src/mvp/scene_sheets/definitive_experiments/run_4_camera_path.sh            # every step, as a one-GPU job
#   bash src/mvp/scene_sheets/definitive_experiments/run_4_camera_path.sh runs analysis   # only some steps
#
# Steps: env inputs tests render prompts smoke runs analysis (README.md, "Running on the cluster").
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_experiment 4 "$@"
