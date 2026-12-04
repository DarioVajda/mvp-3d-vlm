#!/usr/bin/env bash
# Experiment 7, sheet statistics: pipeline_v4's sheets against their gold counterparts, without a model.
# File: src/mvp/scene_sheets/definitive_experiments/7_sheet_statistics.md. No runs of section 4; no GPU, except for
# pipeline_v4's build when $PIPE_ROOT has none (build_pipeline_v4.sh, one GPU).
#
#   bash src/mvp/scene_sheets/definitive_experiments/run_7_sheet_statistics.sh
#
# Writes experiments/results/zeroshot/vsibench/definitive/sheet_statistics/ (7.md and one CSV per unit).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_python "$PY" PY
log_to experiment_7
step "pipeline_v4's sheets"; ensure_pipeline_v4
step "tests"; "$PY" -m unittest discover -s "$DEF" -p "test_sheet_statistics.py"
step "sheet statistics (CPU)"; PIPE_WORK=$PIPE_WORK "$PY" "$DEF/sheet_statistics.py" --root "$PIPE_ROOT"
step "experiment 7: done"
