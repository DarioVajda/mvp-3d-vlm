#!/usr/bin/env bash
# Ablation: pipeline positions vs pipeline sizes (pipeline_v4's sheet with its repeated rows removed, and gold's
# positions, sizes or both given to its rows, on the questions where it finds every named object).
# File: src/mvp/scene_sheets/definitive_experiments/ablations/positions_vs_sizes.md. Runs: R23-R26 on the subset; R9
# (experiment 3) and R3 (experiment 1) are read as they were made, never rerun.
# Needs pipeline_v4's root, R9 and R3 complete, and environment.json (R9's environment, which these runs must share but
# for experiments/). The subset and the four sheets roots are built here first, on the CPU, unless they are built.
#
#   bash src/mvp/scene_sheets/definitive_experiments/ablations/run_positions_vs_sizes.sh            # every step, one-GPU job
#   bash src/mvp/scene_sheets/definitive_experiments/ablations/run_positions_vs_sizes.sh runs analysis   # only some steps
#
# Steps: env inputs build tests render prompts smoke runs analysis (README.md, "Running on the cluster"; every step can
# be run again). Also: ABL_ROOT, where the four roots go (default tasks/openvocab_adapter/out_v4_ablation).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
ABL=$DEF/ablations
export ABL_ROOT=${ABL_ROOT:-$REPO/tasks/openvocab_adapter/out_v4_ablation}

ablation() { "$PY" "$ABL/positions_vs_sizes.py" "$@"; }

steps=("$@")
(( ${#steps[@]} )) || steps=(env inputs build tests render prompts smoke runs analysis)
need_python "$PY" PY
log_to ablation_positions_vs_sizes
for s in "${steps[@]}"; do
    case $s in
        env) step "1. R9's environment (only experiments/ may differ)"; ablation env ;;
        inputs) step "2. inputs, hashes and counts; R9 and R3 complete"; ablation inputs ;;
        build) step "3. the subset and the four sheets roots (CPU; the same every time)"
               take_lock "$ABL_ROOT.lock"; ablation build; release_locks ;;
        tests) step "4. tests"; ablation tests ;;
        render) step "5. render check (every run, every subset question; the roots against pipeline_v4's)"
                ablation render-check ;;
        prompts) step "6. prompt check (--print-prompt on the smoke questions)"; ablation prompt-check ;;
        smoke) step "7. smoke test and the model's revision"; ablation smoke ;;
        runs) step "8. R23-R26 (each made once)"; ablation run ;;
        analysis) step "9. analysis"; "$PY" "$ABL/analysis_positions_vs_sizes.py" ;;
        *) echo "unknown step $s: one of env inputs build tests render prompts smoke runs analysis" >&2; exit 1 ;;
    esac
done
step "ablation positions vs sizes: done (${steps[*]})"
