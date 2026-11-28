#!/usr/bin/env bash
# pipeline_v4's sheets for experiments 3 and 4 (README.md 2.5) on all 288 scenes, in $PIPE_ROOT
# (build_pipeline_v4.py has the details). One GPU for the gpu stage; the others run on its CPU.
#
#   bash experiments/definitive_experiments/build_pipeline_v4.sh trees     # once, on the login node (needs git)
#   bash experiments/definitive_experiments/build_pipeline_v4.sh           # as a one-GPU job: inputs, gpu, sheets
#   bash experiments/definitive_experiments/build_pipeline_v4.sh status
#
# Stages can also be named one by one (inputs, gpu, sheets). Every stage skips what is done, so after a stop the same
# command continues. Only one build runs at a time ($PIPE_WORK/build.lock); a second one waits for it.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
stages=("$@")
(( ${#stages[@]} )) || stages=(trees inputs gpu sheets)
B="$DEF/build_pipeline_v4.py"
ARGS=(--work "$PIPE_WORK" --out "$PIPE_ROOT" --adapted "$ADAPTED" --export "$EXPORT" --dense-root "$VGGT_ROOT")
if [[ ${stages[*]} == status ]]; then
    need_python "$PY" PY; "$PY" "$B" status "${ARGS[@]}"; exit
fi
log_to build_pipeline_v4
take_lock "$PIPE_WORK/build.lock"
for s in "${stages[@]}"; do
    case $s in
        trees)
            step "code trees (b4135e7's tracker, 50fe543's sizing)"
            if [[ -f $PIPE_WORK/code/TREES.json ]]; then echo "made already"
            else need_python "$PY" PY; "$PY" "$B" trees "${ARGS[@]}"; fi ;;
        inputs)
            step "inputs: the 16 frames, dense depth, question folders (CPU)"
            need_python "$PY" PY; "$PY" "$B" inputs "${ARGS[@]}" ;;
        gpu)
            step "SAM 3 and the registered tracker (GPU)"
            need_python "$OV_PY" OV_PY
            "$OV_PY" - <<'EOF'
import torch
assert torch.cuda.is_available(), "no GPU visible: run the gpu stage as a GPU job"
print("GPU:", torch.cuda.get_device_name(0))
EOF
            "$OV_PY" "$B" gpu "${ARGS[@]}" ;;
        sheets)
            step "the sheets: upright frames, the registered post-processing, relations, metres (CPU)"
            need_python "$PY" PY; "$PY" "$B" sheets "${ARGS[@]}"
            cat "$PIPE_ROOT/build_report.md" | head -12 ;;
        *) echo "unknown stage $s: one of trees inputs gpu sheets status" >&2; exit 1 ;;
    esac
done
step "pipeline_v4 build: done (${stages[*]})"
