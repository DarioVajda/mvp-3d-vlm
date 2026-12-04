#!/usr/bin/env bash
# pipeline_v4's sheets for experiments 3, 4 and 7 (README.md 2.5) on the 287 analysed scenes (README.md 2.3), in $PIPE_ROOT
# (build_pipeline_v4.py has the details). One GPU for the gpu stage; the others run on its CPU.
#
#   bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh trees     # once, on the login node (needs git)
#   bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh           # as a one-GPU job: inputs, gpu, sheets
#   bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh status
#   bash src/mvp/scene_sheets/definitive_experiments/build_pipeline_v4.sh sheets --force   # replace a root built from other scenes
#
# Stages can also be named one by one (inputs, gpu, sheets). Every stage skips what is done, so after a stop the same
# command continues. Only one build runs at a time ($PIPE_WORK/build.lock); a second one waits for it. --force lets the
# sheets stage replace a finished root built from another run (another scene list): only if no experiment's runs have
# used it (README.md 6.9).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
stages=(); FORCE=()
for a in "$@"; do
    if [[ $a == --force ]]; then FORCE=(--force); else stages+=("$a"); fi
done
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
            need_python "$PY" PY; "$PY" "$B" sheets "${ARGS[@]}" ${FORCE[@]+"${FORCE[@]}"}
            cat "$PIPE_ROOT/build_report.md" | head -12 ;;
        *) echo "unknown stage $s: one of trees inputs gpu sheets status" >&2; exit 1 ;;
    esac
done
step "pipeline_v4 build: done (${stages[*]})"
