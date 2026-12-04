# The shared part of the definitive experiments' scripts (README.md, "Running on the cluster"). Sourced by
# run_<n>_*.sh and build_pipeline_v4.sh; not run on its own.
#
# Settings, from the environment (defaults relative to the repository root):
#   PY          the eval's Python, with the linear-attention kernels            .venv/bin/python
#   OV_PY       SAM 3 and the tracker's Python (hpc/setup_env.sh)               .venv-ov4d/bin/python
#   DEF_OUT     where every run's predictions go                                experiments/results/zeroshot/vsibench/definitive
#   GOLD_ROOT   the gold sheets (built here if missing)                         tasks/openvocab_adapter/out_full
#   PIPE_ROOT   pipeline_v4's sheets (built by build_pipeline_v4.sh)            tasks/openvocab_adapter/out_v4
#   PIPE_WORK   the pipeline_v4 build's work folder                             tasks/openvocab_adapter/out_v4_work
#   ADAPTED     adapter outputs at subset:uniform16, <dataset>__<scene>/subset-uniform16/scene/
#                                                                               tasks/openvocab_adapter/out
#   EXPORT      the 128-frame VGGT export, scenes/<dataset>/<scene>/            tasks/vggt_data/out
#   VGGT_ROOT   VGGT's outputs: frame_indices.npy, meta.json, dense depth       data/vggt
#   BATCH_9B    the 9B's --batch-size (README.md, TODO C5)                      8
#   HF_HUB_OFFLINE  1: the models come from the Hugging Face cache only (checked by the inputs step)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
REPO=$PWD
DEF=src/mvp/scene_sheets/definitive_experiments
PY=${PY:-.venv/bin/python}
OV_PY=${OV_PY:-.venv-ov4d/bin/python}
export DEF_OUT=${DEF_OUT:-$REPO/experiments/results/zeroshot/vsibench/definitive}
export GOLD_ROOT=${GOLD_ROOT:-$REPO/tasks/openvocab_adapter/out_full}
export PIPE_ROOT=${PIPE_ROOT:-$REPO/tasks/openvocab_adapter/out_v4}
export VGGT_ROOT=${VGGT_ROOT:-$REPO/data/vggt}
export BATCH_9B=${BATCH_9B:-8}
PIPE_WORK=${PIPE_WORK:-$REPO/tasks/openvocab_adapter/out_v4_work}
ADAPTED=${ADAPTED:-$REPO/tasks/openvocab_adapter/out}
EXPORT=${EXPORT:-$REPO/tasks/vggt_data/out}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}  # the cached snapshots only: a run never fetches another revision
export PYTHONPATH=$REPO/src
export PYTHONUNBUFFERED=1

step() { echo; echo "=== $(date '+%F %T') $* ==="; }

need_python() {
    [[ -x $1 ]] || { echo "no $1: set ${2} to the Python of that environment (README.md, Running)" >&2; exit 1; }
}

log_to() {  # log_to <name>: everything this script prints also goes to $DEF_OUT/logs/<name>_<date>.log
    mkdir -p "$DEF_OUT/logs"
    local log="$DEF_OUT/logs/$1_$(date +%Y%m%d-%H%M%S)${SLURM_JOB_ID:+_$SLURM_JOB_ID}.log"
    exec > >(tee -a "$log") 2>&1
    echo "log: $log"
    echo "host $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown), job ${SLURM_JOB_ID:-none}"
}

# A lock is a folder with its owner; held_by prints the owner of a lock someone else holds.
take_lock() {  # take_lock <dir>: wait until it is ours (a lock whose process is gone on this host is taken over)
    local dir=$1 waited=0
    mkdir -p "$(dirname "$dir")"
    while ! mkdir "$dir" 2>/dev/null; do
        local host pid
        host=$(sed -n 's/^host=//p' "$dir/owner" 2>/dev/null || true)
        pid=$(sed -n 's/^pid=//p' "$dir/owner" 2>/dev/null || true)
        if [[ $host == "$(hostname)" && -n $pid ]] && ! kill -0 "$pid" 2>/dev/null; then
            echo "taking over the stale lock $dir (pid $pid is gone)"; rm -rf "$dir"; continue
        fi
        if (( waited % 600 == 0 )); then
            echo "waiting for $dir, held by: $(tr '\n' ' ' < "$dir/owner" 2>/dev/null)"
            echo "  (if that job is no longer running, delete $dir)"
        fi
        sleep 60; waited=$((waited + 60))
    done
    printf 'host=%s\npid=%s\njob=%s\nsince=%s\n' "$(hostname)" "$$" "${SLURM_JOB_ID:-}" "$(date -Is)" > "$dir/owner"
    LOCKS_HELD+=("$dir")
}
LOCKS_HELD=()
release_locks() { local d; for d in "${LOCKS_HELD[@]:-}"; do [[ -n $d ]] && rm -rf "$d"; done; LOCKS_HELD=(); }
trap release_locks EXIT

ensure_pipeline_v4() {  # experiments 3 and 4: build pipeline_v4's sheets unless they are built
    if [[ -f $PIPE_ROOT/BUILD_DONE.json ]]; then
        echo "pipeline_v4's sheets are built: $PIPE_ROOT"
        return
    fi
    echo "pipeline_v4's sheets are not built in $PIPE_ROOT: building them (build_pipeline_v4.sh)"
    bash "$DEF/build_pipeline_v4.sh"
}

definitive() { "$PY" "$DEF/definitive.py" "$@"; }

# run_experiment <n> [steps...]: the experiment's steps, in order (all of them by default). Every step can be run
# again: checks are cheap, and runs and smoke runs that are complete are skipped (definitive.py).
run_experiment() {
    local n=$1; shift
    local steps=("$@")
    (( ${#steps[@]} )) || steps=(env inputs tests render prompts smoke runs analysis)
    need_python "$PY" PY
    log_to "experiment_$n"
    if [[ $n == 3 || $n == 4 ]] && [[ " ${steps[*]} " =~ " inputs " ]]; then
        step "pipeline_v4's sheets"; ensure_pipeline_v4
    fi
    for s in "${steps[@]}"; do
        case $s in
            env) step "1. one commit, one environment"; definitive env ;;
            inputs) step "2. inputs, hashes and counts"; definitive inputs --experiment "$n" ;;
            tests) step "3. tests"; definitive tests --experiment "$n" ;;
            render) step "4. render check (every run, every question, no model)"; definitive render-check --experiment "$n" ;;
            prompts) step "5. prompt check (--print-prompt)"; definitive prompt-check --experiment "$n" ;;
            smoke) step "6. smoke test and model revisions"; definitive smoke --experiment "$n" ;;
            runs) step "7. the runs (each made once, shared with other experiments)"; definitive run --experiment "$n" ;;
            analysis) step "8. analysis"; "$PY" "$DEF/analysis.py" "$n" ;;
            *) echo "unknown step $s: one of env inputs tests render prompts smoke runs analysis" >&2; exit 1 ;;
        esac
    done
    step "experiment $n: done (${steps[*]})"
}
