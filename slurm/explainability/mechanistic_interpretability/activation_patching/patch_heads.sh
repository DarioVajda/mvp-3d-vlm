#!/usr/bin/env bash
# The head stage of the donor-patching study (patch_heads.py) for the two geometry checkpoints of seed 0. Each part is
# one Slurm job on B200 GPUs (the GPU type of the stored module maps) that runs one process per GPU and finishes the
# part in one submission. It does not use the task pool (slurm/pool.sh), whose helper jobs may run on other GPU types.
#
#   smoke [hours]                   1 GPU: the first question of the head screen with --full-checks (tag smoke), one
#                                   checkpoint after the other: all heads of a module against the module on every
#                                   decoder layer and fusion site, the checks inside the hook, the timing by number of
#                                   head patches. The screen is submitted only if these checks pass.
#   screen <n> [hours]              2n GPUs: the head screen on the 30 screen questions, n shards by video per checkpoint
#   sets <file> <ids> <n> [hours]   2n GPUs: the named sets of <file> (JSON, see patch_heads.py) on the part <ids> of
#                                   head_screen.json (screen, validation or all); tag <name of the file>_<ids>
#   worker <tag> <n> <options ...>  inside a job: patch_heads.py with these options for every checkpoint and shard
#
# Before it: head_screen_prep.py (head_screen.json) and the stored broad maps (patch_donor.py --stage broad); the code
# committed, since every run records `git rev-parse HEAD` (a part is not submitted if a hashed code file differs from it).
# Logs: logs/heads/<job name>_<job id>.out and, per process, logs/heads/<tag>_<run>_<k>of<n>_<job id>.out.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
GEOMETRY="2B_v10_xa3_qknu 2B_v9_fmix_additive"
CODE="src/mvp/mechanistic_interpretability/activation_patching/patch_heads.py src/mvp/mechanistic_interpretability/activation_patching/head_screen_prep.py src/mvp/mechanistic_interpretability/activation_patching/patch_donor.py src/mvp/mechanistic_interpretability/activation_patching/patch_modules.py
      src/mvp/mechanistic_interpretability/activation_patching/patch_tokens.py src/mvp/mechanistic_interpretability/activation_patching/split_prep.py src/mvp/fusion/model.py src/mvp/fusion/inputs.py src/mvp/benchmarks/vsibench.py"

submit() {  # submit <job name> <GPUs> <hours> <tag> <shards per checkpoint> <patch_heads.py options ...>
    local name=$1 gpus=$2 hours=$3 rev
    shift 3
    for f in experiments/results/explainability/patch_donor/split.json experiments/results/explainability/patch_donor/head_screen.json experiments/results/explainability/forward_conditions/donors.json; do
        [[ -s $f ]] || { echo "missing $f: run the prep scripts first" >&2; exit 1; }
    done
    git ls-files --error-unmatch $CODE > /dev/null && git diff --quiet HEAD -- $CODE || { echo "commit the code first: $(git status --short -- $CODE | tr '\n' ' ')" >&2; exit 1; }
    rev=$(git rev-parse HEAD)
    LOGDIR=heads slurm/submit.sh -J "$name" -c $((8 * gpus)) --mem $((128 * gpus))G --gres "gpu:$gpus" -t "$((hours / 24))-$((hours % 24)):00:00" \
        --constraint GPU_BRD:B200 -- bash slurm/explainability/mechanistic_interpretability/activation_patching/patch_heads.sh worker "$@" --rev "$rev"
}

case ${1:-} in
    smoke)
        submit heads_smoke 1 "${2:-2}" smoke 1 --stage screen --ids screen --limit 1 --full-checks --tag smoke ;;
    screen)
        n=${2:?shards per checkpoint}
        submit heads_screen $((2 * n)) "${3:-6}" screen "$n" --stage screen --ids screen ;;
    sets)
        file=${2:?sets file}; ids=${3:?screen, validation or all}; n=${4:?shards per checkpoint}
        [[ -s $file ]] || { echo "missing $file" >&2; exit 1; }
        tag="$(basename "$file" .json)_$ids"
        submit "heads_$tag" $((2 * n)) "${5:-6}" "$tag" "$n" --stage sets --sets "$file" --ids "$ids" --tag "$tag" ;;
    worker)
        tag=$2; n=$3; shift 3
        job=${SLURM_JOB_ID:-local}
        IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
        mkdir -p logs/heads
        echo "[$(date '+%F %T')] job $job on $(hostname): GPUs ${G[*]}, tag $tag, $n shards per checkpoint, options: $*"
        tasks=()
        for run in $GEOMETRY; do for (( k = 0; k < n; k++ )); do tasks+=("$run $k"); done; done
        rc=0
        one() {  # one <GPU> <run> <shard>
            local log="logs/heads/${tag}_${2}_s0_${3}of${n}_$job.out"
            CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=src python -m mvp.mechanistic_interpretability.activation_patching.patch_heads --run "${2}_s0" --shard "$3/$n" "${@:4}" > "$log" 2>&1 \
                && echo "[$(date '+%F %T')] $2 shard $3/$n done ($log)" \
                || { echo "[$(date '+%F %T')] $2 shard $3/$n FAILED ($log)"; return 1; }
        }
        if (( ${#G[@]} == ${#tasks[@]} )); then          # one process per GPU
            pids=()
            for i in "${!tasks[@]}"; do one "${G[$i]}" ${tasks[$i]} "$@" & pids+=($!); sleep 5; done
            for p in "${pids[@]}"; do wait "$p" || rc=1; done
        elif (( ${#G[@]} == 1 )); then                   # one GPU: one after the other
            for t in "${tasks[@]}"; do one "${G[0]}" $t "$@" || rc=1; done
        else
            echo "${#tasks[@]} processes need ${#tasks[@]} GPUs or 1, the job has ${#G[@]}" >&2; exit 1
        fi
        echo "[$(date '+%F %T')] job $job: $([[ $rc == 0 ]] && echo all processes finished || echo SOME PROCESSES FAILED)"
        exit $rc ;;
    *) sed -n '2,18p' "$0"; exit 1 ;;
esac
