#!/usr/bin/env bash
# Extended training (2026-11-20): Qwen3.5 on an extended mix, one pass, cross-attention (the ablation's base, v10) and
# LoRA only, otherwise the ablation recipe (lr, frame mix 8/16/32 = 60/30/10, LoRA r64). Questions about different
# media are packed into one micro-batch, grouped by length (--pack-tokens, data.pack_plan). wsd: 750 warmup steps,
# stable to one epoch minus the 750 decay steps; a single decay branch at the end, then the full VSI-Bench eval at 32
# frames. Training states at a quarter, half and three quarters of the stable phase are kept for a restart
# (--continue-from) only; they are not decayed.
# Runs <size>_<mix>_<arm>_s<seed>: size 2B, 4B, 9B or 35B-A3B (MoE, 2026-11-24); mix ext (data/mix/ext_450k.jsonl, mvp.train.mix ext) or ext500
# (ext_500k.jsonl, mvp.train.mix ext500: ext plus more DK-VLM route data, 2026-11-21); arm xa3_nu or lora.
#
#   slurm/experiment_launchers/extended.sh run <run>...    on the 4 visible GPUs, one run after another, e.g. 2B_ext500_xa3_nu_s0; first a smoke
#                                     test of each, then per run: training, decay, VSI-Bench, then the other 8 benchmarks
#                                     (mvp.eval.bench via slurm/eval/eval_bench.sh, results in the checkpoint's eval/)
#   slurm/experiment_launchers/extended.sh smoke <run>...  20 steps, decay 10, 5 VSI questions per task, 2 per task of the other benchmarks;
#                                     experiments/results/train/smoke_<run> (not tracked)
#
#   slurm/submit.sh -J 2B_ext500_xa3_nu_s0 -A lkm --constraint GPU_BRD:B300 --gres gpu:4 -c 64 --mem 512G \
#       -t 3-00:00:00 -- bash slurm/experiment_launchers/extended.sh run 2B_ext500_xa3_nu_s0
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

NP=4
common=(--pack-tokens 80000 --appearance --lr 5e-5 --fusion-lr 5e-6 --weight-decay 0.01 --bias-lr 1e-3
        --eval-every 1000 --dev-every 200 --frame-mix '{"8":60,"16":30,"32":10}' --workers 12)
config() {  # config <arm>
    case $1 in
        xa3_nu) echo xattn_aligned --pe 3d --rope3 --local-bias --pe-dmax 10 --bias-nu 0.1 6 ;;
        lora)   echo lora ;;
        *) echo "unknown arm $1" >&2; return 1 ;;
    esac
}
declare -A MIXES=([ext]=data/mix/ext_450k.jsonl [ext500]=data/mix/ext_500k.jsonl)
RUN_RE='^(2B|4B|9B|35B-A3B)_(ext|ext500)_(xa3_nu|lora)_s[0-9]$'
job=${SLURM_JOB_ID:-local}
LOGS=logs/train/extended
log() { echo "[$(date '+%F %T')] $*"; }

lane() {  # lane <run> [extra train options]
    local run=$1; shift
    local row=${run%_s*} seed=${run##*_s} trunk=experiments/results/train/$run
    row=${row#smoke_}
    [[ ${row}_s$seed =~ $RUN_RE ]] || { log "unknown run '$run'"; return 1; }
    local size=${BASH_REMATCH[1]} mix=${MIXES[${BASH_REMATCH[2]}]}
    # The cached 35B-A3B snapshot belongs to another group member and is read-only for us; online, the hub resolves a
    # newer revision and fails to download it there
    [[ $size == 35B-A3B ]] && export HF_HUB_OFFLINE=1
    local cfg; read -ra cfg <<< "$(config "${BASH_REMATCH[3]}")" || return 1
    local gpus; IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:?no GPU}"
    (( ${#gpus[@]} == NP )) || { log "$run: needs $NP GPUs, ${#gpus[@]} visible"; return 1; }
    mkdir -p "$trunk" "$LOGS"
    echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) x$NP job $job" > "$trunk/gpu.txt"
    log "$run: trunk on GPUs $CUDA_VISIBLE_DEVICES ($(cat "$trunk/gpu.txt"))"
    torchrun --standalone --nproc_per_node "$NP" -m mvp.train.run --model "Qwen/Qwen3.5-$size" --arm "${cfg[0]}" --out "$trunk" \
        --schedule wsd --warmup-steps 750 --decay-steps "${DECAY_STEPS:-750}" --mix "$mix" "${common[@]}" "${cfg[@]:1}" \
        --init-seed "$seed" "$@" > "$LOGS/train_${run}_$job.out" 2>&1 || { log "$run: trunk FAILED (exit $?)"; return 1; }
    local step; step=$(python -c "import json; print(json.load(open('$trunk/args.json'))['branch_steps'][-1])")
    log "$run: decay branch from step $step"
    NPROC=$NP DECAY_STEPS=${DECAY_STEPS:-750} EVAL_ARGS=${EVAL_ARGS:-} bash slurm/train/decay_eval.sh "$trunk" "$step" \
        > "$LOGS/decay_${run}_$job.out" 2>&1 || { log "$run: branch FAILED (exit $?)"; return 1; }
    if [[ " $* " != *" --no-wandb "* ]]; then
        python -m mvp.train.wsd_collect "$trunk" > "$LOGS/collect_${run}_$job.out" 2>&1 || log "$run: collector FAILED"
    fi
    log "$run: done"
}

# bench <run>: the other benchmarks (BENCHES) on the decayed checkpoint, on the lane's GPUs (LIMIT: questions per task,
# results to eval/smoke/)
BENCHES="sitebench mvbench videomme viewspatial revsi cvbench mindcube mmsibench"
bench() {
    local run=$1 trunk=experiments/results/train/$1 step
    step=$(python -c "import json; print(json.load(open('$trunk/args.json'))['branch_steps'][-1])") || return 1
    log "$run: benchmarks on step $step"
    BENCHES=$BENCHES bash slurm/eval/eval_bench.sh "$trunk/branches/step$step/final.pt" \
        > "$LOGS/bench_${run}_$job.out" 2>&1 || { log "$run: benchmarks FAILED (exit $?)"; return 1; }
    log "$run: benchmarks done"
}

smoke() {  # smoke <run>: 20 steps, decay 10, 5 VSI questions per task, 2 questions per task of every benchmark
    rm -rf "experiments/results/train/smoke_$1"
    DECAY_STEPS=10 EVAL_ARGS="--per-type 5" lane "smoke_$1" --no-wandb --max-steps 20 --stable-steps 10 \
        --warmup-steps 10 --branch-steps 20 --eval-every 10 --dev-every 10 && LIMIT=2 bench "smoke_$1"
}

case ${1:-} in
    run)  # run <run>...: a smoke test of every run first (stops if one fails), then each run and its benchmarks in turn
        shift
        (( $# )) || { echo "no run given" >&2; exit 1; }
        for r in "$@"; do [[ $r =~ $RUN_RE ]] || { echo "unknown run '$r'" >&2; exit 1; }; done
        for r in "$@"; do smoke "$r" || { log "smoke test of $r FAILED, nothing run"; exit 1; }; done
        log "smoke tests passed"
        status=0
        for r in "$@"; do
            lane "$r" --fit-epoch --n-branches 4 && bench "$r" || status=1
        done
        exit $status ;;
    smoke)
        shift
        for r in "$@"; do smoke "$r" || exit 1; done ;;
    *) sed -n '2,20p' "$0"; exit 1 ;;
esac
