#!/usr/bin/env bash
# Task pool for one-GPU analysis commands. A helper job holds N GPUs and runs one worker per GPU; each worker takes the
# next queued command, runs it on its GPU from the project root, and then takes the next. Commands can be added at any
# time; a worker with nothing to do waits up to IDLE_MIN minutes (default 20) for new ones before it exits, so a
# running helper picks up new work without queueing again, and idle GPUs are released.
#
#   slurm/pool.sh add [-n name] [-H hours] -- <command ...>    queue a command (one GPU; -H: expected run time,
#                                                               default 1; a worker only starts it if that much of its
#                                                               job's time limit is left)
#   slurm/pool.sh helper <N> [hours] [sbatch options ...]      submit a helper job with N GPUs (default limit 8 h)
#   slurm/pool.sh status                                       queued, running (job, GPU, alive?), done, failed
#   slurm/pool.sh drain <job|all> | undrain <job|all>          finish the current tasks, take no new ones / undo
#   slurm/pool.sh requeue <name>                               put a failed or orphaned task back at the front
#   slurm/pool.sh remove <name>                                delete a queued task
#   slurm/pool.sh worker                                       inside a helper job
#
# Commands run with PYTHONPATH=src (this checkout's code, also from a worktree) and CUDA_VISIBLE_DEVICES set to the
# worker's GPU. Each task's output goes to logs/pool/<name>_<job>.out; done/ and failed/ record the job, node and GPU
# type. Task state lives in pool/ (not tracked). A task is taken by renaming its file from todo/ to running/, which is
# atomic on the shared file system, so no two workers take the same task. Failed tasks are not retried.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
P=$ROOT/pool
mkdir -p "$P"/{todo,running,done,failed,stop} logs/pool
job=${SLURM_JOB_ID:-local}
log() { echo "[$(date '+%F %T')] $*"; }
stopped() { [[ -e $P/stop/all || -e $P/stop/$job ]]; }
START=$(date +%s)
left_h() { echo $(( (${LIMIT_H:-8} * 3600 - ($(date +%s) - START)) / 3600 )); }

# take <gpu>: claim the first queued task that fits in the time left; prints its file name
take() {
    local f h
    for f in $(ls "$P/todo" 2>/dev/null | sort); do
        h=$(sed -n 1p "$P/todo/$f" 2>/dev/null | awk '{print $2}')
        (( ${h:-1} <= $(left_h) )) || continue
        if mv -n "$P/todo/$f" "$P/running/$f" 2>/dev/null && [[ -f $P/running/$f && ! -e $P/todo/$f ]]; then
            echo "$f"; return 0
        fi
    done
    return 1
}

worker() {  # worker <gpu>
    local gpu=$1 f name idle=0 rc t0 gname
    gname=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    while ! stopped; do
        if ! f=$(take "$gpu"); then
            (( idle >= ${IDLE_MIN:-20} * 60 )) && { log "GPU $gpu: idle ${IDLE_MIN:-20} min, exiting"; return 0; }
            sleep 30; idle=$((idle + 30)); continue
        fi
        idle=0; name=${f#*_}; t0=$(date +%s)
        info="job $job GPU $gpu $(hostname) ($gname) start $(date '+%F %T')"
        sed -i "1a # $info" "$P/running/$f"
        log "GPU $gpu: $name"
        CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=src bash -c "$(sed '1,2d' "$P/running/$f")" > "logs/pool/${name}_$job.out" 2>&1
        rc=$?
        end="end $(date '+%F %T') ($(( ($(date +%s) - t0) / 60 )) min)"
        if (( rc == 0 )); then sed -i "2s/\$/, $end/" "$P/running/$f"; mv "$P/running/$f" "$P/done/$f"; log "GPU $gpu: $name done"
        else sed -i "2s/\$/, $end, rc $rc/" "$P/running/$f"; mv "$P/running/$f" "$P/failed/$f"; log "GPU $gpu: $name FAILED (rc $rc)"; fi
    done
    log "GPU $gpu: drained"
}

case ${1:-} in
    add)
        shift; name=task; hours=1
        while [[ $# -gt 0 && $1 != -- ]]; do
            case $1 in -n) name=$2; shift 2 ;; -H) hours=$2; shift 2 ;; *) echo "unknown option $1" >&2; exit 1 ;; esac
        done
        shift; [[ $# -gt 0 ]] || { echo "usage: $0 add [-n name] [-H hours] -- <command ...>" >&2; exit 1; }
        [[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "name: letters, digits, . _ - only" >&2; exit 1; }
        f="$(date '+%Y%m%d%H%M%S')$(printf '%03d' $((RANDOM % 1000)))_$name"
        { echo "hours $hours"; printf '%q ' "$@"; echo; } > "$P/todo/$f.tmp" && mv "$P/todo/$f.tmp" "$P/todo/$f"
        echo "queued $name: $(sed -n 2p "$P/todo/$f")" ;;
    helper)
        n=${2:?number of GPUs}; h=${3:-8}; shift 2; shift $(( $# > 0 ))
        LIMIT_H=$h LOGDIR=pool slurm/submit.sh -J interpretability_pool -c $((8 * n)) --mem $((128 * n))G --gres "gpu:$n" \
            -t "$((h / 24))-$((h % 24)):00:00" "$@" -- bash slurm/pool.sh worker ;;
    worker)
        IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
        log "helper job $job on $(hostname): GPUs ${G[*]}, limit ${LIMIT_H:-8} h, idle exit ${IDLE_MIN:-20} min"
        for g in "${G[@]}"; do worker "$g" & sleep 5; done
        wait; log "helper job $job: all workers finished" ;;
    status)
        alive=" $(squeue -u "$USER" -h -o %i | tr '\n' ' ') "
        echo "queued: $(ls "$P/todo" | grep -vc '\.tmp$')   running: $(ls "$P/running" | wc -l)   done: $(ls "$P/done" | wc -l)   failed: $(ls "$P/failed" | wc -l)   drained: $(ls "$P/stop" | tr '\n' ' ')"
        for f in $(ls "$P/todo" | grep -v '\.tmp$' | sort); do echo "  queued  ${f#*_} ($(sed -n 1p "$P/todo/$f")): $(sed -n 2p "$P/todo/$f")"; done
        for f in $(ls "$P/running" | sort); do
            read -r _ _ j _ <<< "$(sed -n 2p "$P/running/$f")"
            [[ $alive == *" $j "* ]] && st=alive || st="ORPHANED (job $j gone; slurm/pool.sh requeue ${f#*_})"
            echo "  running ${f#*_}: $(sed -n 2p "$P/running/$f" | cut -c3-)  $st"
        done
        for f in $(ls "$P/failed" | sort); do echo "  failed  ${f#*_}: $(sed -n 2p "$P/failed/$f" | cut -c3-)"; done
        for f in $(ls "$P/done" | sort); do echo "  done    ${f#*_}: $(sed -n 2p "$P/done/$f" | cut -c3-)"; done ;;
    drain) : > "$P/stop/${2:?job id or all}"; echo "drain $2" ;;
    undrain) rm -f "$P/stop/${2:?job id or all}"; echo "undrain $2" ;;
    requeue)
        name=${2:?name}
        f=$(ls "$P/failed" "$P/running" 2>/dev/null | grep "_$name$" | head -1)
        [[ -n $f ]] || { echo "$name is not failed or running"; exit 1; }
        src=$([[ -e $P/failed/$f ]] && echo failed || echo running)
        if [[ $src == running ]]; then
            read -r _ _ j _ <<< "$(sed -n 2p "$P/running/$f")"
            squeue -h -j "$j" 2>/dev/null | grep -q . && { echo "$name: job $j is still running"; exit 1; }
        fi
        sed -i 2d "$P/$src/$f"; mv "$P/$src/$f" "$P/todo/00000000000000000_$name"; echo "requeued $name (front)" ;;
    remove)
        f=$(ls "$P/todo" | grep "_${2:?name}$" | head -1)
        [[ -n $f ]] && rm "$P/todo/$f" && echo "removed ${2}" || { echo "${2} is not queued"; exit 1; } ;;
    *) sed -n '2,22p' "$0"; exit 1 ;;
esac
