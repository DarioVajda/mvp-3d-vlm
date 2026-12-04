#!/usr/bin/env bash
# Observer-heading study on ReVSI-32 (the hand-off in experiments/results/explainability/revsi/heading_v1/handoff), a follow-up to
# slurm/explainability/mechanistic_interpretability/das/das_method.sh. One job; the work is spread over the GPUs
# of the job (one process per GPU at a time, the tasks of a GPU one after another), so it runs on one GPU or on four:
#   1. smoke runs, the job stops if any fails: mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps (calibration on 4 mirror pairs, heading patch
#      on pairs of two videos, all checks) on a SpaceTime-VLM run and on a LoRA-only run
#   2. mvp.mechanistic_interpretability.heading_pairs_swaps.object_masks: SAM 3 masks of the named objects in the seven videos (no decoder)
#   3. per checkpoint (SpaceTime-VLM, LoRA-only and Additive, two seeds each): heading_swaps (calibration of the frozen
#      question subspace by token location on the mirror pairs, then the heading patch with label shifts and fusion
#      off). Every stage resumes from its done.npy.
#   4. the reports (CPU): the original four checkpoints (report/) and all six (report_with_additive/)
# The subspaces, their ranks and layers are read from experiments/results/explainability/revsi/upstream (frozen there on the discovery rooms);
# nothing is fitted here. The mechanics are tested without a GPU by the --selftest of heading_swaps.
#   slurm/submit.sh -J heading_swaps -t 06:00:00 --gres gpu:1 -c 12 --mem 96G --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/explainability/mechanistic_interpretability/heading_pairs_swaps/heading_swaps.sh
set -uo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960
REV="$(git -C "$WT" rev-parse HEAD)+uncommitted"
nvidia-smi --query-gpu=index,name --format=csv,noheader
G=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "worktree $REV; $(nproc) cpus; $G gpus"
QKNU="2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1"
LORA="2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1"
ADDITIVE="2B_v9_fmix_additive_s0 2B_v9_fmix_additive_s1"
RUNS="$QKNU $LORA $ADDITIVE"
[ -f experiments/results/explainability/revsi/heading_v1/select/items.json ] || { echo "no experiments/results/explainability/revsi/heading_v1/select/items.json (mvp.mechanistic_interpretability.datasets.heading_pairs.construct_heading_pairs)"; exit 1; }
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/upstream/options/$r/das_bases.npz ] && [ -f experiments/results/explainability/revsi/interchange/$r/logits.npy ] || { echo "no upstream or interchange results for $r"; exit 1; }
done
for r in $QKNU $ADDITIVE; do
    [ -f experiments/results/explainability/revsi/upstream/question/$r/das_bases.npz ] || { echo "no question-site subspaces for $r"; exit 1; }
done
L=logs/revsi_heading_${SLURM_JOB_ID}
T=$(( $(nproc) / G )); [ $T -gt 8 ] && T=8
env_py() { CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T PYTHONPATH=$WT/src python -m "${@:2}"; }
# task <gpu> <name> <module and arguments>: one line per task, run by the queue of its GPU
TASKS=$(mktemp)
task() { printf '%s\t%s\t%s\n' "$1" "$2" "${*:3}" >> $TASKS; }
# the queues of all GPUs in parallel, the tasks of a GPU in the order given; returns the number of GPUs with a failed task
queues() {
    local pids="" bad=0 g
    for g in $(seq 0 $((G - 1))); do
        ( ok=0
          while IFS=$'\t' read -r tg name cmd; do
              [ "$tg" = "$g" ] || continue
              echo "[$(date +%H:%M:%S)] gpu $g: $name"
              env_py $g $cmd > ${L}_$name.log 2>&1 < /dev/null || { ok=1; echo "failed: $name"; }
              tail -n 6 ${L}_$name.log
          done < $TASKS
          exit $ok ) &
        pids="$pids $!"
    done
    for p in $pids; do wait $p || bad=$((bad + 1)); done
    : > $TASKS
    return $bad
}
rm -rf experiments/results/explainability/revsi/heading_v1/smoke
task 0 smoke_heading_qknu mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --run 2B_v10_xa3_qknu_s0 --rev "$REV" --strict --limit 4 --check 2
task $((1 % G)) smoke_heading_lora mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --run 2B_v9_fmix_lora_s0 --rev "$REV" --strict --limit 4 --check 2
queues || { echo "smoke run failed"; exit 1; }
task $((2 % G)) masks mvp.mechanistic_interpretability.heading_pairs_swaps.object_masks --rev "$REV"
g=0
for r in $RUNS; do
    task $g heading_$r mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --run $r --rev "$REV" --strict
    g=$(( (g + 1) % G ))
done
queues; bad=$?
[ $bad -eq 0 ] || { echo "$bad GPUs had a failed task or checks beyond their limits (see the logs)"; exit 1; }
report() { OMP_NUM_THREADS=16 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_report "$@"; }
report --runs $QKNU $LORA
report --runs $QKNU $LORA $ADDITIVE --out-name report_with_additive
echo "all done"
