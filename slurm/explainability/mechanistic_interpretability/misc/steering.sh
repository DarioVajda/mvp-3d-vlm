#!/usr/bin/env bash
# The interventions at the frozen end-of-question site (mvp.mechanistic_interpretability.shared.steering). One job, four GPUs on one node, one run
# per GPU:
#   1. smoke runs of 6 recipients for one run of each arm (GPUs 0 and 1), with the checks of the cached passes against
#      full-sequence passes; the job stops if either fails
#   2. the four runs, one per GPU (each resumes from its done.npy)
# The report (--report of mvp.mechanistic_interpretability.shared.steering_report) needs no GPU.
#   slurm/submit.sh -J steering -t 03:00:00 --gres gpu:4 -c 32 --constraint GPU_BRD:B200 -- bash slurm/explainability/mechanistic_interpretability/misc/steering.sh
set -uo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960
REV="$(git -C "$WT" rev-parse HEAD)+uncommitted"
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "worktree $REV; $(nproc) cpus"
RUNS="2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1"
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/readouts/$r/question_selection.json ] && [ -f experiments/results/explainability/revsi/readouts/$r/question_directions.npz ] || { echo "no frozen site for $r"; exit 1; }
done
steer() { CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.steering --run $2 --rev "$REV" "${@:3}"; }
rm -rf experiments/results/explainability/revsi/steer/smoke
steer 0 2B_v10_xa3_qknu_s0 --limit 6 --strict > logs/revsi_steer_${SLURM_JOB_ID}_smoke_qknu.log 2>&1 &
p0=$!
steer 1 2B_v9_fmix_lora_s0 --limit 6 --strict > logs/revsi_steer_${SLURM_JOB_ID}_smoke_lora.log 2>&1 &
p1=$!
wait $p0; s0=$?
wait $p1; s1=$?
tail -12 logs/revsi_steer_${SLURM_JOB_ID}_smoke_qknu.log logs/revsi_steer_${SLURM_JOB_ID}_smoke_lora.log
[ $s0 -eq 0 ] && [ $s1 -eq 0 ] || { echo "smoke run failed ($s0, $s1)"; exit 1; }
g=0
for r in $RUNS; do
    steer $g $r > logs/revsi_steer_${SLURM_JOB_ID}_$r.log 2>&1 &
    g=$((g + 1))
done
wait
for r in $RUNS; do tail -3 logs/revsi_steer_${SLURM_JOB_ID}_$r.log; done
