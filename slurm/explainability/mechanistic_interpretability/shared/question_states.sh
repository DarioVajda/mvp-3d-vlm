#!/usr/bin/env bash
# The follow-up to the two-site readout test: states at the end of the question, then the readouts there. One job, four
# GPUs on one node, one run per GPU, then a CPU stage:
#   1. a 4-row smoke run of mvp.mechanistic_interpretability.shared.states --stage question (token and position checks, comparison with the
#      first extraction) on GPU 0; the job stops if it fails
#   2. the six runs (SpaceTime-VLM, LoRA-only, Additive; two seeds each), one per GPU at a time (each resumes from
#      its records file)
#   3. mvp.mechanistic_interpretability.shared.question_states --select for the four runs in parallel (discovery rooms only; each writes a frozen
#      question_selection.json and is skipped if the file exists), then --confirm for the four, then --report (the original four runs: the
#      Additive states feed the mirror layer map and DAS only)
#   slurm/submit.sh -J question_states -t 01:15:00 --gres gpu:4 -c 32 --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/explainability/mechanistic_interpretability/shared/question_states.sh
set -uo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960
REV="$(git -C "$WT" rev-parse HEAD)+uncommitted"
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "worktree $REV; $(nproc) cpus"
RUNS="2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1"
ADDITIVE="2B_v9_fmix_additive_s0 2B_v9_fmix_additive_s1"
states() { CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.states --stage question --run $2 --rev "$REV" "${@:3}"; }
states 0 2B_v10_xa3_qknu_s0 --limit 4 || { echo "smoke run failed"; exit 1; }
g=0
for r in $RUNS; do
    states $g $r > logs/revsi_question_${SLURM_JOB_ID}_$r.log 2>&1 &
    g=$((g + 1))
done
wait
g=0
for r in $ADDITIVE; do
    states $g $r > logs/revsi_question_${SLURM_JOB_ID}_$r.log 2>&1 &
    g=$((g + 1))
done
wait
for r in $RUNS $ADDITIVE; do tail -4 logs/revsi_question_${SLURM_JOB_ID}_$r.log; done
for r in $RUNS $ADDITIVE; do
    grep -q agreement_with_first_extraction experiments/results/explainability/revsi/states/$r/meta_question.json || { echo "states of $r incomplete"; exit 1; }
done
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/readouts/$r/question_selection.json ] || ( PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.question_states --run $r --select > experiments/results/explainability/revsi/readouts/$r/question_select.log 2>&1 ) &
done
wait
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/readouts/$r/question_selection.json ] || { echo "no selection for $r"; tail -5 experiments/results/explainability/revsi/readouts/$r/question_select.log; exit 1; }
done
for r in $RUNS; do
    ( PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.question_states --run $r --confirm ) &
done
wait
PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.question_states --report
