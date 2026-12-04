#!/usr/bin/env bash
# One job, two GPUs, one worker per GPU:
#   GPU 0  the toward/away diagnostic of the LoRA-only arm (2B_v9_fmix_lora_s0, _s1; resumes), the full ReVSI-32 benchmark
#          of 2B_v10_xa3_qknu_s1 (main checkout's mvp.eval.bench), then the decoder states of 2B_v9_fmix_lora_s1
#   GPU 1  a 4-row smoke run of mvp.mechanistic_interpretability.shared.states (hook and token checks), then the decoder states of
#          2B_v10_xa3_qknu_s0, 2B_v9_fmix_lora_s0 and 2B_v10_xa3_qknu_s1
#   then on each GPU the decoder states of one Additive run (2B_v9_fmix_additive_s1 on GPU 0, _s0 on GPU 1)
#   slurm/submit.sh -J states -t 03:30:00 --gres gpu:2 -c 32 --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/explainability/mechanistic_interpretability/shared/states.sh
set -uo pipefail
WT=$(pwd)
MAIN=$(cd "$WT/../.." && pwd)
export OMP_NUM_THREADS=$(( $(nproc) / 2 )) MKL_NUM_THREADS=$(( $(nproc) / 2 )) DECORD_EOF_RETRY_MAX=40960
REV="$(git -C "$WT" rev-parse HEAD)+uncommitted"
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "worktree $REV; main $(git -C "$MAIN" rev-parse HEAD)"
diag() { CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.misc.toward_away --run $2; }
states() { CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.states --run $2 --rev "$REV" "${@:3}"; }
bench() {
    (cd "$MAIN" && CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$MAIN/src python -m mvp.eval.bench --bench revsi \
        --fusion-ckpt experiments/results/train/$2/branches/step5750/final.pt --out "$MAIN/experiments/results/train/$2/branches/step5750/eval/revsi.jsonl")
}
( diag 0 2B_v9_fmix_lora_s0; diag 0 2B_v9_fmix_lora_s1; bench 0 2B_v10_xa3_qknu_s1; states 0 2B_v9_fmix_lora_s1; states 0 2B_v9_fmix_additive_s1 ) &
( states 1 2B_v10_xa3_qknu_s0 --limit 4 && states 1 2B_v10_xa3_qknu_s0 && states 1 2B_v9_fmix_lora_s0 && states 1 2B_v10_xa3_qknu_s1 && states 1 2B_v9_fmix_additive_s0 ) &
wait
for r in 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1; do
    PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.misc.toward_away --run $r --report > experiments/results/explainability/revsi/$r/away_report.txt
done
