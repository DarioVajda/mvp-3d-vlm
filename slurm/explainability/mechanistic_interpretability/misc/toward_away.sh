#!/usr/bin/env bash
# One job, two GPUs, one worker per GPU:
#   1. the toward/away diagnostic (mvp.mechanistic_interpretability.misc.toward_away, this worktree's code) for SpaceTime-VLM (2B_v10_xa3_qknu) and
#      the matched LoRA-only arm (2B_v9_fmix_lora), seeds 0 and 1, and its reports;
#   2. the full ReVSI-32 benchmark of 2B_v10_xa3_qknu_s0 and _s1 (fusion on) with mvp.eval.bench of the main checkout,
#      the code that produced the LoRA-only arm's ReVSI runs, which are reused.
#   slurm/submit.sh -J toward_away -t 03:00:00 --gres gpu:2 -c 32 --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/explainability/mechanistic_interpretability/misc/toward_away.sh
set -euo pipefail
WT=$(pwd)
MAIN=$(cd "$WT/../.." && pwd)
export OMP_NUM_THREADS=$(( $(nproc) / 2 )) MKL_NUM_THREADS=$(( $(nproc) / 2 )) DECORD_EOF_RETRY_MAX=40960
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "worktree $(git -C "$WT" rev-parse HEAD) (+ uncommitted revsi_labels.py, toward_away.py); main $(git -C "$MAIN" rev-parse HEAD)"
diag() { CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.misc.toward_away --run $2; }
bench() {
    local out=$MAIN/experiments/results/train/$2/branches/step5750/eval/revsi.jsonl
    (cd "$MAIN" && CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$MAIN/src python -m mvp.eval.bench --bench revsi \
        --fusion-ckpt experiments/results/train/$2/branches/step5750/final.pt --out "$out")
}
(diag 0 2B_v10_xa3_qknu_s0 && diag 0 2B_v10_xa3_qknu_s1 && bench 0 2B_v10_xa3_qknu_s0) &
(diag 1 2B_v9_fmix_lora_s0 && diag 1 2B_v9_fmix_lora_s1 && bench 1 2B_v10_xa3_qknu_s1) &
wait
for r in 2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1; do
    PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.misc.toward_away --run $r --report > experiments/results/explainability/revsi/$r/away_report.txt
done
