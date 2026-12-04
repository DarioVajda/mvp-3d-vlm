#!/usr/bin/env bash
# Where SpaceTime-VLM's fusion cross-attention looks, and whether attention outside a visual token's own cell matters
# (mvp.mechanistic_interpretability.attention_tests.fusion_attention_masks): a smoke run, then seeds 0 and 1 on the 318 mirror pairs, one per GPU,
# then the report. One job, two GPUs on one node. First run as job 238912 (2x B200, 30 Nov 2026).
# The unmasked passes are checked against the stored 2x2 passes (rgb_geometry_2_by_2); those ran on B300 and differed by
# up to 0.81 logits (tolerance 0.35, so --strict exited non-zero), while a repeated pass in this job agreed to 0.18 and
# the own full-sequence check to 0.08. Run on the GPU type of the 2x2 to compare like with like.
#   slurm/submit.sh -J revsi_xattn -t 01:00:00 --gres gpu:2 -c 16 --mem 96G --constraint 'GPU_BRD:B300|GPU_BRD:B200' \
#       -- bash slurm/explainability/mechanistic_interpretability/attention_tests/fusion_attention_masks.sh
set -euo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
REV="$(git -C "$WT" rev-parse HEAD)"
nvidia-smi --query-gpu=index,name --format=csv,noheader
L=logs/revsi_xattn_${SLURM_JOB_ID:-local}
mask() { CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.attention_tests.fusion_attention_masks "${@:2}"; }
mask 0 --run 2B_v10_xa3_qknu_s0 --limit 4 --check 2 --strict --rev "$REV" > ${L}_smoke.log 2>&1
mask 0 --report --smoke --runs 2B_v10_xa3_qknu_s0 >> ${L}_smoke.log 2>&1
bad=0
mask 0 --run 2B_v10_xa3_qknu_s0 --strict --rev "$REV" > ${L}_s0.log 2>&1 & p0=$!
mask 1 --run 2B_v10_xa3_qknu_s1 --strict --rev "$REV" > ${L}_s1.log 2>&1 & p1=$!
wait $p0 || bad=1; wait $p1 || bad=1
mask "" --report --runs 2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1
[ $bad -eq 0 ] || { echo "checks beyond their tolerance (see ${L}_s*.log); the outputs are written either way"; exit 1; }
