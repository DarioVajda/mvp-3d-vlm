#!/usr/bin/env bash
# The RGB x geometry 2x2 mirror test (mvp.mechanistic_interpretability.rgb_geometry_2_by_2.rgb_geometry_2_by_2) for SpaceTime-VLM and Additive, seeds
# 0 and 1, then the report. Needs the frozen question subspaces of all four runs (das/das_method.sh). One job, four
# GPUs on one node, one run per GPU after a smoke run. First run in a local task queue (job 237747, 4x B300, 28 Nov 2026).
#   slurm/submit.sh -J revsi_rgbgeo -t 01:00:00 --gres gpu:4 -c 32 --mem 192G --constraint 'GPU_BRD:B300|GPU_BRD:B200' \
#       -- bash slurm/explainability/mechanistic_interpretability/rgb_geometry_2_by_2/rgb_geometry_2_by_2.sh
set -euo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
REV="$(git -C "$WT" rev-parse HEAD)"
nvidia-smi --query-gpu=index,name --format=csv,noheader
L=logs/revsi_rgbgeo_${SLURM_JOB_ID:-local}
RUNS="2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1 2B_v9_fmix_additive_s0 2B_v9_fmix_additive_s1"
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/upstream/question/$r/das_bases.npz ] || { echo "no question subspace for $r"; exit 1; }
done
rgbgeo() { CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.rgb_geometry_2_by_2.rgb_geometry_2_by_2 "${@:2}"; }
rgbgeo 0 --run 2B_v10_xa3_qknu_s0 --limit 4 --strict --rev "$REV" > ${L}_smoke.log 2>&1 || { echo "smoke run failed"; exit 1; }
g=0; pids=""
for r in $RUNS; do
    rgbgeo $g --run $r --strict --rev "$REV" > ${L}_$r.log 2>&1 & pids="$pids $!"
    g=$((g + 1))
done
bad=0; for p in $pids; do wait $p || bad=1; done
rgbgeo "" --report --runs $RUNS
[ $bad -eq 0 ] || { echo "a run failed or had checks beyond their limits (${L}_*.log)"; exit 1; }
