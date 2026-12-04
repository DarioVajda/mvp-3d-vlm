#!/usr/bin/env bash
# CPU only. The left/right and front/back readouts (mvp.mechanistic_interpretability.shared.readouts) for the six runs, in parallel: the
# primary sites with intervals and 100 label permutations, then the layer sweep (point estimates).
#   sbatch without a GPU (see the submission in the session notes): 32 cpus, 96G, container as slurm/submit.sh
set -uo pipefail
WT=$(pwd)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "worktree $(git -C "$WT" rev-parse HEAD)+uncommitted; $(nproc) cpus"
for r in 2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1 2B_v9_fmix_additive_s0 2B_v9_fmix_additive_s1; do
    ( PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.readouts --run $r ) &
    ( PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.shared.readouts --run $r --sweep ) &
done
wait
