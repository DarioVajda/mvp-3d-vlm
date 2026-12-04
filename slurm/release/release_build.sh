#!/usr/bin/env bash
# Export and verify the four SpaceTimeVLM checkpoints (mvp.release.build), one GPU per size, in parallel.
#   slurm/submit.sh -J release_build -t 03:00:00 --gres gpu:4 -c 32 --mem 400G --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/release/release_build.sh
set -euo pipefail
export HF_HUB_OFFLINE=1
mkdir -p data/release logs/release
i=0
for size in 2B 4B 9B 35B-A3B; do
    HF_MODULES_CACHE=$PWD/data/tmp/hf_modules/$size CUDA_VISIBLE_DEVICES=$i \
        python -m mvp.release.build --size $size --out data/release/SpaceTimeVLM-$size > logs/release/build_$size.log 2>&1 &
    i=$((i + 1))
done
fail=0
for job in $(jobs -p); do wait $job || fail=1; done
grep -H SUMMARY logs/release/build_*.log
exit $fail
