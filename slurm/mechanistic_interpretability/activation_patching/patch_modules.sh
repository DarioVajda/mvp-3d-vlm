#!/bin/bash
# Module-wise and head-wise patching (src/mvp/mechanistic_interpretability/activation_patching/patch_modules.py) for our model and the additive baseline,
# clean -> mirrored geometry.
#   test   questions 3584 (hard), 1107 (medium), 1252 (easy) per model, 2 processes on one GPU:
#            slurm/submit.sh -J patch_mod_test -t 02:00:00 -- bash <this file> test
#   main   every fourth question of the 211 (53), 4 processes per model, one GPU per model:
#            slurm/submit.sh -J patch_mod -t 12:00:00 --gres gpu:2 -- bash <this file> main
set -u
mode=$1
runs="2B_v10_xa3_qknu_s0 2B_v9_fmix_additive_s0"
mkdir -p logs/pool
g=0
for run in $runs; do
    if [ "$mode" = test ]; then
        CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m mvp.mechanistic_interpretability.activation_patching.patch_modules --run $run --corrupt mirror \
            --ids 3584 1107 1252 --out experiments/results/explainability/patch_modules_mirror_test \
            > logs/pool/patch_modules_test_${run}.log 2>&1 &
    else
        for s in 0 4 8 12; do
            CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src python -m mvp.mechanistic_interpretability.activation_patching.patch_modules --run $run --corrupt mirror \
                --shard $s/16 --out experiments/results/patch_modules_mirror > logs/pool/patch_modules_${run}_shard${s}of16.log 2>&1 &
        done
        g=$((g + 1))
    fi
done
fail=0
for p in $(jobs -p); do wait $p || fail=1; done
tail -n 3 logs/pool/patch_modules_*${mode/main/shard}*.log
exit $fail
