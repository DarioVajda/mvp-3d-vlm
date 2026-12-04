#!/usr/bin/env bash
# Queue parts of the donor-patching study in the task pool (slurm/pool.sh). Each part is one argument; parts are queued
# in the order given, and the pool runs them in that order.
#
#   pilot            patch_donor.py --stage pilot for the two geometry checkpoints of seed 0: integrity checks of the
#                    donor implementation, the eight subsets of the fusion updates, timing per batch size
#   seed1            the forward-only study (fusion_conditions.py) on seed 1 of the three models: the 211 sampled
#                    questions under six geometry conditions for the two geometry models (two shards each), clean for
#                    the LoRA-only baseline, and the partner questions of the swap pairs for all three (clean)
#   aligned          the second questions of the swap pairs with another option order, presented with their partner's
#                    option list (pairs_aligned.json of align_options.py), for the three models of seeds 0 and 1 (clean)
#   broad <n> <B>    patch_donor.py --stage broad for the two geometry checkpoints of seed 0, n shards by video per
#                    checkpoint, B rows per forward pass (both chosen from the pilot's timing)
#   fine <contrast> <n> <B>
#                    patch_contrast.py (module x row x layer maps) of one contrast (C, A, B_reflection, B_natural) for the
#                    two geometry checkpoints of seed 0, n shards by video per checkpoint, B rows per forward pass
#   objects <n> <B>  patch_contrast.py --contrast B_reflection --object-rows: the rows V_target, V_random, V_rest (and
#                    V_mirror again, to compare with the fine map) for the two geometry checkpoints of seed 0, suffix
#                    _objects, preceded by a one-case smoke task per checkpoint (suffix _objects_smoke)
#
# Before it: split_prep.py (split.json), construct_vsi_pairs_standing_facing_objects.py (donors.json, pairs.json), align_options.py (pairs_aligned.json);
# the code committed, since every task records `git rev-parse HEAD`.
# After it, one helper job for everything, on one GPU type, e.g. three B200 GPUs for at most a day:
#   slurm/explainability/mechanistic_interpretability/activation_patching/patch_donor.sh pilot seed1 aligned && IDLE_MIN=30 slurm/pool.sh helper 3 24 --constraint GPU_BRD:B200
# Tasks can be added, removed or requeued while the helper runs (slurm/pool.sh status).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
GEOMETRY="2B_v10_xa3_qknu 2B_v9_fmix_additive"
LORA=2B_v9_fmix_lora
REV=$(git rev-parse HEAD)
for f in experiments/results/explainability/patch_donor/split.json experiments/results/explainability/forward_conditions/donors.json experiments/results/explainability/forward_conditions/pairs.json \
         experiments/results/explainability/forward_conditions/pairs_aligned.json; do
    [[ -s $f ]] || { echo "missing $f: run the prep scripts first" >&2; exit 1; }
done

add() {  # add <hours> <name> <command ...>; the queue is ordered by time stamp (seconds), so one task per second
    slurm/pool.sh add -n "$2" -H "$1" -- "${@:3}"
    sleep 1.1
}
forward="python -m mvp.mechanistic_interpretability.behaviour.fusion_conditions"
donor="python -m mvp.mechanistic_interpretability.activation_patching.patch_donor --rev $REV"

while (( $# )); do
    case $1 in
        pilot)
            for run in $GEOMETRY; do
                add 3 "pilot_${run}_s0" $donor --run ${run}_s0 --stage pilot
            done ;;
        seed1)
            for run in $GEOMETRY; do
                for k in 0 1; do
                    add 1 "fwd_${run}_s1_${k}of2" $forward --run ${run}_s1 --conditions clean off mirror donor1 donor2 donor3 --shard $k/2
                done
            done
            add 1 "fwd_${LORA}_s1" $forward --run ${LORA}_s1 --conditions clean
            for run in $GEOMETRY $LORA; do
                add 1 "pairs_${run}_s1" $forward --run ${run}_s1 --set partners --conditions clean
            done ;;
        aligned)
            for seed in 0 1; do
                for run in $GEOMETRY $LORA; do
                    add 1 "aligned_${run}_s${seed}" $forward --run ${run}_s${seed} --set aligned --conditions clean
                done
            done ;;
        broad)
            n=$2; B=$3; shift 2
            for (( k = 0; k < n; k++ )); do
                for run in $GEOMETRY; do
                    add 6 "broad_${run}_s0_${k}of${n}" $donor --run ${run}_s0 --stage broad --shard $k/$n --batch $B
                done
            done ;;
        fine)
            c=$2; n=$3; B=$4; shift 3
            for (( k = 0; k < n; k++ )); do
                for run in $GEOMETRY; do
                    add 3 "fine_${c}_${run}_s0_${k}of${n}" python -m mvp.mechanistic_interpretability.activation_patching.patch_contrast --rev $REV --run ${run}_s0 --contrast $c --shard $k/$n --batch $B
                done
            done ;;
        objects)
            n=$2; B=$3; shift 2
            rows="V_mirror V_target V_random V_rest"
            for run in $GEOMETRY; do
                add 1 "objects_smoke_${run}_s0" python -m mvp.mechanistic_interpretability.activation_patching.patch_contrast --rev $REV --run ${run}_s0 --contrast B_reflection --object-rows --rows $rows --limit 1 --suffix _objects_smoke --batch $B
            done
            for (( k = 0; k < n; k++ )); do
                for run in $GEOMETRY; do
                    add 3 "objects_${run}_s0_${k}of${n}" python -m mvp.mechanistic_interpretability.activation_patching.patch_contrast --rev $REV --run ${run}_s0 --contrast B_reflection --object-rows --rows $rows --shard $k/$n --suffix _objects --batch $B
                done
            done ;;
        *) echo "unknown part: $1" >&2; exit 1 ;;
    esac
    shift
done
