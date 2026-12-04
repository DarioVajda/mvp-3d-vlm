#!/usr/bin/env bash
# Queue the forward-only study in the task pool (slurm/pool.sh), in the order in which it should run:
#   1. our model and the additive baseline on the 211 sampled relative-direction questions under six geometry
#      conditions (clean, off, mirror, three donor videos), two shards per model
#   2. the LoRA-only baseline on the same questions (it has no geometry: clean only)
#   3. the three models on the partner questions of the anchor/facing swap pairs (clean)
#   4. the audit of the two large single patches of the module-patching pilot, per model
# Before it: python -m mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects (donors.json, pairs.json; login node, no model).
# After it, one helper job for everything, e.g. two GPUs for at most three hours, idle exit after ten minutes:
#   slurm/explainability/mechanistic_interpretability/behaviour/fusion_conditions.sh && IDLE_MIN=10 slurm/pool.sh helper 2 3
# Tasks can be added, removed or requeued while the helper runs (slurm/pool.sh status).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
OURS=2B_v10_xa3_qknu_s0
ADDITIVE=2B_v9_fmix_additive_s0
LORA=2B_v9_fmix_lora_s0
[[ -s experiments/results/explainability/forward_conditions/donors.json && -s experiments/results/explainability/forward_conditions/pairs.json ]] || { echo "run forward_prep first" >&2; exit 1; }

add() {  # add <name> <command ...>; the queue is ordered by time stamp (seconds), so one task per second
    slurm/pool.sh add -n "$1" -H 1 -- "${@:2}"
    sleep 1.1
}
forward="python -m mvp.mechanistic_interpretability.behaviour.fusion_conditions"
for run in $OURS $ADDITIVE; do
    for k in 0 1; do
        add "fwd_${run}_${k}of2" $forward --run $run --conditions clean off mirror donor1 donor2 donor3 --shard $k/2
    done
done
add "fwd_${LORA}" $forward --run $LORA --conditions clean
for run in $OURS $ADDITIVE $LORA; do
    add "pairs_${run}" $forward --run $run --set partners --conditions clean
done
for run in $OURS $ADDITIVE; do
    add "audit_${run}" python -m mvp.mechanistic_interpretability.activation_patching.patch_audit --run $run --ids 1107 1252 --patches "mix@10|V" "mix@7|question"
done
