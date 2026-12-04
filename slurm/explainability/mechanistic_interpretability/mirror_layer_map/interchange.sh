#!/usr/bin/env bash
# The interchange map and the learned subspaces at the final site (mvp.mechanistic_interpretability.mirror_layer_map.interchange), a follow-up to the
# two-site test of slurm/explainability/mechanistic_interpretability/misc/steering.sh. One job, four GPUs on one node, one run per GPU:
#   1. smoke runs of 6 pairs (3 discovery, 3 confirmation) and 2 training epochs for one run of each arm (GPUs 0 and 1),
#      with the checks of the cached and edited passes against full-sequence passes; the job stops if either fails
#   2. the four runs, one per GPU: the subspaces are fitted on the discovery pairs and k* is written to das.json before
#      the conditions are run (each run resumes from its das.json and done.npy)
#   3. the Additive arm the same way: a smoke run, then both seeds
#   4. the reports (CPU): SpaceTime-VLM and LoRA-only (its site layers are read by das/das_method.sh), each Additive run
#      on its own (the site layers of the Additive subspaces), and all six runs together
# The mechanics are tested without a GPU by `python -m mvp.mechanistic_interpretability.mirror_layer_map.interchange --selftest`.
#   slurm/submit.sh -J interchange -t 06:00:00 --gres gpu:4 -c 32 --mem 192G --constraint GPU_BRD:B200 -- bash slurm/explainability/mechanistic_interpretability/mirror_layer_map/interchange.sh
set -uo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960
REV="$(git -C "$WT" rev-parse HEAD)+uncommitted"
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "worktree $REV; $(nproc) cpus"
RUNS="2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1"
ADDITIVE="2B_v9_fmix_additive_s0 2B_v9_fmix_additive_s1"
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/states/$r/records_question.jsonl ] && [ -f experiments/results/explainability/revsi/steer/$r/logits.npy ] || { echo "no states or steering results for $r"; exit 1; }
done
for r in $ADDITIVE; do
    [ -f experiments/results/explainability/revsi/states/$r/records_question.jsonl ] || { echo "no states for $r"; exit 1; }
done
L=logs/revsi_interchange_${SLURM_JOB_ID}
inter() { CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.mirror_layer_map.interchange --run $2 --rev "$REV" --strict "${@:3}"; }
rm -rf experiments/results/explainability/revsi/interchange/smoke
inter 0 2B_v10_xa3_qknu_s0 --limit 6 --epochs 2 > ${L}_smoke_qknu.log 2>&1 &
p0=$!
inter 1 2B_v9_fmix_lora_s0 --limit 6 --epochs 2 > ${L}_smoke_lora.log 2>&1 &
p1=$!
wait $p0; s0=$?
wait $p1; s1=$?
tail -n 25 ${L}_smoke_qknu.log ${L}_smoke_lora.log
[ $s0 -eq 0 ] && [ $s1 -eq 0 ] || { echo "smoke run failed ($s0, $s1)"; exit 1; }
g=0; pids=""
for r in $RUNS; do
    inter $g $r > ${L}_$r.log 2>&1 &
    pids="$pids $!"
    g=$((g + 1))
done
bad=0
for p in $pids; do wait $p || bad=$((bad + 1)); done
for r in $RUNS; do tail -n 4 ${L}_$r.log; done
[ $bad -eq 0 ] || { echo "$bad runs failed or did not pass the checks"; exit 1; }
inter 0 2B_v9_fmix_additive_s0 --limit 6 --epochs 2 > ${L}_smoke_additive.log 2>&1 || { tail -n 25 ${L}_smoke_additive.log; echo "smoke run failed (additive)"; exit 1; }
g=0; pids=""
for r in $ADDITIVE; do
    inter $g $r > ${L}_$r.log 2>&1 &
    pids="$pids $!"
    g=$((g + 1))
done
for p in $pids; do wait $p || bad=$((bad + 1)); done
for r in $ADDITIVE; do tail -n 4 ${L}_$r.log; done
[ $bad -eq 0 ] || { echo "$bad runs failed or did not pass the checks"; exit 1; }
report() { OMP_NUM_THREADS=16 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.mirror_layer_map.interchange_report "$@"; }
report --runs $RUNS
for r in $ADDITIVE; do report --runs $r --report-out experiments/results/explainability/revsi/interchange/site/$r; done
report --runs $RUNS $ADDITIVE --report-out experiments/results/explainability/revsi/interchange/with_additive
