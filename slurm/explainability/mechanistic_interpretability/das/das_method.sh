#!/usr/bin/env bash
# Learned subspaces at the two upstream sites of the interchange map (mvp.mechanistic_interpretability.das.das_method), a follow-up to
# slurm/explainability/mechanistic_interpretability/mirror_layer_map/interchange.sh. One job, six GPUs on one node, one (run, site) per GPU:
#   1. smoke runs in parallel, the job stops if any fails: the question site on a SpaceTime-VLM run and the options site
#      on a LoRA-only run (6 pairs, 3 discovery and 3 confirmation, 2 training epochs, all checks), and interchange
#      on 2 pairs (its run() now uses the module-level setup and Session shared with das_method)
#   2. the question site for both SpaceTime-VLM runs and the options site for all four runs: the subspaces are fitted on
#      the discovery pairs and k* is written to das.json before the conditions are run (each run resumes from its
#      das.json and done.npy)
#   3. both sites for the two Additive runs, each with the site layers of its own interchange report
#      (experiments/results/explainability/revsi/interchange/site/<run>, written by mirror_layer_map/interchange.sh)
#   4. the report (CPU)
# The mechanics are tested without a GPU by `python -m mvp.mechanistic_interpretability.das.das_method --selftest`.
#   slurm/submit.sh -J das_method -t 08:00:00 --gres gpu:6 -c 48 --mem 288G --constraint GPU_BRD:B200 -- bash slurm/explainability/mechanistic_interpretability/das/das_method.sh
set -uo pipefail
WT=$(pwd)
export DECORD_EOF_RETRY_MAX=40960
REV="$(git -C "$WT" rev-parse HEAD)+uncommitted"
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "worktree $REV; $(nproc) cpus"
QKNU="2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1"
RUNS="$QKNU 2B_v9_fmix_lora_s0 2B_v9_fmix_lora_s1"
ADDITIVE="2B_v9_fmix_additive_s0 2B_v9_fmix_additive_s1"
[ -f experiments/results/explainability/revsi/interchange/report.json ] || { echo "no experiments/results/explainability/revsi/interchange/report.json (the site layers are read from it)"; exit 1; }
for r in $RUNS; do
    [ -f experiments/results/explainability/revsi/states/$r/records_question.jsonl ] && [ -f experiments/results/explainability/revsi/interchange/$r/logits.npy ] || { echo "no states or interchange results for $r"; exit 1; }
done
for r in $ADDITIVE; do
    [ -f experiments/results/explainability/revsi/interchange/site/$r/report.json ] || { echo "no site report for $r (mirror_layer_map/interchange.sh)"; exit 1; }
done
L=logs/revsi_upstream_${SLURM_JOB_ID}
env_py() { CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONPATH=$WT/src python -m "${@:2}"; }
up() { env_py $1 mvp.mechanistic_interpretability.das.das_method --run $2 --site $3 --rev "$REV" --strict "${@:4}"; }
rm -rf experiments/results/explainability/revsi/upstream/question/smoke experiments/results/explainability/revsi/upstream/options/smoke experiments/results/explainability/revsi/interchange/smoke/2B_v10_xa3_qknu_s1
up 0 2B_v10_xa3_qknu_s0 question --limit 6 --epochs 2 > ${L}_smoke_question.log 2>&1 &
p0=$!
up 1 2B_v9_fmix_lora_s0 options --limit 6 --epochs 2 > ${L}_smoke_options.log 2>&1 &
p1=$!
env_py 2 mvp.mechanistic_interpretability.mirror_layer_map.interchange --run 2B_v10_xa3_qknu_s1 --rev "$REV" --strict --limit 2 --epochs 1 --check 1 > ${L}_smoke_interchange.log 2>&1 &
p2=$!
wait $p0; s0=$?
wait $p1; s1=$?
wait $p2; s2=$?
tail -n 12 ${L}_smoke_question.log ${L}_smoke_options.log ${L}_smoke_interchange.log
[ $s0 -eq 0 ] && [ $s1 -eq 0 ] && [ $s2 -eq 0 ] || { echo "smoke run failed ($s0, $s1, $s2)"; exit 1; }
g=0; pids=""; names=""
for r in $QKNU; do
    up $g $r question > ${L}_question_$r.log 2>&1 &
    pids="$pids $!"; names="$names question_$r"; g=$((g + 1))
done
for r in $RUNS; do
    up $g $r options > ${L}_options_$r.log 2>&1 &
    pids="$pids $!"; names="$names options_$r"; g=$((g + 1))
done
bad=0
for p in $pids; do wait $p || bad=$((bad + 1)); done
for n in $names; do tail -n 4 ${L}_$n.log; done
[ $bad -eq 0 ] || { echo "$bad runs failed or did not pass the checks"; exit 1; }
g=0; pids=""; names=""
for r in $ADDITIVE; do
    for site in question options; do
        up $g $r $site --report experiments/results/explainability/revsi/interchange/site/$r/report.json > ${L}_${site}_$r.log 2>&1 &
        pids="$pids $!"; names="$names ${site}_$r"; g=$((g + 1))
    done
done
for p in $pids; do wait $p || bad=$((bad + 1)); done
for n in $names; do tail -n 4 ${L}_$n.log; done
[ $bad -eq 0 ] || { echo "$bad runs failed or did not pass the checks"; exit 1; }
OMP_NUM_THREADS=16 PYTHONPATH=$WT/src python -m mvp.mechanistic_interpretability.das.das_report
