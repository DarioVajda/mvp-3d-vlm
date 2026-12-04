#!/usr/bin/env bash
# Visual tokens removed from the decoder after layer L (mvp.eval.drop_visual), in one job, inside the container:
#   0. frames: the 32 frames of every VSI-Bench video decoded once into data/cache/vsibench_frames32 (CPU, all cores)
#   1. check: the L = -1 path reproduces FusionVL.generate on 4 videos (stops the job if not)
#   2. eval: all of VSI-Bench for every (model, L), one worker per GPU taking the next task until none is left;
#      finished settings (with a summary) are skipped, unfinished ones resume
#   3. speed: timing of SpaceTimeVLM on 24 videos, on one GPU with nothing else running
#   slurm/submit.sh -J drop_visual -t 06:00:00 -c 32 --mem 256G --gres gpu:3 --constraint GPU_BRD:B300 \
#       -- bash slurm/experiment_launchers/drop_visual.sh
# SMOKE=1: 2 videos for check and speed, 1 question per type for eval, results under experiments/results/drop_visual/smoke/.
set -uo pipefail
XA=experiments/results/train/2B_ext500_xa3_nu_s0/branches/step16451/final.pt
LORA=experiments/results/train/2B_ext500_lora_s0/branches/step16451/final.pt
DROPS=(${DROPS:--1 3 7 9 11 15})
OUT=experiments/results/drop_visual${SMOKE:+/smoke}
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:?}"
export OMP_NUM_THREADS=$(( $(nproc) / ${#gpus[@]} > 0 ? $(nproc) / ${#gpus[@]} : 1 ))
export MKL_NUM_THREADS=$OMP_NUM_THREADS
nv=4; sv=24; lim=()
[[ ${SMOKE:-} == 1 ]] && { nv=2; sv=2; lim=(--per-type 1); }
mkdir -p "$OUT"
name() { [[ $1 == "$XA" ]] && echo 2B_ext500_xa3_nu_s0 || echo 2B_ext500_lora_s0; }

echo "[$(date '+%F %T')] frames"
OMP_NUM_THREADS=1 python -m mvp.eval.drop_visual --mode frames --workers "$(nproc)" > "$OUT/frames.log" 2>&1 \
    || { echo "frames failed: $OUT/frames.log"; tail -20 "$OUT/frames.log"; exit 1; }
tail -1 "$OUT/frames.log"

echo "[$(date '+%F %T')] check on GPU ${gpus[0]}"
CUDA_VISIBLE_DEVICES=${gpus[0]} python -m mvp.eval.drop_visual --mode check --fusion-ckpt "$XA" --videos $nv \
    --out "$OUT/check" > "$OUT/check.log" 2>&1 || { echo "check failed: $OUT/check.log"; tail -20 "$OUT/check.log"; exit 1; }
tail -1 "$OUT/check.log"

queue=$(mktemp)
for m in "$XA" "$LORA"; do
    for d in "${DROPS[@]}"; do
        f=$OUT/$(name "$m")/vsi_drop$d.jsonl
        [[ -f ${f%.jsonl}_summary.json ]] || echo "$m $d" >> "$queue"
    done
done
echo "[$(date '+%F %T')] $(wc -l < "$queue") eval tasks on ${#gpus[@]} GPUs"
for g in "${gpus[@]}"; do
    while task=$(flock "$queue" bash -c 'head -1 "$0"; sed -i 1d "$0"' "$queue") && [[ -n $task ]]; do
        read -r m d <<< "$task"
        dir=$OUT/$(name "$m"); mkdir -p "$dir"
        echo "[$(date '+%F %T')] GPU $g: $(name "$m") drop after $d"
        CUDA_VISIBLE_DEVICES=$g python -m mvp.eval.drop_visual --mode eval --fusion-ckpt "$m" --drop-after "$d" \
            "${lim[@]}" --out "$dir/vsi_drop$d.jsonl" >> "$dir/vsi_drop$d.log" 2>&1 \
            || echo "FAILED: $(name "$m") drop $d ($dir/vsi_drop$d.log)"
    done &
done
wait
rm -f "$queue"

echo "[$(date '+%F %T')] speed on GPU ${gpus[0]}"
CUDA_VISIBLE_DEVICES=${gpus[0]} python -m mvp.eval.drop_visual --mode speed --fusion-ckpt "$XA" --videos $sv \
    --drop-list -1 7 9 11 15 --out "$OUT/2B_ext500_xa3_nu_s0/speed.json" > "$OUT/speed.log" 2>&1 \
    || echo "FAILED: speed ($OUT/speed.log)"
tail -6 "$OUT/speed.log"

missing=0
for m in "$XA" "$LORA"; do for d in "${DROPS[@]}"; do
    [[ -f $OUT/$(name "$m")/vsi_drop${d}_summary.json ]] || { echo "missing: $(name "$m") drop $d"; missing=1; }
done; done
[[ -f $OUT/2B_ext500_xa3_nu_s0/speed.json ]] || missing=1
echo "[$(date '+%F %T')] done"
exit $missing
