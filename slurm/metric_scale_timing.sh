#!/usr/bin/env bash
# Time per video of every metric depth model (mvp.metric_scale.timing), one queue per GPU, all GPUs of one type, plus
# Depth Anything 3 (multi-view) on all 128 frames of every video.
#   LOGDIR=metric_scale slurm/submit.sh -J ms_timing -t 01:00:00 --gres gpu:4 -c 32 --mem 256G \
#       --constraint GPU_BRD:B200 -- bash slurm/metric_scale_timing.sh
set -uo pipefail
export PYTHONPATH=$PWD/src TORCH_HOME=/shared/workspace/povejmo/math/cache/torch
declare -A VENV=(
    [da3_nested]=.venv-depth-da3 [mapanything]=.venv-depth-mapanything [metric3d_giant]=.venv-depth-metric3d
    [unidepth_v2]=.venv-depth-unidepth [moge2]=.venv-depth-moge [metric3d_large]=.venv-depth-metric3d
    [da3_metric]=.venv-depth-da3 [metricanything_point]=.venv-depth-metricanything
    [metricanything_depth]=.venv-depth-metricanything [da2_metric_indoor]=.venv
)
# one line per GPU; "da3_nested_128f" is da3_nested --all-frames on all videos
queues=("metric3d_giant da2_metric_indoor" "metric3d_large mapanything" "da3_nested_128f da3_nested moge2"
        "metricanything_point metricanything_depth unidepth_v2 da3_metric")
mkdir -p logs/metric_scale/timing
for g in "${!queues[@]}"; do
    (
        for m in ${queues[$g]}; do
            args=(--model "$m")
            [[ $m == da3_nested_128f ]] && args=(--model da3_nested --all-frames --scenes 147)
            CUDA_VISIBLE_DEVICES=$g "${VENV[${args[1]}]}/bin/python" -m mvp.metric_scale.timing "${args[@]}" \
                > "logs/metric_scale/timing/$m.log" 2>&1 && echo "[gpu$g] $m done" || echo "[gpu$g] $m FAILED (logs/metric_scale/timing/$m.log)"
        done
    ) &
done
wait
