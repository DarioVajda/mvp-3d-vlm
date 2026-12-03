#!/usr/bin/env bash
# Run the metric depth models of mvp.metric_scale.predict, spread over the job's GPUs (one sequential queue per GPU,
# each model in its own venv). Extra arguments go to every predict call (e.g. --limit 2 for a smoke test).
#   LOGDIR=metric_scale slurm/submit.sh -J ms_pred -t 04:00:00 --gres gpu:4 -c 32 --mem 256G -- bash slurm/metric_scale_predict.sh [args]
# MODELS="moge2 depthpro" overrides the model list.
set -uo pipefail
export PYTHONPATH=$PWD/src TORCH_HOME=/shared/workspace/povejmo/math/cache/torch
declare -A VENV=(
    [da3_nested]=.venv-depth-da3 [mapanything]=.venv-depth-mapanything [metric3d_giant]=.venv-depth-metric3d
    [unidepth_v2]=.venv-depth-unidepth [moge2]=.venv-depth-moge [metric3d_large]=.venv-depth-metric3d
    [da3_metric]=.venv-depth-da3 [depthpro]=.venv-depth-depthpro [metricanything_point]=.venv-depth-metricanything
    [metricanything_depth]=.venv-depth-metricanything [da2_metric_indoor]=.venv
)
models=(${MODELS:-da3_nested mapanything metric3d_giant unidepth_v2 moge2 metric3d_large da3_metric depthpro metricanything_point metricanything_depth da2_metric_indoor})
ngpu=$(nvidia-smi -L | wc -l)
mkdir -p logs/metric_scale/pred
for g in $(seq 0 $((ngpu - 1))); do
    (
        for ((i = g; i < ${#models[@]}; i += ngpu)); do
            m=${models[$i]}
            CUDA_VISIBLE_DEVICES=$g "${VENV[$m]}/bin/python" -m mvp.metric_scale.predict --model "$m" "$@" \
                > "logs/metric_scale/pred/$m.log" 2>&1 && echo "[gpu$g] $m done" || echo "[gpu$g] $m FAILED (logs/metric_scale/pred/$m.log)"
        done
    ) &
done
wait
