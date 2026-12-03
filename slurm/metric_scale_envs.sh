#!/usr/bin/env bash
# Clone the depth-model repos (pinned commits) into third_party/ and build one venv per model family, so that their
# dependencies don't clash: .venv-depth-<name>, all on torch 2.14.1+cu130. Depth Anything V2 runs in the project's
# .venv (transformers). Run as a CPU job:
#   LOGDIR=metric_scale slurm/submit.sh -J ms_envs -t 02:00:00 --gres gpu:0 -c 8 --mem 32G -- bash slurm/metric_scale_envs.sh [names]
set -uo pipefail
export UV_CACHE_DIR=/shared/workspace/povejmo/math/cache/uv UV_LINK_MODE=hardlink
UV=$HOME/.local/bin/uv
declare -A REPO=(
    [moge]="https://github.com/microsoft/MoGe 74fbce054ebe"
    [unidepth]="https://github.com/lpiccinelli-eth/UniDepth 8d8cfe4c7ee1"
    [metric3d]="https://github.com/YvanYin/Metric3D eb5b6fac0dc1"
    [da3]="https://github.com/ByteDance-Seed/Depth-Anything-3 3d835ec1a580"
    [mapanything]="https://github.com/facebookresearch/map-anything 3d10cf7a3016"
    [metricanything]="https://github.com/metric-anything/metric-anything 616a5e6762f5"
    [depthpro]="https://github.com/apple/ml-depth-pro 9e65e4dbe956"
)
TORCH="torch==2.14.1+cu130 torchvision==0.29.1+cu130"
IDX="--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match"
OVR=$(mktemp); printf 'torch==2.14.1+cu130\ntorchvision==0.29.1+cu130\n' > "$OVR"
names=${*:-moge unidepth metric3d da3 mapanything metricanything depthpro}
mkdir -p third_party
status=0
for n in $names; do
    read -r url commit <<< "${REPO[$n]}"
    dir=third_party/depth_$n
    [[ -d $dir/.git ]] || git clone -q "$url" "$dir"
    git -C "$dir" checkout -q "$commit" || { echo "[$n] checkout failed"; status=1; continue; }
    venv=.venv-depth-$n
    [[ -x $venv/bin/python ]] || $UV venv -q --python /usr/bin/python3 "$venv"
    pip() { $UV pip install -q --python "$venv/bin/python" $IDX --override "$OVR" "$@"; }
    pip $TORCH numpy pillow opencv-python-headless av scipy huggingface_hub || { echo "[$n] torch install failed"; status=1; continue; }
    case $n in
        moge) pip -e "$dir" ;;
        unidepth) grep -viE '^(torch|torchvision|torchaudio|xformers|triton)\b' "$dir/requirements.txt" > "$OVR.req"
                  pip -r "$OVR.req" && pip --no-deps -e "$dir" ;;
        metric3d) # mmcv 1.7 without its CUDA ops (Metric3D imports only mmcv.utils); its setup.py needs pkg_resources
                  pip "setuptools<70" wheel && pip --no-build-isolation "mmcv==1.7.2" && pip mmengine timm "numpy<2" ;;
        da3) pip -e "$dir" addict ;;  # addict is imported but not declared
        mapanything) pip -e "$dir" ;;
        depthpro) pip -e "$dir" ;;
        metricanything) pip "git+https://github.com/microsoft/MoGe@74fbce054ebe" timm einops safetensors \
                            "git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"
                        for r in "$dir"/models/student_depthmap/requirements*.txt; do
                            [[ -f $r ]] && grep -viE '^(torch|torchvision|xformers)\b' "$r" > "$OVR.req" && pip -r "$OVR.req"
                        done ;;
    esac
    if [[ $? -ne 0 ]]; then echo "[$n] package install failed"; status=1; continue; fi
    "$venv/bin/python" -c "import torch; print('[$n] ok, torch', torch.__version__)" || status=1
done
exit $status
