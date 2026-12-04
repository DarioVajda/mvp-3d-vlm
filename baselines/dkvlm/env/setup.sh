#!/usr/bin/env bash
# DK-VLM's pinned inference environment (third_party/DK-VLM/requirements.txt), inside the container on a GPU node.
#   bash baselines/dkvlm/env/setup.sh            # .venv-dkvlm: exactly their pins (torch 2.6 + cu124), for A100/H100
#   bash baselines/dkvlm/env/setup.sh blackwell  # .venv-dkvlm-bw: the same pins except torch 2.14.1 + cu130 (and
#                                                # its torchvision and triton), since torch 2.6 does not run on B200/B300
# Create the empty venv first on the login node: /usr/bin/python3 -m venv .venv-dkvlm[-bw]. Their sources (DK-VLM,
# vggt-omega, Qwen3-VL at the pinned commit) are cloned to third_party/ by download.sh, next to this file.
# flash-attn is optional: without it the loader uses SDPA (the Blackwell env always uses SDPA).
set -euo pipefail
cd "$(dirname "$0")/../../.."  # the repository root: the venvs are .venv-dkvlm* there
export PIP_CACHE_DIR=/shared/workspace/povejmo/pip_cache
req=third_party/DK-VLM/requirements.txt
if [[ ${1:-} == blackwell ]]; then
    py=.venv-dkvlm-bw/bin/python
    if ! $py -c "import torch, transformers, peft, decord" 2>/dev/null; then
        $py -m pip install -q torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
        $py -m pip install -q $(grep -E '^[a-zA-Z]' $req | grep -vE '^(torch|torchvision|triton)==') pandas
    fi
else
    py=.venv-dkvlm/bin/python
    if ! $py -c "import torch, transformers, peft, decord" 2>/dev/null; then
        $py -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
        $py -m pip install -q -r $req pandas
        $py -m pip install -q packaging ninja wheel
        $py -m pip install -q flash-attn==2.7.4.post1 --no-build-isolation --no-deps || echo "flash-attn not installed: SDPA"
    fi
fi
$py -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
$py -c "import flash_attn; print('flash-attn', flash_attn.__version__)" 2>/dev/null || echo "flash-attn: none (SDPA)"
