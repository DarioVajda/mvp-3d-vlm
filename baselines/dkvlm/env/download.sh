#!/usr/bin/env bash
# DK-VLM 8B (HITshan/DK-VLM-Model, DKVLM_Qwen3_8B), its base Qwen3-VL-8B-Instruct and the inference code with the two
# source dependencies its environment.md pins, for the RC chain comparison on our eval set. Compute node only: run it
# in a job with the HF_* cache variables set (README, Installation), never on the login node.
#   bash baselines/dkvlm/env/download.sh
# The three repositories are checked out at the commits our results used: DK-VLM and vggt-omega as they were in
# third_party/ when the results were made, Qwen3-VL at the commit DK-VLM's environment.md pins.
set -euo pipefail
cd "$(dirname "$0")/../../../third_party"
clone() {  # clone <url> <dir> <commit>
    [[ -d $2 ]] || git clone "$1" "$2"
    git -C "$2" checkout -q "$3"
}
clone https://github.com/sumuru789/DK-VLM DK-VLM 4df7101c6ee5aa6da4d8a78dfa10662286a14a03
clone https://github.com/facebookresearch/vggt-omega.git vggt-omega 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
clone https://github.com/QwenLM/Qwen3-VL.git Qwen3-VL 96588727e44c78b25ba03ea03b8e12f7e64fd0da
for r in DK-VLM vggt-omega Qwen3-VL; do echo "$r $(git -C $r log -1 --format='%H %cd')"; done
python3 - <<'PY'
from huggingface_hub import snapshot_download
for repo, pat in [("HITshan/DK-VLM-Model", ["DKVLM_Qwen3_8B/*", "README.md"]), ("Qwen/Qwen3-VL-8B-Instruct", None)]:
    print(repo, snapshot_download(repo, allow_patterns=pat), flush=True)
PY
