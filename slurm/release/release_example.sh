#!/usr/bin/env bash
# Add the example video and its expected-output figure to the exported repos (mvp.release.example) and upload just the changed files.
# Usage: LOGDIR=release slurm/submit.sh -J release_example --gres gpu:0 -c 8 --mem 32G -- bash slurm/release/release_example.sh
set -euo pipefail
# Source video (CC BY-SA 4.0), downloaded beforehand from
# https://upload.wikimedia.org/wikipedia/commons/f/fa/UE4Arch.com_-_Viennese_apartment.webm
SRC=data/tmp/example_video/src/viennese.webm
REPOS="data/release/SpaceTimeVLM-2B data/release/SpaceTimeVLM-4B data/release/SpaceTimeVLM-9B data/release/SpaceTimeVLM-35B-A3B"
.venv/bin/python -m mvp.release.example $SRC $REPOS
mkdir -p data/tmp/xet_upload
HF_XET_CACHE=$PWD/data/tmp/xet_upload HF_TOKEN="$(cat ~/hf_token.txt)" .venv/bin/python -m mvp.release.upload \
    --only README.md LICENSE "examples/*" -- $REPOS
