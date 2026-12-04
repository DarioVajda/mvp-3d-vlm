#!/usr/bin/env bash
# Upload the exported SpaceTimeVLM repos as private Hugging Face repos (mvp.release.upload). The token is read here
# from ~/hf_token.txt into the environment only; it is never printed or passed on a command line.
#   slurm/submit.sh -J release_upload -t 06:00:00 --gres gpu:0 -c 8 --mem 32G -- bash slurm/release/release_upload.sh
set -euo pipefail
mkdir -p data/tmp/xet_upload
# the shared xet cache has folders that are not group-writable; upload staging needs no sharing
HF_XET_CACHE=$PWD/data/tmp/xet_upload HF_TOKEN="$(cat ~/hf_token.txt)" python -m mvp.release.upload \
    data/release/SpaceTimeVLM-2B data/release/SpaceTimeVLM-4B data/release/SpaceTimeVLM-9B data/release/SpaceTimeVLM-35B-A3B
