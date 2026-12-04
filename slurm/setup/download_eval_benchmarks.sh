#!/bin/bash
# Download the evaluation benchmarks not yet on disk (CV-Bench, ViewSpatial-Bench, SITE-Bench, MVBench, ReVSI's videos)
# into the shared Hugging Face cache (HF_HUB_CACHE, set by slurm/submit.sh) and unpack their media to
# data/bench_media/<bench>/. Run inside a CPU job (the container has no unzip, so zips are unpacked with Python):
#   slurm/submit.sh -J dl_eval_bench -A lkm --gres=none --constraint= -c 16 --mem 32G -t 12:00:00 \
#       -- bash slurm/setup/download_eval_benchmarks.sh
# Safe to rerun: downloads resume and finished extractions are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${HF_HUB_CACHE:?set HF_HUB_CACHE to the shared cache}"
HF=.venv/bin/hf
PY=".venv/bin/python -I"

$HF download nyu-visionx/CV-Bench --repo-type dataset &
$HF download lidingm/ViewSpatial-Bench --repo-type dataset &
$HF download OpenGVLab/MVBench --repo-type dataset &
$HF download franky-veteran/SITE-Bench --repo-type dataset &  # SITE-Bench (Wang et al. 2025): images and videos in 15 zips
$HF download 3dlg-hcvc/ReVSI video.zip --repo-type dataset &
wait
echo "[$(date -u +%FT%TZ)] downloads done"

# unpack every zip of a repo (or the given files) into data/bench_media/<name>; a .<zip>_done marker skips finished ones
unpack() {  # unpack <repo> <out dir> [glob]
    $PY - "$1" "$2" "${3:-*.zip}" <<'EOF'
import fnmatch, pathlib, sys, zipfile
from huggingface_hub import snapshot_download
repo, out, pat = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
root = pathlib.Path(snapshot_download(repo, repo_type="dataset", local_files_only=True,
                                       allow_patterns=[pat, f"*/{pat}"]))  # only the zips: other files may be missing
out.mkdir(parents=True, exist_ok=True)
for z in sorted(p for p in root.rglob("*.zip") if fnmatch.fnmatch(p.name, pat)):
    done = out / f".{z.stem}_done"
    if done.exists():
        continue
    with zipfile.ZipFile(z) as f:
        f.extractall(out)
    done.touch()
    print(f"{repo}: unpacked {z.name}", flush=True)
EOF
}
unpack OpenGVLab/MVBench data/bench_media/mvbench &
unpack lidingm/ViewSpatial-Bench data/bench_media/viewspatial &
unpack franky-veteran/SITE-Bench data/bench_media/site &
unpack 3dlg-hcvc/ReVSI data/bench_media/revsi video.zip &
wait
echo "[$(date -u +%FT%TZ)] unpacked"
for d in mvbench viewspatial site revsi; do du -sh data/bench_media/$d; ls data/bench_media/$d; done
