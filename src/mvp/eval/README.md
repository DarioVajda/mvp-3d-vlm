# Evaluation

The benchmarks behind the SpaceTimeVLM results, run with plain Python commands from the repository root (after
`pip install -r requirements.txt && pip install -e .`). Each benchmark's data loading, prompts and scoring are in
`src/mvp/benchmarks/<benchmark>.py`; the scripts here run a model on them.

| Script | Benchmarks |
| --- | --- |
| `python -m mvp.eval.vsibench` | VSI-Bench (5,130 questions over 288 videos) |
| `python -m mvp.eval.mmsibench` | MMSI-Bench (1,000 multi-image questions) |
| `python -m mvp.eval.bench --bench <name>` | `cvbench`, `viewspatial`, `sitebench`, `mindcube`, `spar`, `vstibench`, `videomme`, `mvbench`, `revsi` |

## Choosing the model

Every script takes one of:

- `--hub DarioVajda/SpaceTimeVLM-2B` (or `-4B`, `-9B`, `-35B-A3B`): a released checkpoint, downloaded from Hugging
  Face. It is evaluated with the same inputs as the training checkpoint it was exported from.
- `--fusion-ckpt <run>/final.pt`: a checkpoint you trained yourself with `python -m mvp.train.run`.
- `--model Qwen/Qwen3.5-2B` (any Qwen3.5 or Qwen3-VL id): the base model without geometry, for comparison. Add
  `--images` to give it the frames exactly as SpaceTimeVLM gets them.

## Data

The scripts read the benchmarks from `data/` and from the Hugging Face cache (`HF_HUB_CACHE`, by default
`~/.cache/huggingface/hub`). Use the same `HF_HUB_CACHE` for downloading and for evaluating.

```bash
# VSI-Bench: questions and videos in data/raw/VSI-Bench/
hf download nyu-visionx/VSI-Bench --repo-type dataset --local-dir data/raw/VSI-Bench
(cd data/raw/VSI-Bench && for z in arkitscenes scannet scannetpp; do unzip -q $z.zip; done)

# MMSI-Bench: data/raw/MMSI-Bench/MMSI_Bench.parquet
hf download RunsenXu/MMSI-Bench --repo-type dataset --local-dir data/raw/MMSI-Bench

# CV-Bench, ViewSpatial, SITE, MVBench and ReVSI: into the cache, media unpacked to data/bench_media/
bash slurm/setup/download_eval_benchmarks.sh      # plain bash (no Slurm), with the .venv; needs HF_HUB_CACHE set

# SPAR-Bench-Tiny: the cache only
hf download jasonzhango/SPAR-Bench-Tiny --repo-type dataset

# VSTI-Bench and Video-MME: into the cache, videos unpacked to data/bench_media/{vstibench,videomme}/
mkdir -p data/bench_media/vstibench data/bench_media/videomme
tar -xzf "$(hf download Journey9ni/vstibench --repo-type dataset)"/ScanNet.tar.gz -C data/bench_media/vstibench
for z in "$(hf download lmms-eval/Video-MME --repo-type dataset)"/videos_chunked_*.zip; do unzip -q -o "$z" -d data/bench_media/videomme; done

# MindCube-Tiny: data/train_media/mindcube/data/raw/MindCube_tinybench.jsonl and its images
mkdir -p data/train_media/mindcube
unzip -q "$(hf download MLL-Lab/MindCube data.zip --repo-type dataset)" -d data/train_media/mindcube
```

## Running

The settings of the reported results:

```bash
M=DarioVajda/SpaceTimeVLM-2B
python -m mvp.eval.vsibench --hub $M --nframes 32 --out results/vsibench.jsonl
python -m mvp.eval.mmsibench --hub $M --out results/mmsibench.jsonl
for b in cvbench viewspatial sitebench mindcube; do
    python -m mvp.eval.bench --bench $b --hub $M --out results/$b.jsonl
done
```

Each run writes one line per question (the question, the correct answer, the prediction and its score) to `--out`,
and the scores per task and overall to `<out>_summary.json`. A run resumes from its `--out` file if it is interrupted.

- **A quick check:** `--per-type 2` (VSI-Bench, MMSI-Bench) or `--limit 2` (the others) takes a few questions per task.
- **Memory:** lower `--batch-size` (default 8) or `--token-budget` (default 120,000 input tokens per batch);
  MMSI-Bench runs one question at a time.
- **Scene sheets** (VSI-Bench only, no training) are added with `--sheet-source` and `--sheet-format`: see the main
  README's Scene Sheets section.
