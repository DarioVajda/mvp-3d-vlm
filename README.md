# Explicit 3D cues for spatial reasoning in small VLMs (MVP course project)

Can a small open VLM (Qwen3-VL and Qwen3.5, 2B to 9B) get much of the benefit of 3D geometry encoders cheaply, by
being given the output of a frozen 3D reconstruction model (VGGT, [2503.11651](https://arxiv.org/abs/2503.11651))?
We evaluate on VSI-Bench (5,130 questions over 288 indoor videos) and MMSI-Bench (1,000 multi-image questions), with
three approaches:

1. **Zero-shot baselines.** Plain Qwen3-VL and Qwen3.5, with uniform or space-aware frame sampling, against released
   3D-aware models (SpatialStack, Spatial-MLLM, VG-LLM) run with their authors' code.
2. **Scene sheets, with no training.** VGGT's reconstruction, SAM 3 masks and a tracker turn the objects a question
   names into a table of 3D positions and sizes in metres, written into the prompt.
3. **Gated cross-attention, trained.** The LLM reads frozen VGGT features through new gated cross-attention blocks,
   trained with LoRA adapters. It is compared with SpatialStack-style additive injection and a LoRA-only control
   ([docs/idea.md](docs/idea.md), [docs/param_budget.md](docs/param_budget.md); code in `src/mvp/fusion/` and
   `src/mvp/train/`).

Examples of the training data (SpatialStack's mix): [docs/training_data_examples.md](docs/training_data_examples.md).

## Layout

```
src/mvp/                  the Python package (installed into .venv, run as python -m mvp.<module>)
├── paths.py              project, data and results paths
├── benchmarks/           VSI-Bench and MMSI-Bench: loading, prompts, answer extraction, metrics; scene_sheet.py
│                         writes a scene sheet into the prompt
├── openvocab_adapter/    scene sheet pipeline: object prompts, VGGT adapter, SAM 3, sheets (its README.md)
├── models/               Qwen3-VL wrapper
├── eval/                 evaluation scripts, one per benchmark
├── vggt_outputs/         VGGT extraction, check figures, space-aware frame sampling
└── reporting/            tables, run comparisons, example figures, video previews, walkthrough figures
slurm/                    submit.sh (sbatch wrapper), venv and VGGT install scripts
experiments/              one folder per experiment (TEMPLATE.md); definitive_experiments/ holds the scene sheet runs
openvocab-4D-main/        OpenVocab-4D (a cloned and edited copy, see below): the tracker (trackA/) that links SAM 3
                          masks into 3D objects
baselines/<method>/       Spatial-MLLM, SpatialStack, VG-LLM: env/ (setup, freezes), eval/ (wrappers), checks/
docs/                     idea, baselines plan and results, stage 1 details (zeroshot_baselines.md), walkthrough of
                          one question, training data examples, scene sheet plan and the 75-scene sheets
data/                     benchmarks (raw/), VGGT outputs (vggt/), video previews (previews/); gitignored except subsets/
results/
├── zeroshot/             our Qwen3-VL runs: vsibench/<protocol>/, mmsibench/, summary.json
├── baselines/<method>/   baseline outputs with manifest, freeze and input fingerprints
├── figures/              examples/ (linked below) and walkthrough/
└── _scratch/             smoke tests and cancelled runs (gitignored)
tasks/                    run requests for the cluster, one file per task
task-results/<id>/        outputs of each task, same name as its task file (local, gitignored)
third_party/              reference repos: vggt (a288dd0), Spatial-MLLM (9fc4738), baselines (gitignored)
logs/                     Slurm logs by area (gitignored)
```

`openvocab-4D-main/` is a copy of [muhammadmahadazher/openvocab-4D](https://github.com/muhammadmahadazher/openvocab-4D)
at commit `e810f27` (6 July 2026, still its latest), committed here and then edited. Our changes: `pyproject.toml` pins
`pyarrow<26` (to keep numpy below 2); `trackA/milestone3_fuse.py` and `trackA/milestone4_video.py` can reuse saved
SAM 3 masks (new `trackA/saved_masks.py`); `milestone4_video.py` also gained voxel-overlap matching of detections across
frames, a per-mask depth-confidence rule (new `trackA/depth_rule.py`, shared with the scene sheet code) and a minimum
track length. Everything else is upstream's, unchanged. Use this copy, not a fresh clone: the scene sheet pipeline
needs these changes, and the definitive experiments record the folder's git tree id.

The models (`Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct`, `facebook/VGGT-1B`) are in the Hugging Face cache (`~/.cache/huggingface/hub`).

## Running

Never run models on the login node; everything goes through Slurm on B200/B300 GPUs.

```bash
# one-off: create the venv on the login node, install inside a job
/usr/bin/python3 -m venv .venv
slurm/submit.sh -J setup_venv -t 00:40:00 -- bash slurm/setup_venv.sh

# VSI-Bench (full 5130 questions); --per-type N for a stratified subset, --split debiased for the debiased subset,
# --sampling uniform128|sa to pick frames among the 128 VGGT candidates (Spatial-MLLM protocol, needs data/vggt)
slurm/submit.sh -J vsi_4B_f32 -t 02:00:00 -- .venv/bin/python -m mvp.eval.vsibench \
    --model Qwen/Qwen3-VL-4B-Instruct --nframes 32 --out results/zeroshot/vsibench/qwen_sampling/4B_f32.jsonl

# MMSI-Bench (1000 questions)
slurm/submit.sh -J mmsi_4B -t 01:00:00 -- .venv/bin/python -m mvp.eval.mmsibench \
    --model Qwen/Qwen3-VL-4B-Instruct --out results/zeroshot/mmsibench/4B.jsonl

# Qwen3.5 (thinking off): 16 uniform frames; on MMSI it reasons before answering, so allow 2048 new tokens
slurm/submit.sh -J vsi_q35_4B_f16 -t 02:00:00 -- .venv/bin/python -m mvp.eval.vsibench \
    --model Qwen/Qwen3.5-4B --nframes 16 --out results/zeroshot/vsibench/qwen3_5/qwen3_5_4B_f16.jsonl
slurm/submit.sh -J mmsi_q35_4B -t 04:00:00 -- .venv/bin/python -m mvp.eval.mmsibench \
    --model Qwen/Qwen3.5-4B --max-new-tokens 2048 --out results/zeroshot/mmsibench/qwen3_5_4B.jsonl

# VGGT: reference repos, weights, install, then extraction sharded over 4 GPUs
git clone --depth 1 https://github.com/facebookresearch/vggt third_party/vggt
git clone --depth 1 https://github.com/diankun-wu/Spatial-MLLM third_party/Spatial-MLLM
hf download facebook/VGGT-1B
slurm/submit.sh -J vggt_install -t 00:20:00 --gres gpu:0 -- bash slurm/install_vggt.sh
for s in 0 1 2 3; do slurm/submit.sh -J vggt_s$s -t 02:00:00 -- .venv/bin/python -m mvp.vggt_outputs.extract --shard $s --num-shards 4; done

# tables and examples (light; fine on the login node)
.venv/bin/python -m mvp.reporting.tables
.venv/bin/python -m mvp.reporting.examples --vsi results/zeroshot/vsibench/qwen_sampling/{2B,4B}_f32.jsonl \
    --mmsi results/zeroshot/mmsibench/{2B,4B}.jsonl
```

Both eval scripts resume from an existing `--out` file. On one B300, the 2B / 4B models run VSI-Bench in
about 9 / 10 min at 8 frames and 24 / 34 min at 32 frames, and MMSI-Bench in about 4 / 6 min.
Qwen3.5 is slower: VSI-Bench at 16 frames takes about 18 min on one H100 (22 min without the kernels below), and
MMSI-Bench about 2 h 10 min because of the long answers (measured without the kernels).

**Qwen3.5 kernels.** Its linear-attention (Gated DeltaNet) layers use `flash-linear-attention` (Triton) and
`causal-conv1d` (CUDA, built from source for sm_75–sm_121 by `slurm/install_linear_attn_kernels.sh`, which
`setup_venv.sh` calls); transformers picks both up automatically, otherwise it falls back to slow PyTorch code and
warns. On one 32-frame VSI-Bench video (5k tokens, `experiments/linear_attn_kernels/`), compared with that fallback:

| GPU | prefill, batch 1 | prefill, batch 8 | greedy decoding | train step (fwd + bwd, frozen model) |
|---|---|---|---|---|
| A100 | 1.9× | 1.7× | 1.2× | 4.4× (5.05 → 1.15 s) |
| H100 | 2.0× | 1.7× | 1.1× | 5.5× (2.69 → 0.49 s) |
| B200 | 2.4× | 1.9× | 1.1× | 5.8× (1.77 → 0.31 s) |
| B300 | 3.3× | 1.8× | 1.1× | 8.8× (2.87 → 0.33 s) |

Full VSI-Bench (Qwen3.5-4B, 16 frames, H100) gives 48.4 with the kernels vs 48.3 without, with 89.6% of
predictions identical (bf16 differences); wall time goes from 22 to 18 min, since video decoding, the vision encoder
and token-by-token decoding dominate there. The first run on a new GPU type spends a few minutes compiling Triton
kernels (cached in `~/.triton/cache`).

## Zero-shot baselines

VSI-Bench follows lmms-eval's protocol and prompt: greedy decoding, exact match on multiple choice, mean relative
accuracy on numeric answers, and an overall score that averages the 8 tasks. MMSI-Bench uses its official prompt and
answer regex. The full protocol, every table, example predictions and failure cases are in
[docs/zeroshot_baselines.md](docs/zeroshot_baselines.md).

| Model | Frames | VSI-Bench | MMSI-Bench |
|---|---|---|---|
| Qwen3-VL-2B | 32, uniform / space-aware | 50.5 / 51.3 | 29.0 |
| Qwen3-VL-4B | 32, uniform / space-aware | 54.4 / 55.6 | 27.5 |
| Qwen3.5-2B | 16, uniform | 43.5 | 27.7 |
| Qwen3.5-4B | 16, uniform | 48.3 | 32.2 |
| SpatialStack-Qwen3.5-4B | 32 | 67.5 | 28.0 |
| Spatial-MLLM-v1.1-820K | 16, uniform / space-aware | 53.3 / 53.1 | |
| VG-LLM-8B | 32 | 50.7 | 27.2 |

* **Frames.** Going from 8 to 32 frames adds 7–9 points, mostly on counting, room size, relative distance and
  appearance order. Space-aware sampling adds at most 1.7.
* **Viewpoint tasks.** Relative direction (40–46) and route planning (about 29, near chance) don't improve with more
  frames. They are the main targets for 3D cues.
* **MMSI-Bench.** Every model scores 26–32, close to chance (25%), and the VSI-trained baselines do no better than
  plain Qwen3-VL.
* **Baselines.** Their reported VSI-Bench scores are reproduced within 0.5 points, except VG-LLM-4B (−0.8).
* **Qwen3.5's token limit.** The Qwen3.5 rows cap replies at 16 tokens, which cuts off its reasoning on multiple
  choice. With `--max-new-tokens 2048 --final-answer`, Qwen3.5-2B (32 frames as images) scores 45.7.

## VGGT reconstructions

`src/mvp/vggt_outputs/extract.py` runs the frozen [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) once per video,
on 128 uniformly spaced frames. All 288 VSI-Bench videos are done, in `data/vggt/<dataset>/<scene>/` (232 GB):
cameras, depth and its confidence, point maps, last-layer tokens and a fused point cloud.
* **Scale.** The geometry has an unknown scale per scene, so metric answers need a separate scale source.
* **Portrait videos.** Portrait ARKitScenes videos are kept upright, because VGGT fails on them when they are rotated.
* **Uses.** Space-aware sampling and the scene sheets read these outputs.
* **More detail.** The file layout and check figures are in
  [docs/zeroshot_baselines.md](docs/zeroshot_baselines.md#vggt-reconstructions), and one question worked through
  end to end is in [docs/walkthrough.md](docs/walkthrough.md).

## Scene sheets: explicit 3D cues as text

For each question, a **scene sheet** lists the objects the question names, each with its 3D centre and size in metres.
It goes between the video and the question, and nothing is trained. Sheets come from two sources:
* **Pipeline sheets** are built from what a model can see.
* **Gold sheets** come from VSI-Bench's labelled 3D boxes and serve as the upper bound.

Optional **relations** add the closest-point distances between the named objects. For distance questions this
includes a line that states the answer. Pipeline sheets can also add the camera's path.

The pipeline is pipeline_v4 (`src/mvp/openvocab_adapter/`, `experiments/definitive_experiments/build_pipeline_v4.py`).
It works on the 16 frames the VLM sees, in five steps:
1. It extracts the object names from the question.
2. SAM 3 segments those objects in each frame.
3. OpenVocab-4D's tracker links the masks across frames into 3D objects, using VGGT's cameras and dense depth.
4. Each object's centre and box are written in upright axes, with z pointing up from the floor.
5. The metric scale comes from typical object sizes, the room's height and door heights, never from gold.

Here is question 706 with its gold sheet, as the model receives it after the video:

```
These are frames of a video.
Scene sheet. Positions x, y, z are object centres in metres, with the z axis pointing up. size_x, size_y and size_z are each object's extent along x, y and z, in metres.
id,label,x,y,z,size_x,size_y,size_z
dishwasher_1,dishwasher,-4.429,-1.033,-0.569,0.581,0.631,0.908
refrigerator_1,refrigerator,-2.070,-1.531,-0.095,0.694,0.647,1.857
Measuring from the closest point of each object, what is the distance between the dishwasher and the refrigerator (in meters)?
Please answer the question using a single word or phrase.
```

Below are the pipeline sheet's rows for the same question. They find each object twice, with sizes far from gold's.
These rows come from the 75-scene sheets, built before pipeline_v4, in the first camera's axes:

```
id,label,x,y,z,size_x,size_y,size_z,visible
dishwasher_1,dishwasher,-0.772,-1.211,3.930,0.082,0.809,0.586,"[3.0, 3.0], [28.4, 41.3]"
refrigerator_1,refrigerator,-1.174,-0.547,1.868,0.074,0.628,0.500,"[15.5, 15.5]"
dishwasher_2,dishwasher,0.116,-1.420,4.047,0.522,0.651,0.195,"[41.3, 54.2]"
refrigerator_2,refrigerator,-1.182,-0.812,2.093,0.665,1.197,0.113,"[92.9, 92.9]"
```

The eval adds a sheet with `--sheet-source gold|pipeline|gold_relations|pipeline_relations` and
`--sheet-format csv|markdown_table|json|text|narrative`. It reads the sheets from `--sheets-root`, one of three folders:

* `data/scene_sheets_75` (the default) has both sources for the 2,728 questions on 75 scenes. Its pipeline sheets are
  in relative units, so add `--metric-scale priors`.
* `tasks/openvocab_adapter/out_full` has gold sheets for all 5,130 questions.
* `tasks/openvocab_adapter/out_v4` has pipeline_v4's sheets and relations for the 5,125 analysed questions. They are
  already in metres (`--metric-scale sheet`).

`--cameras` adds the camera path, and `--no-video` leaves the video out. The design and its history are in
[docs/scene_sheet_plan.md](docs/scene_sheet_plan.md). The final experiments and their methodology are in
[experiments/definitive_experiments/README.md](experiments/definitive_experiments/README.md).

### Running the experiments

**Look at the prompts (no GPU needed).** These use the 75-scene sheets:

```bash
# one question's prompt, with each source
.venv/bin/python -m mvp.benchmarks.scene_sheet --question 706 --source gold --format csv --prompt
.venv/bin/python -m mvp.benchmarks.scene_sheet --question 706 --source pipeline --format csv --metric-scale priors --prompt
# what each source and format costs in tokens
.venv/bin/python -m mvp.benchmarks.scene_sheet --tokens Qwen/Qwen3.5-2B
# the eval's own prompts for 4 questions, video labels included (loads the videos, not the weights)
.venv/bin/python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 \
    --sheet-source gold --ids experiments/2026-11-19-gold-sheet-relations/prompt_check_ids.txt --print-prompt 4
```

**Run one condition on a GPU.** This runs 20 questions, 2 per question type, on the 75 scenes:

```bash
.venv/bin/python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 \
    --max-new-tokens 2048 --final-answer --sheet-source gold --sheet-format csv \
    --ids experiments/2026-11-19-gold-sheet-relations/smoke_ids.txt --out results/_scratch/smoke_gold_csv.jsonl
# the pipeline sheet instead: --sheet-source pipeline --metric-scale priors
```

`experiments/2026-11-18-scene-sheet-formats/explore200_ids.txt` is a 200-question development set on the same scenes.
The eval resumes from its `--out` file. Use the same `--batch-size` for every condition you compare. On a 6 GB GPU,
`--batch-size 2` fits Qwen3.5-2B at 16 frames.

**The definitive experiments** run on the cluster, one script per experiment, each submitted as a one-GPU job from the
repository root. `slurm/submit.sh` was written for the earlier cluster, so use the current cluster's own scheduler.
Before the first job (section 6.1 of that README):

1. Check out the commit to run. Change nothing in `src/`, `experiments/` or `openvocab-4D-main/` until every run is
   done: the first job records them in `environment.json`, and every later job stops if they differ.
2. Set up `.venv` with Qwen3.5's linear-attention kernels (`slurm/setup_venv.sh`). The pipeline_v4 build also needs
   `.venv-ov4d`, with SAM 3 and the tracker (`src/mvp/openvocab_adapter/hpc/setup_env.sh`).
3. Put the data in place: `data/raw/VSI-Bench/` (`test.jsonl`, the videos, `test_debiased.parquet`, `meta_info/`) and
   `data/vggt/<dataset>/<scene>/` with the dense depth. The build also needs each scene's 16 adapted frames or its
   128-frame export.
4. Put the models in the Hugging Face cache, since the jobs run offline: `Qwen/Qwen3.5-2B`, plus `-4B` and `-9B` for
   experiment 6. The build also needs `facebook/sam3` at `3c879f3` (gated: accept its licence) and DINOv2, fetched
   once with `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`.
5. For the build, run `bash experiments/definitive_experiments/build_pipeline_v4.sh trees` on the login node (it needs
   git).

| Script (`experiments/definitive_experiments/`) | Experiment | Runs |
|---|---|---|
| `run_1_formats.sh` | 1, sheet formats | R1, R3, R6–R8 |
| `run_3_pipeline_vs_video.sh` | 3, pipeline sheet vs video | R1, R9, R11–R13 |
| `run_4_camera_path.sh` | 4, camera path | R1, R9, R10, R14–R16 |
| `run_5_cot.sh` | 5, concise CoT | R1, R3, R5, R17 |
| `run_6_model_size.sh` | 6, model size | R3, R20, R22 |
| `run_7_sheet_statistics.sh` | 7, sheet statistics | none: CPU, no model |
| `ablations/run_positions_vs_sizes.sh` | pipeline positions vs sizes | R23–R26 |

Experiment 2 (gold sheet and relations) is finished and has no script. Its runs are in
`results/zeroshot/vsibench/gold_sheet_relations_full/`.

```bash
bash experiments/definitive_experiments/run_1_formats.sh                  # every step
bash experiments/definitive_experiments/run_1_formats.sh runs analysis    # only the steps named
bash experiments/definitive_experiments/build_pipeline_v4.sh              # pipeline_v4's sheets (3, 4 and 7 build them if missing)
.venv/bin/python experiments/definitive_experiments/definitive.py list    # every run's full eval command
.venv/bin/python experiments/definitive_experiments/definitive.py status  # questions answered, wall time, GPU, peak memory
```

* **Steps:** `env`, `inputs`, `tests`, `render`, `prompts`, `smoke`, `runs`, `analysis`. Each step stops on a failed
  hash, count, test or check. When one does, report it; don't edit code to get past it.
* **Shared runs** (R1, R3, R9) are made once. Other scripts skip them, or wait while one is locked. If a job hits its
  time limit, submit the same command again: runs resume from their prediction files.
* **Paths** come from environment variables (`PY`, `GOLD_ROOT`, `PIPE_ROOT`, `VGGT_ROOT`, `DEF_OUT`, …; section 6.7).
* **Outputs** go to `results/zeroshot/vsibench/definitive/`: `<model>_<run>.jsonl` with its `_summary.json`,
  `analysis/<n>.md` (each experiment's Results), `sheet_statistics/`, `logs/` and `environment.json`. Commit only that
  folder, and name the code commit in the message.
* **Time:** on one B300, a 5,125-question run with direct answers took 17–19 min with the video and 7–8 min without.

### Results (Qwen3.5-2B, 16 frames)

All runs use the 5,125 analysed questions, greedy decoding and `--final-answer`. The overall score is the mean of the
8 task scores. Full tables, paired tests and per-task scores are in
`results/zeroshot/vsibench/definitive/analysis/`.

| Condition | Overall | Without counting | Input tokens (median) |
|---|---|---|---|
| Video only | 43.3 | 43.8 | 2,546 |
| + gold sheet | 48.9 | 41.8 | 2,738 |
| + gold sheet + relations | 61.3 | 56.0 | 2,762 |
| Gold sheet only | 39.8 | 31.5 | 257 |
| + pipeline sheet | 37.5 | 37.6 | 2,924 |
| + pipeline sheet + relations | 39.8 | 40.2 | 2,941 |
| Pipeline sheet only | 29.8 | 29.3 | 441 |

* **A correct sheet helps only where it holds the answer.** All of the gold sheet's +5.6 comes from counting
  (40.1 → 98.7). Relations add another 12.4, all of it on absolute and relative distance, where they state the
  answer.
* **pipeline_v4's sheet costs 5.8 points**, mostly on object size and room size. Its relations raise relative direction
  (46.5 → 61.1), but not the distance questions.
* **The way the sheet is written barely matters.** csv, markdown table and json score the same, and text scores 1.5
  lower. Camera paths don't help, whether as a table, a compass path or a narrative.
* **Concise chain of thought** with the gold sheet gains 4.4 points on the three computing tasks (44.0 → 48.4). That
  falls short of the 5 points the analysis requires.
* **The pipeline's errors** (measured without a model):
  * It finds 78% of the named objects and gets 33% of the counts right.
  * After aligning to gold, its objects are about half a metre off (median).
  * An ablation swapped gold's values into its rows. Removing repeated rows (+7.7, from counting) and using gold sizes
    (+3.9) help; gold positions don't (+0.3).
