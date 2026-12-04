# Training

How the released SpaceTimeVLM checkpoints were trained, as plain Python commands from the repository root. Run them on
your own machines or cluster however you like; for how we ran them on Slurm, see
[`slurm/experiment_launchers/extended.sh`](../../../slurm/experiment_launchers/extended.sh).

| Script | What it does |
| --- | --- |
| `python -m mvp.train.prep_vsi590k` | unpacks VSI-590K's videos and checks that they decode |
| `python -m mvp.train.concat_zip` | unpacks a zip archive that is split into parts (PhysGame) |
| `python -m mvp.train.mix` | builds the 500K training mix, `data/mix/ext_500k.jsonl` |
| `python -m mvp.train.run` | trains one model (a trunk), and decays it (a branch) |
| `python -m mvp.train.wsd_collect` | collects a trunk's branches and their VSI-Bench scores into one table |

## Setup

```bash
pip install -r requirements.txt && pip install -e .
pip install --no-deps git+https://github.com/facebookresearch/vggt   # VGGT-1B's code (we used commit a288dd0)
```

Training logs to Weights & Biases (`--wandb-entity`, `--wandb-project`); pass `--no-wandb` to turn this off.

## Data

The training questions are released as [SpaceTimeVLM-500K](https://huggingface.co/datasets/DarioVajda/SpaceTimeVLM-500K),
but the trainer needs the mix file that `mvp.train.mix` builds, which also holds the room of each question (to keep the
VSI-Bench and dev rooms out) and the token counts used for packing. Building it needs the source annotations and their
media. The dataset card lists every source with the revision we downloaded. The paths below are the ones the code
expects:

| Path | From (Hugging Face dataset) |
| --- | --- |
| `data/raw/SpatialStackData/` | `Journey9ni/SpatialStackData` (`spar_234k.json`, `llava_hound_64k.json`, `merged_qa_scannet_train.json`) |
| `data/raw/VLM-3R-DATA/` | `Journey9ni/VLM-3R-DATA` (`vsibench_train/`, `vstibench_train/`) |
| `data/raw/VSI-590K/` | `nyu-visionx/VSI-590K` (`vsi_590k.jsonl`, `media_tar/`) |
| `data/raw/PhysGame-40K/` | `PhysGame/PhysGame-40K` (`PhysInstruct_anno_40k.json`, `PhysInstruct_part_*`) |
| `data/raw/Cambrian-S-3M/` | `nyu-visionx/Cambrian-S-3M` (`cambrian_s_3m.jsonl` and the `<source>_*.tar.zst` archives of the 14 sources in `CAMBRIAN_SOURCES`, `mix.py`) |
| the Hugging Face cache | `HITshan/DK-VLM-RCdata` (the route chains; `RC` in `mix.py` points at its snapshot, so set it to yours) |

The media go to `data/train_media/`:

```bash
M=data/train_media
# ScanNet videos (gated: accept the ScanNet terms on the dataset page first)
hf download Journey9ni/aweb --repo-type dataset --include "ScanNet/videos/train/**" --local-dir data/raw/aweb
mkdir -p $M/scannet && ln -sfn ../../raw/aweb/ScanNet/videos/train $M/scannet/videos
# SPAR-7M images: 16 parts of one tar.gz, at the revision that still has the images
hf download jasonzhango/SPAR-7M --repo-type dataset --revision 976c19177468eabe64e9e2dd0f0450cd32dacc1f \
    --include "spar-*.tar.gz" --local-dir data/raw/SPAR-7M
ls data/raw/SPAR-7M/spar-*.tar.gz | sort -V | xargs cat | tar -xzf - -C $M
[ -d $M/spar/spar ] && mv $M/spar/spar/* $M/spar/ && rmdir $M/spar/spar
# LLaVA-Hound frames
hf download ShareGPTVideo/train_video_and_instruction --repo-type dataset --include "train_300k/**" \
    --local-dir data/raw/LLaVA-Hound
mkdir -p $M/llava_hound/frames
for t in data/raw/LLaVA-Hound/train_300k/chunk_*.tar.gz; do tar -xzf $t -C $M/llava_hound/frames; done
# MindCube images
mkdir -p $M/mindcube && unzip -q "$(hf download MLL-Lab/MindCube data.zip --repo-type dataset)" -d $M/mindcube
# Cambrian-S videos: each <source>_NNN.tar.zst into cambrian/<source>/
for f in data/raw/Cambrian-S-3M/*.tar.zst; do b=$(basename $f .tar.zst); mkdir -p $M/cambrian/${b%_*}
    tar -I zstd -xf $f -C $M/cambrian/${b%_*}; done

python -m mvp.train.concat_zip extract data/raw/PhysGame-40K/PhysInstruct_part_* --to $M/physgame
python -m mvp.train.prep_vsi590k extract adt arkitscenes hypersim procthor robotics s3dis scannetppv2 ytb_roomtour
python -m mvp.train.prep_vsi590k validate    # writes data/train_media/vsi590k/manifest.json
```

Then build the mix. `ext` builds the 450K mix and `ext500` adds the extra route-chain questions to it. Each decodes
every new media file once (as the trainer would), drops the ones that fail, and writes `data/mix/ext_500k.jsonl`.
VSI-Bench must be in `data/raw/VSI-Bench/` (see the [evaluation instructions](../eval/README.md)), because its rooms are
excluded.

```bash
python -m mvp.train.mix ext --workers 32
python -m mvp.train.mix ext500 --workers 32
```

## Training

One run is a warmup-stable-decay schedule: a **trunk** trains at a constant learning rate for one epoch of the mix
(minus the decay), then a **branch** decays the learning rate to zero over 750 steps from the trunk's last saved state.
The released models are the branch at step 16,451 of the cross-attention arm, with the same settings for every size:

```bash
SIZE=2B   # 2B, 4B, 9B or 35B-A3B
OUT=experiments/results/train/${SIZE}_ext500_xa3_nu_s0
torchrun --standalone --nproc_per_node 4 -m mvp.train.run --model Qwen/Qwen3.5-$SIZE --out $OUT \
    --arm xattn_aligned --pe 3d --rope3 --local-bias --pe-dmax 10 --bias-nu 0.1 6 \
    --mix data/mix/ext_500k.jsonl --pack-tokens 80000 --appearance --frame-mix '{"8":60,"16":30,"32":10}' \
    --lr 5e-5 --fusion-lr 5e-6 --weight-decay 0.01 --bias-lr 1e-3 \
    --schedule wsd --warmup-steps 750 --decay-steps 750 --fit-epoch --n-branches 4 \
    --eval-every 1000 --dev-every 200 --workers 12 --init-seed 0

STEP=$(python -c "import json; print(json.load(open('$OUT/args.json'))['branch_steps'][-1])")   # 16451
torchrun --standalone --nproc_per_node 4 -m mvp.train.run --branch-of $OUT --branch-step $STEP --decay-steps 750
```

- **The trained model** is `$OUT/branches/step$STEP/final.pt`. Evaluate it with `--fusion-ckpt` (see the
  [evaluation instructions](../eval/README.md)), e.g.
  `python -m mvp.eval.vsibench --fusion-ckpt $OUT/branches/step$STEP/final.pt --nframes 32 --split full --out ...`.
- **The LoRA-only baseline:** `--arm lora` in place of the five cross-attention options.
- **Hardware:** we used 4 B300 GPUs (288 GB each) per run. A 2B or 4B run took about 15 hours. Use the same number of
  GPUs for the branch as for the trunk. With other GPU counts, `--pack-tokens` (tokens per micro-batch) and
  `--mb-per-step` (micro-batches per step, over all GPUs) set the batch size.
- **The dev set:** the trunk holds out 60 VLM-3R ScanNet videos and 40 VSI-590K appearance-order videos (the mix
  already leaves out their rooms), and logs their accuracy every `--eval-every` steps to `$OUT/log.jsonl`.
- **A quick check:** add `--no-wandb --max-steps 20 --stable-steps 10 --warmup-steps 10 --branch-steps 20 --eval-every
  10 --dev-every 10` in place of `--fit-epoch --n-branches 4`, and decay with `--decay-steps 10`.
- The trunk saves its full state at every branch step (`state_step*.pt`), so a branch can be decayed from any of them.
  Every option is in `python -m mvp.train.run --help`.
