"""Export the SpaceTimeVLM training mix (data/mix/ext_500k.jsonl, mvp.train.mix ext500) as a text-only Hugging Face
dataset: every question and answer exactly as trained, with a pointer to its media in the source dataset (videos and
images are not included; they stay under their own terms).

  python -m mvp.release.dataset --out data/release/SpaceTimeVLM-500K   # Slurm CPU job

Writes <out>/data/train-00000-of-00001.parquet and <out>/README.md. Then, with HF_TOKEN set:

  python -m mvp.release.dataset --upload data/release/SpaceTimeVLM-500K
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from mvp.paths import DATA

MIX = DATA / "mix" / "ext_500k.jsonl"
REPO = "DarioVajda/SpaceTimeVLM-500K"

# Question sources: (Hugging Face dataset, revision downloaded, license).
QUESTIONS = {
    "vsi590k": ("nyu-visionx/VSI-590K", "346fbd4e41dec974bf24894d0541a49327ee6669", "apache-2.0"),
    "vlm3r_vsi": ("Journey9ni/VLM-3R-DATA", "aae3535e513d36be5fd0a1edbaab523c8a3c45e4", "apache-2.0"),
    "vlm3r_vsti": ("Journey9ni/VLM-3R-DATA", "aae3535e513d36be5fd0a1edbaab523c8a3c45e4", "apache-2.0"),
    "rc": ("HITshan/DK-VLM-RCdata", "8b84d48a3a5474ff02f0b41a1198bf420fc3ef64", "mit"),
    "spar": ("jasonzhango/SPAR-7M", "976c19177468eabe64e9e2dd0f0450cd32dacc1f", "mit"),
    "mindcube": ("MLL-Lab/MindCube", "9c941b46a6bd65b6914669ef7a579948fc9c8467", "mit"),
    "llava_hound": ("ShareGPTVideo/train_video_and_instruction", "7ed0b5422bfdcfb385cd394d69675b81eb14261c", "apache-2.0"),
    "physgame": ("PhysGame/PhysGame-40K", "e8fbe23b2c8ae598b9ae983d6cdaeaf32ac256a5", "apache-2.0"),
    "cambrian": ("nyu-visionx/Cambrian-S-3M", "4b3baf755096a798f4ad497a9796420ce9efb9dd", "apache-2.0"),
}
# Media, by the first component of the path: (Hugging Face dataset, revision, where the path is inside it).
MEDIA = {
    "vsi590k": ("nyu-visionx/VSI-590K", "346fbd4e41dec974bf24894d0541a49327ee6669",
                "`vsi590k/<source>/<file>` is `<source>/<file>` in `media_tar/<source>.tar.gz`"),
    "scannet": ("Journey9ni/aweb", "a2767c00ed0fd961d455750cb0e92d92254919fd",
                "`scannet/videos/<scene>.mp4` is `ScanNet/videos/train/<scene>.mp4` (ScanNet videos, gated: "
                "accept the ScanNet Terms of Use)"),
    "spar": ("jasonzhango/SPAR-7M", "976c19177468eabe64e9e2dd0f0450cd32dacc1f",
             "`spar/...` is the same path in the archive `spar-*.tar.gz` (16 parts, concatenated) of this revision; "
             "later revisions no longer include the images"),
    "mindcube": ("MLL-Lab/MindCube", "9c941b46a6bd65b6914669ef7a579948fc9c8467",
                 "`mindcube/data/...` is `data/...` in `data.zip`"),
    "llava_hound": ("ShareGPTVideo/train_video_and_instruction", "7ed0b5422bfdcfb385cd394d69675b81eb14261c",
                    "`llava_hound/frames/<video>` is the frame folder `<video>/` in `train_300k/chunk_*.tar.gz`"),
    "physgame": ("PhysGame/PhysGame-40K", "e8fbe23b2c8ae598b9ae983d6cdaeaf32ac256a5",
                 "`physgame/PhysInstruct/<file>.mp4` is `PhysInstruct/<file>.mp4` in the zip archive split into "
                 "`PhysInstruct_part_*` (concatenate the parts)"),
    "cambrian": ("nyu-visionx/Cambrian-S-3M", "4b3baf755096a798f4ad497a9796420ce9efb9dd",
                 "`cambrian/<path>` is the sample's video path `<path>` (`<source>/...`) after unpacking the "
                 "`<source>_*.tar.zst` archives with the dataset's `decompress.sh`"),
}
SOURCE_NAMES = {
    "vsi590k": "VSI-590K", "vlm3r_vsi": "VLM-3R (VSI-Bench-style)", "vlm3r_vsti": "VLM-3R (VSTI-Bench)",
    "rc": "DK-VLM route chains (RC)", "spar": "SPAR-7M", "mindcube": "MindCube", "llava_hound": "LLaVA-Hound",
    "physgame": "PhysGame PhysInstruct", "cambrian": "Cambrian-S-3M",
}


def row(s):
    media = s["media"] if isinstance(s["media"], list) else [s["media"]]
    m = {p.split("/")[0] for p in media}
    assert len(m) == 1 and m <= set(MEDIA), (s["id"], m)
    src, rev, lic = QUESTIONS[s["source"]]
    mrepo, mrev, _ = MEDIA[m.pop()]
    return {"id": s["id"], "source": s["source"], "task": str(s["task"]), "question": s["question"], "answer": s["answer"],
            "media": media, "media_type": "images" if isinstance(s["media"], list) else "video",
            "frames": s.get("frames"), "repeat": s["id"].endswith("-rep"),
            "question_dataset": src, "question_revision": rev, "license": lic,
            "media_dataset": mrepo, "media_revision": mrev}


SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("task", pa.string()), ("question", pa.string()),
                    ("answer", pa.string()), ("media", pa.list_(pa.string())), ("media_type", pa.string()),
                    ("frames", pa.int32()), ("repeat", pa.bool_()), ("question_dataset", pa.string()),
                    ("question_revision", pa.string()), ("license", pa.string()), ("media_dataset", pa.string()),
                    ("media_revision", pa.string())])


def table_md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def readme(rows):
    n = len(rows)
    by_src = Counter(r["source"] for r in rows)
    tasks = {k: Counter(r["task"] for r in rows if r["source"] == k) for k in by_src}
    src_rows = [(SOURCE_NAMES[k], f"[{QUESTIONS[k][0]}](https://huggingface.co/datasets/{QUESTIONS[k][0]})",
                 QUESTIONS[k][2], f"{c:,}", len(tasks[k])) for k, c in by_src.most_common()]
    media_rows = [(f"`{k}/`", f"[{v[0]}](https://huggingface.co/datasets/{v[0]}) (`{v[1][:8]}`)", v[2])
                  for k, v in MEDIA.items()]
    reps = sum(r["repeat"] for r in rows)
    return f"""---
license:
- apache-2.0
- mit
pretty_name: SpaceTimeVLM-500K
task_categories:
- video-text-to-text
- visual-question-answering
language:
- en
size_categories:
- 100K<n<1M
tags:
- spatial-reasoning
- 3d
- video
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
---

# SpaceTimeVLM-500K

The {n:,} question-answer pairs that the [SpaceTimeVLM models](https://huggingface.co/collections/DarioVajda/spacetimevlm)
were fine-tuned on, as text: every question and answer exactly as the models saw them in training, with a pointer to
the video or images it is about. **The videos and images are not included**; they come from the source datasets below,
under their own terms.

```python
from datasets import load_dataset

ds = load_dataset("{REPO}", split="train")
print(ds[0]["question"], "->", ds[0]["answer"], ds[0]["media"])
```

## Sources

| Questions from | Dataset | License | Questions | Task types |
|---|---|---|---:|---:|
""" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in src_rows) + f"""

The mix is spatial video understanding (VSI-590K, VLM-3R, SPAR-7M, MindCube, and the DK-VLM route chains, which ask
for headings and turns along a path through the room) plus general video question answering (LLaVA-Hound, PhysGame,
Cambrian-S-3M). The rooms of VSI-Bench's test set are excluded. {reps:,} route-chain questions on videos appear twice
(`repeat` is true for the second copy, whose id ends in `-rep`), as in training.

## Fields

- `id`, `source` (the question's source, as in the table above), `task` (its question type in that source);
- `question`, `answer`: the training text. Video questions start with "These are frames of a video."; multiple-choice
  questions list their options and end with the answer instruction. The media go before the question, except in
  the SPAR questions that label their images inline (`Frame-0: <image>`, `Frame-1: <image>`, ...), where each
  `<image>` is replaced by that image;
- `media`: the video (one path) or the images (a list of paths), `media_type` (`video` or `images`), and `frames`: for
  questions that name frames ("between frame 23 and frame 28 of 32"), the number of frames the video was sampled to,
  uniformly;
- `question_dataset`, `question_revision`, `license`: where the question comes from, and its license;
- `media_dataset`, `media_revision`: the Hugging Face dataset (and the revision) the media were downloaded from.

## Finding the media

Each media path starts with a folder that names its source; inside the source dataset (at the revision given) it is:

""" + table_md(["Path", "Media from", "Where"], media_rows) + f"""

## License

The questions and answers keep their sources' licenses (the `license` field): Apache 2.0 (VSI-590K, VLM-3R,
LLaVA-Hound, PhysGame, Cambrian-S-3M) or MIT (SPAR-7M, MindCube, DK-VLM route chains). The videos and images are not
part of this dataset; many come from datasets with their own terms of use (for example ScanNet, ScanNet++,
ARKitScenes, Matterport3D, and the video datasets collected in Cambrian-S-3M), which apply when you download them.
Please cite the source datasets when you use their data.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--upload", type=Path, help="upload this exported folder instead")
    args = ap.parse_args()
    if args.upload:
        return upload(args.upload)
    rows = [row(json.loads(l)) for l in open(MIX)]
    assert len(rows) == 500_000 and len({r["id"] for r in rows}) == len(rows)
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), args.out / "data" / "train-00000-of-00001.parquet",
                   compression="zstd", row_group_size=20_000)
    (args.out / "README.md").write_text(readme(rows))
    print(json.dumps({"rows": len(rows), "by_source": Counter(r["source"] for r in rows),
                      "media_dataset": Counter(r["media_dataset"] for r in rows),
                      "repeat": sum(r["repeat"] for r in rows)}), flush=True)



def upload(folder):
    """Upload <folder> as a private dataset repo (an existing one keeps its visibility), add it to the collection,
    then load it back from the Hub and compare it with the local file.

      HF_TOKEN=... python -m mvp.release.dataset --upload data/release/SpaceTimeVLM-500K
    """
    from huggingface_hub import HfApi
    from mvp.release.upload import OWNER, collection_slug
    api = HfApi()
    assert api.whoami()["name"] == OWNER
    if not api.repo_exists(REPO, repo_type="dataset"):
        api.create_repo(REPO, repo_type="dataset", private=True)
    api.upload_folder(repo_id=REPO, folder_path=str(folder), repo_type="dataset", commit_message="Add SpaceTimeVLM-500K",
                      ignore_patterns=[".cache/*"])
    slug = collection_slug(api)
    if REPO not in {i.item_id for i in api.get_collection(slug).items}:
        api.add_collection_item(slug, item_id=REPO, item_type="dataset")
    import datasets
    hub = datasets.load_dataset(REPO, split="train", cache_dir=str(folder.parent / ".hf_datasets_check"))
    local = pq.read_table(folder / "data" / "train-00000-of-00001.parquet")
    info = api.dataset_info(REPO)
    res = {"repo": REPO, "private": info.private, "sha": info.sha, "rows": len(hub),
           "equal": hub.data.table.select(local.column_names).equals(local) if len(hub) == len(local) else False,
           "in_collection": REPO in {i.item_id for i in api.get_collection(slug).items}}
    print(json.dumps(res), flush=True)
    assert res["equal"] and res["in_collection"], res


if __name__ == "__main__":
    main()
