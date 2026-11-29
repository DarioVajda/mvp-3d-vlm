"""SITE-Bench (franky-veteran/SITE-Bench: 8,068 multiple-choice questions, 4,449 on single images or image sets and
3,619 on videos, gathered from 30-odd existing benchmarks, in 6 spatial categories) data, prompts and metrics.

Prompt and scoring follow GeoThinker's lmms-eval task (tasks/SITE), whose settings DK-VLM uses: the images (or 32
uniform frames of the video, as for the other video benchmarks), then "These are frames of a video.\n{question}\n
Options:\nA. ...\nB. ...\nAnswer with the option's letter from the given choices directly." (options that are images
appear as "<image>", the images in the order given); at most 16 new tokens; the first word of the prediction
(trailing "." stripped) must equal the answer letter, case-insensitively. Overall = SITE's official chance-adjusted
accuracy over all questions, 100 * sum(acc - 1/K) / sum(1 - 1/K) with K options (SITE-Bench eval_scripts/aggregate.py;
GeoThinker's SITE_CAA); "category_mean" = mean raw accuracy of the 6 categories (GeoThinker's SITE_score).
1,121 of the video questions are on VSI-Bench videos.
"""
import json
import pathlib
import string

from PIL import Image

from mvp.benchmarks.vsibench import fuzzy_matching
from mvp.paths import BENCH_MEDIA

REPO = "franky-veteran/SITE-Bench"
MAX_NEW_TOKENS = 16
NFRAMES = 32
PRE = "These are frames of a video."
POST = "Answer with the option's letter from the given choices directly."
ROOT = BENCH_MEDIA / "site"  # data/<source benchmark>/... (slurm/download_eval_benchmarks.sh)
VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".avi", ".mov", ".gif")


def load():
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", local_files_only=True, allow_patterns=["*.json"])
    docs = []
    for split in ("image", "video"):
        for i, r in enumerate(json.load(open(f"{root}/{split}_test.json"))):
            options = "Options:\n" + "\n".join(f"{string.ascii_uppercase[j]}. {o}" for j, o in enumerate(r["options"]))
            docs.append({"id": f"{split}_{i}", "task": r["category"], "split": split, "dataset": r["dataset"],
                         "image_paths": r["visual"], "n_options": len(r["options"]),
                         "prompt": "\n".join([PRE, r["question"], options, POST]),
                         "question": r["question"], "answer": r["answer"]})
    return docs


def group_key(doc):  # questions on the same images or video share one decode
    return tuple(doc["image_paths"])


def frames(doc):
    from mvp.fusion.inputs import media_frames
    paths = [ROOT / p for p in doc["image_paths"]]
    if len(paths) == 1 and (paths[0].is_dir() or paths[0].suffix.lower() in VIDEO_SUFFIXES):
        return media_frames(paths[0], NFRAMES)[0]
    return [Image.open(p).convert("RGB") for p in paths]


def score(doc, pred):
    return float(fuzzy_matching(str(pred).strip()).lower() == doc["answer"].lower())


def summarize(df):
    chance = 1 / df["n_options"]
    caa = 100 * float((df["score"] - chance).sum() / (1 - chance).sum())
    per_cat = {k: 100 * float(v) for k, v in df.groupby("task")["score"].mean().items()}
    out = {"overall": caa, "category_mean": sum(per_cat.values()) / len(per_cat),
           "accuracy": 100 * float(df["score"].mean())}
    for split, d in df.groupby("split"):
        c = 1 / d["n_options"]
        out[f"{split}_caa"] = 100 * float((d["score"] - c).sum() / (1 - c).sum())
    return {**out, **per_cat}
