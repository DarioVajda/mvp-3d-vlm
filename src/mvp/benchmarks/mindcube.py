"""MindCube-Tiny (MindCube_tinybench.jsonl)."""
import json

from PIL import Image

from mvp.benchmarks.mmsibench import extract_choice
from mvp.paths import TRAIN_MEDIA

ROOT = TRAIN_MEDIA / "mindcube" / "data"
MAX_NEW_TOKENS = 16
POST = "Answer with the option's letter from the given choices directly."


def load():
    return [{"id": d["id"], "task": d["id"].split("_")[0], "type": d["type"], "image_paths": d["images"],
             "prompt": d["question"].strip() + "\n" + POST, "question": d["question"], "answer": d["gt_answer"]}
            for d in map(json.loads, open(ROOT / "raw" / "MindCube_tinybench.jsonl"))]


def images(doc):
    return [Image.open(ROOT / p).convert("RGB") for p in doc["image_paths"]]


def score(doc, pred):
    return float(extract_choice(pred) == doc["answer"])


def summarize(df):
    out = {"overall": 100 * float(df["score"].mean())}
    out.update({k: 100 * float(v) for k, v in df.groupby("task")["score"].mean().items()})
    return out
