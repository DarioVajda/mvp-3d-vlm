"""CV-Bench (nyu-visionx/CV-Bench: 2,638 single-image questions, 2D count / relation from ADE20K and COCO, 3D depth /
distance from Omni3D) data, prompts and metrics.

Prompt and scoring follow GeoThinker's lmms-eval task (tasks/CV_Bench), whose settings DK-VLM uses: the image, then
"These are frames of a video.\n{question}\nOptions:\nA. ...\nB. ...\nAnswer with the option's letter from the given
choices directly." (the task's empty pre-prompt falls back to the video sentence, also for images; SpatialStack's and
VG-LLM's cvbench tasks do the same); at most 16 new tokens; the first word of the prediction (trailing "." stripped)
must equal the answer letter, case-insensitively. Overall = mean of the 2D and 3D accuracies (GeoThinker);
"cambrian_overall" is Cambrian-1's official score (2D = mean of ADE20K and COCO, then the mean with 3D).
"""
import io
import string

from PIL import Image

from mvp.benchmarks.vsibench import fuzzy_matching

REPO = "nyu-visionx/CV-Bench"
MAX_NEW_TOKENS = 16
PRE = "These are frames of a video."
POST = "Answer with the option's letter from the given choices directly."


def load():
    import pandas as pd
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", local_files_only=True, allow_patterns=["*.parquet"])
    docs = []
    for split in ("2d", "3d"):
        for r in pd.read_parquet(f"{root}/test_{split}.parquet").to_dict("records"):
            options = "Options:\n" + "\n".join(f"{string.ascii_uppercase[i]}. {c}" for i, c in enumerate(r["choices"]))
            docs.append({"id": f"{r['type']}_{r['idx']}", "task": r["task"], "type": r["type"], "source": r["source"],
                         "image_bytes": r["image"]["bytes"], "prompt": "\n".join([PRE, r["question"], options, POST]),
                         "question": r["question"], "answer": r["answer"].strip("()")})
    return docs


def images(doc):
    return [Image.open(io.BytesIO(doc["image_bytes"])).convert("RGB")]


def score(doc, pred):
    return float(fuzzy_matching(str(pred).strip()).lower() == doc["answer"].lower())


def summarize(df):
    by_type = {k: 100 * float(v) for k, v in df.groupby("type")["score"].mean().items()}
    by_source = df.groupby("source")["score"].mean()
    out = {"overall": sum(by_type.values()) / len(by_type), **by_type}
    if {"ADE20K", "COCO", "Omni3D"} <= set(by_source.index):
        out["cambrian_overall"] = 100 * float(((by_source["ADE20K"] + by_source["COCO"]) / 2 + by_source["Omni3D"]) / 2)
    out.update({k: 100 * float(v) for k, v in df.groupby("task")["score"].mean().items()})
    return out
