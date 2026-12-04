"""ViewSpatial-Bench (lidingm/ViewSpatial-Bench)."""
import json

from PIL import Image

from mvp.benchmarks.vsibench import fuzzy_matching
from mvp.paths import BENCH_MEDIA

REPO = "lidingm/ViewSpatial-Bench"
MAX_NEW_TOKENS = 16
PRE = "These are frames of a video."
POST = "Answer with the option's letter from the given choices directly."
ROOT = BENCH_MEDIA / "viewspatial"  # scannetv2_val/ and val2017/ (slurm/setup/download_eval_benchmarks.sh)


def load():
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", local_files_only=True, allow_patterns=["*.json"])
    docs = []
    for i, r in enumerate(json.load(open(f"{root}/ViewSpatial-Bench.json"))):
        docs.append({"id": i, "task": r["question_type"],
                     "image_paths": [p.removeprefix("ViewSpatial-Bench/") for p in r["image_path"]],
                     "prompt": "\n".join([PRE, r["question"], "Options:\n" + r["choices"].strip(), POST]),
                     "question": r["question"], "answer": r["answer"].split(".")[0].strip()})
    return docs


def images(doc):
    return [Image.open(ROOT / p).convert("RGB") for p in doc["image_paths"]]


def score(doc, pred):
    return float(fuzzy_matching(str(pred).strip()).lower() == doc["answer"].lower())


def summarize(df):
    per_type = {k: 100 * float(v) for k, v in df.groupby("task")["score"].mean().items()}
    person = [v for k, v in per_type.items() if k.startswith("Person")]
    return {"overall": sum(per_type.values()) / len(per_type), "micro_overall": 100 * float(df["score"].mean()),
            **({"person": sum(person) / len(person)} if person else {}), **per_type}
