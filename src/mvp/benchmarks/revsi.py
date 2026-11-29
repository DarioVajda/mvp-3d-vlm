"""ReVSI-32 (3dlg-hcvc/ReVSI, 32_frame config: 6,158 questions on 32-frame videos of 5 scene datasets) data, prompts
and metrics.

Official protocol (lmms-eval task revsi): the question's own 32-frame video (video.zip: 32_frame/<scene_id>.mp4, all
of its frames), then "These are frames of a video.\n{question}\nOptions:\n{options}\nAnswer with the option's letter
from the given choices directly." (multiple choice) or "...\n{question}\nAnswer the question using a single integer or
decimal number." (numeric); at most 16 new tokens. The answer is the first word of the prediction (trailing "."
stripped): multiple choice by case-insensitive exact match, numbers by mean relative accuracy (thresholds .50:.05:.95).
Overall = mean of the 7 task groups (counting, abs. distance, object size, room size, rel. distance, rel. direction,
route plan), each sub-typed group the mean of its sub-types, as DK-VLM's ReVSI table reports it (its overall is the
mean of its 7 columns). The lmms-eval aggregate averages per-type and group scores together; we also write it
("upstream_overall").
"""
import numpy as np

from mvp.benchmarks.vsibench import exact_match, fuzzy_matching, mean_relative_accuracy
from mvp.paths import BENCH_MEDIA

REPO = "3dlg-hcvc/ReVSI"
MAX_NEW_TOKENS = 16
NFRAMES = 32
PRE = "These are frames of a video."
MCA_POST = "Answer with the option's letter from the given choices directly."
NA_POST = "Answer the question using a single integer or decimal number."
GROUPS = {
    "counting": ["object_counting_single", "object_counting_multiple"],
    "abs_distance": ["object_abs_distance"],
    "obj_size": ["object_size_estimation"],
    "room_size": ["room_size_estimation_single", "room_size_estimation_multiple"],
    "rel_distance": ["object_rel_distance_closest", "object_rel_distance_farthest"],
    "rel_direction": [f"object_rel_direction_{d}_{h}" for d in ("forward", "backward") for h in ("easy", "hard")],
    "route_plan": ["route_planning"],
}
NUMERIC = {"object_counting_single", "object_counting_multiple", "object_abs_distance", "object_size_estimation",
           "room_size_estimation_single", "room_size_estimation_multiple"}


def load():
    import pandas as pd
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", local_files_only=True, allow_patterns=["32_frame/*.parquet"])
    df = pd.read_parquet(f"{root}/32_frame/test-00000-of-00001.parquet")
    docs = []
    for r in df.to_dict("records"):
        if r["question_type"] in NUMERIC:
            prompt = PRE + "\n" + r["question"] + "\n" + NA_POST
        else:
            prompt = PRE + "\n" + r["question"] + "\nOptions:\n" + "\n".join(r["options"]) + "\n" + MCA_POST
        docs.append({"id": int(r["id"]), "task": r["question_type"], "dataset": r["dataset"],
                     "video": str(BENCH_MEDIA / "revsi" / "32_frame" / f"{r['scene_id']}.mp4"),
                     "prompt": prompt, "question": r["question"], "answer": r["ground_truth"]})
    return docs


def score(doc, pred):
    p = fuzzy_matching(str(pred).strip())
    if doc["task"] not in NUMERIC:
        return exact_match(p, doc["answer"])
    try:
        return float(mean_relative_accuracy(float(p), float(doc["answer"])))
    except (ValueError, ZeroDivisionError):
        return 0.0


def summarize(df):
    per_type = {k: 100 * float(v) for k, v in df.groupby("task")["score"].mean().items()}
    groups = {g: float(np.mean([per_type[t] for t in ts if t in per_type])) for g, ts in GROUPS.items()
              if any(t in per_type for t in ts)}
    composite = {g: v for g, v in groups.items() if len(GROUPS[g]) > 1}
    return {"overall": float(np.mean(list(groups.values()))), **groups,
            "upstream_overall": float(np.mean(list(per_type.values()) + list(composite.values()))), **per_type}
