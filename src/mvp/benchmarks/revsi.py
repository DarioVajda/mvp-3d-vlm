"""ReVSI-32 (3dlg-hcvc/ReVSI, 32_frame config)."""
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
