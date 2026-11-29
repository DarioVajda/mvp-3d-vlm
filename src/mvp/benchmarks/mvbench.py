"""MVBench (OpenGVLab/MVBench: 20 video tasks of 200 questions) data, prompts and metrics.

Fine-grained pose is left out: its NTU RGB+D videos are not in the repo (nturgbd.zip was removed; NTU needs a licence
request), so we report the other 19 tasks (3,800 questions). Videos and frame folders are where the official
MVBench evaluation expects them (its data_list), unpacked to data/bench_media/mvbench/ (data0613/ holds a few
replacement clips, used when a file is missing from the main folder). The tasks on Charades (STAR), STA and TVQA give
a start/end time; as in the official evaluation, only that segment is sampled (TVQA is a folder of frames at 3 fps).
32 frames spaced uniformly over the video or segment (np.linspace, like our other video benchmarks; DK-VLM uses up to
32 frames for MVBench).

Prompt (lmms-eval mvbench): "Question:{question}\nOption:\n(A) ...\n(B) ...\nOnly give the best option.\n", at most
16 new tokens; options in the order given. The answer letter is the prediction's leading "A"/"(A)" (else the first
"(X)" in it), a simplification of lmms-eval's parser that agrees on answers that start with the option. Overall = mean
over questions (lmms-eval weights tasks by size; all have 200 questions, so it equals the mean of the task scores).
"""
import json
import re

import numpy as np
from PIL import Image

from mvp.paths import BENCH_MEDIA

REPO = "OpenGVLab/MVBench"
MAX_NEW_TOKENS = 16
NFRAMES = 32
POST = "Only give the best option.\n"
ROOT = BENCH_MEDIA / "mvbench"
# task -> (folder, uses start/end), from the official evaluation's data_list
TASKS = {
    "action_sequence": ("star/Charades_v1_480", True),
    "action_prediction": ("star/Charades_v1_480", True),
    "action_antonym": ("ssv2_video", False),
    "fine_grained_action": ("Moments_in_Time_Raw/videos", False),
    "unexpected_action": ("FunQA_test/test", False),
    "object_existence": ("clevrer/video_validation", False),
    "object_interaction": ("star/Charades_v1_480", True),
    "object_shuffle": ("perception/videos", False),
    "moving_direction": ("clevrer/video_validation", False),
    "action_localization": ("sta/sta_video", True),
    "scene_transition": ("scene_qa/video", False),
    "action_count": ("perception/videos", False),
    "moving_count": ("clevrer/video_validation", False),
    "moving_attribute": ("clevrer/video_validation", False),
    "state_change": ("perception/videos", False),
    "character_order": ("perception/videos", False),
    "egocentric_navigation": ("vlnqa", False),
    "episodic_reasoning": ("tvqa/frames_fps3_hq", True),
    "counterfactual_inference": ("clevrer/video_validation", False),
}
LEADING = re.compile(r"^\(?([A-E])\b")
PAREN = re.compile(r"\(([A-E])\)")


def video_path(folder, name):
    p = ROOT / folder / name
    alt = ROOT / "data0613" / folder / name
    return p if p.exists() or not alt.exists() else alt


def load():
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", local_files_only=True, allow_patterns=["json/*.json"])
    docs = []
    for task, (folder, bounded) in TASKS.items():
        for i, r in enumerate(json.load(open(f"{root}/json/{task}.json"))):
            options = "".join(f"({chr(65 + j)}) {c}\n" for j, c in enumerate(r["candidates"]))
            docs.append({"id": f"{task}_{i}", "task": task, "video": str(video_path(folder, r["video"])),
                         "start": r["start"] if bounded else None, "end": r["end"] if bounded else None,
                         "fps": r.get("fps", 3), "prompt": "Question:" + r["question"] + "\nOption:\n" + options + POST,
                         "question": r["question"], "answer": chr(65 + r["candidates"].index(r["answer"]))})
    return docs


def group_key(doc):
    return (doc["video"], doc["start"], doc["end"])


def span(n, fps, start, end, first=0):
    """NFRAMES indices spaced uniformly over the frames of [start, end] seconds (clipped to [first, n - 1 + first])."""
    lo = max(first, round(start * fps))
    hi = min(round(end * fps), n - 1 + first)
    hi = max(hi, lo)
    return np.linspace(lo, hi, NFRAMES).round().astype(int) if hi - lo + 1 > NFRAMES else np.arange(lo, hi + 1)


def frames(doc):
    from mvp.fusion.inputs import media_frames
    import pathlib
    path = pathlib.Path(doc["video"])
    if doc["start"] is None:
        return media_frames(path, NFRAMES)[0]
    if path.is_dir():  # TVQA: 00001.jpg, ... at doc["fps"]
        n = len([p for p in path.iterdir() if p.suffix == ".jpg"])
        return [Image.open(path / f"{i:05d}.jpg").convert("RGB")
                for i in span(n, doc["fps"], doc["start"], doc["end"], first=1)]
    from decord import VideoReader, cpu
    vr = VideoReader(str(path), ctx=cpu(0))
    idx = span(len(vr), vr.get_avg_fps(), doc["start"], doc["end"])
    return [Image.fromarray(f) for f in vr.get_batch(idx.tolist()).asnumpy()]


def extract_choice(pred):
    s = str(pred).strip()
    m = LEADING.match(s) or PAREN.search(s)
    return m[1] if m else None


def score(doc, pred):
    return float(extract_choice(pred) == doc["answer"])


def summarize(df):
    out = {"overall": 100 * float(df["score"].mean())}
    out.update({k: 100 * float(v) for k, v in df.groupby("task")["score"].mean().items()})
    return out
