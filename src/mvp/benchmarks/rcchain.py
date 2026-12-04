"""DK-VLM's RC chain evaluation (arXiv 2610.22356, Appendix A.8, Table 4), rebuilt on our data: data, prompts, metrics.

DK-VLM did not release its evaluation set, so `build` makes one with the paper's procedure from the released RC data
(HITshan/DK-VLM-RCdata, the same chains our mixes sample their RC questions from):
  * four target types: SPAR local yaw increments (rc_spar_delta) and cumulative headings (rc_spar_heading), VSI turn
    angles (rc_composition_angle) and discrete actions (rc_composition_action, straight/right/back/left), the VSI types
    on videos only (the hypersim image rows have no media here);
  * chain lengths 2, 3 and 4; every training mix has the 2- and 3-step chains only, so 4 steps are unseen;
  * up to 80 questions per type and length, picked round-robin over groups: SPAR by source x the 30-degree bin of the
    largest folded turn of the chain (min(t, 360 - t) of each step's turn), VSI angles by that bin, actions by their
    full action sequence;
  * no overlap with training samples (the paper's criterion), as far apart as possible: first questions on rooms that
    are in none of our training mixes (sft_500k, ext_450k, ext_500k: VSI-Bench and dev rooms, and the ablation's RL
    rooms); where a cell has fewer than 80 of those, then questions on media (video or image tuple) that no training
    mix uses; then questions that are in no training mix, on trained media (in practice: 4-step chains on training
    videos). Each question records which ("split": room / media / question). Every mix has all the 2- and 3-step
    video chains of its rooms, so those come from held-out rooms only and some cells have fewer than 80.
Metrics: a step is correct if its circular difference from the target is at most 10 degrees (actions: exact label);
Answers are read as the first JSON array, else the numbers (or action words) in the text, in order (see parse).
Progress = 100 k / n for the first k correct steps of an n-step target; Chain Acc = 100 if the prediction has n steps,
all correct. Both are pooled over the four types per chain length, as in the paper.

  python -m mvp.benchmarks.rcchain build   # Slurm CPU job: data/rcchain/eval.jsonl and stats.json
  python -m mvp.eval.bench --bench rcchain --fusion-ckpt ... --out ...
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict

from mvp.paths import DATA, TRAIN_MEDIA

OUT = DATA / "rcchain"
EVAL = OUT / "eval.jsonl"
MIXES = ["sft_500k", "ext_450k", "ext_500k"]
PER_CELL = 80
LENGTHS = (2, 3, 4)
TOL = 10
MAX_NEW_TOKENS = 64
NFRAMES = 32
TYPES = {"rc_spar_delta": "spar_delta", "rc_spar_heading": "spar_heading", "rc_composition_angle": "vsi_angle",
         "rc_composition_action": "vsi_action"}


# ---- building the evaluation set ----

def turns(qtype, answer):
    """Each step's turn in degrees (clockwise), for the angle bin; headings are cumulative, so their differences."""
    a = [float(x) for x in answer]
    if qtype == "rc_spar_heading":
        a = [h - p for h, p in zip(a, [0.0] + a[:-1])]
    return [x % 360 for x in a]


def group_of(qtype, media, answer):
    if qtype == "rc_composition_action":
        return tuple(answer)
    folded = max(min(t, 360 - t) for t in turns(qtype, answer))
    b = min(int(folded // 30), 5)
    return (media[0].split("/")[1], b) if qtype.startswith("rc_spar") else b


def round_robin(cands, n, rng):
    groups = defaultdict(list)
    for c in cands:
        groups[c["group"]].append(c)
    order = sorted(groups, key=str)
    for g in order:
        rng.shuffle(groups[g])
    out = []
    while len(out) < n and any(groups.values()):
        for g in order:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


def build():
    from mvp.train.mix import RC, clean, room_of
    from mvp.train.prep_vsi590k import MANIFEST, media_path
    rooms, media, questions = set(), set(), set()
    for m in MIXES:
        for s in map(json.loads, open(DATA / "mix" / f"{m}.jsonl")):
            key = json.dumps(s["media"]) if isinstance(s["media"], list) else s["media"]
            rooms.add(s["room"])
            media.add(key)
            questions.add((key, s["question"]))
    ok = {p for p, r in json.loads(MANIFEST.read_text()).items() if r["ok"]}
    print(f"training: {len(rooms)} rooms, {len(media)} media", flush=True)

    cands, seen = defaultdict(list), set()
    rows = [("vsi", i, r) for i, r in enumerate(map(json.loads, open(RC / "rc_vsi_sft_all_2to4.jsonl")))]
    for part in (1, 2):
        rows += [(f"spar{part}", i, r) for i, r in
                 enumerate(map(json.loads, open(RC / f"rc_spar_sft_all_2to4.part{part}.jsonl")))]
    for src, i, r in rows:
        if src == "vsi" and "video" not in r:
            continue
        q, a = r["conversations"][0]["value"], r["conversations"][1]["value"]
        answer = json.loads(a)
        m = media_path(r["video"]) if src == "vsi" else r["images"]
        key = m if src == "vsi" else json.dumps(m)
        if (key, q) in seen:
            continue
        seen.add((key, q))
        room = room_of(m)
        split = ("room" if room not in rooms else "media" if key not in media else
                 "question" if (key, clean(q)) not in questions else None)
        if split is None:
            continue
        if src == "vsi" and m not in ok:
            continue
        cands[(r["question_type"], len(answer))].append(
            {"id": f"rc_{src}-{i}", "task": TYPES[r["question_type"]], "steps": len(answer), "media": m,
             "question": clean(q), "answer": a, "room": room, "split": split,
             "group": group_of(r["question_type"], m, answer)})
    del rows

    out, stats = [], {}
    for qt in TYPES:
        for n in LENGTHS:
            rng = random.Random(f"rcchain-{qt}-{n}")
            pool = sorted(cands[(qt, n)], key=lambda c: c["id"])
            room = [c for c in pool if c["split"] == "room"]
            if qt.startswith("rc_spar"):  # images must be on disk (SPAR's rooms are only partly downloaded)
                room = [c for c in room if all((TRAIN_MEDIA / p).exists() for p in c["media"])]
            got = round_robin(room, PER_CELL, rng)
            for tier in ("media", "question"):
                if len(got) < PER_CELL:
                    rest = [c for c in pool if c["split"] == tier]
                    if qt.startswith("rc_spar"):
                        rng.shuffle(rest)
                        rest = [c for c in rest[:20 * PER_CELL] if all((TRAIN_MEDIA / p).exists() for p in c["media"])]
                    got += round_robin(rest, PER_CELL - len(got), rng)
            out += got
            stats[f"{TYPES[qt]}_{n}"] = {"candidates_room": len(room), **{f"candidates_{t}": sum(
                                         c["split"] == t for c in pool) for t in ("media", "question")},
                                         "selected": len(got),
                                         "selected_by_split": dict(Counter(c["split"] for c in got)),
                                         "groups": len({str(c["group"]) for c in got})}
            print(TYPES[qt], n, stats[f"{TYPES[qt]}_{n}"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(EVAL, "w") as f:
        for c in out:
            c["group"] = str(c["group"])
            f.write(json.dumps(c) + "\n")
    stats["total"] = dict(Counter(c["steps"] for c in out))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["total"]))


# ---- the benchmark interface of mvp.eval.bench ----

def load():
    docs = []
    for d in map(json.loads, open(EVAL)):
        d["task"] = f"{d['task']}_{d['steps']}"
        if isinstance(d["media"], list):
            d["image_paths"] = [str(TRAIN_MEDIA / p) for p in d["media"]]
        else:
            d["video"] = str(TRAIN_MEDIA / d["media"])
        d["prompt"] = d["question"]
        docs.append(d)
    return docs


def group_key(doc):
    return doc.get("video") or json.dumps(doc["image_paths"])


def images(doc):
    from PIL import Image
    return [Image.open(p).convert("RGB") for p in doc["image_paths"]]


ACTIONS = r"\b(straight|right|back|left)\b"


def parse(pred, actions=False):
    """The first JSON array in the prediction (the training answer format); without one, the action words (actions)
    or numbers in the text, in order (a model never trained on chains answers e.g. "30"); None if there are none.
    The paper gives no parsing rule, but its model without RC scores above zero, so it must read such answers."""
    pred = str(pred)
    m = re.search(r"\[[^\[\]]*\]", pred)
    if m:
        try:
            out = json.loads(m.group(0))
        except json.JSONDecodeError:
            out = [x.strip().strip("'\"") for x in m.group(0)[1:-1].split(",") if x.strip()]
        if isinstance(out, list):
            return out
    out = re.findall(ACTIONS, pred.lower()) if actions else re.findall(r"-?\d+(?:\.\d+)?", pred)
    return out or None


def parsed_kind(pred):
    return "array" if re.search(r"\[[^\[\]]*\]", str(pred)) else "text"


def step_ok(p, t):
    if isinstance(t, str):
        return isinstance(p, str) and p.strip().lower() == t.lower()
    try:
        d = abs(float(p) - float(t)) % 360
    except (TypeError, ValueError):
        return False
    return min(d, 360 - d) <= TOL


def progress_chain(doc, pred):
    target = json.loads(doc["answer"])
    p = parse(pred, actions=isinstance(target[0], str)) or []
    k = 0
    while k < len(target) and k < len(p) and step_ok(p[k], target[k]):
        k += 1
    return 100 * k / len(target), 100.0 * (len(p) == len(target) and k == len(target))


def score(doc, pred):
    return progress_chain(doc, pred)[1] / 100


def summarize(df):
    pc = [progress_chain(d, d["prediction"]) for d in df.to_dict("records")]
    df = df.assign(progress=[x[0] for x in pc], chain=[x[1] for x in pc],
                   array=[parsed_kind(p) == "array" for p in df["prediction"]])
    out = {}
    for n, g in df.groupby("steps"):
        out[f"progress_{n}"], out[f"chain_acc_{n}"] = float(g["progress"].mean()), float(g["chain"].mean())
    for t, g in df.groupby("task"):
        out[f"{t}_progress"], out[f"{t}_chain_acc"] = float(g["progress"].mean()), float(g["chain"].mean())
    out["overall"] = float(df["chain"].mean())
    out["array_pct"] = 100 * float(df["array"].mean())  # answers in the JSON array format
    return out


if __name__ == "__main__":
    assert sys.argv[1:] == ["build"], __doc__
    build()
