"""Fixed inputs of the forward-only study (fusion_conditions.py), written before any model runs. No GPU, no model.

  donors.json       for every video of the question sample, three donor videos whose VGGT geometry replaces its own
  pairs.json        the anchor/facing swap pairs among the relative-direction questions
  pairs_sheet.csv   the same pairs with both questions in full, for checking by hand (columns exclude, note)

Donors. Eligible for a source video: the videos with a relative-direction question in VSI-Bench (--pool), of the same
dataset, of another scene (patch_both.scene: two visits of one ScanNet room are one scene), with the same number of
sampled frames and the same frame size (the frame size fixes the token grid; fusion_conditions.py asserts that the
grids are equal before a donor is used). One generator, numpy default_rng(--seed), goes through the sources in sorted
order of their paths: it draws three eligible scenes uniformly without replacement, then, for each drawn scene in
turn, one of its eligible videos uniformly if it has several. A source with fewer than three eligible scenes is listed
under "flagged" and gets the scenes it has. The mapping belongs to the video: every question about it and every model
use the same donors.

Pairs. Two questions form a pair when they are about the same video, have the same question type (difficulty) and
the same target object, the anchor and the facing object exchanged, and different answer texts. Kept: the pairs with
at least one question in the sample.

  python -m mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects --out results/explainability/forward_conditions
"""
import argparse, csv, json, os, re, sys
sys.path.insert(0, "src")
import cv2
import numpy as np
from mvp.benchmarks.vsibench import load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample, scene
from mvp.mechanistic_interpretability.activation_patching.patch_text import TYPES

OBJECTS = re.compile(r"standing by the (.+?) and facing the (.+?), is the (.+?) to ")
FRAMES = 32


def video_shape(path):
    """(sampled frames, height, width) of a video, as uniform_frames(path, FRAMES) would return them."""
    cap = cv2.VideoCapture(path)
    n, h, w = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    assert n > 0 and h > 0 and w > 0, path
    return min(n, FRAMES), h, w


def donors(sources, pool, dataset, seed, k=3):
    """{source: [k donor videos]}, and the sources with fewer than k eligible scenes."""
    shape = {v: video_shape(v) for v in sorted(set(sources) | set(pool))}
    rng = np.random.default_rng(seed)
    out, flagged = {}, {}
    for src in sorted(sources):
        by_scene = {}
        for v in sorted(pool):
            if dataset[v] == dataset[src] and scene(v) != scene(src) and shape[v] == shape[src]:
                by_scene.setdefault(scene(v), []).append(v)
        scenes = sorted(by_scene)
        if len(scenes) < k:
            flagged[src] = len(scenes)
        drawn = [scenes[i] for i in rng.choice(len(scenes), size=min(k, len(scenes)), replace=False)]
        out[src] = [by_scene[s][int(rng.integers(len(by_scene[s])))] if len(by_scene[s]) > 1 else by_scene[s][0] for s in drawn]
        assert len(set(out[src])) == len(out[src]) and src not in out[src]
    return out, flagged, shape


def answer_text(doc):
    """The text of the correct option, without its letter."""
    letter = str(doc["ground_truth"]).strip()[0]
    hit = [o for o in doc["options"] if o.strip()[0] == letter]
    assert len(hit) == 1, (doc["id"], doc["options"])
    return hit[0].strip()[1:].lstrip(". ").strip().lower()


def swap_pairs(rel, sample_ids):
    """Unique pairs (lower id first) with at least one question in the sample."""
    key, docs = {}, {int(d["id"]): d for d in rel}
    for d in rel:
        mt = OBJECTS.search(d["question"])
        assert mt, d["question"]
        key.setdefault((d["video_path"], d["question_type"], *mt.groups()), []).append(int(d["id"]))
    pairs = set()
    for (video, qtype, anchor, facing, target), ids in key.items():
        for a in ids:
            for b in key.get((video, qtype, facing, anchor, target), []):
                if a != b and answer_text(docs[a]) != answer_text(docs[b]) and (a in sample_ids or b in sample_ids):
                    pairs.add((min(a, b), max(a, b)))
    return sorted(pairs), docs


CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vsi_pairs_standing_facing_objects.csv")


def write_csv(out="results/explainability/forward_conditions"):
    """vsi_pairs_standing_facing_objects.csv from the frozen pair list: the 105 pairs with both questions, the hand review
    (pairs_sheet_reviewed.csv) and, for the pairs whose two option lists differ, question 2 with the options of question
    1 (pairs_aligned.json, align_options.py), which is how the pairs were scored."""
    pairs = [tuple(p) for p in json.load(open(f"{ROOT}/{out}/pairs.json"))["pairs"]]
    sheet = list(csv.DictReader(open(f"{ROOT}/{out}/pairs_sheet_reviewed.csv")))
    aligned = {e["pair"]: e for e in json.load(open(f"{ROOT}/{out}/pairs_aligned.json"))["rerun"]}
    assert [(int(r["id_1"]), int(r["id_2"])) for r in sheet] == pairs and len(pairs) == 105
    cols = ["pair", "dataset", "scene", "difficulty", "target", "object_x", "object_y", "id_1", "in_sample_1", "question_1",
            "options_1", "answer_1", "id_2", "in_sample_2", "question_2", "options_2", "answer_2"]
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["options_2_scored", "answer_2_scored", "review_note"])
        for r in sheet:
            a = aligned.get(int(r["pair"]))
            scored = (" | ".join(a["options"]), a["ground_truth"]) if a else (r["options_2"], r["answer_2"].strip()[0])
            w.writerow([r[c] for c in cols] + list(scored) + [r["note"]])
    print(f"{len(pairs)} pairs ({len(aligned)} with question 2 in the option order of question 1) -> {os.path.relpath(CSV, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="only write the dataset csv from the frozen pair list")
    ap.add_argument("--out", default="results/explainability/forward_conditions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-type", type=int, default=70)
    ap.add_argument("--add", type=int, nargs="*", default=[3584])
    args = ap.parse_args()
    if args.csv:
        return write_csv(args.out)
    out = f"{ROOT}/{args.out}"
    os.makedirs(out, exist_ok=True)
    df = load_vsibench("full")
    rel = df[df["question_type"].isin(TYPES)].to_dict("records")
    docs = sample(df, args.per_type, args.add)
    sample_ids = {int(d["id"]) for d in docs}
    sources = sorted({d["video_path"] for d in docs})
    dataset = {d["video_path"]: d["dataset"] for d in rel}
    pool = sorted(dataset)

    mapping, flagged, shape = donors(sources, pool, dataset, args.seed)
    rel_path = lambda v: os.path.relpath(v, ROOT)
    json.dump({"rule": "see construct_vsi_pairs_standing_facing_objects.py", "seed": args.seed, "pool": f"{len(pool)} videos with a relative-direction question",
               "sources": len(sources), "flagged": {rel_path(v): n for v, n in flagged.items()},
               "shape": {rel_path(v): list(shape[v]) for v in sources},
               "donors": {rel_path(v): [rel_path(x) for x in ds] for v, ds in mapping.items()}},
              open(f"{out}/donors.json", "w"), indent=1)
    used = sorted({x for ds in mapping.values() for x in ds})
    print(f"donors: {len(sources)} sources, pool {len(pool)}, {len(used)} distinct donors, flagged {len(flagged)}; "
          f"sources by (dataset, frames, h, w): "
          f"{ {k: sum((dataset[v], *shape[v]) == k for v in sources) for k in sorted({(dataset[v], *shape[v]) for v in sources})} }")

    pairs, by_id = swap_pairs(rel, sample_ids)
    inside = [p for p in pairs if p[0] in sample_ids and p[1] in sample_ids]
    partners = sorted({q for p in pairs for q in p if q not in sample_ids})
    eligible = sorted({q for p in pairs for q in p if q in sample_ids})
    assert all(sum(q in p for p in pairs) == 1 for q in eligible), "a sampled question with more than one partner"
    assert all(by_id[q]["video_path"] in sources for q in partners), "a partner question about a video outside the sample"
    json.dump({"rule": "see construct_vsi_pairs_standing_facing_objects.py", "pairs": [list(p) for p in pairs], "both_in_sample": [list(p) for p in inside],
               "partners_outside_sample": partners}, open(f"{out}/pairs.json", "w"), indent=1)
    with open(f"{out}/pairs_sheet.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "exclude", "note", "dataset", "scene", "difficulty", "target", "object_x", "object_y",
                    "id_1", "in_sample_1", "question_1", "options_1", "answer_1",
                    "id_2", "in_sample_2", "question_2", "options_2", "answer_2"])
        for i, (a, b) in enumerate(pairs, 1):
            da, db = by_id[a], by_id[b]
            anchor, facing, target = OBJECTS.search(da["question"]).groups()
            side = lambda d: [int(d["id"]), int(d["id"]) in sample_ids, " ".join(d["question"].split()), " | ".join(d["options"]),
                              next(o for o in d["options"] if o.strip()[0] == str(d["ground_truth"]).strip()[0])]
            w.writerow([i, "", "", da["dataset"], da["scene_name"], da["question_type"].split("_")[-1], target, anchor, facing,
                        *side(da), *side(db)])
    print(f"pairs: {len(pairs)} ({len(inside)} with both questions in the sample), {len(eligible)} sampled questions in a pair, "
          f"{len(partners)} partner questions outside the sample, {len({by_id[p[0]]['video_path'] for p in pairs})} videos")
    print("written:", out)


if __name__ == "__main__":
    main()
