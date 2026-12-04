"""The frozen split and question draw of the donor-patching study, written before any discovery run. No GPU, no model:
only the benchmark's metadata and ground-truth labels are read.

Sample: the 211 relative-direction questions of patch_both.sample (70 per difficulty, seed 0, plus 3584), on 92 videos.

Split of the videos (the unit is the source video; every question follows its video):
  quotas      discovery / confirmation: arkitscenes 23 / 15, scannet 20 / 13, scannetpp 12 / 9 (55 / 37)
  pilot       the videos of the pilot questions (--pilot) go to discovery first and count against their dataset's quota
  fill        the rest of each dataset's discovery quota: the videos in ascending order of
              sha256("<date>|split|<dataset>|<video id>") (UTF-8, hex digest), ties by video id; the remainder is confirmation
  names       dataset: the benchmark's `dataset` field (arkitscenes, scannet, scannetpp); video id: its `scene_name`
              (the file name of the video without the extension)

Broad-scan questions: exactly one question per discovery video. Among all such assignments, in this order:
  1. the smallest sum over the difficulties k of |n_k - 55 c_k / N|, where n_k counts the chosen questions, c_k the
     questions of the discovery pool (all sampled questions on discovery videos) and N is the size of that pool
  2. the smallest such sum over the correct answer directions (the text of the correct option: left, right, back,
     front-left, front-right, back-left, back-right)
  3. the questions are ordered by sha256("<date>|question|<video id>|<question id>") (ties by question id) and gone
     through once: a question is taken when its video has none yet and an assignment that is optimal under 1 and 2
     still exists with it; otherwise it is dropped. The result is the optimal assignment that comes first in that order.
Both sums are compared as integers (multiplied by N). The search is exact: every reachable vector of counts is kept.

Also written: the question of every extra pilot scene (the first non-pilot discovery video of each dataset in the fill
order, with its broad-scan question), all questions of the confirmation videos, and where confirmation videos were
used as geometry donors (donors.json of construct_vsi_pairs_standing_facing_objects.py).

  python -m mvp.mechanistic_interpretability.activation_patching.split_prep --out results/explainability/patch_donor
"""
import argparse, collections, hashlib, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.benchmarks.vsibench import load_vsibench
from mvp.explain import ROOT
from mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects import answer_text
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample, scene

QUOTA = {"arkitscenes": (23, 15), "scannet": (20, 13), "scannetpp": (12, 9)}      # discovery, confirmation
DIFFICULTY = ["easy", "medium", "hard"]
DIRECTION = ["left", "right", "back", "front-left", "front-right", "back-left", "back-right"]
BITS = 6                                                                           # counts up to 63 per label


def digest(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def split(videos, pilot_videos, date):
    """videos: {video id: dataset}. Returns discovery (pilot videos first, then the fill order) and confirmation
    (fill order), per dataset, and the hash of every video."""
    h = {v: digest(date, "split", ds, v) for v, ds in videos.items()}
    disc, conf = {}, {}
    for ds, (nd, nc) in QUOTA.items():
        mine = sorted((v for v in videos if videos[v] == ds), key=lambda v: (h[v], v))
        assert len(mine) == nd + nc, (ds, len(mine))
        first = [v for v in pilot_videos if videos[v] == ds]
        rest = [v for v in mine if v not in first]
        disc[ds] = first + rest[:nd - len(first)]
        conf[ds] = rest[nd - len(first):]
        assert len(disc[ds]) == nd and len(conf[ds]) == nc
    return disc, conf, h


def code(labels):
    """One question as an integer: one BITS-wide counter per label of DIFFICULTY + DIRECTION."""
    names = DIFFICULTY + DIRECTION
    return sum(1 << (BITS * names.index(x)) for x in labels)


def counts(states):
    """[n, labels] counts of an array of state integers."""
    return np.stack([(states >> (BITS * j)) & ((1 << BITS) - 1) for j in range(len(DIFFICULTY) + len(DIRECTION))], 1)


def best(options, target, total):
    """The smallest (difficulty deviation, direction deviation), both times `total`, over one question per video.
    options: per video, the state integers of its admissible questions. target: label -> count in the pool."""
    cur = np.zeros(1, dtype=np.int64)
    for o in options:
        cur = np.unique((cur[:, None] + np.asarray(o, dtype=np.int64)[None, :]).ravel())
    n = counts(cur)
    names = DIFFICULTY + DIRECTION
    dev = np.abs(total * n - len(options) * np.array([target[x] for x in names])[None, :])
    a, b = dev[:, :len(DIFFICULTY)].sum(1), dev[:, len(DIFFICULTY):].sum(1)
    i = np.lexsort((b, a))[0]
    return (int(a[i]), int(b[i])), len(cur)


def draw(pool, date, kind="question"):
    """pool: {video id: [question records]} of the discovery videos. One question per video (see the module text).
    kind: the second part of the hashed string (contrast_prep.py draws pairs with "pair")."""
    lab = lambda d: (d["question_type"].split("_")[-1], answer_text(d))
    allq = [d for v in pool for d in pool[v]]
    total = len(allq)
    target = collections.Counter(x for d in allq for x in lab(d))
    assert set(target) <= set(DIFFICULTY + DIRECTION), set(target)
    open_ = {v: {int(d["id"]): code(lab(d)) for d in pool[v]} for v in pool}       # still admissible, per video
    opt, states = best([list(o.values()) for o in open_.values()], target, total)
    qhash = {int(d["id"]): digest(date, kind, v, int(d["id"])) for v in pool for d in pool[v]}
    video = {int(d["id"]): v for v in pool for d in pool[v]}
    chosen = {}
    for q in sorted(qhash, key=lambda q: (qhash[q], q)):
        v = video[q]
        if v in chosen:
            continue
        if len(open_[v]) == 1:                                                     # nothing to decide
            chosen[v] = q
            continue
        trial = {**open_, v: {q: open_[v][q]}}
        if best([list(o.values()) for o in trial.values()], target, total)[0] == opt:
            chosen[v], open_ = q, trial
        else:
            del open_[v][q]
    assert len(chosen) == len(pool) and all(len(o) == 1 for o in open_.values())
    assert best([list(o.values()) for o in open_.values()], target, total)[0] == opt
    return chosen, opt, target, total, qhash, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/patch_donor")
    ap.add_argument("--date", default="20261120", help="the prefix of every hashed string")
    ap.add_argument("--pilot", type=int, nargs="+", default=[1107, 1252, 3584], help="pilot questions: their videos go to discovery first")
    ap.add_argument("--prep", default="results/explainability/forward_conditions", help="folder of donors.json (construct_vsi_pairs_standing_facing_objects.py)")
    ap.add_argument("--per-type", type=int, default=70)
    ap.add_argument("--add", type=int, nargs="*", default=[3584])
    args = ap.parse_args()
    out = f"{ROOT}/{args.out}"
    os.makedirs(out, exist_ok=True)
    docs = sample(load_vsibench("full"), args.per_type, args.add)
    by_id = {int(d["id"]): d for d in docs}
    vid = lambda d: d["scene_name"]
    assert all(os.path.basename(d["video_path"]).split(".")[0] == vid(d) for d in docs)
    videos = {vid(d): d["dataset"] for d in docs}
    path = {vid(d): os.path.relpath(d["video_path"], ROOT) for d in docs}
    assert len(videos) == len({d["video_path"] for d in docs}) == sum(a + b for a, b in QUOTA.values())
    pilot_videos = list(dict.fromkeys(vid(by_id[q]) for q in args.pilot))
    disc, conf, vhash = split(videos, pilot_videos, args.date)
    discovery, confirmation = [v for ds in QUOTA for v in disc[ds]], [v for ds in QUOTA for v in conf[ds]]
    questions = {v: [d for d in docs if vid(d) == v] for v in videos}
    part = {**{v: "discovery" for v in discovery}, **{v: "confirmation" for v in confirmation}}

    chosen, opt, target, total, qhash, states = draw({v: questions[v] for v in discovery}, args.date)
    lab = lambda d: (d["question_type"].split("_")[-1], answer_text(d))
    tally = lambda ds, j: dict(collections.Counter(lab(d)[j] for d in ds))
    picked = [by_id[chosen[v]] for v in discovery]
    extra = {ds: next(v for v in disc[ds] if v not in pilot_videos) for ds in QUOTA}

    donors = json.load(open(f"{ROOT}/{args.prep}/donors.json"))["donors"]
    stem = lambda p: os.path.basename(p).split(".")[0]
    used_by = collections.defaultdict(list)                                        # donor video -> the sources it was a donor of
    for src, ds in donors.items():
        for k, d in enumerate(ds, 1):
            used_by[stem(d)].append((stem(src), k))
    conf_scenes = {scene(path[v]): v for v in confirmation}
    overlap = {v: {"donor_of_discovery": sorted(f"{s}#{k}" for s, k in used_by[v] if part.get(s) == "discovery"),
                   "donor_of_confirmation": sorted(f"{s}#{k}" for s, k in used_by[v] if part.get(s) == "confirmation")}
               for v in confirmation if used_by[v]}
    same_scene = sorted({d for d in used_by if d not in videos and scene(d) in conf_scenes})   # another video of a confirmation scene
    report = {
        "rule": "see src/mvp/mechanistic_interpretability/activation_patching/split_prep.py", "date": args.date,
        "hash_strings": {"split": f"{args.date}|split|<dataset>|<video id>", "question": f"{args.date}|question|<video id>|<question id>"},
        "sample": {"questions": len(docs), "videos": len(videos), "per_type": args.per_type, "add": args.add, "seed": 0},
        "quota": {ds: {"discovery": a, "confirmation": b} for ds, (a, b) in QUOTA.items()},
        "pilot": {"questions": args.pilot, "videos": pilot_videos,
                  "extra_scenes": {ds: {"video": v, "question": chosen[v]} for ds, v in extra.items()}},
        "videos": {v: {"dataset": videos[v], "path": path[v], "sha256": vhash[v], "partition": part[v],
                       "questions": [int(d["id"]) for d in questions[v]],
                       "difficulty": tally(questions[v], 0)} for v in sorted(videos, key=lambda v: (videos[v], vhash[v], v))},
        "discovery": {"videos": discovery, "questions": sorted(int(d["id"]) for v in discovery for d in questions[v])},
        "confirmation": {"videos": confirmation, "questions": sorted(int(d["id"]) for v in confirmation for d in questions[v])},
        "counts": {p: {"videos": dict(collections.Counter(videos[v] for v in vs)), "questions": sum(len(questions[v]) for v in vs),
                       "questions_by_dataset": dict(collections.Counter(videos[v] for v in vs for _ in questions[v])),
                       "difficulty": tally([d for v in vs for d in questions[v]], 0),
                       "direction": tally([d for v in vs for d in questions[v]], 1),
                       "questions_per_video": dict(sorted(collections.Counter(len(questions[v]) for v in vs).items()))}
                   for p, vs in (("discovery", discovery), ("confirmation", confirmation))},
        "broad_scan": {
            "questions": [{"id": int(d["id"]), "video": vid(d), "dataset": d["dataset"], "difficulty": lab(d)[0], "direction": lab(d)[1],
                           "sha256": qhash[int(d["id"])], "candidates": len(questions[vid(d)])} for d in picked],
            "ids": sorted(int(d["id"]) for d in picked),
            "pool": total, "expected": {x: len(discovery) * target[x] / total for x in DIFFICULTY + DIRECTION if target[x]},
            "chosen": {"difficulty": tally(picked, 0), "direction": tally(picked, 1)},
            "deviation": {"difficulty": opt[0] / total, "direction": opt[1] / total, "times_pool": list(opt)},
            "search": {"exact": True, "count_vectors_reached": states}},
        "donor_overlap": {
            "note": "confirmation videos whose geometry was used as a donor (source video#draw), and donor videos outside the "
                    "sample that show a confirmation scene",
            "confirmation_videos_used_as_donor": overlap,
            "n_used_by_discovery": sum(bool(o["donor_of_discovery"]) for o in overlap.values()),
            "n_used_by_confirmation": sum(bool(o["donor_of_confirmation"]) for o in overlap.values()),
            "other_videos_of_confirmation_scenes_used_as_donor": same_scene},
    }
    json.dump(report, open(f"{out}/split.json", "w"), indent=1)
    c = report["counts"]
    print(f"discovery {len(discovery)} videos / {c['discovery']['questions']} questions, confirmation {len(confirmation)} / "
          f"{c['confirmation']['questions']}; by dataset {c['discovery']['videos']} | {c['confirmation']['videos']}")
    print("difficulty:", c["discovery"]["difficulty"], "|", c["confirmation"]["difficulty"])
    print("direction:", c["discovery"]["direction"], "|", c["confirmation"]["direction"])
    b = report["broad_scan"]
    print(f"broad scan: {len(b['ids'])} questions; expected { {k: round(v, 2) for k, v in b['expected'].items()} }; chosen {b['chosen']}; "
          f"deviation {b['deviation']}; count vectors {states}")
    print("pilot extra scenes:", report["pilot"]["extra_scenes"])
    print(f"confirmation videos used as a donor: {len(overlap)} of {len(confirmation)} ({report['donor_overlap']['n_used_by_discovery']} by a "
          f"discovery source, {report['donor_overlap']['n_used_by_confirmation']} by a confirmation source); other videos of confirmation scenes: {len(same_scene)}")
    print("written:", f"{out}/split.json")


if __name__ == "__main__":
    main()
