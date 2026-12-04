"""The frozen cases of the two semantic contrasts of the donor-patching study, written before any model runs on them.
No GPU, no model: only the benchmark's metadata and ground-truth labels, the reviewed pair sheet, the frozen split and
the size of the videos are read. No model prediction is read.

Contrast A, text. The video, its geometry, the target and the option list are fixed; the anchor and the facing object
are exchanged with the partner question of a reviewed swap pair (pairs_sheet_reviewed.csv; question 2 is presented with
the option list of question 1, pairs_aligned.json).
  discovery     one pair per discovery video that has a pair, drawn as the broad-scan questions are (split_prep.draw:
                difficulty balance, then balance of the answer direction of question 1, then the order of
                sha256("<date>|pair|<video id>|<pair number>"))
  confirmation  every pair on a confirmation video

Contrast B, video. The question and its option list are fixed; the video changes, and with it the relation asked for.
  natural       two benchmark questions on two videos with the same question text (so the same object roles and
                wording), the same set of option directions and different answer directions. Both videos must be in the
                same partition of the split; pairs across the partitions, or with a video outside the sample, are
                counted and left out. The second question is presented with the option list of the first. Every
                candidate is listed with what differs between the two videos (dataset, scene, frame size, token grid);
                the column "review" is empty until object identity, visibility and the intended relation have been
                checked on the frames, with predictions hidden. One candidate per discovery video is marked in the order
                of sha256("<date>|natural|<id 1>|<id 2>") (a candidate is taken when neither of its videos has one yet).
  reflection    the whole video mirrored left-right (every RGB frame, VGGT recomputed on the mirrored frames). The answer
                of the mirrored video follows from the geometry: a reflection exchanges left and right as seen by any
                observer in the scene and keeps front and back, so left <-> right, front-left <-> front-right,
                back-left <-> back-right, back -> back. Per question: the direction before and after, the correct letter
                after, and whether the label changes ("changed") or not ("invariant", the answer "back"). The benchmark
                label itself is taken as given: it was not annotated again. A question inherits the partition of its
                video. Discovery: the broad-scan question of every discovery video (split.json). Confirmation: every
                sampled question on a confirmation video.

  python -m mvp.mechanistic_interpretability.activation_patching.contrast_prep --out results/explainability/patch_donor
"""
import argparse, collections, csv, hashlib, json, os, sys
sys.path.insert(0, "src")
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.explain import ROOT
from mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.align_options import aligned, letters
from mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects import OBJECTS, answer_text, video_shape
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import scene
from mvp.mechanistic_interpretability.activation_patching.patch_text import TYPES
from mvp.mechanistic_interpretability.activation_patching.split_prep import digest, draw

MIRROR = {"left": "right", "right": "left", "back": "back", "front-left": "front-right", "front-right": "front-left",
          "back-left": "back-right", "back-right": "back-left"}
sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
difficulty = lambda d: d["question_type"].split("_")[-1]
tally = lambda xs: dict(sorted(collections.Counter(xs).items()))


def contrast_a(rows, man, by_id, part, date):
    """The reviewed swap pairs by partition, and one pair per discovery video."""
    rerun = {e["pair"]: e for e in man["rerun"]}
    cases = {}
    for r in rows:
        k, d1, d2 = int(r["pair"]), by_id[int(r["id_1"])], by_id[int(r["id_2"])]
        e = rerun.get(k)
        options, gt2 = (e["options"], e["ground_truth"]) if e else (list(d2["options"]), str(d2["ground_truth"]).strip()[0])
        assert options == list(d1["options"]) and letters(options)[gt2] == answer_text(d2) != answer_text(d1), k
        anchor, facing, target = OBJECTS.search(d1["question"]).groups()
        assert OBJECTS.search(d2["question"]).groups() == (facing, anchor, target), k
        new2 = {**d2, "options": options, "ground_truth": gt2}
        cases[k] = {"pair": k, "video": d1["scene_name"], "dataset": d1["dataset"], "partition": part[d1["scene_name"]],
                    "difficulty": r["difficulty"], "id_1": int(d1["id"]), "id_2": int(d2["id"]), "anchor_1": anchor, "facing_1": facing,
                    "target": target, "options": options, "letter_to_direction": letters(options),
                    "gt_1": str(d1["ground_truth"]).strip()[0], "gt_2": gt2, "direction_1": answer_text(d1), "direction_2": answer_text(d2),
                    "question_2_reordered": e is not None, "prompt_sha256_1": sha(build_prompt(d1)), "prompt_sha256_2": sha(build_prompt(new2))}
        assert e is None or cases[k]["prompt_sha256_2"] == e["prompt_sha256"]
    disc = [c for c in cases.values() if c["partition"] == "discovery"]
    pool = collections.defaultdict(list)
    for c in disc:                                                 # a pair stands in the draw as its question 1, numbered by the pair
        pool[c["video"]].append({"id": c["pair"], "question_type": by_id[c["id_1"]]["question_type"],
                                 "options": by_id[c["id_1"]]["options"], "ground_truth": by_id[c["id_1"]]["ground_truth"]})
    chosen, opt, target, total, qhash, _ = draw(dict(pool), date, kind="pair")
    conf = [c for c in cases.values() if c["partition"] == "confirmation"]
    picked = [cases[chosen[v]] for v in sorted(chosen)]
    return {"hash_string": f"{date}|pair|<video id>|<pair number>", "pairs": len(cases),
            "discovery_pool": {"pairs": len(disc), "videos": len(pool), "difficulty": tally(c["difficulty"] for c in disc)},
            "discovery": {"pairs": sorted(c["pair"] for c in picked), "videos": len(picked), "scenes": len({scene(c["video"]) for c in picked}),
                          "difficulty": tally(c["difficulty"] for c in picked), "reordered": sum(c["question_2_reordered"] for c in picked),
                          "deviation_times_pool": list(opt), "sha256": {str(chosen[v]): qhash[chosen[v]] for v in sorted(chosen)}},
            "confirmation": {"pairs": sorted(c["pair"] for c in conf), "videos": len({c["video"] for c in conf}),
                             "scenes": len({scene(c["video"]) for c in conf}), "difficulty": tally(c["difficulty"] for c in conf)},
            "cases": [cases[k] for k in sorted(cases)]}


def natural(rel, part, date):
    """Candidate pairs of questions with one text on two videos and different answer directions."""
    by_text = collections.defaultdict(list)
    for d in rel:
        by_text[" ".join(d["question"].split())].append(d)
    shape = {}
    size = lambda d: shape.setdefault(d["video_path"], list(video_shape(d["video_path"])))
    cands, left_out = [], collections.Counter()
    for text, ds in sorted(by_text.items()):
        ds = sorted(ds, key=lambda d: int(d["id"]))
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                a, b = ds[i], ds[j]
                if a["video_path"] == b["video_path"]:
                    continue
                if a["question_type"] != b["question_type"] or sorted(letters(a["options"]).values()) != sorted(letters(b["options"]).values()):
                    left_out["other options"] += 1
                    continue
                if answer_text(a) == answer_text(b):
                    left_out["same answer direction"] += 1
                    continue
                pa, pb = part.get(a["scene_name"], "outside the sample"), part.get(b["scene_name"], "outside the sample")
                if pa != pb or pa == "outside the sample":
                    left_out["across partitions" if "outside the sample" not in (pa, pb) else "a video outside the sample"] += 1
                    continue
                options, gt_b = aligned(a, b)
                new_b = {**b, "options": options, "ground_truth": gt_b}
                anchor, facing, target = OBJECTS.search(a["question"]).groups()
                cands.append({
                    "id_1": int(a["id"]), "id_2": int(b["id"]), "partition": pa, "difficulty": difficulty(a), "question": text,
                    "anchor": anchor, "facing": facing, "target": target, "options": options, "letter_to_direction": letters(options),
                    "gt_1": str(a["ground_truth"]).strip()[0], "gt_2": gt_b, "direction_1": answer_text(a), "direction_2": answer_text(b),
                    "video_1": a["scene_name"], "video_2": b["scene_name"], "dataset_1": a["dataset"], "dataset_2": b["dataset"],
                    "question_2_reordered": list(b["options"]) != options,
                    "prompt_sha256_1": sha(build_prompt(a)), "prompt_sha256_2": sha(build_prompt(new_b)),
                    "differences": {"dataset": a["dataset"] != b["dataset"], "same_scene_other_visit": scene(a["video_path"]) == scene(b["video_path"]),
                                    "frames_height_width_1": size(a), "frames_height_width_2": size(b), "same_token_grid": size(a) == size(b)},
                    "sha256": digest(date, "natural", int(a["id"]), int(b["id"])), "review": "", "review_note": "", "selected": False})
    used = set()
    for c in sorted(cands, key=lambda c: (c["sha256"], c["id_1"], c["id_2"])):
        if c["partition"] == "discovery" and not {c["video_1"], c["video_2"]} & used:
            c["selected"] = True
            used |= {c["video_1"], c["video_2"]}
    by = lambda p: [c for c in cands if c["partition"] == p]
    return {"hash_string": f"{date}|natural|<id 1>|<id 2>", "question_texts_on_several_videos": sum(len({d['video_path'] for d in ds}) > 1 for ds in by_text.values()),
            "left_out": dict(left_out), "candidates": len(cands),
            "discovery": {"candidates": len(by("discovery")), "videos": len({v for c in by("discovery") for v in (c["video_1"], c["video_2"])}),
                          "selected": sum(c["selected"] for c in cands), "same_token_grid": sum(c["differences"]["same_token_grid"] for c in by("discovery")),
                          "difficulty": tally(c["difficulty"] for c in by("discovery"))},
            "confirmation": {"candidates": len(by("confirmation")), "videos": len({v for c in by("confirmation") for v in (c["video_1"], c["video_2"])}),
                             "same_token_grid": sum(c["differences"]["same_token_grid"] for c in by("confirmation")),
                             "difficulty": tally(c["difficulty"] for c in by("confirmation"))},
            "review": "pending: no candidate has been checked on the frames", "cases": cands}


def reflection(docs, split):
    """Every sampled question on the mirrored video: the answer that the geometry gives."""
    part = {v: r["partition"] for v, r in split["videos"].items()}
    broad = set(split["broad_scan"]["ids"])
    cases = []
    for d in sorted(docs, key=lambda d: int(d["id"])):
        l2d = letters(d["options"])
        before = answer_text(d)
        after = MIRROR[before]
        hit = [a for a, text in l2d.items() if text == after]
        assert len(hit) == 1 and set(l2d.values()) == {MIRROR[x] for x in l2d.values()}, (d["id"], d["options"])
        p = part[d["scene_name"]]
        cases.append({"id": int(d["id"]), "video": d["scene_name"], "dataset": d["dataset"], "partition": p, "difficulty": difficulty(d),
                      "options": list(d["options"]), "letter_to_direction": l2d, "gt": str(d["ground_truth"]).strip()[0], "direction": before,
                      "gt_mirrored": hit[0], "direction_mirrored": after, "label": "changed" if after != before else "invariant",
                      "decision": "geometric rule (left and right exchanged, front and back kept); benchmark label not annotated again",
                      "ambiguity": "", "prompt_sha256": sha(build_prompt(d)),
                      "set": "discovery" if int(d["id"]) in broad else "confirmation" if p == "confirmation" else "discovery, not drawn"})
    by = lambda s: [c for c in cases if c["set"] == s]
    count = lambda cs: {"questions": len(cs), "videos": len({c["video"] for c in cs}), "label": tally(c["label"] for c in cs),
                        "difficulty": tally(c["difficulty"] for c in cs), "changed_by_difficulty": tally(c["difficulty"] for c in cs if c["label"] == "changed")}
    return {"rule": MIRROR, "discovery": {"ids": sorted(c["id"] for c in by("discovery")), **count(by("discovery"))},
            "confirmation": {"ids": sorted(c["id"] for c in by("confirmation")), **count(by("confirmation"))}, "cases": cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/patch_donor")
    ap.add_argument("--prep", default="results/explainability/forward_conditions")
    ap.add_argument("--sheet", default="pairs_sheet_reviewed.csv")
    args = ap.parse_args()
    out = f"{ROOT}/{args.out}"
    split = json.load(open(f"{out}/split.json"))
    date = split["date"]
    part = {v: r["partition"] for v, r in split["videos"].items()}
    df = load_vsibench("full")
    rel = df[df["question_type"].isin(TYPES)].to_dict("records")
    by_id = {int(d["id"]): d for d in rel}
    raw = open(f"{ROOT}/{args.prep}/{args.sheet}", "rb").read()
    man = json.load(open(f"{ROOT}/{args.prep}/pairs_aligned.json"))
    assert hashlib.sha256(raw).hexdigest() == man["sheet_sha256"]
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    sampled = [by_id[q] for v in split["videos"].values() for q in v["questions"]]
    assert len(sampled) == split["sample"]["questions"]

    report = {"rule": "see src/mvp/mechanistic_interpretability/activation_patching/contrast_prep.py", "date": date,
              "inputs": {"split_sha256": hashlib.sha256(open(f"{out}/split.json", "rb").read()).hexdigest(), "sheet": args.sheet,
                         "sheet_sha256": man["sheet_sha256"],
                         "pairs_aligned_sha256": hashlib.sha256(open(f"{ROOT}/{args.prep}/pairs_aligned.json", "rb").read()).hexdigest()},
              "A": contrast_a(rows, man, by_id, part, date),
              "B_natural": natural(rel, part, date),
              "B_reflection": reflection(sampled, split)}
    json.dump(report, open(f"{out}/contrasts.json", "w"), indent=1)
    with open(f"{out}/contrast_b_natural_review.csv", "w", newline="") as fh:      # for the check on the frames, predictions hidden
        w = csv.writer(fh)
        w.writerow(["id_1", "id_2", "partition", "selected", "review", "review_note", "difficulty", "question", "options", "answer_1", "answer_2",
                    "video_1", "video_2", "dataset_1", "dataset_2", "same_scene_other_visit", "same_token_grid", "anchor", "facing", "target"])
        for c in report["B_natural"]["cases"]:
            w.writerow([c["id_1"], c["id_2"], c["partition"], c["selected"], "", "", c["difficulty"], c["question"], " | ".join(c["options"]),
                        f"{c['gt_1']}. {c['direction_1']}", f"{c['gt_2']}. {c['direction_2']}", c["video_1"], c["video_2"], c["dataset_1"], c["dataset_2"],
                        c["differences"]["same_scene_other_visit"], c["differences"]["same_token_grid"], c["anchor"], c["facing"], c["target"]])
    for k in ("A", "B_natural", "B_reflection"):
        print(k, json.dumps({x: v for x, v in report[k].items() if x not in ("cases", "rule")})[:1500])
    print("written:", f"{out}/contrasts.json", f"{out}/contrast_b_natural_review.csv")


if __name__ == "__main__":
    main()
