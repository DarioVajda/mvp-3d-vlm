"""Geometric labels and toward/away pairs of the ReVSI-32 relative-direction questions, written before any model runs.
No GPU, no model: only the benchmark's questions, its 3D annotation and the prior study's split and donors are read.

Questions: the four question types object_rel_direction_{forward,backward}_{easy,hard} of the 32_frame config
(3dlg-hcvc/ReVSI). "forward" questions say "facing the <F>" (toward), "backward" ones "facing in the opposite
direction of the <F>" (away). queried_object_ids is (anchor, facing, target); this order is asserted against the
object names of the question text.

Labels (analysis inputs only; nothing here is shown to the model). Box centres of metadata/3d_annotation.json, projected
onto the horizontal plane (the dataset's up axis is z; the agreement with the published answer is reported for x, y
and z). The observer stands at the anchor centre a. Forward f = unit(F - a) in the plane, negated for an away question;
right r = f x up (z up: r = (f_y, -f_x)). With d = T - a in the plane:
  right    x = d . r        (> 0: right)
  forward  y = d . f        (> 0: front)
  angle    atan2(x, y) in degrees (0 ahead, +90 right)
  four-option quadrant  ("front" if y > 0 else "back") + "-" + ("right" if x > 0 else "left")
  three-option answer   "back" if |angle| >= 135, else the sign of x
  boundary  min(|x|, |y|) in metres, and the angle to the nearest of the two axes in degrees
The published answer is the text of the correct option; "agree" compares it with the quadrant.

Toward/away pairs: two four-option questions about the same video with the same (anchor, facing, target) instance ids,
one toward and one away.

Prior study overlap: for every ReVSI scene, the roles its video had in the VSI-Bench donor-patching study
(results/explainability/patch_donor/split.json: discovery, confirmation, pilot; results/explainability/forward_conditions/donors.json: donor), matched by
room with the prior study's own rule (patch_both.scene: two visits sceneXXXX_YY of one ScanNet room are one scene; the
ARKitScenes and ScanNet++ ids are the same strings in both benchmarks).

  python -m mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels --out results/explainability/revsi
"""
import argparse, collections, hashlib, json, os, re, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import scene as room

REPO = "3dlg-hcvc/ReVSI"
# the prompt of mvp.benchmarks.revsi on main (lmms-eval task revsi), copied verbatim
PRE = "These are frames of a video."
MCA_POST = "Answer with the option's letter from the given choices directly."
TYPES = [f"object_rel_direction_{d}_{h}" for d in ("forward", "backward") for h in ("easy", "hard")]
TEXT = re.compile(r"standing by the (.+?) and facing (?:in the opposite direction of )?the (.+?), is the (.+?) to my")
ROT180 = {"front-left": "back-right", "back-right": "front-left", "front-right": "back-left", "back-left": "front-right"}
MEDIA = f"{ROOT}/data/bench_media/revsi/32_frame"


def snapshot():
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, repo_type="dataset", local_files_only=True,
                             allow_patterns=["32_frame/*.parquet", "metadata/*.json"])


def prompt(question, options):
    return PRE + "\n" + question + "\nOptions:\n" + "\n".join(options) + "\n" + MCA_POST


def letters(options):
    """{letter: direction text} of an option list such as ['A. back-right', ...]."""
    out = {o.split(".", 1)[0].strip(): o.split(".", 1)[1].strip().lower() for o in options}
    assert len(out) == len(options), options
    return out


def load():
    """The relative-direction questions of the 32_frame config, as dicts."""
    import pandas as pd
    root = snapshot()
    df = pd.read_parquet(f"{root}/32_frame/test-00000-of-00001.parquet")
    df = df[df["question_type"].isin(TYPES)]
    docs = []
    for r in df.to_dict("records"):
        docs.append({"id": int(r["id"]), "dataset": r["dataset"], "scene": r["scene_id"], "type": r["question_type"],
                     "away": "_backward_" in r["question_type"], "four": r["question_type"].endswith("_hard"),
                     "question": r["question"], "options": [str(o) for o in r["options"]], "gt": str(r["ground_truth"]).strip(),
                     "ids": [int(i) for i in r["queried_object_ids"]], "video": f"{MEDIA}/{r['scene_id']}.mp4"})
    return docs, root


def coordinates(a, f, t, away, up):
    k = "xyz".index(up)
    h = [j for j in range(3) if j != k]
    fw = (f - a)[h]
    fw = fw / np.linalg.norm(fw)
    if away:
        fw = -fw
    u, f3 = np.zeros(3), np.zeros(3)
    u[k], f3[h] = 1.0, fw
    rt = np.cross(f3, u)[h]
    d = (t - a)[h]
    x, y = float(d @ rt), float(d @ fw)
    ang = float(np.degrees(np.arctan2(x, y)))
    return {"right": x, "forward": y, "angle": ang, "boundary_m": min(abs(x), abs(y)),
            "boundary_deg": float(min(abs(ang) % 90, 90 - abs(ang) % 90))}


def label(doc, objects):
    names = [objects[i]["name"] for i in doc["ids"]]
    mt = TEXT.search(doc["question"])
    assert mt and list(mt.groups()) == names, (doc["id"], names, doc["question"])
    a, f, t = (np.array(objects[i]["obb"]["center"], float) for i in doc["ids"])
    answer = letters(doc["options"])[doc["gt"]]
    out = {}
    for up in "xyz":
        c = coordinates(a, f, t, doc["away"], up)
        if doc["four"]:
            q = ("front" if c["forward"] > 0 else "back") + "-" + ("right" if c["right"] > 0 else "left")
        else:
            q = "back" if abs(c["angle"]) >= 135 else ("right" if c["right"] > 0 else "left")
        out[up] = {**c, "quadrant": q, "agree": q == answer}
    return {**{k: doc[k] for k in ("id", "dataset", "scene", "type", "away", "four", "options", "gt", "ids")},
            "names": names, "answer": answer, "letter_to_direction": letters(doc["options"]),
            "prompt_sha256": hashlib.sha256(prompt(doc["question"], doc["options"]).encode("utf-8")).hexdigest(),
            **out["z"], "agree_by_up_axis": {up: out[up]["agree"] for up in "xyz"}}


def toward_away_pairs(labels):
    key = collections.defaultdict(list)
    for r in labels:
        if r["four"]:
            key[(r["scene"], tuple(r["ids"]))].append(r)
    assert all(len(g) <= 2 for g in key.values())
    pairs = []
    for g in key.values():
        if len(g) == 2 and {r["away"] for r in g} == {False, True}:
            t, a = sorted(g, key=lambda r: r["away"])
            assert ROT180[t["answer"]] == a["answer"], (t["id"], a["id"])
            pairs.append({"toward": t["id"], "away": a["id"], "scene": t["scene"], "dataset": t["dataset"],
                          "names": t["names"], "toward_quadrant": t["answer"], "away_quadrant": a["answer"]})
    return sorted(pairs, key=lambda p: (p["scene"], p["toward"]))


def prior_roles(prior):
    split = json.load(open(f"{ROOT}/{prior}/patch_donor/split.json"))
    donors = json.load(open(f"{ROOT}/{prior}/forward_conditions/donors.json"))["donors"]
    stem = lambda p: os.path.basename(p).split(".")[0]
    roles = collections.defaultdict(set)                                 # room -> roles of any of its videos
    for v, r in split["videos"].items():
        roles[room(v)].add(r["partition"])
    for v in split["pilot"]["videos"] + [e["video"] for e in split["pilot"]["extra_scenes"].values()]:
        roles[room(v)].add("pilot")
    for ds in donors.values():
        for d in ds:
            roles[room(stem(d))].add("donor")
    return roles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi")
    ap.add_argument("--prior", default="results/explainability", help="folder holding the prior study's patch_donor/ and forward_conditions/")
    args = ap.parse_args()
    out = f"{ROOT}/{args.out}"
    os.makedirs(out, exist_ok=True)
    docs, root = load()
    ann = {s["scene_id"]: {o["id"]: o for o in s["objects"]} for s in json.load(open(f"{root}/metadata/3d_annotation.json"))}
    vis = {k: {v["object_id"]: v for v in vs} for k, vs in json.load(open(f"{root}/metadata/obj_visibility.json")).items()}
    frames = json.load(open(f"{root}/metadata/sampled_video_frame_idx.json"))
    labels = [label(d, ann[d["scene"]]) for d in docs]
    for r in labels:
        r["visible_32"] = [bool(vis[r["scene"]][i]["visibility_32"]) for i in r["ids"]]
    pairs = toward_away_pairs(labels)
    roles = prior_roles(args.prior)
    scenes = sorted({r["scene"] for r in labels})
    four = [r for r in labels if r["four"]]
    tally = lambda xs: dict(sorted(collections.Counter(xs).items()))
    audit = {
        "questions": len(labels), "scenes": len(scenes), "by_type": tally(r["type"] for r in labels),
        "agree_by_up_axis": {up: f"{sum(r['agree_by_up_axis'][up] for r in labels)}/{len(labels)}" for up in "xyz"},
        "all_three_objects_visible_32": f"{sum(all(r['visible_32']) for r in labels)}/{len(labels)}",
        "four_option_boundary_deg": {"min": min(r["boundary_deg"] for r in four), "max": max(r["boundary_deg"] for r in four)},
        "four_option_quadrant": {k: tally(r["answer"] for r in four if r["away"] == aw) for k, aw in (("toward", False), ("away", True))},
        "four_option_letter": {k: tally(r["gt"] for r in four if r["away"] == aw) for k, aw in (("toward", False), ("away", True))},
        "pairs": {"n": len(pairs), "scenes": len({p["scene"] for p in pairs}), "by_dataset": tally(p["dataset"] for p in pairs),
                  "toward_quadrant": tally(p["toward_quadrant"] for p in pairs),
                  "pairs_per_scene": tally(collections.Counter(p["scene"] for p in pairs).values())},
        "hand_check": {str(i): {k: next(r for r in labels if r["id"] == i)[k] for k in ("names", "answer", "right", "forward", "angle")}
                       for i in (5534, 5903)},
        "prior_study_overlap": {role: sorted(s for s in scenes if role in roles.get(room(s), ()))
                                for role in ("discovery", "confirmation", "pilot", "donor")},
    }
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/datasets/orientation_subspace_dataset/revsi_labels.py", "snapshot": root, "labels": labels,
               "frame_indices_32": {s: frames[s]["32-frame"] for s in scenes}}, open(f"{out}/labels.json", "w"), indent=1)
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/datasets/orientation_subspace_dataset/revsi_labels.py", "pairs": pairs}, open(f"{out}/pairs.json", "w"), indent=1)
    json.dump(audit, open(f"{out}/audit.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in audit.items() if k != "prior_study_overlap"}, indent=1))
    print("prior study overlap:", {k: len(v) for k, v in audit["prior_study_overlap"].items()})
    print("written:", out)


if __name__ == "__main__":
    main()
