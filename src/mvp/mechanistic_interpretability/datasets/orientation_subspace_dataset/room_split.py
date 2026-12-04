"""The room split of ReVSI-32 for the left/right and front/back readouts: discovery and confirmation, frozen before any
readout is fitted. Labels and metadata only; no model output is read.

Rooms (one physical room; all its videos go to one partition):
  ScanNet      sceneXXXX_YY             -> sceneXXXX (the visits YY of one room)
  MultiScan    scene_XXXXX_YY           -> scene_XXXXX (the scans YY of one room)
  ARKitScenes  video id                 -> visit id of the ARKitScenes metadata (raw/raw_train_val_splits.csv of
                                           github.com/apple/ARKitScenes, sha256 in split.json): videos of one visit
                                           are one room
  ScanNet++    scene id                 -> itself, except bde1e479ad -> 21d970d8de (80% of object names shared,
                                           revsi_labels audit)
  3RScan       scan id                  -> itself. When the split was frozen, the reference/rescan mapping
                                           (3RScan.json, campar.in.tum.de) was not reachable from the cluster and only
                                           the largest share of object names between two 3RScan scans of the benchmark
                                           was recorded in split.json; that share does not establish that two scans are
                                           different rooms. --rescan-check settles it afterwards with the reference
                                           lists of the 3RScan repository (splits/{train,val,test}.txt, one reference
                                           scan per scene; rescans are not listed): if every 3RScan scan of the
                                           benchmark is a reference scan, the scans are that many different scenes and
                                           none is a rescan of another. Written to split_3rscan.json; split.json is
                                           not changed.
Prior-viewed rooms: rooms with any video in the VSI-Bench donor-patching study (results/explainability/patch_donor/split.json:
discovery, confirmation, pilot; results/explainability/forward_conditions/donors.json: donors), mapped with the same rules (ARKitScenes
via the visit id, so a different video of a room seen before counts as seen).

Partitions:
  discovery     every prior-viewed room, plus, for each source dataset with no prior-viewed room (3RScan, MultiScan),
                rooms drawn in a seeded random order (seed 0) until discovery holds at least DISC_SHARE of that dataset's
                toward questions, so that both partitions cover all five datasets
  confirmation  every other room: never seen in the prior study in any role, and held out from readout fitting and from
                the choice of steering strengths. The design (toward-only primary test, mirrored videos as the primary
                contrast) was chosen after behavioural results pooled over all rooms, so confirmation rooms are held out
                from fitting and selection, not from every look at the data.
Counts are of four-option toward questions (object_rel_direction_forward_hard); every other prompt of a room (mirrored
video, away question, neutral questions) follows its room.

  python -m mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.room_split
  python -m mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.room_split --rescan-check
"""
import argparse, collections, csv, hashlib, itertools, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import snapshot

ARKIT_META = "data/meta/arkitscenes/raw_train_val_splits.csv"
ARKIT_URL = "https://raw.githubusercontent.com/apple/ARKitScenes/main/raw/raw_train_val_splits.csv"
SCANNETPP_SAME = {"bde1e479ad": "21d970d8de"}
RSCAN_META = "data/meta/3rscan/{}_references.txt"
RSCAN_URL = "https://raw.githubusercontent.com/WaldJohannaU/3RScan/master/splits/{}.txt"
RSCAN_COMMIT = "e7922106cc932c77bc6fc6b28eee076788616dfd"                  # last commit of splits/ when downloaded
DISC_SHARE = 0.25
SEED = 0


def dataset_of(s):
    """Source dataset from the id format (ReVSI and VSI-Bench ids)."""
    if s.startswith("scene_"):
        return "MultiScan"
    if s.startswith("scene"):
        return "ScanNetv2"
    if len(s) == 8 and s.isdigit():
        return "ARKitScenes"
    if len(s) == 10 and all(c in "0123456789abcdef" for c in s):
        return "ScanNetPPv2"
    if len(s) == 36 and s.count("-") == 4:
        return "3RScan"
    raise ValueError(s)


def room_rule(visits):
    def room(s):
        ds = dataset_of(s)
        if ds == "MultiScan":
            return "_".join(s.split("_")[:2])
        if ds == "ScanNetv2":
            return s.split("_")[0]
        if ds == "ARKitScenes":
            return f"arkit_visit_{visits[s]}"
        return SCANNETPP_SAME.get(s, s)
    return room


def prior_videos(prior):
    split = json.load(open(f"{ROOT}/{prior}/patch_donor/split.json"))
    donors = json.load(open(f"{ROOT}/{prior}/forward_conditions/donors.json"))["donors"]
    stem = lambda p: os.path.basename(str(p)).split(".")[0]
    out = collections.defaultdict(set)
    for v, r in split["videos"].items():
        out[stem(v)].add(r["partition"])
    for v in split["pilot"]["videos"] + [e["video"] for e in split["pilot"]["extra_scenes"].values()]:
        out[stem(v)].add("pilot")
    for ds in donors.values():
        for d in ds:
            out[stem(d)].add("donor")
    return out


def rescan_check(prep):
    """Are the 3RScan scans of the benchmark reference scans (one per scene)? Writes split_3rscan.json."""
    split = json.load(open(f"{ROOT}/{prep}/split.json"))
    refs, files = {}, {}
    for part in ("train", "val", "test"):
        path = f"{ROOT}/{RSCAN_META.format(part)}"
        ids = open(path).read().split()
        assert len(ids) == len(set(ids)) and all(dataset_of(i) == "3RScan" for i in ids), path
        files[part] = {"path": RSCAN_META.format(part), "url": RSCAN_URL.format(part), "references": len(ids),
                       "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
        for i in ids:
            assert i not in refs, i
            refs[i] = part
    scans = sorted(s for s in split["scenes"] if dataset_of(s) == "3RScan")
    rows = {s: {"reference_list": refs.get(s), "partition": split["scenes"][s]} for s in scans}
    unresolved = [s for s in scans if s not in refs]
    out = {"rule": "see src/mvp/mechanistic_interpretability/datasets/orientation_subspace_dataset/room_split.py (--rescan-check)", "source_commit": RSCAN_COMMIT, "files": files,
           "references_total": len(refs), "scans": rows, "all_reference_scans": not unresolved, "unresolved": unresolved,
           "conclusion": (f"all {len(scans)} 3RScan scans of the benchmark are reference scans, so they are {len(scans)} different "
                          "scenes and none is a rescan of another: every one is its own room, as in split.json") if not unresolved else
                         "some scans are not reference scans: their scene is unresolved without the full mapping (3RScan.json)"}
    json.dump(out, open(f"{ROOT}/{prep}/split_3rscan.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("references_total", "scans", "all_reference_scans", "unresolved", "conclusion")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--prior", default="results/explainability")
    ap.add_argument("--rescan-check", action="store_true", help="only the 3RScan reference check (split_3rscan.json)")
    args = ap.parse_args()
    if args.rescan_check:
        return rescan_check(args.prep)
    labels = json.load(open(f"{ROOT}/{args.prep}/labels.json"))["labels"]
    meta = f"{ROOT}/{ARKIT_META}"
    visits = {r["video_id"]: r["visit_id"] for r in csv.DictReader(open(meta))}
    room = room_rule(visits)
    scenes = sorted({r["scene"] for r in labels})
    assert all(dataset_of(s) == next(r["dataset"] for r in labels if r["scene"] == s) for s in scenes)
    assert all(visits.get(s, "NA") != "NA" for s in scenes if dataset_of(s) == "ARKitScenes")
    pv = prior_videos(args.prior)
    unmapped = sorted(v for v in pv if dataset_of(v) == "ARKitScenes" and visits.get(v, "NA") == "NA")
    prior_rooms = collections.defaultdict(set)
    for v, roles in pv.items():
        if dataset_of(v) == "ARKitScenes" and v in unmapped:
            prior_rooms[f"arkit_video_{v}"] |= roles
        else:
            prior_rooms[room(v)] |= roles

    toward = [r for r in labels if r["four"] and not r["away"]]
    R = collections.defaultdict(lambda: {"scenes": set(), "dataset": None, "toward": 0, "quadrants": collections.Counter()})
    for s in scenes:
        R[room(s)]["scenes"].add(s); R[room(s)]["dataset"] = dataset_of(s)
    for r in toward:
        R[room(r["scene"])]["toward"] += 1; R[room(r["scene"])]["quadrants"][r["answer"]] += 1

    part = {k: ("discovery" if k in prior_rooms else None) for k in R}
    rng = np.random.default_rng(SEED)
    draws = {}
    for ds in sorted({v["dataset"] for v in R.values()}):
        ks = sorted(k for k in R if R[k]["dataset"] == ds)
        if any(part[k] == "discovery" for k in ks):
            continue
        total, have, order = sum(R[k]["toward"] for k in ks), 0, [ks[i] for i in rng.permutation(len(ks))]
        draws[ds] = []
        for k in order:
            if have >= DISC_SHARE * total:
                break
            if R[k]["toward"] == 0:
                continue
            part[k] = "discovery"; have += R[k]["toward"]; draws[ds].append(k)
    for k in part:
        part[k] = part[k] or "confirmation"

    # 3RScan: largest share of object names between two scans (a rescan of one room would repeat nearly all objects)
    ann = {s["scene_id"]: s for s in json.load(open(f"{snapshot()}/metadata/3d_annotation.json"))}
    bag = {s: collections.Counter(o["name"] for o in ann[s]["objects"]) for s in scenes}
    jac = lambda a, b: sum((bag[a] & bag[b]).values()) / sum((bag[a] | bag[b]).values())
    rs = [s for s in scenes if dataset_of(s) == "3RScan"]
    top3r = max(((jac(a, b), a, b) for a, b in itertools.combinations(rs, 2)), default=None)

    scene_part = {s: part[room(s)] for s in scenes}
    tab = lambda P, f: dict(sorted(collections.Counter(f(r) for r in toward if scene_part[r["scene"]] == P).items()))
    summary = {}
    for P in ("discovery", "confirmation"):
        rooms_p = [k for k in R if part[k] == P]
        summary[P] = {"rooms": len(rooms_p), "rooms_with_toward": sum(R[k]["toward"] > 0 for k in rooms_p),
                      "videos": sum(len(R[k]["scenes"]) for k in rooms_p),
                      "toward": sum(R[k]["toward"] for k in rooms_p),
                      "by_quadrant": tab(P, lambda r: r["answer"]),
                      "by_front_back": tab(P, lambda r: r["answer"].split("-")[0]),
                      "by_side": tab(P, lambda r: r["answer"].split("-")[1]),
                      "by_dataset": tab(P, lambda r: r["dataset"]),
                      "rooms_by_quadrant": {q: sum(R[k]["quadrants"][q] > 0 for k in rooms_p)
                                            for q in ("front-left", "front-right", "back-left", "back-right")},
                      "prior_viewed_rooms": sum(k in prior_rooms for k in rooms_p)}
    out = {"rule": "see src/mvp/mechanistic_interpretability/datasets/orientation_subspace_dataset/room_split.py", "seed": SEED, "disc_share": DISC_SHARE,
           "arkit_metadata": {"path": ARKIT_META, "url": ARKIT_URL,
                              "sha256": hashlib.sha256(open(meta, "rb").read()).hexdigest()},
           "arkit_prior_videos_without_visit": unmapped,
           "rescan_check_3rscan": {"max_object_name_share": round(top3r[0], 3), "pair": top3r[1:]} if top3r else None,
           "drawn_into_discovery": draws, "summary": summary,
           "scenes": scene_part,
           "rooms": {k: {"partition": part[k], "dataset": v["dataset"], "scenes": sorted(v["scenes"]),
                         "toward": v["toward"], "quadrants": dict(v["quadrants"]),
                         "prior_roles": sorted(prior_rooms.get(k, ()))} for k, v in sorted(R.items())}}
    path = f"{ROOT}/{args.prep}/split.json"
    assert not os.path.exists(path), f"{path} exists: the split is frozen"
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("arkit_prior_videos_without_visit", "rescan_check_3rscan", "drawn_into_discovery", "summary")}, indent=1))
    print("written:", path)


if __name__ == "__main__":
    main()
