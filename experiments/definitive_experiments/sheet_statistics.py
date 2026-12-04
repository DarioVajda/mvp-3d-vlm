"""Experiment 7: pipeline_v4's scene sheets against their gold counterparts, without a model (7_sheet_statistics.md).

Reads pipeline_v4's sheets root (build_pipeline_v4.py: each question's pipeline sheet and its gold sheet, with the same
object names), the trimmed boxes its relations use (the build's work folder), and VSI-Bench's questions; runs on a CPU.

  PYTHONPATH=src python experiments/definitive_experiments/sheet_statistics.py [--root R] [--trimmed T] [--write-file]

Writes <DEF_OUT>/sheet_statistics/: 7.md (the Results block; --write-file also puts it in 7_sheet_statistics.md) and one
CSV per unit: questions.csv, classes.csv (scene x named class), objects.csv (pipeline rows matched to gold objects),
pairs.csv (pairs of single-object classes), scenes.csv. Every measure is summarised by n, mean, std, median, 10th and
90th percentile. The units and rules (7_sheet_statistics.md, Design):

  classes        a scene's named classes (the questions' prompts without `room`, scorecard.named) less room fragments.
                 Their rows come from the undeduplicated sheet folders (a class's rows are the same in each); gold's
                 from the scene's gold sheets
  alignment      per scene, gold ~ s R_z(yaw) p + t (z up in both) from every row and gold object of the named classes:
                 RANSAC over pairs of same-class candidates from two classes, scored by one-to-one matches within
                 INLIER m, refitted on them (align_scene); aligned with MIN_INLIERS matches from two classes or more.
                 Its scale is gold's metres per pipeline metre (v4's scale error); a full 3D similarity on the matches
                 gives the tilt between the two ups (MIN_TILT or more)
  matching       under the scene's alignment: a row is near a gold object of its class when its centre is within MARGIN
                 m of the gold box; each row goes to its nearest one. A gold object with no row near is missed, with two
                 or more split; a row near none is a false row; a row whose box holds two or more gold centres is a
                 merge. One-to-one pairs (closest centres first, among near pairs) give the size and position errors;
                 a pair's position error is measured under a rigid least-squares fit (the sheet's own metres) on the
                 alignment's matches of the other classes (leave one class out)
"""
import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "2026-11-18-scene-sheet-formats"))
import build_pipeline_v4 as build  # noqa: E402
import definitive as d  # noqa: E402
import explore_sheets as es  # noqa: E402
import pipeline_scorecard as sc  # noqa: E402

MARGIN = 0.5  # m: a row is near a gold object when its centre is this close to the gold box (scorecard, diagnosis)
INLIER = 0.6  # m: an alignment correspondence's residual (explore_sheets.align)
MIN_SEPARATION = 0.5  # m: a RANSAC pair's horizontal separation in gold, so that it fixes the yaw
MIN_INLIERS = 3
MIN_TILT = 4
SCALE_RANGE = (0.5, 2.0)  # the alignment's scale, gold metres per pipeline metre
MAX_HYPOTHESES = 20_000
SEED = 0
INFLATED = sc.BOX_INFLATED  # 1.5
# [low, high): the gold object's longest side, and the frames (of 16) the row was detected in
SIZE_BINS = [(0.0, 0.5, "small (< 0.5 m)"), (0.5, 1.5, "medium (0.5-1.5 m)"), (1.5, np.inf, "large (>= 1.5 m)")]
FRAME_BINS = [(1, 2, "1 frame"), (2, 4, "2-3 frames"), (4, 8, "4-7 frames"), (8, 17, "8-16 frames")]
DATASETS = ["arkitscenes", "scannet", "scannetpp"]
DIRECTION = re.compile(r"is to (?:your ([\w-]+)|the ([\w-]+) of the .+?)\.$", re.M)
ABS_RELATION = re.compile(r"Closest-point distance between the .+? and the .+?: ([\d.]+) m\.")
REL_RELATION = re.compile(r"Closest to the .+?: (.+?)\.$", re.M)
START, END = "<!-- make_table:start -->", "<!-- make_table:end -->"


# ---------------------------------------------------------------------------- reading

def read(path):
    return sc.read(path)


def centre(r):
    return np.array([float(r[k]) for k in "xyz"])


def extent(r):
    return np.array([float(r[f"size_{k}"]) for k in "xyz"])


def frames_of(r):
    """The sheet frames (0-15) a pipeline row was detected in, from its frame flags."""
    return [int(k.split("_")[1]) for k, v in r.items() if k.startswith("frame_") and v == "1"]


def scene_class_rows(root, folders, problems, where, spread=None):
    """{class: rows} over sheet folders, from the first folder (sorted) that has the class. A class's rows are the same
    tracks, seen in the same frames, in each folder (tracking, the score filter and the merge are per class and scene);
    a folder with other tracks or frames is reported in problems. Their centres differ a little, since the sheet
    creator subsamples each folder's points with one random generator over its prompts: spread, a dict, gets each
    class's largest distance between one row's centres in two folders."""
    out = {}
    for folder in sorted(folders):
        by_class = defaultdict(list)
        for r in read(Path(root) / folder / "objects.csv"):
            by_class[r["concept"]].append(r)
        for c, rows in by_class.items():
            if c not in out:
                out[c] = rows
                if spread is not None:
                    spread[c] = 0.0
                continue
            a = sorted(out[c], key=lambda r: int(r["track_id"]))
            b = sorted(rows, key=lambda r: int(r["track_id"]))
            if [(r["track_id"], r.get("num_frames")) for r in a] != [(r["track_id"], r.get("num_frames")) for r in b]:
                problems.append(f"{where} {c}: {folder} has other tracks or frames than another folder")
            elif spread is not None:
                spread[c] = max([spread[c]] + [float(np.linalg.norm(centre(x) - centre(y))) for x, y in zip(a, b)])
    return out


def named_classes(questions):
    return list(dict.fromkeys(c for q in questions for c in sc.named(q) if c not in sc.FRAGMENTS))


# ---------------------------------------------------------------------------- alignment

def rot_z(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fit(P, G, scale=False):
    """(s, R, t) minimising sum |G - (s R P + t)|^2 with R a rotation about z (s = 1 unless scale)."""
    P, G = np.asarray(P, float), np.asarray(G, float)
    mp, mg = P.mean(0), G.mean(0)
    p, g = P - mp, G - mg
    theta = math.atan2(float((p[:, 0] * g[:, 1] - p[:, 1] * g[:, 0]).sum()),
                       float((p[:, 0] * g[:, 0] + p[:, 1] * g[:, 1]).sum()))
    R = rot_z(theta)
    s = float(((p @ R.T) * g).sum() / max((p * p).sum(), 1e-12)) if scale else 1.0
    return s, R, mg - s * R @ mp


def apply(T, X):
    s, R, t = T
    return s * np.asarray(X, float) @ R.T + t


def invert(T, Y):
    s, R, t = T
    return (np.asarray(Y, float) - t) @ R / s


def candidates(pipe, gold, classes):
    """Every (class, row index, gold index) pairing a pipeline row with a gold object of its class, with their centres:
    (keys, P, G)."""
    keys, P, G = [], [], []
    for c in classes:
        for i, r in enumerate(pipe.get(c, [])):
            for j, g in enumerate(gold.get(c, [])):
                keys.append((c, i, j))
                P.append(centre(r))
                G.append(centre(g))
    return keys, np.array(P).reshape(-1, 3), np.array(G).reshape(-1, 3)


def one_to_one(keys, P, G, T):
    """The candidates within INLIER m of their gold object after T, one per row and per gold object, closest first:
    [(candidate index, residual)]."""
    res = np.linalg.norm(apply(T, P) - G, axis=1)
    used_rows, used_golds, out = set(), set(), []
    for k in np.argsort(res):
        if res[k] >= INLIER:
            break
        c, i, j = keys[k]
        if (c, i) in used_rows or (c, j) in used_golds:
            continue
        used_rows.add((c, i))
        used_golds.add((c, j))
        out.append((int(k), float(res[k])))
    return out


def align_scene(keys, P, G, seed=SEED):
    """The scene's alignment, gold ~ s R_z(yaw) p + t (z up in both), from every row and gold object of the named
    classes: RANSAC over pairs of candidates of two different classes at least MIN_SEPARATION apart in gold (at most
    MAX_HYPOTHESES, drawn with seed), each scored by its one-to-one matches within INLIER m (then the classes they
    cover, then their summed residual), the scale kept within SCALE_RANGE; then refitted on the matches until they no
    longer change. The scale is fitted so that v4's own scale error does not stop the match; position errors are then
    measured under rigid fits (rigid_fit). Returns (T, matched candidate indices) or None with fewer than MIN_INLIERS
    matches or matches from one class."""
    n = len(keys)
    hyps = [(a, b) for a, b in itertools.combinations(range(n), 2)
            if keys[a][0] != keys[b][0] and np.linalg.norm(G[a, :2] - G[b, :2]) >= MIN_SEPARATION]
    if len(hyps) > MAX_HYPOTHESES:
        rng = np.random.default_rng(seed)
        hyps = [hyps[k] for k in sorted(rng.choice(len(hyps), MAX_HYPOTHESES, replace=False))]
    best = None
    for a, b in hyps:
        T = fit(P[[a, b]], G[[a, b]], scale=True)
        if not SCALE_RANGE[0] <= T[0] <= SCALE_RANGE[1]:
            continue
        m = one_to_one(keys, P, G, T)
        key = (len(m), len({keys[k][0] for k, _ in m}), -sum(r for _, r in m))
        if best is None or key > best[0]:
            best = (key, [k for k, _ in m])
    if best is None or len(best[1]) < MIN_INLIERS:
        return None
    matched = best[1]
    for _ in range(10):
        T = fit(P[matched], G[matched], scale=True)
        new = [k for k, _ in one_to_one(keys, P, G, T)]
        if sorted(new) == sorted(matched) or len(new) < MIN_INLIERS:
            break
        matched = new
    T = fit(P[matched], G[matched], scale=True)
    if len({keys[k][0] for k in matched}) < 2:
        return None
    return T, matched


def rigid_fit(keys, P, G, matched, exclude=None, scale=False):
    """A least-squares fit (rigid unless scale) on the matched candidates, without class exclude (leave one class
    out); None with fewer than two left."""
    use = [k for k in matched if keys[k][0] != exclude]
    return fit(P[use], G[use], scale) if len(use) >= 2 else None


def tilt_deg(P, G, matched):
    """The angle between the pipeline's up and gold's up from a full 3D similarity (explore_sheets.umeyama) on the
    matched candidates, or None with fewer than MIN_TILT."""
    if len(matched) < MIN_TILT:
        return None
    _, R, _ = es.umeyama(P[matched], G[matched])
    return math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))


# ---------------------------------------------------------------------------- matching

def box_distance(point, box_centre, box_extent):
    """The distance from a point to an axis-aligned box (0 inside it)."""
    return float(np.linalg.norm(np.maximum(0, np.abs(point - box_centre) - box_extent / 2)))


def match_class(rows, golds, T):
    """Rows and gold objects of one class under alignment T: {"nearest": per row its gold index or None, "near_count":
    per gold object the rows near it, "merges": per row the gold centres inside its box, "pairs": one-to-one (row,
    gold) pairs, closest centres first among near pairs}."""
    q = [apply(T, centre(r)) for r in rows]
    dist = [[box_distance(qi, centre(g), extent(g)) for g in golds] for qi in q]
    cdist = [[float(np.linalg.norm(qi - centre(g))) for g in golds] for qi in q]
    nearest = []
    for i in range(len(rows)):
        j = min(range(len(golds)), key=lambda k: (dist[i][k], cdist[i][k])) if golds else None
        nearest.append(j if j is not None and dist[i][j] <= MARGIN else None)
    near_count = [sum(n == j for n in nearest) for j in range(len(golds))]
    inside = [invert(T, centre(g)) for g in golds]
    merges = [sum(bool(np.all(np.abs(u - centre(r)) <= extent(r) / 2)) for u in inside) for r in rows]
    candidates = sorted((cdist[i][j], i, j) for i in range(len(rows)) for j in range(len(golds))
                        if dist[i][j] <= MARGIN)
    used_r, used_g, pairs = set(), set(), []
    for _, i, j in candidates:
        if i not in used_r and j not in used_g:
            pairs.append((i, j))
            used_r.add(i)
            used_g.add(j)
    return {"nearest": nearest, "near_count": near_count, "merges": merges, "pairs": pairs}


def size_measures(p_ext, g_ext, prefix=""):
    """Pipeline over gold: the height (z), the longer and the shorter horizontal side (sorted: gold boxes are turned to
    fit their objects, the pipeline's follow the axes), the longest side, the volume; the longest side's difference."""
    ph, gh = sorted(p_ext[:2]), sorted(g_ext[:2])
    ratio = lambda a, b: float(a / b) if b > 0 else np.nan  # noqa: E731
    out = {"height ratio": ratio(p_ext[2], g_ext[2]), "longer horizontal ratio": ratio(ph[1], gh[1]),
           "shorter horizontal ratio": ratio(ph[0], gh[0]), "longest side ratio": ratio(p_ext.max(), g_ext.max()),
           "volume ratio": ratio(np.prod(p_ext), np.prod(g_ext)),
           "longest side difference (m)": float(p_ext.max() - g_ext.max())}
    out["over 1.5x (longest side)"] = float(out["longest side ratio"] > INFLATED)
    return {prefix + k: v for k, v in out.items()}


def bin_of(value, bins):
    return next((name for lo, hi, name in bins if lo <= value < hi), None)


# ---------------------------------------------------------------------------- the trimmed boxes

class Trimmed:
    """The trimmed boxes (trimmed_sheets.py's, the relations' boxes) of the root's rows, in metres: the same track in
    the undeduplicated folder, its box scaled by the scene's scale. None where the work folder is not there."""

    def __init__(self, path, scales):
        self.path, self.scales, self.cache = Path(path) if path else None, scales, {}
        self.ok = self.path is not None and self.path.is_dir()

    def extent(self, folder, row, scene):
        if not self.ok:
            return None
        key = str(folder)
        if key not in self.cache:
            f = self.path / folder / "objects.csv"
            self.cache[key] = {(r["concept"], r["track_id"]): r for r in read(f)} if f.is_file() else {}
        t = self.cache[key].get((row["concept"], row["track_id"]))
        if t is None or t["num_frames"] != row["num_frames"]:
            return None
        return extent(t) * self.scales[scene]["scale"]


# ---------------------------------------------------------------------------- the fixed rules and the relations

def option_letters(q):
    """{option text: letter} of a multiple-choice question."""
    opts = q["options"].split(" | ") if q["options"] else []
    return {o.split(".", 1)[1].strip(): o.split(".", 1)[0].strip() for o in opts}


def direction_rule(q, rows, axes):
    """The direction the rows imply (each of the three objects once), as an option letter, or None."""
    m = re.search(r"standing by the (.+?) and facing the (.+?), is the (.+?) (?:to (?:my|the)|in)", q["question"])
    if not m:
        return None
    pos = {}
    for name in m.groups():
        mine = [r for r in rows if r["concept"] == name]
        if len(mine) != 1:
            return None
        pos[name] = centre(mine[0])
    by, facing, target = m.groups()
    word = (build.upright_direction_word if axes == "upright" else es.direction_word)(
        q["question_type"], pos[by], pos[facing], pos[target])
    return option_letters(q).get(word)


def order_rule(q, rows):
    """Appearance order (pipeline sheets only): the named classes by the first frame a row of theirs was detected in;
    the option with the most pairs in that order (ties: the first option). None unless every class has a row."""
    names = [c for c in sc.named(q)]
    first = {}
    for c in names:
        frames = [f for r in rows if r["concept"] == c for f in frames_of(r)]
        if not frames:
            return None
        first[c] = min(frames)
    best = None
    for text, letter in sorted(option_letters(q).items(), key=lambda kv: kv[1]):
        order = [x.strip() for x in text.split(",")]
        if sorted(order) != sorted(names):
            continue
        agree = sum(first[a] < first[b] for a, b in itertools.combinations(order, 2))
        if best is None or agree > best[0]:
            best = (agree, letter)
    return best[1] if best else None


def rules(q, rows, axes, pipeline):
    """{task: (applies, score)} of the fixed rules reading only this sheet (scorecard.rule_score, k = 1 in metres; a
    rule that does not apply scores 0)."""
    t, names = q["question_type"], sc.named(q)
    have = {r["concept"] for r in rows}
    if t in sc.RULE_TYPES:
        need = names[:1] if t in ("object_counting", "object_size_estimation") else names
        applies = set(need) <= have if t != "object_rel_distance" else names[-1] in have and bool(set(names[:-1]) & have)
        return applies, sc.rule_score(q, rows, 1.0)
    if t.startswith("object_rel_direction"):
        letter = direction_rule(q, rows, axes)
        return letter is not None, float(letter == q["ground_truth"])
    if t == "obj_appearance_order" and pipeline:
        letter = order_rule(q, rows)
        return letter is not None, float(letter == q["ground_truth"])
    return None


def gold_closest(q, golds):
    """The closest-point distance between the two named classes' gold boxes (abs distance), or None."""
    names = sc.named(q)
    a = [sc.box(r) for r in golds if r["concept"] == names[0]]
    b = [sc.box(r) for r in golds if len(names) > 1 and r["concept"] == names[1]]
    return min((sc.gap(x, y) for x in a for y in b), default=None)


def closest_letter(q, rows):
    """Relative distance: the letter of the candidate whose boxes come closest to the target's (scorecard's rule), or
    None without the target or any candidate."""
    *candidates, target = sc.named(q)
    gaps = {c: min((sc.gap(sc.box(a), sc.box(b)) for a in rows if a["concept"] == c for b in rows
                    if b["concept"] == target), default=np.inf) for c in candidates}
    best = min(gaps, key=gaps.get) if gaps else None
    return option_letters(q).get(best) if best is not None and np.isfinite(gaps[best]) else None


def relation_record(q, text, golds):
    """How good a pipeline_v4 relation is: absolute distance against the truth and gold's closest-point distance;
    relative distance's closest object and the direction against the truth and gold's own rule."""
    t, gt = q["question_type"], q["ground_truth"]
    rec = {"id": int(q["id"]), "question_type": t, "dataset": q["scene"].split("/")[0]}
    if t == "object_abs_distance":
        m = ABS_RELATION.search(text)
        if m:
            v, truth = float(m.group(1)), float(gt)
            rec.update({"stated (m)": v, "MRA of the stated distance": sc.mra(v, truth),
                        "relative error": abs(v - truth) / truth})
            g = gold_closest(q, golds)
            if g is not None:
                rec["stated − gold closest-point (m)"] = v - g
    elif t == "object_rel_distance":
        m = REL_RELATION.search(text)
        if m:
            letter = option_letters(q).get(m.group(1).strip())
            rec["closest object right"] = float(letter == gt)
            gold_letter = closest_letter(q, golds)
            if gold_letter is not None:
                rec["agrees with gold's rule"] = float(letter == gold_letter)
    elif t.startswith("object_rel_direction"):
        m = DIRECTION.search(text)
        if m:
            letter = option_letters(q).get(m.group(1) or m.group(2))
            rec["direction right"] = float(letter == gt)
            gold_letter = direction_rule(q, golds, "upright")  # gold: the dataset's frame, z up
            if gold_letter is not None:
                rec["agrees with gold's rule"] = float(letter == gold_letter)
    return rec


# ---------------------------------------------------------------------------- one scene

def scene_records(root, scene, questions, scales, trimmed, problems):
    """The records of one scene: its questions, classes, matched objects, single-object pairs and the scene itself."""
    root = Path(root)
    name = build.scene_name(scene)
    dataset = scene.split("/")[0]
    plain = {q["pipeline_sheet"].split("__q")[0] for q in questions}  # the undeduplicated folders
    spread = {}
    pipe = scene_class_rows(root, plain, problems, f"{scene} pipeline", spread)
    gold = scene_class_rows(root, {q["gold_sheet"] for q in questions}, problems, f"{scene} gold")
    classes = named_classes(questions)
    folder_of = {}  # class -> an undeduplicated folder holding its rows (for the trimmed boxes)
    for folder in sorted(plain):
        for r in read(root / folder / "objects.csv"):
            folder_of.setdefault(r["concept"], folder)
    single = [c for c in classes if len(gold.get(c, [])) == 1 and pipe.get(c)]  # for the alignment-free pairs
    keys, P, G = candidates(pipe, gold, classes)
    found = align_scene(keys, P, G)
    matched = found[1] if found else []
    similar = found[0] if found else None  # for matching: gold's frame, v4's scale error absorbed
    rigid = rigid_fit(keys, P, G, matched) if found else None  # for positions: the sheet's own metres
    upright_record = root / name / build.LABEL / "scene" / "upright.json"
    frame = json.loads(upright_record.read_text()) if upright_record.is_file() else {}
    cams = read(root / sorted(plain)[0] / "cameras.csv") if plain else []
    srec = {"scene": scene, "dataset": dataset, "named classes": len(classes),
            "candidate pairs": len(keys), "aligned": found is not None, "alignment matches": len(matched),
            "alignment classes": len({keys[k][0] for k in matched}), "floor found": (frame.get("method") == "floor") if frame else None,
            "camera height (m)": float(np.median([float(r["z"]) for r in cams])) if cams else np.nan,
            "floor normal vs cameras' up (deg)": (frame.get("diagnostics") or {}).get("tilt_from_cameras_deg")}
    if similar:
        s = similar[0]
        srec["fitted scale (gold m per pipeline m)"] = s
        v = scales[scene]
        truth = v["scale"] * s  # metres per reconstruction unit, by gold
        for key, label in (("scale", "median (used)"), ("priors", "priors"), ("room_height", "room height"),
                           ("door_height", "door height")):
            if v.get(key):
                srec[f"{label} estimate / gold-fitted"] = v[key] / truth
    if found:
        srec["tilt between the ups (deg)"] = tilt_deg(P, G, matched)
    crecs, orecs = [], []
    for c in classes:
        rows, golds = pipe.get(c, []), gold.get(c, [])
        crec = {"scene": scene, "dataset": dataset, "class": c, "gold objects": len(golds), "pipeline rows": len(rows),
                "centre spread across the scene's sheets (m)": spread.get(c) if rows else None}
        if golds:
            crec.update({"rows − gold (signed)": len(rows) - len(golds), "|rows − gold|": abs(len(rows) - len(golds)),
                         "count equal": float(len(rows) == len(golds))})
        if found and golds and rows:
            m = match_class(rows, golds, similar)
            crec.update({"gold missed": sum(n == 0 for n in m["near_count"]),
                         "gold split": sum(n >= 2 for n in m["near_count"]),
                         "false rows": sum(n is None for n in m["nearest"]),
                         "merged rows": sum(n >= 2 for n in m["merges"])})
            loco = rigid_fit(keys, P, G, matched, exclude=c)
            loco_sim = rigid_fit(keys, P, G, matched, exclude=c, scale=True)
            for i, j in m["pairs"]:
                r, g = rows[i], golds[j]
                rec = {"scene": scene, "dataset": dataset, "class": c, "track_id": r["track_id"],
                       "frames detected": int(r["num_frames"]),
                       "frames bin": bin_of(int(r["num_frames"]), FRAME_BINS),
                       "gold longest side (m)": float(extent(g).max()),
                       "size bin": bin_of(float(extent(g).max()), SIZE_BINS),
                       **size_measures(extent(r), extent(g))}
                te = trimmed.extent(folder_of.get(c, ""), r, scene)
                if te is not None:
                    rec.update(size_measures(te, extent(g), "trimmed: "))
                for label, T in (("", rigid), ("held out: ", loco), ("held out, scale fitted: ", loco_sim)):
                    if T is None:
                        continue
                    e = apply(T, centre(r)) - centre(g)
                    rec.update({f"{label}position error (m)": float(np.linalg.norm(e)),
                                f"{label}horizontal error (m)": float(np.linalg.norm(e[:2])),
                                f"{label}vertical error (m)": float(abs(e[2]))})
                orecs.append(rec)
        elif found and golds:  # the class was not detected: each gold object missed
            crec.update({"gold missed": len(golds), "gold split": 0, "false rows": 0, "merged rows": 0})
        if rows and not golds:  # needs no alignment
            crec["rows of a class gold lacks"] = len(rows)
        crecs.append(crec)
    precs = []
    for a, b in itertools.combinations(single, 2):
        pa, pb = sc.most_seen(pipe[a]), sc.most_seen(pipe[b])
        ga, gb = gold[a][0], gold[b][0]
        dg = float(np.linalg.norm(centre(ga) - centre(gb)))
        if dg <= 0.1:
            continue
        dp = float(np.linalg.norm(centre(pa) - centre(pb)))
        precs.append({"scene": scene, "dataset": dataset, "pair": f"{a} / {b}", "gold distance (m)": dg,
                      "centre distance error (m)": abs(dp - dg), "centre distance relative error": abs(dp / dg - 1),
                      "closest-point gap error (m)": abs(sc.gap(sc.box(pa), sc.box(pb)) - sc.gap(sc.box(ga), sc.box(gb)))})
    return srec, crecs, orecs, precs


def question_records(root, questions, relations):
    """Per question: the sheets' sizes, what the pipeline sheet has of the named objects, the relations, the rules."""
    root = Path(root)
    qrecs, rrecs = [], []
    for q in questions:
        shown, golds = read(root / q["pipeline_sheet"] / "objects.csv"), read(root / q["gold_sheet"] / "objects.csv")
        axes = json.loads((root / q["pipeline_sheet"] / "question.json").read_text()).get("axes", "camera0")
        names = [c for c in sc.named(q) if c not in sc.FRAGMENTS]
        have, gold_have = {r["concept"] for r in shown}, {r["concept"] for r in golds}
        rec = {"id": int(q["id"]), "scene": q["scene"], "dataset": q["scene"].split("/")[0],
               "question_type": q["question_type"], "pipeline rows": len(shown), "gold rows": len(golds),
               "pipeline rows of named objects": sum(r["concept"] in names for r in shown),
               "rows − gold rows (signed)": len(shown) - len(golds), "|rows − gold rows|": abs(len(shown) - len(golds)),
               "empty sheet": float(not shown), "with relations": float(int(q["id"]) in relations)}
        if names:
            rec.update({"named classes": len(names), "named found": sum(c in have for c in names),
                        "every named object found": float(set(names) <= have),
                        "missed, gold has the class": sum(c not in have and c in gold_have for c in names),
                        "missed, gold lacks the class": sum(c not in have and c not in gold_have for c in names)})
        for label, rows, pipeline in (("pipeline", shown, True), ("gold", golds, False)):
            out = rules(q, rows, axes if pipeline else "upright", pipeline)
            if out is not None:
                rec[f"{label} rule applies"], rec[f"{label} rule score"] = float(out[0]), out[1]
        qrecs.append(rec)
        if int(q["id"]) in relations:
            rrecs.append(relation_record(q, relations[int(q["id"])], golds))
    return qrecs, rrecs


# ---------------------------------------------------------------------------- summaries

def summary(values):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.{digits}f}"


def md_cell(text):
    """text for a markdown table cell: its bars escaped, so a measure like |rows − gold| does not split the row."""
    return str(text).replace("|", "\\|")


def stats_table(df, columns, scale=None):
    """Measure | n | mean | std | median | p10 | p90 for each column of df present; scale: {column: factor} (e.g. 100
    for shares, written in %)."""
    lines = ["| Measure | n | mean | std | median | p10 | p90 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for c in columns:
        if c not in df:
            continue
        s = summary(df[c].tolist())
        k = (scale or {}).get(c, 1)
        name = md_cell(c) + (" (%)" if k == 100 else "")
        if not s["n"]:
            lines.append(f"| {name} | 0 | – | – | – | – | – |")
            continue
        lines.append(f"| {name} | {s['n']} | " + " | ".join(fmt(s[x] * k, 1 if k == 100 else 3)
                                                             for x in ("mean", "std", "median", "p10", "p90")) + " |")
    return "\n".join(lines)


def by_group_table(df, columns, group, groups, scale=None):
    """Mean ± std (n) of each column, overall and per group."""
    head = ["Measure", "all"] + groups
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for c in columns:
        if c not in df:
            continue
        k = (scale or {}).get(c, 1)
        cells = []
        for part in [df] + [df[df[group] == g] for g in groups]:
            s = summary(part[c].tolist()) if c in part else {"n": 0}
            cells.append("–" if not s["n"] else f"{s['mean'] * k:.{1 if k == 100 else 3}f} ± "
                         f"{s['std'] * k:.{1 if k == 100 else 3}f} ({s['n']})")
        lines.append(f"| {md_cell(c)}{' (%)' if k == 100 else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def with_gold(classes):
    """The scene x class records whose class gold has objects of."""
    return classes[classes["gold objects"] > 0] if "gold objects" in classes else classes


def shares(columns):
    return {c: 100 for c in columns}


def report(questions_df, classes_df, objects_df, pairs_df, scenes_df, relations_df, trimmed_ok, root):
    out = []
    add = out.extend
    q, c, o, p, s, r = questions_df, classes_df, objects_df, pairs_df, scenes_df, relations_df
    add([f"Sheets root `{root}`: {len(s)} scenes, {len(q)} questions, {len(c)} scene × class pairs, "
         f"{len(o)} pipeline rows matched one to one to gold objects. Every measure: n, mean, std, median, 10th and "
         "90th percentile; shares in %.", ""])
    add(["### 1. The sheets as the model sees them (per question)", "",
         stats_table(q, ["pipeline rows", "pipeline rows of named objects", "gold rows", "rows − gold rows (signed)",
                         "|rows − gold rows|", "empty sheet", "with relations"],
                     shares(["empty sheet", "with relations"])), ""])
    add(["### 2. Object sizes (matched objects; pipeline over gold)", "",
         "Heights are along z in both sheets; the horizontal sides are sorted, since gold boxes are turned to fit their "
         "objects and the pipeline's follow the axes.", "",
         stats_table(o, ["gold longest side (m)", "longest side difference (m)", "longest side ratio", "height ratio",
                         "longer horizontal ratio", "shorter horizontal ratio", "volume ratio",
                         "over 1.5x (longest side)"], shares(["over 1.5x (longest side)"])), ""])
    if trimmed_ok:
        add(["The relations' trimmed boxes (10th-90th percentile of each object's points) against gold:", "",
             stats_table(o, ["trimmed: longest side ratio", "trimmed: height ratio", "trimmed: longer horizontal ratio",
                             "trimmed: shorter horizontal ratio", "trimmed: volume ratio",
                             "trimmed: over 1.5x (longest side)"], shares(["trimmed: over 1.5x (longest side)"])), ""])
    else:
        add(["The trimmed boxes were not compared: the build's work folder (its v4/trimmed) is not there.", ""])
    add(["### 3. Detection (per question and named class)", "",
         stats_table(q, ["named classes", "named found", "every named object found", "missed, gold has the class",
                         "missed, gold lacks the class"], shares(["every named object found"])), ""])
    if "named classes" in q:
        recall = 100 * q["named found"].sum() / q["named classes"].sum()
        add([f"Named objects found: {recall:.1f}% of {int(q['named classes'].sum())} (question, named class) pairs.", ""])
    if len(with_gold(c)):
        per_class = with_gold(c).groupby("class").agg(
            n=("class", "size"), found=("pipeline rows", lambda x: 100 * float((x > 0).mean())),
            signed=("rows − gold (signed)", "mean"))
        worst = per_class[per_class["n"] >= 3].sort_values("found").head(15)
        add(["The classes found least often (scenes with the class in gold, at least 3):", "",
             "| Class | Scenes | Found in (%) | Rows − gold, mean |", "|---|---:|---:|---:|"]
            + [f"| {k} | {v.n} | {v.found:.1f} | {v.signed:+.2f} |" for k, v in worst.iterrows()] + [""])
    add(["### 4. Counts and matching (per scene × named class with gold objects)", "",
         "Counts are the undeduplicated sheets' rows. Matching needs the scene's alignment (section 5): a row is near a "
         f"gold object of its class when its centre is within {MARGIN} m of the gold box.", "",
         stats_table(with_gold(c),
                     ["gold objects", "pipeline rows", "rows − gold (signed)", "|rows − gold|", "count equal",
                      "gold missed", "gold split", "false rows", "merged rows",
                      "centre spread across the scene's sheets (m)"], shares(["count equal"])), "",
         "The centre spread: a class's rows are the same tracks in every sheet of its scene, but the sheet creator "
         "subsamples each sheet's points, so the same row's centre moves a little from one question's sheet to "
         "another's.", ""])
    if "rows of a class gold lacks" in c:
        add([f"Rows of named classes gold has no object of: {int(c['rows of a class gold lacks'].sum())}.", ""])
    add(["### 5. Alignment, scale and the upright frame (per scene)", "",
         f"Yaw, translation and scale (z up in both), from every row and gold object of the named classes (RANSAC, "
         f"one-to-one matches within {INLIER} m); {int(s['aligned'].sum())} of {len(s)} scenes aligned (at least "
         f"{MIN_INLIERS} matches from two classes or more). Its scale is gold's metres per pipeline metre (1: right); each "
         "of v4's estimates is over the scale gold implies.", "",
         stats_table(s, ["candidate pairs", "alignment matches", "alignment classes",
                         "fitted scale (gold m per pipeline m)",
                         "median (used) estimate / gold-fitted", "priors estimate / gold-fitted",
                         "room height estimate / gold-fitted", "door height estimate / gold-fitted",
                         "tilt between the ups (deg)", "floor normal vs cameras' up (deg)", "camera height (m)",
                         "floor found"], shares(["floor found"])), ""])
    add(["### 6. Positions", "",
         "Matched objects, under a rigid least-squares fit (the sheet's own metres) on the alignment's matches of the "
         "other classes (held out), or of all classes, or held out with a scale fitted too (the layout's error alone):",
         "",
         stats_table(o, ["held out: position error (m)", "held out: horizontal error (m)",
                         "held out: vertical error (m)", "position error (m)", "horizontal error (m)",
                         "vertical error (m)", "held out, scale fitted: position error (m)"]), "",
         "Without any alignment: distances between pairs of classes with one gold object (the rows seen in the most "
         "frames), pipeline against gold:", "",
         stats_table(p, ["gold distance (m)", "centre distance error (m)", "centre distance relative error",
                         "closest-point gap error (m)"]), ""])
    add(["### 7. The relations (questions that get them)", "",
         stats_table(r, ["MRA of the stated distance", "relative error", "stated − gold closest-point (m)",
                         "closest object right", "direction right", "agrees with gold's rule"],
                     shares(["MRA of the stated distance", "closest object right", "direction right",
                             "agrees with gold's rule"])), ""])
    rows = []
    for t in sorted(q["question_type"].unique()):
        part = q[q["question_type"] == t]
        if "pipeline rule score" not in part or part["pipeline rule score"].isna().all():
            continue
        cell = lambda col: f"{100 * part[col].mean():.1f}" if col in part and part[col].notna().any() else "–"  # noqa
        rows.append(f"| {t} | {len(part)} | {cell('pipeline rule applies')} | {cell('pipeline rule score')} | "
                    f"{cell('gold rule applies')} | {cell('gold rule score')} |")
    add(["### 8. Fixed rules reading only the sheet (VSI-Bench's score ×100; 0 where the rule does not apply)", "",
         "counting: the asked class's rows; object size: its largest row's longest side; absolute distance: the "
         "smallest closest-point gap between the two classes; relative distance: the candidate closest to the target; "
         "relative direction: the direction the rows imply (each object once); appearance order: the order of each "
         "class's first detection (pipeline only).", "",
         "| Question type | n | Pipeline: applies | Pipeline: score | Gold: applies | Gold: score |",
         "|---|---:|---:|---:|---:|---:|"] + rows + [""])
    key_q = ["pipeline rows", "every named object found", "empty sheet"]
    key_c = ["|rows − gold|", "count equal", "gold missed", "gold split", "false rows"]
    key_o = ["longest side ratio", "height ratio", "over 1.5x (longest side)", "held out: position error (m)"]
    add(["### 9. Breakdowns", "", "Mean ± std (n), by dataset:", "",
         by_group_table(q, key_q, "dataset", DATASETS, shares(["every named object found", "empty sheet"])), "",
         by_group_table(with_gold(c), key_c, "dataset", DATASETS, shares(["count equal"])),
         "", by_group_table(o, key_o, "dataset", DATASETS, shares(["over 1.5x (longest side)"])), "",
         "By the gold object's size:", "",
         by_group_table(o, key_o, "size bin", [b[2] for b in SIZE_BINS], shares(["over 1.5x (longest side)"])), "",
         "By the frames the row was detected in:", "",
         by_group_table(o, key_o, "frames bin", [b[2] for b in FRAME_BINS], shares(["over 1.5x (longest side)"]))])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(d.PIPE_ROOT), help="pipeline_v4's sheets root")
    ap.add_argument("--trimmed", help="trimmed_sheets.py's sheets (default: <PIPE_WORK>/v4/trimmed)")
    ap.add_argument("--out", default=str(d.OUT / "sheet_statistics"))
    ap.add_argument("--no-root-check", action="store_true",
                    help="any root (e.g. a test build): skip the check against pipeline_v4's recorded hashes")
    ap.add_argument("--write-file", action="store_true", help="also put the block into 7_sheet_statistics.md")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    if not args.no_root_check:
        d.PIPE_ROOT = root
        d.fail(d.check_pipeline_root(), "pipeline_v4's sheets")
    trimmed_path = Path(args.trimmed) if args.trimmed else Path(
        os.environ.get("PIPE_WORK", d.REPO / "tasks/openvocab_adapter/out_v4_work")) / "v4" / "trimmed"
    scales = json.loads((root / build.SCALES_FILE).read_text())
    relations = {int(k): v for k, v in json.loads((root / build.RELATIONS_FILE).read_text()).items()}
    index = read(root / "index.csv")
    trimmed = Trimmed(trimmed_path, scales)
    problems, srecs, crecs, orecs, precs = [], [], [], [], []
    by_scene = defaultdict(list)
    for row in index:
        by_scene[row["scene"]].append(row)
    for i, (scene, qs) in enumerate(sorted(by_scene.items()), 1):
        srec, cr, orr, pr = scene_records(root, scene, qs, scales, trimmed, problems)
        srecs.append(srec)
        crecs += cr
        orecs += orr
        precs += pr
        if i % 25 == 0 or i == len(by_scene):
            print(f"[sheet_statistics] {i}/{len(by_scene)} scenes", flush=True)
    qrecs, rrecs = question_records(root, index, relations)
    frames = {"questions": pd.DataFrame(qrecs), "classes": pd.DataFrame(crecs), "objects": pd.DataFrame(orecs),
              "pairs": pd.DataFrame(precs), "scenes": pd.DataFrame(srecs), "relations": pd.DataFrame(rrecs)}
    for frame in frames.values():
        if "dataset" not in frame:
            frame["dataset"] = []
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    commit = subprocess.run(["git", "-C", str(d.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    block = (f"Written by `sheet_statistics.py` at `{commit[:10]}` (CSVs in `{out}`).\n\n"
             + report(frames["questions"], frames["classes"], frames["objects"], frames["pairs"], frames["scenes"],
                      frames["relations"], trimmed.ok, root))
    if problems:
        block += "\n\nProblems found while reading the sheets:\n\n" + "\n".join(f"- {x}" for x in problems[:30])
    (out / "7.md").write_text("# Experiment 7: sheet statistics\n\n" + block + "\n")
    print(block)
    print(f"\nwrote {out / '7.md'} and {len(frames)} CSVs")
    if args.write_file:
        path = HERE / "7_sheet_statistics.md"
        text = path.read_text()
        head, rest = text.split(START, 1)
        path.write_text(head + START + "\n" + block + "\n" + END + rest.split(END, 1)[1])
        print(f"wrote the Results block into {path}")


if __name__ == "__main__":
    main()
