"""The ablation "pipeline positions vs pipeline sizes" (positions_vs_sizes.md, this folder): pipeline_v4's sheet with its
repeated rows removed, and gold's positions, sizes or both given to its rows, on the questions where it finds every
named object. The shared code of its script (run_positions_vs_sizes.sh); it can also be run by hand.

  python experiments/definitive_experiments/ablations/positions_vs_sizes.py env   # R9's environment, experiments/ aside
  python ... inputs        # definitive.py's inputs, R9 and R3 complete, VSI-Bench's labelled boxes
  python ... build         # the subset and the four sheets roots (CPU); the same every time it is built
  python ... tests         # the unit tests of the code the runs use (none may fail)
  python ... render-check  # every run's prompt for every subset question; the roots against pipeline_v4's; R9's and
                           # R3's prompts as they were made
  python ... prompt-check  # --print-prompt on the smoke questions, checked against the renderer
  python ... smoke         # up to 2 subset questions per question type for each run, then the model's revision
  python ... run           # R23-R26, each made once
  python ... status | list

**The runs** are definitive.py's (README.md 2.1-2.6): R9's flags, with --sheets-root one of the four roots and --ids the
subset. They are made once each with definitive.py's own code (locks, resuming, run_log.jsonl), into
results/zeroshot/vsibench/definitive/qwen3_5_2B_R23.jsonl ... R26. A (R9) and F (R3) are read as they were made.

**The subset and the roots** (positions_vs_sizes.md, Design), built from pipeline_v4's root (PIPE_ROOT):

  alignment   per scene, experiment 7's (sheet_statistics.align_scene, on the same rows): gold ~ s R_z(yaw) p + t
  pairing     per question and named class of the sheet the model sees: the one-to-one pairing of rows and gold
              objects with the least total dissimilarity (assign), at any distance. The dissimilarity, in metres:
              |s R p + t - g| + |s sides(row) - sides(gold)|, sides = (longer horizontal, shorter horizontal, height)
  subset      aligned scenes; questions that name an object; no named class missing (fewer rows than gold objects,
              or no gold object). Room rows (room, wall, floor, ceiling) take no part and are never changed
  repeats     the rows the pairing leaves out; removed in every root
  positions   gold_positions, gold_both: a paired row's x, y, z become its gold object's centre in the pipeline's frame,
              R^T (g - t) by the scene's rigid fit (sheet_statistics.rigid_fit: a turn about z and a shift, no scale)
  sizes       gold_sizes, gold_both: its size_x, size_y, size_z become its gold box's sides (VSI-Bench's axesLengths along
              normalizedAxes), the box turned by the same R^T and its sides put on the nearest axes by the gold build's
              rule (scene_sheet_creator.match_world_axes); size, the volume, recomputed

Each root holds index.csv (the subset's rows of pipeline_v4's), each subset question's pipeline sheet folder (objects.csv
rewritten, every other file copied) and gold sheet folder, and each scene's frames record (scene/*.json). The build's
record (build.json: the subset's and each root's hashes), the subset and smoke ids, its report and its CSVs (questions,
pairs, scenes) go to results/zeroshot/vsibench/definitive/ablation_positions_vs_sizes/, to be committed with the runs.
A build that would change a recorded subset or root stops. Every later step checks the roots against the record.

**The environment** (positions_vs_sizes.md, Runs and cost): the runs are made after R9 and R3, at a later commit. `env`
compares this job with environment.json (R9's environment, README.md 2.1): src/ and openvocab-4D-main/'s trees, Python,
the packages, torch, transformers and the GPU type must be the same; only experiments/ may differ. The first ablation job
records its own environment (ablation_positions_vs_sizes/environment.json), and every later one must match it whole.

Paths come from the environment as in definitive.py, plus ABL_ROOT (tasks/openvocab_adapter/out_v4_ablation, the four
roots) and GOLD_META (data/raw/VSI-Bench/meta_info, VSI-Bench's labelled boxes).
"""
import argparse
import csv
import dataclasses
import functools
import hashlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEF_DIR = HERE.parent
sys.path.insert(0, str(DEF_DIR))
import build_pipeline_v4 as build  # noqa: E402
import definitive as d  # noqa: E402
import sheet_statistics as st  # noqa: E402

es, sc = st.es, st.sc  # explore_sheets (the sheets' csv reader and writer), pipeline_scorecard (named classes)
sys.path.insert(0, str(d.REPO / "src/mvp/openvocab_adapter"))
import scene_sheet_creator as ssc  # noqa: E402

NAME = "positions_vs_sizes"
ABL_ROOT = d.env_path("ABL_ROOT", "tasks/openvocab_adapter/out_v4_ablation")  # the four sheets roots (not committed)
GOLD_META = d.env_path("GOLD_META", "data/raw/VSI-Bench/meta_info")  # VSI-Bench's labelled boxes
ABL_OUT = d.OUT / "ablation_positions_vs_sizes"  # what the build records, committed with the runs
SUBSET_IDS = ABL_OUT / "subset_ids.txt"
SMOKE_IDS = ABL_OUT / "smoke_ids.txt"
RECORD = ABL_OUT / "build.json"
SMOKE_PER_TYPE = 2
MIN_TASK = 30  # the score over the tasks with at least this many subset questions (positions_vs_sizes.md, Metrics)
FAR = 1.0  # m: a scene whose pairs' median position term is above this is listed (Threats: a wrong alignment)
VARIANTS = {  # root: (repeats removed, gold positions, gold sizes)
    "repeats_removed": (True, False, False),
    "gold_positions": (True, True, False),
    "gold_sizes": (True, False, True),
    "gold_both": (True, True, True),
}
UNCHANGED = (False, False, False)  # the render check's null rewrite
SIZE_COLUMNS = ["size_x", "size_y", "size_z", "size"]
# Where R9 and R3 were made: run_log.jsonl's done events, else (experiment 1's runs predate run_log.jsonl) the commit
# their results' commit names (f1ecb88: "runs made at 3e8fe19")
MADE_AT = {"R3": "3e8fe19"}


@dataclasses.dataclass(frozen=True)
class AblationRun(d.Run):
    """A definitive.py run on one of the ablation's roots and the subset's questions."""
    variant: str = ""

    @property
    def root(self):
        return ABL_ROOT / self.variant

    @property
    def smoke_ids(self):
        return SMOKE_IDS


RUNS = {r.name: r for r in [
    AblationRun("R23", source="pipeline", ids=SUBSET_IDS, variant="repeats_removed",
                what="B: pipeline sheet, repeats removed"),
    AblationRun("R24", source="pipeline", ids=SUBSET_IDS, variant="gold_positions", what="C: gold positions"),
    AblationRun("R25", source="pipeline", ids=SUBSET_IDS, variant="gold_sizes", what="D: gold sizes"),
    AblationRun("R26", source="pipeline", ids=SUBSET_IDS, variant="gold_both", what="E: gold positions and sizes"),
]}
CONDITIONS = {"A": "R9", "B": "R23", "C": "R24", "D": "R25", "E": "R26", "F": "R3"}  # positions_vs_sizes.md, Design


def register():
    """Make the runs known to definitive.py's code in this process (its smoke test looks runs up by name)."""
    d.RUNS.update(RUNS)
    d.EXPERIMENTS[NAME] = dict(name="ablation: positions vs sizes", file="ablations/positions_vs_sizes.md",
                               runs=list(RUNS), smoke=list(RUNS), prompts=list(RUNS))


def log(message):
    print(f"[positions_vs_sizes {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------------------- pairing

def assign(cost):
    """The pairing of rows and columns of cost (n rows >= m columns) with the least total cost, every column paired:
    [(row, column)], by the Hungarian algorithm (scipy's linear_sum_assignment is not in the eval's environment)."""
    C = np.asarray(cost, float).T  # m x n: each gold object (a row of C) gets one pipeline row (a column of C)
    m, n = C.shape
    if m > n:
        raise ValueError(f"{n} rows cannot pair {m} columns")
    u, v = np.zeros(m + 1), np.zeros(n + 1)
    p, way = [0] * (n + 1), [0] * (n + 1)
    for i in range(1, m + 1):
        p[0], j0 = i, 0
        minv, used = [math.inf] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    return sorted((j - 1, p[j] - 1) for j in range(1, n + 1) if p[j])


def sides(extent):
    """(longer horizontal side, shorter horizontal side, height): gold's boxes are turned to fit their objects and the
    pipeline's follow the axes, so the horizontal sides are compared sorted (sheet_statistics.size_measures)."""
    return np.array([max(extent[0], extent[1]), min(extent[0], extent[1]), extent[2]])


def dissimilarity(row, gold, T):
    """(position term, size term) in metres, under the scene's alignment T = (s, R, t): the row's centre against the
    gold centre, and its sides times s against gold's."""
    position = float(np.linalg.norm(st.apply(T, st.centre(row)) - st.centre(gold)))
    size = float(np.linalg.norm(T[0] * sides(st.extent(row)) - sides(st.extent(gold))))
    return position, size


def named(q):
    """The classes a question names that can pair with gold: its prompts without room fragments."""
    return [c for c in dict.fromkeys(sc.named(q)) if c not in sc.FRAGMENTS]


def plan_question(q, shown, golds, T):
    """(status, pairs, repeats) for one question: its own sheet's rows (shown) and its gold sheet's objects (golds)
    under the scene's alignment T (None: not aligned). pairs: [(row index, gold index, position term, size term)];
    repeats: the row indices the pairing leaves out. Status "in", or why the question is out."""
    names = named(q)
    if not names:
        return "out: names no object", [], []
    if T is None:
        return "out: scene not aligned", [], []
    pairs, repeats = [], []
    for c in names:
        rows = [i for i, r in enumerate(shown) if r["concept"] == c]
        gs = [j for j, g in enumerate(golds) if g["concept"] == c]
        if not gs:
            return f"out: gold has no {c}", [], []
        if len(rows) < len(gs):
            return f"out: {c} missing ({len(rows)} rows, {len(gs)} gold)", [], []
        terms = [[dissimilarity(shown[i], golds[j], T) for j in gs] for i in rows]
        chosen = assign([[a + b for a, b in t] for t in terms])
        paired = {a for a, _ in chosen}
        pairs += [(rows[a], gs[b], *terms[a][b]) for a, b in chosen]
        repeats += [rows[a] for a in range(len(rows)) if a not in paired]
    return "in", sorted(pairs), sorted(repeats)


def scene_alignment(root, scene, questions, notes):
    """The scene's alignment as experiment 7 makes it (sheet_statistics.scene_records), from all its questions:
    (similarity T, rigid fit, record), T and the rigid fit None when the scene is not aligned."""
    plain = {q["pipeline_sheet"].split("__q")[0] for q in questions}  # the undeduplicated folders
    pipe = st.scene_class_rows(root, plain, notes, f"{scene} pipeline")
    gold = st.scene_class_rows(root, {q["gold_sheet"] for q in questions}, notes, f"{scene} gold")
    keys, P, G = st.candidates(pipe, gold, st.named_classes(questions))
    found = st.align_scene(keys, P, G)
    rec = {"scene": scene, "dataset": scene.split("/")[0], "aligned": found is not None,
           "alignment matches": len(found[1]) if found else 0}
    if not found:
        return None, None, rec
    T, matched = found
    rigid = st.rigid_fit(keys, P, G, matched)
    rec.update({"fitted scale (gold m per pipeline m)": T[0],
                "rigid yaw (deg)": math.degrees(math.atan2(rigid[1][1, 0], rigid[1][0, 0]))})
    return T, rigid, rec


# ---------------------------------------------------------------------------- gold's boxes and the rewrite

@functools.lru_cache(maxsize=None)
def gold_dataset(dataset, gold_dir):
    return json.loads((Path(gold_dir) / ssc.GOLD_FILES[dataset][0]).read_text())


def gold_boxes(scene, golds, gold_dir=GOLD_META):
    """Each gold sheet row's labelled box (VSI-Bench's metadata): (axes as columns, side lengths). Its class is the one
    the gold build matched to the row's prompt (match_gold_class) and its track_id the box's number in that class.
    ValueError unless the row is the box: its centre and its sides as the gold build writes them (6 digits)."""
    dataset, name = scene.split("/", 1)
    info = gold_dataset(dataset, str(gold_dir))[name]
    out = []
    for g in golds:
        cls = ssc.match_gold_class(info, g["concept"])
        box = info["object_bbox"][cls][int(g["track_id"]) - 1]
        axes = np.asarray(box["normalizedAxes"], float).reshape(3, 3).T
        lengths = np.asarray(box["axesLengths"], float)
        _, written = ssc.match_world_axes(axes, lengths)
        if not (np.allclose(box["centroid"], st.centre(g), rtol=1e-5, atol=1e-5)
                and np.allclose(written, st.extent(g), rtol=1e-5, atol=1e-5)):
            raise ValueError(f"{scene}: gold row {g['concept']} {g['track_id']} is not VSI-Bench's box {cls} "
                             f"{g['track_id']} ({box['centroid']}, {written.tolist()})")
        out.append((axes, lengths))
    return out


def gold_sides_in(box, rigid):
    """A gold box's sides on the pipeline's axes: the box turned by the rigid fit's R^T, its sides put on the nearest
    axes (match_world_axes, the gold build's rule)."""
    axes, lengths = box
    return ssc.match_world_axes(rigid[1].T @ axes, lengths)[1]


def rewrite(shown, golds, boxes, pairs, repeats, rigid, variant):
    """The sheet's rows for one variant (VARIANTS): the repeats removed; paired rows given gold's centre (in the
    pipeline's frame) and/or gold's sides. Untouched cells keep their text."""
    remove, positions, sizes = variant
    gold_of = {i: j for i, j, *_ in pairs}
    out = []
    for i, r in enumerate(shown):
        if remove and i in repeats:
            continue
        r = dict(r)
        j = gold_of.get(i)
        if j is not None and positions:
            r.update({k: repr(float(v)) for k, v in zip("xyz", st.invert(rigid, st.centre(golds[j])))})
        if j is not None and sizes:
            e = gold_sides_in(boxes[j], rigid)
            r.update({f"size_{k}": repr(float(v)) for k, v in zip("xyz", e)})
            if "size" in r:
                r["size"] = repr(float(np.prod(e)))
        out.append(r)
    return out


# ---------------------------------------------------------------------------- the build

def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_root(dest, root, index_rows, index_fields, objects):
    """A sheets root at dest for index_rows: index.csv; each question's pipeline sheet folder with objects.csv from
    objects[folder] = (rows, fields) and every other file copied; its gold sheet folder; its scene's frames record
    (scene/*.json, which the renderer reads the frames and timestamps from)."""
    dest, root = Path(dest), Path(root)
    for q in index_rows:
        for folder in (q["pipeline_sheet"], q["gold_sheet"]):
            if (dest / folder).is_dir():
                continue
            (dest / folder).mkdir(parents=True)
            for f in sorted((root / folder).iterdir()):
                if f.is_file() and not (folder == q["pipeline_sheet"] and f.name == "objects.csv"):
                    shutil.copy2(f, dest / folder / f.name)
            if folder == q["pipeline_sheet"]:
                rows, fields = objects[folder]
                es.write_csv(dest / folder / "objects.csv", rows, fields)
        scene_dir = Path(q["pipeline_sheet"]).parents[1] / "scene"
        if not (dest / scene_dir).is_dir():
            (dest / scene_dir).mkdir(parents=True)
            for f in sorted((root / scene_dir).glob("*.json")):
                shutil.copy2(f, dest / scene_dir / f.name)
    with open(dest / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=index_fields)
        w.writeheader()
        w.writerows(index_rows)


def plan_all(root, gold_dir=GOLD_META, progress=True):
    """Every analysed question's plan, scene by scene. Returns (questions, pairs, scenes, notes, objects) where
    objects[variant][folder] = (rows, fields) for every subset question's pipeline sheet folder."""
    root = Path(root)
    index = es.read_csv(root / "index.csv")[0]
    by_scene = defaultdict(list)
    for q in index:
        by_scene[q["scene"]].append(q)
    from mvp.benchmarks.vsibench import task_of
    qrecs, precs, srecs, notes = [], [], [], []
    objects = {v: {} for v in VARIANTS}
    seen = {}  # folder -> (gold sheet, names): questions sharing a folder must share its plan
    for k, (scene, qs) in enumerate(sorted(by_scene.items()), 1):
        T, rigid, srec = scene_alignment(root, scene, qs, notes)
        terms = []
        for q in qs:
            shown, fields = es.read_csv(root / q["pipeline_sheet"] / "objects.csv")
            gold_csv = root / q["gold_sheet"] / "objects.csv"
            golds = es.read_csv(gold_csv)[0] if gold_csv.is_file() else []
            status, pairs, repeats = plan_question(q, shown, golds, T)
            names = named(q)
            rec = {"id": int(q["id"]), "scene": scene, "dataset": scene.split("/")[0],
                   "question_type": q["question_type"], "task": task_of(q["question_type"]), "status": status,
                   "in subset": status == "in", "named classes": len(names), "sheet rows": len(shown),
                   "named rows": sum(r["concept"] in names for r in shown),
                   "gold objects": sum(g["concept"] in names for g in golds)}
            if status == "in":
                boxes = gold_boxes(scene, golds, gold_dir)
                rec.update({"repeats removed": len(repeats), "pairs": len(pairs),
                            "max position term (m)": max(p[2] for p in pairs)})
                key = (q["gold_sheet"], tuple(names))
                if seen.setdefault(q["pipeline_sheet"], key) != key:
                    raise SystemExit(f"{q['pipeline_sheet']}: questions sharing it name other objects or another gold "
                                     f"sheet; the folder cannot hold both plans")
                for v, variant in VARIANTS.items():
                    objects[v].setdefault(q["pipeline_sheet"], (rewrite(shown, golds, boxes, pairs, repeats, rigid,
                                                                        variant), fields))
                for i, j, pos, size in pairs:
                    r, g = shown[i], golds[j]
                    moved = st.invert(rigid, st.centre(g)) - st.centre(r)
                    pe, ge = st.extent(r), st.extent(g)
                    precs.append({"id": int(q["id"]), "scene": scene, "dataset": rec["dataset"],
                                  "question_type": q["question_type"], "class": r["concept"],
                                  "track_id": r["track_id"], "gold track_id": g["track_id"],
                                  "dissimilarity (m)": pos + size, "position term (m)": pos, "size term (m)": size,
                                  "moved by gold positions (m)": float(np.linalg.norm(moved)),
                                  "pipeline longest side (m)": float(pe.max()), "gold longest side (m)": float(ge.max()),
                                  **st.size_measures(pe, ge)})
                    terms.append(pos)
            qrecs.append(rec)
        srec.update({"questions": len(qs), "subset questions": sum(r["in subset"] for r in qrecs[-len(qs):]),
                     "median position term (m)": float(np.median(terms)) if terms else None})
        srec["far off"] = bool(terms) and srec["median position term (m)"] > FAR
        srecs.append(srec)
        if progress and (k % 25 == 0 or k == len(by_scene)):
            log(f"{k}/{len(by_scene)} scenes")
    return qrecs, precs, srecs, notes, objects


def subset_files(qrecs):
    """The subset's ids, and the smoke questions (the first SMOKE_PER_TYPE ids of each question type), as text."""
    subset = sorted(r["id"] for r in qrecs if r["in subset"])
    by_type = defaultdict(list)
    for r in sorted(qrecs, key=lambda r: r["id"]):
        if r["in subset"]:
            by_type[r["question_type"]].append(r["id"])
    smoke = sorted(i for ids in by_type.values() for i in ids[:SMOKE_PER_TYPE])
    return "\n".join(map(str, subset)) + "\n", "\n".join(map(str, smoke)) + "\n"


def reason(status):
    """A question's status without its class: in, or the kind of reason it is out."""
    for kind in ("gold has no", "missing"):
        if kind in status:
            return {"gold has no": "out: gold has no object of a named class",
                    "missing": "out: a named class has fewer rows than gold objects"}[kind]
    return status


def tasks_with(qrecs, n=MIN_TASK):
    counts = Counter(r["task"] for r in qrecs if r["in subset"])
    return sorted(t for t, k in counts.items() if k >= n)


def make_roots(root, dest, gold_dir=GOLD_META, progress=True):
    """Plan every question and write the four roots under dest (a new folder). Returns (record, tables, notes)."""
    root, dest = Path(root), Path(dest)
    qrecs, precs, srecs, notes, objects = plan_all(root, gold_dir, progress)
    index, fields = es.read_csv(root / "index.csv")
    subset_text, smoke_text = subset_files(qrecs)
    subset = {int(x) for x in subset_text.split()}
    rows = [q for q in index if int(q["id"]) in subset]
    record = {"subset_sha256": sha256_text(subset_text), "smoke_sha256": sha256_text(smoke_text),
              "subset": len(subset), "tasks_30": tasks_with(qrecs), "roots": {}}
    for v in VARIANTS:
        write_root(dest / v, root, rows, fields, objects[v])
        record["roots"][v] = {"index_sha256": d.sha256(dest / v / "index.csv"),
                              "sheets_digest": build.sheets_digest(dest / v)}
    by = lambda key: dict(sorted(Counter(r[key] for r in qrecs if r["in subset"]).items()))  # noqa: E731
    record.update({"by_question_type": by("question_type"), "by_dataset": by("dataset"),
                   "status": dict(Counter(reason(r["status"]) for r in qrecs).most_common()),
                   "questions_with_repeats": sum(r.get("repeats removed", 0) > 0 for r in qrecs),
                   "repeats_removed": sum(r.get("repeats removed", 0) for r in qrecs),
                   "scenes_aligned": sum(s["aligned"] for s in srecs), "scenes": len(srecs),
                   "scenes_far_off": sorted(s["scene"] for s in srecs if s["far off"])})
    return record, {"questions": qrecs, "pairs": precs, "scenes": srecs}, notes, subset_text, smoke_text


def pipeline_root_record():
    """pipeline_v4's root as the definitive runs recorded it (pipeline_v4_root.json): the hashes R9 was made from."""
    rec = json.loads((d.OUT / "pipeline_v4_root.json").read_text())
    return {k: rec[k] for k in ("index_sha256", "relations_sha256", "scales_sha256")}


def gold_meta_problems():
    problems = []
    for dataset, (name, digest) in ssc.GOLD_FILES.items():
        path = GOLD_META / name
        if not path.is_file():
            problems.append(f"no {path} (VSI-Bench's labelled boxes, README.md 6.1)")
        elif d.sha256(path) != digest:
            problems.append(f"{path}: SHA-256 {d.sha256(path)}, not {digest}")
    return problems


def answered_any():
    return [r.name for r in RUNS.values() if d.answered(r.out())[0]]


def report_markdown(record, tables, notes):
    import pandas as pd
    q, p = pd.DataFrame(tables["questions"]), pd.DataFrame(tables["pairs"])
    lines = [f"# Ablation positions vs sizes: the build", "",
             f"From pipeline_v4's root (index.csv `{record['pipeline_root']['index_sha256']}`), at "
             f"`{record['commit'][:10]}`.", "",
             f"- subset: {record['subset']} of {len(q)} analysed questions (SHA-256 `{record['subset_sha256']}`), "
             f"{record['scenes_aligned']} of {record['scenes']} scenes aligned",
             f"- tasks with {MIN_TASK} subset questions or more: {', '.join(record['tasks_30'])}",
             f"- repeats removed: {record['repeats_removed']}, in {record['questions_with_repeats']} questions",
             f"- scenes whose pairs' median position term is over {FAR} m: {len(record['scenes_far_off'])}"
             + (": " + ", ".join(record["scenes_far_off"]) if record["scenes_far_off"] else ""), "",
             "| Root | index.csv SHA-256 | sheets digest |", "|---|---|---|"]
    lines += [f"| {v} | `{r['index_sha256']}` | `{r['sheets_digest']}` |" for v, r in record["roots"].items()]
    lines += ["", "Why questions are out:", "", "| Status | Questions |", "|---|---:|"]
    lines += [f"| {k} | {n} |" for k, n in record["status"].items()]
    rows = []
    for t, part in q.groupby("question_type"):
        inside = part[part["in subset"]]
        rows.append(f"| {t} | {len(part)} | {len(inside)} | "
                    f"{int((inside.get('repeats removed', pd.Series(dtype=float)) > 0).sum())} |")
    lines += ["", "| Question type | Questions | In the subset | With repeats removed |", "|---|---:|---:|---:|"] + rows
    if len(p):
        lines += ["", "The pairs (per subset question and paired row):", "",
                  st.stats_table(p, ["dissimilarity (m)", "position term (m)", "size term (m)",
                                     "moved by gold positions (m)", "longest side ratio", "height ratio",
                                     "over 1.5x (longest side)"], {"over 1.5x (longest side)": 100})]
    if notes:
        lines += ["", "Notes from reading the sheets (as experiment 7 lists them):", ""] + [f"- {n}" for n in notes[:30]]
    return "\n".join(lines) + "\n"


def build_command(force=False, root=None, gold_dir=GOLD_META):
    """Build the subset and the four roots unless they are built: the same every time (a recorded subset or root that
    would change stops the build), never replaced once a run has answers unless --force and no run has any."""
    import pandas as pd
    root = Path(root or d.PIPE_ROOT)
    d.fail(d.check_pipeline_root() + gold_meta_problems(), "pipeline_v4's sheets and VSI-Bench's labelled boxes")
    done = ABL_ROOT / "BUILD_DONE.json"
    previous = json.loads(RECORD.read_text()) if RECORD.is_file() else None
    if previous and done.is_file() and json.loads(done.read_text()) == previous and not check_built():
        log(f"the ablation's roots are built ({ABL_ROOT}) as recorded in {RECORD}; nothing to do")
        return previous
    partial = ABL_ROOT.with_name(ABL_ROOT.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    record, tables, notes, subset_text, smoke_text = make_roots(root, partial, gold_dir)
    record.update(pipeline_root=pipeline_root_record(), commit=d.git("rev-parse", "HEAD"),
                  gold_meta={n: dg for n, dg in ssc.GOLD_FILES.values()})
    problems = check_rewrites(partial, root, tables["pairs"])
    if problems:
        d.fail(problems[:50], f"the roots in {partial}")
    if previous:
        keys = ("subset_sha256", "smoke_sha256", "roots", "pipeline_root")
        changed = [k for k in keys if previous.get(k) != record.get(k)]
        if changed and not force:
            raise SystemExit(f"the build differs from the recorded one ({RECORD}) in {changed}: the subset and its roots "
                             f"are fixed. Stop and report (or --force, only if no run has used them)")
        if changed and answered_any():
            raise SystemExit(f"runs {answered_any()} have answers from the recorded roots: they cannot change")
    ABL_OUT.mkdir(parents=True, exist_ok=True)
    SUBSET_IDS.write_text(subset_text)
    SMOKE_IDS.write_text(smoke_text)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(ABL_OUT / f"{name}.csv", index=False)
    (ABL_OUT / "build_report.md").write_text(report_markdown(record, tables, notes))
    build.write_json(RECORD, record)
    build.write_json(partial / "BUILD_DONE.json", json.loads(RECORD.read_text()))
    if ABL_ROOT.exists():
        shutil.rmtree(ABL_ROOT)
    os.replace(partial, ABL_ROOT)
    log(f"subset: {record['subset']} questions ({record['by_question_type']}); repeats removed: "
        f"{record['repeats_removed']} in {record['questions_with_repeats']} questions; roots in {ABL_ROOT}; record "
        f"{RECORD}")
    return record


def check_built():
    """Problems unless the four roots, the subset and the smoke ids are the recorded ones, from the pipeline_v4 root
    R9 was made from."""
    if not RECORD.is_file():
        return [f"the ablation is not built ({RECORD} missing): run the build step first"]
    rec = json.loads(RECORD.read_text())
    problems = []
    if rec["pipeline_root"] != pipeline_root_record():
        problems.append(f"{RECORD} was built from another pipeline_v4 root than pipeline_v4_root.json's")
    for path, key in ((SUBSET_IDS, "subset_sha256"), (SMOKE_IDS, "smoke_sha256")):
        if not path.is_file() or d.sha256(path) != rec[key]:
            problems.append(f"{path} is not the recorded one ({key})")
    for v, r in rec["roots"].items():
        if not (ABL_ROOT / v / "index.csv").is_file():
            problems.append(f"{ABL_ROOT / v} is not built: run the build step")
            continue
        now = {"index_sha256": d.sha256(ABL_ROOT / v / "index.csv"), "sheets_digest": build.sheets_digest(ABL_ROOT / v)}
        if now != r:
            problems.append(f"{ABL_ROOT / v}: {now}, recorded {r}")
    return problems


# ---------------------------------------------------------------------------- checks of the roots

def key_of(r):
    return r["concept"], r["track_id"]


def check_rewrites(abl_root, root, pairs):
    """Problems in the four roots against pipeline_v4's sheets (positions_vs_sizes.md, Runs and cost, check 3): B
    has A's rows less the repeats, each untouched, and in every named class as many rows as gold objects; C and D
    differ from B only in the swapped columns, room rows nowhere; in E, the distances between paired rows are gold's and
    their sides gold's."""
    abl_root, root = Path(abl_root), Path(root)
    index = es.read_csv(abl_root / "repeats_removed" / "index.csv")[0]
    gold_track = defaultdict(dict)  # (id) -> {(class, track_id): gold track_id}
    for p in pairs:
        gold_track[int(p["id"])][(p["class"], str(p["track_id"]))] = str(p["gold track_id"])
    problems = []
    for q in index:
        qid, folder = int(q["id"]), q["pipeline_sheet"]
        a = {key_of(r): r for r in es.read_csv(root / folder / "objects.csv")[0]}
        sheets = {v: {key_of(r): r for r in es.read_csv(abl_root / v / folder / "objects.csv")[0]} for v in VARIANTS}
        b, names = sheets["repeats_removed"], named(q)
        golds = {(g["concept"], g["track_id"]): g for g in es.read_csv(root / q["gold_sheet"] / "objects.csv")[0]}
        where = f"question {qid}"
        if not set(b) <= set(a) or any(b[k] != a[k] for k in b):
            problems.append(f"{where}: B's rows are not A's, untouched")
        if set(b) != {k for k in a if k[0] not in names} | set(gold_track[qid]):
            problems.append(f"{where}: B keeps other rows than the unnamed ones and the paired ones")
        for c in names:
            if sum(k[0] == c for k in b) != sum(k[0] == c for k in golds):
                problems.append(f"{where}: B's {c} rows are not as many as gold's objects")
        for v, cols in (("gold_positions", list("xyz")), ("gold_sizes", SIZE_COLUMNS), ("gold_both",
                                                                                         list("xyz") + SIZE_COLUMNS)):
            s = sheets[v]
            if set(s) != set(b):
                problems.append(f"{where}: {v} has other rows than B")
                continue
            for k, r in s.items():
                swapped = k in gold_track[qid]
                if any(r[c] != b[k][c] for c in r if c not in cols or not swapped):
                    problems.append(f"{where}: {v} changes {k} beyond its swapped columns")
        e = sheets["gold_both"]
        paired = sorted(gold_track[qid].items())
        for (k1, g1), (k2, g2) in ((x, y) for i, x in enumerate(paired) for y in paired[i + 1:]):
            mine = np.linalg.norm(st.centre(e[k1]) - st.centre(e[k2]))
            gold = np.linalg.norm(st.centre(golds[(k1[0], g1)]) - st.centre(golds[(k2[0], g2)]))
            if abs(mine - gold) > 1e-6:
                problems.append(f"{where}: E's {k1} to {k2} is {mine:.6f} m, gold's {gold:.6f} m")
        for k, g in paired:
            mine, gold = st.extent(e[k]), st.extent(golds[(k[0], g)])
            if not np.allclose(sorted(mine), sorted(gold), rtol=1e-5, atol=1e-5):  # gold's: 6 significant digits
                problems.append(f"{where}: E's {k} sides {mine.tolist()} are not gold's {gold.tolist()}")
    return problems


def identity_problems(root, ids, docs=None, vggt_root=None):
    """The null rewrite (nothing removed or swapped, through the same reading, writing and copying) gives R9's prompt
    text byte for byte on every subset question. docs: {id: question} (default test.jsonl's)."""
    from mvp.benchmarks import scene_sheet as ss
    from mvp.eval import vsibench as ev
    root = Path(root)
    index, fields = es.read_csv(root / "index.csv")
    rows = [q for q in index if int(q["id"]) in set(ids)]
    docs = docs or {int(q["id"]): q for q in d.read_jsonl(d.VSI / "test.jsonl")}
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        objects = {q["pipeline_sheet"]: es.read_csv(root / q["pipeline_sheet"] / "objects.csv") for q in rows}
        write_root(Path(tmp), root, rows, fields, objects)
        ns_a = d.eval_namespace(d.RUNS["R9"])
        ns_a.sheets_root = str(root)
        if vggt_root:
            ns_a.vggt_root = str(vggt_root)
        ns_null = argparse.Namespace(**{**vars(ns_a), "sheets_root": tmp})
        for q in ids:
            doc = {**docs[q], "id": q}
            if ev.prompt_parts(doc, ns_a) != ev.prompt_parts(doc, ns_null):
                problems.append(f"question {q}: the null rewrite changes the prompt")
        ss.load_index.cache_clear()
    return problems


HASH_SCRIPT = r"""
import hashlib, json, sys
src, here, run, ids = sys.argv[1:5]
sys.path[:0] = [src, here]
import definitive as d
from mvp.eval import vsibench as ev
if not ev.__file__.startswith(src):
    raise SystemExit(f"the eval came from {ev.__file__}, not {src}")
ns = d.eval_namespace(d.RUNS[run])
docs = {int(q["id"]): q for q in d.read_jsonl(d.VSI / "test.jsonl")}
out = {}
for q in d.read_ids(ids):
    pre, post = ev.prompt_parts({**docs[q], "id": q}, ns)
    out[q] = hashlib.sha256((pre + "\0" + post).encode()).hexdigest()
print(json.dumps(out))
"""


def made_at(name):
    """The commits run name was made at: run_log.jsonl's done events, else MADE_AT."""
    events = d.read_jsonl(d.OUT / "run_log.jsonl") if (d.OUT / "run_log.jsonl").is_file() else []
    commits = {e["commit"] for e in events if e.get("run") == name and e.get("event") == "done" and not e.get("smoke")}
    return sorted(commits) or ([MADE_AT[name]] if name in MADE_AT else [])


def prompt_hashes(src, run, ids_file):
    out = subprocess.run([sys.executable, "-I", "-c", HASH_SCRIPT, str(src), str(DEF_DIR), run, str(ids_file)],
                         cwd=d.REPO, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"rendering {run}'s prompts with {src} failed: {out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def as_made_problems():
    """R9's and R3's prompts on the subset render now as they did at the commits they were made at: the same src/ tree,
    or the same prompt text rendered with that commit's src/ (git archive)."""
    problems = []
    head = d.git("rev-parse", "HEAD:src")
    for name in ("R9", "R3"):
        commits = made_at(name)
        if not commits:
            problems.append(f"{name}: no record of the commit it was made at (run_log.jsonl)")
        for commit in commits:
            try:
                same = d.git("rev-parse", f"{commit}:src") == head
            except subprocess.CalledProcessError:
                problems.append(f"{name}: commit {commit} is not in this clone's history")
                continue
            if same:
                log(f"{name}: made at {commit[:10]}, whose src/ is this commit's")
                continue
            with tempfile.TemporaryDirectory() as tmp:
                archive = subprocess.run(["git", "-C", str(d.REPO), "archive", commit, "src"], capture_output=True)
                if archive.returncode:
                    problems.append(f"{name}: git archive {commit} failed: {archive.stderr.decode()[-500:]}")
                    continue
                with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
                    try:
                        tar.extractall(tmp, filter="data")
                    except TypeError:  # a Python without extraction filters
                        tar.extractall(tmp)
                then = prompt_hashes(Path(tmp) / "src", name, SUBSET_IDS)
            now = prompt_hashes(d.REPO / "src", name, SUBSET_IDS)
            differ = sorted(q for q in now if then.get(q) != now[q])
            log(f"{name}: made at {commit[:10]}; its prompt text on the {len(now)} subset questions rendered with that "
                f"commit's src/ and this one's: {len(differ)} differ")
            if differ:
                problems.append(f"{name}: {len(differ)} subset prompts differ from those at {commit[:10]}, e.g. {differ[:5]}")
    return problems


def render_check():
    """definitive.py's render check of R23-R26 on every subset question, then the ablation's own: the roots against
    pipeline_v4's (check_rewrites), the null rewrite (identity_problems), R9's and R3's prompts as made."""
    import pandas as pd
    d.fail(check_built(), "the ablation's roots")
    d.render_check(list(RUNS.values()))
    pairs = pd.read_csv(ABL_OUT / "pairs.csv", dtype={"track_id": str, "gold track_id": str}).to_dict("records")
    problems = check_rewrites(ABL_ROOT, d.PIPE_ROOT, pairs)
    log(f"the four roots against pipeline_v4's sheets: {len(problems)} problems")
    found = identity_problems(d.PIPE_ROOT, d.read_ids(SUBSET_IDS))
    log(f"the null rewrite: {len(found)} of {len(d.read_ids(SUBSET_IDS))} prompts differ from R9's")
    d.fail(problems[:50] + found[:50] + as_made_problems(), "the ablation's render check")


def prompt_check():
    """--print-prompt (no weights) on the smoke questions for each run, checked as definitive.py checks its runs'."""
    d.fail(check_built(), "the ablation's roots")
    problems = []
    out_dir = d.SMOKE / "prompts"
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in RUNS.values():
        path = out_dir / f"{run.tag}.txt"
        cmd = [sys.executable, "-m", "mvp.eval.vsibench", *run.eval_args(ids=SMOKE_IDS), "--print-prompt", "4"]
        log("$ " + " ".join(cmd))
        with open(path, "w") as f:
            status = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, cwd=d.REPO,
                                    env={**os.environ, "PYTHONPATH": str(d.REPO / "src")})
        if status.returncode:
            problems.append(f"{run.name}: --print-prompt failed: {status.stderr[-1500:]}")
            continue
        found = d.check_prompt_text(run, path.read_text())
        log(f"{run.name}: {'OK' if not found else str(len(found)) + ' problems'} ({path})")
        problems += found
    d.fail(problems, "prompt check")


# ---------------------------------------------------------------------------- environment, inputs, tests

def check_environment(require_gpu=True):
    """README.md 2.1 with one exception (positions_vs_sizes.md, Runs and cost): this job must have R9's environment
    (environment.json) but for experiments/'s tree, which this ablation's code changes; and every ablation job must
    have the first ablation job's environment whole (ABL_OUT/environment.json)."""
    record, _ = d.environment()
    problems = []
    dirty = subprocess.run(["git", "-C", str(d.REPO), "status", "--porcelain", "--untracked-files=no", "--",
                            *d.CODE_DIRS], capture_output=True, text=True, check=True).stdout.rstrip()
    if dirty:
        problems.append(f"uncommitted changes in the code (commit or revert them first):\n{dirty}")
    if "import_error" in record:
        problems.append(f"the eval's packages don't import: {record['import_error']}")
    elif not all(record["kernels"].values()):
        problems.append(f"the linear-attention kernels are missing ({record['kernels']})")
    if require_gpu and not record.get("gpu"):
        problems.append("no GPU visible: run this as a GPU job")
    keys = ("python", "packages_sha256", "torch", "transformers")
    ref_path = d.OUT / "environment.json"
    if not ref_path.is_file():
        problems.append(f"no {ref_path}: R9's environment, which these runs must share")
    else:
        ref = json.loads(ref_path.read_text())
        for key in keys:
            if ref.get(key) != record.get(key):
                problems.append(f"{key} differs from R9's environment ({ref_path}): {ref.get(key)} there, "
                                f"{record.get(key)} here")
        for tree in ("src", "openvocab-4D-main"):
            if ref["code_trees"].get(tree) != record["code_trees"].get(tree):
                problems.append(f"{tree}/ differs from R9's ({ref['code_trees'].get(tree)} there, "
                                f"{record['code_trees'].get(tree)} here): only experiments/ may change")
        if require_gpu and record.get("gpu") != ref.get("gpu"):
            problems.append(f"the GPU is a {record.get('gpu')}, R9's environment a {ref.get('gpu')}")
    own = ABL_OUT / "environment.json"
    if own.is_file():
        first = json.loads(own.read_text())
        for key in ("code_trees",) + keys + (("gpu",) if require_gpu else ()):
            if first.get(key) != record.get(key):
                problems.append(f"{key} differs from the first ablation job's ({own}): {first.get(key)} there, "
                                f"{record.get(key)} here")
    elif not problems and require_gpu:
        ABL_OUT.mkdir(parents=True, exist_ok=True)
        own.write_text(json.dumps({**record, "recorded": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
        log(f"recorded this environment in {own}")
    d.fail(problems, "environment")
    log(f"commit {record['commit'][:10]}, code trees {record['code_trees']}, GPU {record.get('gpu')}")


def check_inputs():
    """definitive.py's inputs of these runs and of R9 and R3 (test.jsonl, the analysed questions, the videos and VGGT
    frames, both sheet roots, the model), then: R9 and R3 answer the 5,125 analysed questions once each, R9 was made in
    environment.json's environment, VSI-Bench's labelled boxes, and the subset when it is built."""
    d.check_inputs(list(RUNS.values()) + [d.RUNS["R9"], d.RUNS["R3"]])
    problems, expected = gold_meta_problems(), set(d.analysed_ids())
    for name in ("R9", "R3"):
        have, twice = d.answered(d.RUNS[name].out())
        if twice or have != expected:
            problems.append(f"{name} ({d.RUNS[name].out()}): {len(expected - have)} analysed questions missing, "
                            f"{len(have - expected)} not analysed, {twice} twice")
    ref = d.OUT / "environment.json"
    if ref.is_file() and made_at("R9") != [json.loads(ref.read_text())["commit"]]:
        problems.append(f"R9 was made at {made_at('R9')}, not at environment.json's commit")
    if SUBSET_IDS.is_file() and not set(d.read_ids(SUBSET_IDS)) <= expected:
        problems.append(f"{SUBSET_IDS} names questions that are not analysed")
    d.fail(problems, "the ablation's inputs")


SUITES = {**d.TEST_SUITES, "ablation": ("discover", "experiments/definitive_experiments/ablations")}


def run_tests():
    """The unit tests of the code these runs use, as definitive.py runs them: each suite in a process of its own, no
    failure, error or skip outside definitive.ALLOWED_SKIPS."""
    problems = []
    for label in ("scene sheets", "compare_runs", "definitive", "ablation"):
        spec = SUITES[label]
        args = list(spec) if isinstance(spec, tuple) else [spec]
        result = subprocess.run([sys.executable, d.__file__, "_unittest", *args], cwd=d.REPO, capture_output=True,
                                text=True, env={**os.environ, "PYTHONPATH": str(d.REPO / "src")})
        try:
            report = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            print(result.stderr[-6000:])
            problems.append(f"{label}: the tests did not run")
            continue
        bad = [(t, why) for t, why in report["skipped"] if not any(f".{c}." in f".{t}." for c in d.ALLOWED_SKIPS)]
        log(f"{label}: {report['ran']} tests, {len(report['failures'])} failed, {len(report['errors'])} errors, "
            f"{len(report['skipped'])} skipped")
        if report["failures"] or report["errors"]:
            print(result.stderr[-6000:])
            problems.append(f"{label}: failed {report['failures'] + report['errors']}")
        problems += [f"{t} skipped: {why}" for t, why in bad]
    d.fail(problems, "the ablation's tests")


# ---------------------------------------------------------------------------- smoke, runs, status

def smoke(wait=True):
    """definitive.py's smoke test of R23-R26 on the smoke questions; then B's prompts against R9's: the same length
    where nothing was removed, shorter where repeats were."""
    import pandas as pd
    register()
    d.smoke(NAME, wait=wait)
    q = pd.read_csv(ABL_OUT / "questions.csv").set_index("id")
    b = pd.read_json(RUNS["R23"].out(True), lines=True).set_index("id")["n_prompt_tokens"]
    a = pd.read_json(d.RUNS["R9"].out(), lines=True).set_index("id")["n_prompt_tokens"]
    problems = []
    for i, n in b.items():
        removed = q.loc[i, "repeats removed"] > 0
        if (n < a[i]) != removed or (not removed and n != a[i]):
            problems.append(f"question {i}: B's prompt has {n} tokens, R9's {a[i]}, with "
                            f"{int(q.loc[i, 'repeats removed'])} repeats removed")
    d.fail(problems, "B's prompts against R9's")


def status():
    print(f"build: {'recorded in ' + str(RECORD) if RECORD.is_file() else 'not built'}"
          + (f"; roots {'as recorded' if not check_built() else 'NOT as recorded'}" if RECORD.is_file() else ""))
    for run in [d.RUNS["R9"], d.RUNS["R3"]] + list(RUNS.values()):
        expected = set(run.expected_ids()) if run.id_file().is_file() else set()
        have, twice = d.answered(run.out())
        state = f"{len(have & expected)}/{len(expected)}" + (" DONE" if expected and have == expected and not twice
                                                              else " RUNNING" if d.lock_path(run).is_dir() else "")
        print(f"{run.name:5} {state:>15}  {run.what}" + (f" ({twice} twice!)" if twice else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["env", "inputs", "build", "tests", "render-check", "prompt-check", "smoke",
                                        "run", "status", "list"])
    ap.add_argument("--no-wait", action="store_true", help="smoke, run: don't wait for runs another job holds")
    ap.add_argument("--no-gpu", action="store_true", help="env: don't require a GPU (checks on a CPU node)")
    ap.add_argument("--force", action="store_true", help="build: replace a recorded build (only if no run has used it)")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, d.release_all)
    signal.signal(signal.SIGINT, d.release_all)
    os.chdir(d.REPO)
    register()
    if args.command == "env":
        check_environment(require_gpu=not args.no_gpu)
    elif args.command == "inputs":
        check_inputs()
    elif args.command == "build":
        build_command(force=args.force)
    elif args.command == "tests":
        run_tests()
    elif args.command == "render-check":
        render_check()
    elif args.command == "prompt-check":
        prompt_check()
    elif args.command == "smoke":
        check_environment()
        d.fail(check_built(), "the ablation's roots")
        smoke(wait=not args.no_wait)
    elif args.command == "run":
        check_environment()
        d.fail(check_built() + d.check_pipeline_root(), "the ablation's roots")
        d.make_runs(list(RUNS.values()), wait=not args.no_wait)
        status()
    elif args.command == "status":
        status()
    elif args.command == "list":
        for run in RUNS.values():
            print(f"{run.name}: {run.what}\n  python -m mvp.eval.vsibench {' '.join(run.eval_args())} --out {run.out()}")


if __name__ == "__main__":
    try:
        main()
    finally:
        d.release_all()
