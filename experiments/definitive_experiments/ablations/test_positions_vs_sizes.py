"""Tests of the ablation positions vs sizes (CPU, no model, no data beyond the repository; made-up roots, boxes and runs):

  positions_vs_sizes.py           the pairing (against brute force), the dissimilarity and which questions are out;
                                  the rewrite of positions (into the pipeline's frame) and sizes (gold's sides on the
                                  nearest axes); a whole build on a made-up pipeline_v4 root with gold sheets from
                                  made-up labelled boxes (the gold build's own code): the subset, the repeats, the roots'
                                  checks, the null rewrite's prompts, the same build twice; the environment check (only
                                  experiments/ may differ from R9's)
  analysis_positions_vs_sizes.py  the per-question scores, their bootstrap and the interaction on made-up runs

  PYTHONPATH=src python -m unittest discover -s experiments/definitive_experiments/ablations -p "test_*.py"
"""
import contextlib
import csv
import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import positions_vs_sizes as pvs  # noqa: E402

st, ssc, d, build = pvs.st, pvs.ssc, pvs.d, pvs.build
IDENTITY = (1.0, np.eye(3), np.zeros(3))


def row(concept, track, c, e, frames=(0,)):
    """A pipeline objects.csv row (as test_sheet_statistics.row)."""
    r = {"object_id": "0", "concept": concept, "track_id": str(track), **{k: repr(float(v)) for k, v in zip("xyz", c)},
         **{f"size_{k}": repr(float(v)) for k, v in zip("xyz", e)}, "size": repr(float(np.prod(e))),
         "num_frames": str(len(frames))}
    r.update({f"frame_{t:03d}": "1" if t in frames else "0" for t in range(16)})
    return r


def gold(concept, track, c, e):
    return {"object_id": "0", "concept": concept, "track_id": str(track), **{k: str(v) for k, v in zip("xyz", c)},
            **{f"size_{k}": str(v) for k, v in zip("xyz", e)}, "size": str(float(np.prod(e)))}


class Assign(unittest.TestCase):
    def test_least_total_cost(self):
        """Every column paired once, rows at most once, and the least total cost, ties included."""
        rng = np.random.default_rng(0)
        for n, m in [(1, 1), (3, 1), (3, 2), (4, 4), (6, 3), (5, 5)]:
            for _ in range(25):
                cost = rng.integers(0, 4, size=(n, m)).astype(float)
                pairs = pvs.assign(cost)
                self.assertEqual(sorted(j for _, j in pairs), list(range(m)))
                self.assertEqual(len({i for i, _ in pairs}), m)
                best = min(sum(cost[r, j] for j, r in enumerate(p)) for p in itertools.permutations(range(n), m))
                self.assertAlmostEqual(sum(cost[i, j] for i, j in pairs), best)
        with self.assertRaises(ValueError):
            pvs.assign(np.zeros((1, 2)))


class Pairing(unittest.TestCase):
    golds = [gold("chair", 1, (0, 0, 0.5), (0.5, 0.5, 1.0)), gold("chair", 2, (3, 0, 0.5), (0.5, 0.5, 1.0))]
    shown = [row("chair", 4, (0.05, 0, 0.5), (0.5, 0.5, 1.0)),  # chair 1
             row("chair", 7, (0.3, 0.2, 0.5), (0.9, 0.5, 1.0)),  # chair 1 again, less like it: a repeat
             row("chair", 9, (2.0, 0, 0.5), (0.5, 0.5, 1.0)),  # chair 2, 1 m off: paired at any distance
             row("room", 1, (1, 1, 1), (5, 5, 3))]  # a room row: no part in it
    q = {"question_type": "object_counting", "prompts": "chair, room"}

    def test_repeats_and_far_rows(self):
        status, pairs, repeats = pvs.plan_question(self.q, self.shown, self.golds, IDENTITY)
        self.assertEqual(status, "in")
        self.assertEqual([(i, j) for i, j, *_ in pairs], [(0, 0), (2, 1)])
        self.assertEqual(repeats, [1])
        self.assertAlmostEqual(pairs[1][2], 1.0)  # the position term of the far row

    def test_dissimilarity(self):
        pos, size = pvs.dissimilarity(self.shown[1], self.golds[0], IDENTITY)
        self.assertAlmostEqual(pos, math.hypot(0.3, 0.2))
        self.assertAlmostEqual(size, 0.4)  # longer horizontal side 0.9 against 0.5
        _, size = pvs.dissimilarity(self.shown[0], self.golds[0], (2.0, np.eye(3), np.zeros(3)))
        self.assertAlmostEqual(size, np.linalg.norm([0.5, 0.5, 1.0]))  # the scale multiplies the row's sides
        self.assertEqual(list(pvs.sides([0.2, 0.7, 1.0])), [0.7, 0.2, 1.0])  # horizontal sides sorted

    def test_one_to_one_gives_every_gold_object_a_row(self):
        """Both rows are most like chair 1; the pairing still gives chair 2 one, so neither is a repeat."""
        shown = [row("chair", 1, (0, 0, 0.5), (0.5, 0.5, 1.0)), row("chair", 2, (0.2, 0, 0.5), (0.5, 0.5, 1.0))]
        status, pairs, repeats = pvs.plan_question(self.q, shown, self.golds, IDENTITY)
        self.assertEqual((status, [(i, j) for i, j, *_ in pairs], repeats), ("in", [(0, 0), (1, 1)], []))

    def test_out(self):
        plan = pvs.plan_question
        self.assertEqual(plan(self.q, self.shown[:1] + self.shown[3:], self.golds, IDENTITY)[0],
                         "out: chair missing (1 rows, 2 gold)")
        self.assertEqual(plan({"question_type": "object_counting", "prompts": "lamp, room"}, self.shown, self.golds,
                              IDENTITY)[0], "out: gold has no lamp")
        self.assertEqual(plan(self.q, self.shown, self.golds, None)[0], "out: scene not aligned")
        self.assertEqual(plan({"question_type": "room_size_estimation", "prompts": "room"}, self.shown, self.golds,
                              IDENTITY)[0], "out: names no object")
        self.assertEqual(pvs.reason("out: chair missing (1 rows, 2 gold)"),
                         "out: a named class has fewer rows than gold objects")


class Rewrite(unittest.TestCase):
    rigid = (1.0, st.rot_z(math.radians(90)), np.array([1.0, 2.0, 0.0]))  # gold = R p + t
    golds = [gold("sofa", 1, (1, 3, 0.4), (2.0, 0.8, 0.8))]
    boxes = [(np.eye(3), np.array([2.0, 0.8, 0.8]))]  # along gold's x
    shown = [row("sofa", 1, (0.9, 0.1, 0.4), (0.7, 1.9, 0.8)), row("sofa", 2, (2, 2, 0.4), (1, 1, 1)),
             row("room", 1, (0, 0, 1), (4, 4, 2))]
    pairs = [(0, 0, 0.1, 0.1)]

    def out(self, variant):
        return pvs.rewrite(self.shown, self.golds, self.boxes, self.pairs, [1], self.rigid, pvs.VARIANTS[variant])

    def test_positions_and_sizes(self):
        both = self.out("gold_both")
        self.assertEqual(len(both), 2)  # the repeat removed, the room row kept
        self.assertTrue(np.allclose(st.centre(both[0]), [1.0, 0.0, 0.4]))  # R^T (g - t)
        self.assertTrue(np.allclose(st.extent(both[0]), [0.8, 2.0, 0.8]))  # the long side lies along the pipeline's y
        self.assertAlmostEqual(float(both[0]["size"]), 0.8 * 2.0 * 0.8)
        self.assertEqual(both[1], self.shown[2])
        positions, sizes = self.out("gold_positions")[0], self.out("gold_sizes")[0]
        self.assertEqual([positions[f"size_{k}"] for k in "xyz"], [self.shown[0][f"size_{k}"] for k in "xyz"])
        self.assertEqual([sizes[k] for k in "xyz"], [self.shown[0][k] for k in "xyz"])
        self.assertEqual(self.out("repeats_removed"), [self.shown[0], self.shown[2]])
        self.assertEqual(pvs.rewrite(self.shown, self.golds, self.boxes, self.pairs, [1], self.rigid, pvs.UNCHANGED),
                         self.shown)

    def test_a_tilted_box_keeps_its_height(self):
        """A box tilted like a ScanNet chair: after any turn about z, its side nearest z is still the height."""
        axes = np.linalg.qr(np.array([[0.63, 0.69, -0.36], [-0.54, 0.72, 0.44], [0.56, -0.09, 0.83]]))[0]
        axes *= np.sign(np.linalg.det(axes))
        lengths = np.array([1.1, 0.6, 0.55])
        height = ssc.match_world_axes(axes, lengths)[1][2]
        for yaw in range(0, 360, 15):
            rigid = (1.0, st.rot_z(math.radians(yaw)), np.zeros(3))
            s = pvs.gold_sides_in((axes, lengths), rigid)
            self.assertAlmostEqual(s[2], height)
            self.assertTrue(np.allclose(sorted(s), sorted(lengths)))


# ---------------------------------------------------------------------------- a whole build

SCENE, NAME_ = "scannet/scene9999_00", "scannet__scene9999_00"
TRUTH = (1.1, st.rot_z(math.radians(30)), np.array([1.0, -2.0, 0.1]))  # gold ~ s R p + t (v4's metres 10% short)


def box(c, lengths, yaw=0.0):
    a = math.radians(yaw)
    rows = [[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
    return {"centroid": list(c), "axesLengths": list(lengths), "normalizedAxes": [x for r in rows for x in r]}


BOXES = {"chair": [box((0, 0, 0.45), (0.5, 0.5, 0.9)), box((2.5, 1.0, 0.45), (0.6, 0.4, 0.9), 90)],
         "table": [box((1.0, 3.0, 0.4), (1.6, 0.8, 0.75), 30)], "sofa": [box((-2.0, 1.5, 0.45), (2.0, 0.9, 0.85))],
         "lamp": [box((3.0, -1.0, 0.8), (0.3, 0.3, 1.6))]}
QUESTIONS = [  # id, type, question, prompts, pipeline folder
    (1, "object_counting", "How many chair(s) are in this room?", ["chair", "room"], "chair+room"),
    (2, "object_size_estimation", "What is the length of the longest dimension (length, width, or height) of the "
     "sofa, measured in centimeters?", ["sofa", "room"], "sofa+room"),
    (3, "object_abs_distance", "Measuring from the closest point of each object, what is the direct distance between "
     "the table and the sofa (in meters)?", ["table", "sofa"], "table+sofa__q3"),
    (4, "object_abs_distance", "Measuring from the closest point of each object, what is the direct distance between "
     "the lamp and the chair (in meters)?", ["lamp", "chair"], "lamp+chair__q4"),
    (5, "room_size_estimation", "What is the size of this room (in square meters)?", ["room"], "room"),
]


def pipeline_rows(rng):
    """The pipeline's rows: each gold object where v4 would put it (the inverse of TRUTH, a little noise), sides along
    the axes in v4's metres; a second, worse row of chair 1; a room row."""
    rows = {}
    for c, k, track, frames in (("chair", 0, 1, (0, 1, 2)), ("chair", 1, 3, (8, 9)), ("table", 0, 1, (4, 5)),
                                ("sofa", 0, 1, (10, 11, 12))):
        b = BOXES[c][k]
        p = st.invert(TRUTH, np.array(b["centroid"])) + rng.normal(scale=0.02, size=3)
        rows.setdefault(c, []).append(row(c, track, p, np.array(b["axesLengths"]) / 1.1 * 1.2, frames))
    p = st.invert(TRUTH, np.array(BOXES["chair"][0]["centroid"])) + np.array([0.2, 0.1, 0.0])
    rows["chair"].insert(1, row("chair", 2, p, (0.9, 0.7, 0.9), (5,)))  # chair 1 again
    rows["room"] = [row("room", 1, (0, 0, 1.2), (6, 5, 2.4), tuple(range(16)))]
    return rows


def make_root(tmp):
    """A pipeline_v4 root with one scene, its gold sheets made by the gold build from made-up labelled boxes, and the
    VGGT record the renderer reads the timestamps from. Returns (root, gold_dir, vggt_root, docs)."""
    tmp = Path(tmp)
    root, gold_dir, vggt = tmp / "out_v4", tmp / "meta_info", tmp / "vggt"
    gold_dir.mkdir()
    for dataset, (file, _) in ssc.GOLD_FILES.items():
        scenes = {"scene9999_00": {"object_bbox": BOXES}} if dataset == "scannet" else {}
        (gold_dir / file).write_text(json.dumps(scenes))
    (vggt / SCENE).mkdir(parents=True)
    (vggt / SCENE / "meta.json").write_text(json.dumps({"video_fps": 30.0}))
    scene_dir = root / NAME_ / build.LABEL / "scene"
    scene_dir.mkdir(parents=True)
    (scene_dir / "adapter_report.json").write_text(json.dumps(
        {"selected_frames": build.VLM_FRAMES, "source_video_frames": [40 * f for f in build.VLM_FRAMES]}))
    (scene_dir / "upright.json").write_text(json.dumps({"method": "floor"}))
    rows = pipeline_rows(np.random.default_rng(0))
    fields = list(rows["chair"][0])
    index, docs = [], {}
    for qid, qtype, text, prompts, folder in QUESTIONS:
        plain = folder.split("__q")[0]
        for f in {plain, folder}:
            out = root / NAME_ / build.LABEL / "sheets" / f
            out.mkdir(parents=True, exist_ok=True)
            mine = [r for c in prompts for r in rows.get(c, [])]
            if f != plain:  # the deduplicated folder: the row seen in the most frames of each class
                mine = [pvs.sc.most_seen([r for r in mine if r["concept"] == c]) for c in prompts
                        if any(r["concept"] == c for r in mine)]
            pvs.es.write_csv(out / "objects.csv", mine, fields)
            (out / "cameras.csv").write_text("frame,image,x,y,z,qw,qx,qy,qz,forward_x,forward_y,forward_z\n")
            (out / "question.json").write_text(json.dumps({"scene": SCENE, "prompts": prompts, "units": "metres",
                                                           "axes": "upright"}))
        gold_out = root / NAME_ / "gold" / "sheets" / plain
        if not gold_out.is_dir():
            with contextlib.redirect_stdout(io.StringIO()):
                ssc.build_gold_scene_sheet(SCENE, prompts, include_size=True, out_dir=gold_out, gold_dir=gold_dir)
        index.append({"id": qid, "scene": SCENE, "question_type": qtype, "question": text, "options": "",
                      "ground_truth": "1", "prompts": ", ".join(prompts),
                      "pipeline_sheet": f"{NAME_}/{build.LABEL}/sheets/{folder}",
                      "gold_sheet": f"{NAME_}/gold/sheets/{plain}", "pipeline_ok": True, "gold_ok": True})
        docs[qid] = {"id": qid, "question_type": qtype, "question": text, "options": None, "dataset": "scannet",
                     "scene_name": "scene9999_00"}
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=build.INDEX_FIELDS)
        w.writeheader()
        w.writerows(index)
    return root, gold_dir, vggt, docs


def folder_of(qid):
    """A question's pipeline sheet folder, relative to the root."""
    folder = next(q[4] for q in QUESTIONS if q[0] == qid)
    return f"{NAME_}/{build.LABEL}/sheets/{folder}"


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root, self.gold_dir, self.vggt, self.docs = make_root(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, name):
        with contextlib.redirect_stdout(io.StringIO()):
            return pvs.make_roots(self.root, Path(self.tmp.name) / name, self.gold_dir, progress=False)

    def test_subset_repeats_and_roots(self):
        record, tables, notes, subset_text, smoke_text = self.make("abl")
        status = {r["id"]: r["status"] for r in tables["questions"]}
        self.assertEqual(status, {1: "in", 2: "in", 3: "in", 4: "out: lamp missing (0 rows, 1 gold)",
                                  5: "out: names no object"})
        self.assertEqual(subset_text, "1\n2\n3\n")
        self.assertEqual(smoke_text, "1\n2\n3\n")  # at most 2 per question type
        self.assertEqual((record["repeats_removed"], record["questions_with_repeats"]), (1, 1))
        scene, = tables["scenes"]
        self.assertTrue(scene["aligned"])
        self.assertAlmostEqual(scene["fitted scale (gold m per pipeline m)"], 1.1, delta=0.03)
        self.assertAlmostEqual(scene["rigid yaw (deg)"], 30, delta=2)
        chairs = {(p["track_id"], p["gold track_id"]) for p in tables["pairs"] if p["id"] == 1}
        self.assertEqual(chairs, {("1", "1"), ("3", "2")})  # chair 2 (track 2) is the repeat
        abl = Path(self.tmp.name) / "abl"
        self.assertEqual(pvs.check_rewrites(abl, self.root, tables["pairs"]), [])
        b = pvs.es.read_csv(abl / "repeats_removed" / folder_of(1) / "objects.csv")[0]
        self.assertEqual([(r["concept"], r["track_id"]) for r in b], [("chair", "1"), ("chair", "3"), ("room", "1")])
        self.assertEqual(set(record["roots"]), set(pvs.VARIANTS))
        # the same build again: the same subset and roots, byte for byte
        again, *_ = self.make("abl2")
        self.assertEqual({k: again[k] for k in ("subset_sha256", "smoke_sha256", "roots")},
                         {k: record[k] for k in ("subset_sha256", "smoke_sha256", "roots")})
        # a root changed by hand is caught
        path = abl / "gold_sizes" / folder_of(2) / "objects.csv"
        rows, fields = pvs.es.read_csv(path)
        rows[0]["x"] = "9.0"
        pvs.es.write_csv(path, rows, fields)
        self.assertTrue(any("gold_sizes changes" in p for p in pvs.check_rewrites(abl, self.root, tables["pairs"])))

    def test_the_prompts(self):
        """The renderer reads every root; B drops the repeat; the null rewrite changes no prompt."""
        from mvp.benchmarks import scene_sheet as ss
        self.make("abl")
        abl = Path(self.tmp.name) / "abl"
        text = {v: ss.render_scene(1, "pipeline", "csv", False, abl / v, self.vggt, metric_scale="sheet")
                for v in pvs.VARIANTS}
        before = ss.render_scene(1, "pipeline", "csv", False, self.root, self.vggt, metric_scale="sheet")
        self.assertIn("chair_2", before)
        self.assertNotIn("chair_2", text["repeats_removed"])
        self.assertNotEqual(text["gold_positions"], text["repeats_removed"])
        self.assertTrue(before.splitlines()[0] == text["gold_both"].splitlines()[0])  # the same preamble
        self.assertEqual(pvs.identity_problems(self.root, [1, 2, 3], self.docs, self.vggt), [])
        ss.load_index.cache_clear()


# ---------------------------------------------------------------------------- the environment

class Environment(unittest.TestCase):
    """check_environment: R9's environment but for experiments/, then the first ablation job's whole."""

    ref = {"commit": "a", "code_trees": {"src": "s", "experiments": "e1", "openvocab-4D-main": "o"},
           "python": "3.10", "packages_sha256": "p", "torch": "2", "transformers": "5",
           "kernels": {"causal_conv1d": True, "flash_linear_attention": True}, "gpu": "G"}

    def check(self, record, require_gpu=True):
        with mock.patch.object(d, "environment", return_value=(record, [])):
            pvs.check_environment(require_gpu)

    def test_only_experiments_may_differ(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(d, "OUT", Path(tmp)), \
                mock.patch.object(pvs, "ABL_OUT", Path(tmp) / "abl"), \
                mock.patch.object(pvs.subprocess, "run", return_value=mock.Mock(stdout="")), \
                contextlib.redirect_stdout(io.StringIO()):
            (Path(tmp) / "environment.json").write_text(json.dumps(self.ref))
            mine = {**self.ref, "commit": "b", "code_trees": {**self.ref["code_trees"], "experiments": "e2"}}
            self.check(mine, require_gpu=False)  # a CPU check: nothing recorded
            self.assertFalse((Path(tmp) / "abl" / "environment.json").is_file())
            self.check(mine)
            self.assertEqual(json.loads((Path(tmp) / "abl" / "environment.json").read_text())["code_trees"]
                             ["experiments"], "e2")
            self.check({**mine, "commit": "c"})  # committing results: fine
            for change in ({"code_trees": {**mine["code_trees"], "src": "s2"}},
                           {"code_trees": {**mine["code_trees"], "experiments": "e3"}},  # not the first ablation job's
                           {"packages_sha256": "q"}, {"gpu": "H"}, {"gpu": None},
                           {"kernels": {"causal_conv1d": False, "flash_linear_attention": True}}):
                with self.assertRaises(SystemExit, msg=change):
                    self.check({**mine, **change})


# ---------------------------------------------------------------------------- the analysis

class Analysis(unittest.TestCase):
    def runs(self):
        import pandas as pd
        from mvp.benchmarks.vsibench import MCA_QUESTION_TYPES, NA_QUESTION_TYPES, task_of
        rng = np.random.default_rng(0)
        types = sorted(MCA_QUESTION_TYPES + NA_QUESTION_TYPES)
        rows = [{"id": i, "question_type": t, "task": task_of(t), "dataset": "scannet", "ground_truth": "B",
                 "prediction": "B"} for i, t in enumerate(types * 20 + ["object_size_estimation"] * 100)]
        base = pd.DataFrame(rows).set_index("id")
        b = rng.uniform(0.2, 0.6, len(base)).round(2)
        x, y = rng.uniform(0, 0.2, len(base)).round(2), rng.uniform(0, 0.2, len(base)).round(2)
        runs = {}
        for c, s in {"A": b - 0.1, "B": b, "C": b + x, "D": b + y, "E": b + x + y, "F": b + 0.3}.items():
            runs[c] = base.assign(score=np.clip(s, 0, 1))
        return runs

    def test_scores_and_interaction(self):
        import analysis_positions_vs_sizes as ap
        runs = self.runs()
        types = runs["A"]["question_type"].unique()
        scopes = ap.scopes(types, ["object_size_estimation", "object_counting"])
        boot = ap.an.Bootstrap(runs, n=400)
        primary, without_size = scopes[0], scopes[1]
        self.assertAlmostEqual(ap.score(runs["B"], *primary[1:]), 100 * runs["B"]["score"].mean())
        self.assertNotIn("object_size_estimation", without_size[2])
        self.assertAlmostEqual(float(ap.micro_boot(boot, "B", primary[2]).mean()), 100 * runs["B"]["score"].mean(),
                               delta=1.0)
        row, = ap.compare(runs, boot, [("D", "C")], primary, family=False)
        self.assertAlmostEqual(row["Difference"], 100 * (runs["D"]["score"].mean() - runs["C"]["score"].mean()))
        lo, hi = row["95% interval"]
        self.assertTrue(lo <= row["Difference"] <= hi)
        family = ap.compare(runs, boot, ap.FIRST, primary)
        self.assertTrue(all("Holm p" in r for r in family))
        self.assertEqual(next(r for r in family if r["Comparison"] == "F − E")["Verdict"], "helps")
        inter = {r["Scope"]: r for r in ap.interaction(runs, boot, scopes)}
        self.assertAlmostEqual(inter[primary[0]]["Difference"], 0.0, places=9)  # E = C + D - B, question by question
        macro = scopes[3]
        self.assertAlmostEqual(ap.score(runs["B"], *macro[1:]), ap.an.macro(runs["B"], macro[2]))


if __name__ == "__main__":
    unittest.main()
