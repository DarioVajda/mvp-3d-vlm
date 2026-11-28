"""Tests of experiment 7's sheet statistics (sheet_statistics.py) and the build's scaling of unused folders. CPU only.

  PYTHONPATH=src python -m unittest discover -s experiments/definitive_experiments -p "test_*.py"
"""
import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pipeline_v4 as build  # noqa: E402
import sheet_statistics as st  # noqa: E402


def row(concept, track, c, e, frames=(0,)):
    r = {"object_id": "0", "concept": concept, "track_id": str(track), **{k: repr(float(v)) for k, v in zip("xyz", c)},
         **{f"size_{k}": repr(float(v)) for k, v in zip("xyz", e)}, "size": repr(float(np.prod(e))),
         "num_frames": str(len(frames))}
    r.update({f"frame_{t:03d}": "1" if t in frames else "0" for t in range(16)})
    return r


class Alignment(unittest.TestCase):
    T = (1.0, st.rot_z(math.radians(40)), np.array([2.0, -1.0, 0.3]))

    def test_fit_recovers_a_rigid_and_a_similar_transform(self):
        rng = np.random.default_rng(0)
        P = rng.normal(size=(6, 3)) * 2
        s, R, t = st.fit(P, st.apply(self.T, P))
        self.assertAlmostEqual(s, 1.0)
        self.assertTrue(np.allclose(R, self.T[1]) and np.allclose(t, self.T[2]))
        scaled = (1.7, self.T[1], self.T[2])
        s, R, t = st.fit(P, st.apply(scaled, P), scale=True)
        self.assertAlmostEqual(s, 1.7)
        self.assertTrue(np.allclose(st.invert((s, R, t), st.apply((s, R, t), P)), P))

    def test_alignment_from_every_row_with_a_scale_error(self):
        """align_scene finds the transform from classes with several objects, a wrong row and a 10% scale error, and
        the rigid held-out fits leave a class out."""
        rng = np.random.default_rng(1)
        truth = (1.1, self.T[1], self.T[2])
        pipe, gold = {}, {}
        for c, n in (("chair", 4), ("table", 1), ("sofa", 1), ("lamp", 2)):
            pts = rng.uniform(-3, 3, size=(n, 3))
            gold[c] = [row(c, k + 1, st.apply(truth, q), (0.5, 0.5, 0.5)) for k, q in enumerate(pts)]
            pipe[c] = [row(c, k + 1, q + rng.normal(scale=0.03, size=3), (0.5, 0.5, 0.5)) for k, q in enumerate(pts)]
        pipe["sofa"].append(row("sofa", 9, (9, 9, 0), (1, 1, 1)))  # a false row
        keys, P, G = st.candidates(pipe, gold, ["chair", "table", "sofa", "lamp"])
        T, matched = st.align_scene(keys, P, G)
        self.assertAlmostEqual(T[0], 1.1, delta=0.03)
        self.assertTrue(np.allclose(T[1], truth[1], atol=0.03))
        self.assertEqual(len(matched), 8)  # every real row, not the false one
        self.assertNotIn(("sofa", 1, 0), [keys[k] for k in matched])
        held = st.rigid_fit(keys, P, G, matched, exclude="chair")
        self.assertEqual(held[0], 1.0)  # rigid
        self.assertIsNone(st.rigid_fit(keys, P, G, matched[:1]))
        self.assertIsNone(st.align_scene(*st.candidates({"chair": pipe["chair"]}, {"chair": gold["chair"]}, ["chair"])))


class Matching(unittest.TestCase):
    def test_missed_split_false_and_merged(self):
        identity = (1.0, np.eye(3), np.zeros(3))
        golds = [row("chair", 1, (0, 0, 0.5), (0.5, 0.5, 1.0)), row("chair", 2, (3, 0, 0.5), (0.5, 0.5, 1.0)),
                 row("chair", 3, (6, 0, 0.5), (0.5, 0.5, 1.0)), row("chair", 4, (6.6, 0, 0.5), (0.5, 0.5, 1.0))]
        rows = [row("chair", 1, (0.1, 0, 0.5), (0.5, 0.5, 1.0)),  # gold 1
                row("chair", 2, (-0.3, 0.1, 0.5), (0.5, 0.5, 1.0)),  # gold 1 again: split
                row("chair", 3, (6.3, 0, 0.5), (1.6, 0.6, 1.0)),  # covers golds 3 and 4: a merge
                row("chair", 4, (10, 0, 0.5), (0.5, 0.5, 1.0))]  # near none: false
        m = st.match_class(rows, golds, identity)
        self.assertEqual(m["nearest"], [0, 0, 2, None])
        self.assertEqual(m["near_count"], [2, 0, 1, 0])  # gold 2 missed, gold 1 split
        self.assertEqual(m["merges"], [1, 0, 2, 0])  # the second row's box doesn't reach gold 1's centre
        self.assertEqual(m["pairs"], [(0, 0), (2, 2)])  # one to one, closest first

    def test_sizes_are_sorted_horizontally(self):
        out = st.size_measures(np.array([0.5, 2.0, 1.0]), np.array([1.0, 0.25, 0.5]))
        self.assertAlmostEqual(out["height ratio"], 2.0)
        self.assertAlmostEqual(out["longer horizontal ratio"], 2.0)  # 2.0 / 1.0, though along other axes
        self.assertAlmostEqual(out["shorter horizontal ratio"], 2.0)  # 0.5 / 0.25
        self.assertEqual(out["over 1.5x (longest side)"], 1.0)
        self.assertEqual(st.bin_of(0.5, st.SIZE_BINS), "medium (0.5-1.5 m)")
        self.assertEqual(st.bin_of(1, st.FRAME_BINS), "1 frame")
        self.assertEqual(st.bin_of(16, st.FRAME_BINS), "8-16 frames")


class Rules(unittest.TestCase):
    def test_order_and_direction(self):
        q = {"question_type": "obj_appearance_order", "prompts": "chair, table, lamp", "ground_truth": "B",
             "options": "A. chair, table, lamp | B. table, chair, lamp | C. lamp, table, chair",
             "question": "What will be the first-time appearance order of the following categories: chair, table, lamp?"}
        rows = [row("table", 1, (0, 0, 0), (1, 1, 1), (2, 3)), row("chair", 1, (0, 0, 0), (1, 1, 1), (5,)),
                row("lamp", 1, (0, 0, 0), (1, 1, 1), (9,)), row("chair", 2, (0, 0, 0), (1, 1, 1), (8,))]
        self.assertEqual(st.order_rule(q, rows), "B")
        self.assertIsNone(st.order_rule(q, rows[:2]))  # the lamp was never detected
        d = {"id": "5", "scene": "s/1", "question_type": "object_rel_direction_hard", "prompts": "stove, sofa, tv",
             "ground_truth": "D",
             "options": "A. front-left | B. back-right | C. back-left | D. front-right",
             "question": "If I am standing by the stove and facing the sofa, is the tv to my front-left, front-right, "
                         "back-left, or back-right?"}
        rows = [row("stove", 1, (0, 0, 0), (1, 1, 1)), row("sofa", 1, (0, 2, 0), (1, 1, 1)),
                row("tv", 1, (1, 1, 0), (1, 1, 1))]
        self.assertEqual(st.direction_rule(d, rows, "upright"), "D")
        self.assertIsNone(st.direction_rule(d, rows + [row("tv", 2, (5, 5, 0), (1, 1, 1))], "upright"))
        text = ("Direction from the sheet's positions (the floor seen from above): standing by the stove and facing "
                "the sofa, the tv is to your front-right.")
        self.assertEqual(st.relation_record(d, text, rows)["direction right"], 1.0)


class UnusedFolders(unittest.TestCase):
    def test_scaled_like_the_used_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sheets = root / "s__1" / build.LABEL / "sheets"
            fields = list(row("chair", 1, (1, 2, 3), (1, 1, 1)))
            for name in ("chair", "chair__q7"):
                (sheets / name).mkdir(parents=True)
                with open(sheets / name / "objects.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerow(row("chair", 1, (1, 2, 3), (1, 1, 1)))
                with open(sheets / name / "cameras.csv", "w", newline="") as f:
                    f.write("frame,image,x,y,z,qw,qx,qy,qz,forward_x,forward_y,forward_z\n0,a,1,1,1,1,0,0,0,0,0,1\n")
            with open(root / "index.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "pipeline_sheet"])
                w.writeheader()
                w.writerow({"id": 7, "pipeline_sheet": "s__1/subset-uniform16/sheets/chair__q7"})
            n = build.scale_unused_folders(root, {"s/1": {"scale": 2.0}})
            self.assertEqual(n, 1)
            scaled = st.read(sheets / "chair" / "objects.csv")[0]
            self.assertEqual([float(scaled[k]) for k in ("x", "size_x", "size")], [2.0, 2.0, 8.0])
            self.assertEqual(float(st.read(sheets / "chair" / "cameras.csv")[0]["x"]), 2.0)
            self.assertEqual(float(st.read(sheets / "chair__q7" / "objects.csv")[0]["x"]), 1.0)  # used: not here


if __name__ == "__main__":
    unittest.main()
