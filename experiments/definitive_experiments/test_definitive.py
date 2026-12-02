"""Tests of the definitive experiments' code (CPU, no model, no data beyond the repository):

  definitive.py           the runs table against README.md section 4 and the eval's own option checks; the excluded
                          scenes and the analysed questions (README.md 2.3) and the checks that use them; locks; a run
                          made once, resumed, and skipped when done; a cut-off last line
  drop_excluded.py        the excluded questions taken out of a run made before, byte for byte, and its summary
  build_pipeline_v4.py    the upright cameras (the same pixels for the same points), the upright direction rule (the
                          registered rule in camera 0's axes, turned), and heights along z (the registered room height
                          when the cameras' down is -z)
  analysis.py             the macro score, the paired bootstrap and the comparison table on made-up runs

  PYTHONPATH=src python -m unittest discover -s experiments/definitive_experiments -p "test_*.py"
"""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments/2026-11-18-scene-sheet-formats"))
import build_pipeline_v4 as build  # noqa: E402
import definitive as d  # noqa: E402


class Stop(Exception):
    """Raised where the eval would load the questions: its options were all accepted."""


class RunsTable(unittest.TestCase):
    def test_section_4(self):
        """The 17 runs of README.md section 4, their file names, and each experiment's runs (section 3)."""
        self.assertEqual(list(d.RUNS), ["R1", "R3"] + [f"R{i}" for i in range(5, 18)] + ["R20", "R22"])
        self.assertEqual(d.RUNS["R1"].out().name, "qwen3_5_2B_R1.jsonl")
        self.assertEqual(d.RUNS["R20"].out().name, "qwen3_5_4B_R20.jsonl")
        self.assertEqual(d.RUNS["R22"].out().name, "qwen3_5_9B_R22.jsonl")
        used = {r for e in d.EXPERIMENTS.values() for r in e["runs"]}
        self.assertEqual(used, set(d.RUNS))
        self.assertEqual(d.EXPERIMENTS["4"]["runs"], ["R1", "R9", "R14", "R10", "R15", "R16"])
        for e in d.EXPERIMENTS.values():
            self.assertTrue(set(e["smoke"]) <= set(e["runs"]) and set(e["prompts"]) <= set(e["runs"]), e)
            self.assertTrue((HERE / e["file"]).is_file(), e["file"])

    def test_flags(self):
        """Every run has the common flags; sheets, models and reasoning as section 4 says."""
        for run in d.RUNS.values():
            args = run.eval_args()
            for flag in ("--nframes 16", "--sampling uniform128", "--max-new-tokens 2048", "--final-answer"):
                self.assertIn(flag, " ".join(args), run.name)
            self.assertEqual("--no-video" in args, run.name in ("R12", "R13"), run.name)
            self.assertEqual("--cameras" in args, run.name in ("R14", "R15"), run.name)
            self.assertEqual("--metric-scale" in args, run.pipeline, run.name)
            # every run answers the analysed questions (README.md 2.3), or R17's analysed computing questions
            self.assertEqual(args[args.index("--ids") + 1],
                             str(d.COMPUTING_IDS if run.name == "R17" else d.ANALYSED_IDS), run.name)
            self.assertEqual(run.expected_ids(), d.read_ids(run.id_file()), run.name)
        self.assertIn("--device-map auto", " ".join(d.RUNS["R22"].eval_args()))
        self.assertEqual(d.RUNS["R17"].eval_args()[d.RUNS["R17"].eval_args().index("--reasoning") + 1], "cot_f1")
        self.assertEqual(d.RUNS["R16"].fmt, "narrative")
        self.assertEqual(d.RUNS["R17"].smoke_ids, d.COMPUTING_SMOKE_IDS)
        self.assertEqual(d.RUNS["R1"].smoke_ids, d.SMOKE_IDS)

    def test_the_eval_accepts_every_run(self):
        """mvp.eval.vsibench's own argument checks pass for every run (smoke and full)."""
        from mvp.eval import vsibench as ev
        for run in d.RUNS.values():
            for smoke in (False, True):
                argv = ["vsibench", *run.eval_args(smoke), "--out", "x.jsonl"]
                with mock.patch.object(sys, "argv", argv), mock.patch.object(ev, "load_vsibench", side_effect=Stop), \
                        contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(Stop, msg=(run.name, err.getvalue())):
                        ev.main()


class Exclusion(unittest.TestCase):
    """README.md 2.3: the excluded scenes, the analysed questions, and the checks and runs that use them."""

    def test_lists(self):
        """The committed lists agree: 5,125 analysed questions, 5 excluded ones, no list a run reads names one."""
        analysed, excluded = set(d.analysed_ids()), set(d.excluded_ids())
        self.assertEqual((len(analysed), len(excluded)), (d.N_ANALYSED, 5))
        self.assertEqual(len(d.analysed_ids()), len(analysed))
        self.assertFalse(analysed & excluded)
        self.assertEqual(list(d.excluded_scenes()), ["arkitscenes/42897550"])  # scannetpp/7831862f02 is analysed
        self.assertEqual(len(d.read_ids(d.COMPUTING_IDS)), 2494)
        for path in (d.COMPUTING_IDS, d.COMPUTING_SMOKE_IDS, d.SMOKE_IDS, d.PROMPT_IDS):
            self.assertTrue(set(d.read_ids(path)) <= analysed, path)
        for path, digest in d.ID_FILES.items():
            self.assertEqual(d.sha256(path), digest, path)
        for run in d.RUNS.values():
            self.assertTrue(set(run.expected_ids()) <= analysed, run.name)
            self.assertTrue(set(run.expected_ids(smoke=True)) <= analysed, run.name)

    def fake_lists(self, tmp, analysed, excluded_questions):
        """Patches pointing every list at made-up files in tmp; returns the questions test.jsonl would have."""
        tmp = Path(tmp)
        questions = [{"id": 1, "dataset": "a", "scene_name": "s1", "question_type": "object_counting"},
                     {"id": 2, "dataset": "a", "scene_name": "s1", "question_type": "object_size_estimation"},
                     {"id": 3, "dataset": "b", "scene_name": "s2", "question_type": "object_abs_distance"}]
        (tmp / "excluded.json").write_text(json.dumps({"scenes": {"b/s2": "test"}, "questions": excluded_questions}))
        (tmp / "analysed.txt").write_text("".join(f"{i}\n" for i in analysed))
        (tmp / "computing.txt").write_text("2\n")
        (tmp / "smoke.txt").write_text("1\n")
        patches = [mock.patch.object(d, "EXCLUDED_SCENES", tmp / "excluded.json"),
                   mock.patch.object(d, "ANALYSED_IDS", tmp / "analysed.txt"),
                   mock.patch.object(d, "COMPUTING_IDS", tmp / "computing.txt"),
                   mock.patch.object(d, "N_ANALYSED", 2)] + \
                  [mock.patch.object(d, name, tmp / "smoke.txt")
                   for name in ("COMPUTING_SMOKE_IDS", "SMOKE_IDS", "PROMPT_IDS")]
        return questions, patches

    def test_check_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            for analysed, excluded, n_problems in (([1, 2], [3], 0),  # consistent
                                                   ([1, 2, 3], [3], 1),  # an excluded question is analysed
                                                   ([1, 2], [2], 1)):  # the json names another scene's question
                questions, patches = self.fake_lists(tmp, analysed, excluded)
                with contextlib.ExitStack() as stack:
                    for p in patches:
                        stack.enter_context(p)
                    self.assertEqual(len(d.check_exclusion(questions)), n_problems, (analysed, excluded))

    def test_pipeline_root_has_exactly_the_analysed_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            questions, patches = self.fake_lists(tmp, [1, 2], [3])
            root = tmp / "root"
            root.mkdir()
            for ids, ok in (([1, 2], True), ([1, 2, 3], False), ([1], False)):
                (root / "index.csv").write_text("id,scene\n" + "".join(f"{i},x\n" for i in ids))
                for f in ("relations_v4.json", "scales_v4.json"):
                    (root / f).write_text("{}")
                (root / "BUILD_DONE.json").write_text(json.dumps(
                    {"axes": "upright", "index_sha256": d.sha256(root / "index.csv"),
                     "relations_sha256": d.sha256(root / "relations_v4.json"),
                     "scales_sha256": d.sha256(root / "scales_v4.json")}))
                out = tmp / f"out{len(ids)}"
                with contextlib.ExitStack() as stack:
                    for p in patches + [mock.patch.object(d, "PIPE_ROOT", root), mock.patch.object(d, "OUT", out)]:
                        stack.enter_context(p)
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    self.assertEqual(not d.check_pipeline_root(), ok, ids)

    def test_a_run_made_before_says_what_to_do(self):
        """A run that still answers the excluded questions is not resumed: it names drop_excluded.py."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            questions, patches = self.fake_lists(tmp, [1, 2], [3])
            run = d.Run("R99", what="test")
            with contextlib.ExitStack() as stack:
                for p in patches + [mock.patch.object(d, "OUT", tmp), mock.patch.object(d, "LOCKS", tmp / "locks")]:
                    stack.enter_context(p)
                run.out().write_text("".join(json.dumps({"id": q}) + "\n" for q in (1, 2, 3)))
                with self.assertRaises(SystemExit) as stop:
                    d.make_run(run)
                self.assertIn("drop_excluded.py", str(stop.exception))
                self.assertFalse(d.lock_path(run).exists())

    def test_build_leaves_the_excluded_scenes_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            questions = Path(tmp) / "test.jsonl"
            scenes = ["arkitscenes/42897550", "arkitscenes/41069025", "scannetpp/7831862f02", "scannet/scene0000_00"]
            questions.write_text("".join(json.dumps({"id": i, "dataset": s.split("/")[0], "scene_name": s.split("/")[1]})
                                         + "\n" for i, s in enumerate(scenes)))
            self.assertEqual(build.read_scenes(None, questions),
                             ["arkitscenes/41069025", "scannet/scene0000_00", "scannetpp/7831862f02"])
            listed = Path(tmp) / "scenes.txt"
            listed.write_text("arkitscenes/42897550\n")  # a list given by hand is taken as it is
            self.assertEqual(build.read_scenes(listed, questions), ["arkitscenes/42897550"])


class DropExcluded(unittest.TestCase):
    """drop_excluded.drop: the excluded questions' lines move to excluded/, the rest stay byte for byte, the summary
    is the eval's on what is left, and a second pass changes nothing."""

    def write_run(self, folder):
        types = ["object_counting", "object_size_estimation", "route_planning"]
        lines = [json.dumps({"id": i, "question_type": types[i % 3], "score": (i % 4) / 4, "x": "é"}).encode()
                 for i in range(1, 9)]
        path = Path(folder) / "qwen3_5_2B_R99.jsonl"
        path.write_bytes(b"\n".join(lines) + b"\n")
        (Path(folder) / "qwen3_5_2B_R99_summary.json").write_text(json.dumps({"model": "m", "n": 8, "overall": 1.0}))
        return path, lines

    def test_drop(self):
        import drop_excluded as de
        import pandas as pd
        from mvp.benchmarks.vsibench import summarize
        with tempfile.TemporaryDirectory() as tmp:
            path, lines = self.write_run(tmp)
            report = de.drop(path, {2, 7}, ["b/s2"])
            self.assertEqual((report["before"], report["removed"], report["after"]), (8, 2, 6))
            kept = [l for l in lines if json.loads(l)["id"] not in (2, 7)]
            self.assertEqual(path.read_bytes(), b"".join(l + b"\n" for l in kept))
            self.assertEqual((Path(tmp) / "excluded" / path.name).read_bytes(), lines[1] + b"\n" + lines[6] + b"\n")
            summary = json.loads(de.summary_path(path).read_text())
            expected = summarize(pd.DataFrame([json.loads(l) for l in kept]))
            self.assertEqual(summary["n"], 6)
            self.assertAlmostEqual(summary["overall"], expected["overall"])
            self.assertEqual(summary["model"], "m")
            self.assertEqual((summary["excluded"]["questions"], summary["excluded"]["before"]["n"]), ([2, 7], 8))
            files = {p: p.read_bytes() for p in Path(tmp).rglob("*") if p.is_file()}
            self.assertEqual(de.drop(path, {2, 7}, ["b/s2"])["removed"], 0)  # again: nothing changes
            self.assertEqual({p: p.read_bytes() for p in Path(tmp).rglob("*") if p.is_file()}, files)

    def test_refuses_what_it_cannot_tell(self):
        import drop_excluded as de
        with tempfile.TemporaryDirectory() as tmp:
            path, lines = self.write_run(tmp)
            path.write_bytes(path.read_bytes() + b'{"id": 9, "sco')  # a run being written: nothing is changed
            before = path.read_bytes()
            with self.assertRaises(SystemExit):
                de.drop(path, {2}, ["b/s2"])
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse((Path(tmp) / "excluded").exists())
            path.write_bytes(b"\n".join(lines) + b"\n")
            (Path(tmp) / "excluded").mkdir()
            (Path(tmp) / "excluded" / path.name).write_text(json.dumps({"id": 2, "other": 1}) + "\n")
            with self.assertRaises(SystemExit):  # another answer to question 2 was moved before: stop
                de.drop(path, {2}, ["b/s2"])


class Locks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "locks" / "x.lock"

    def tearDown(self):
        d.release_all()
        self.tmp.cleanup()

    def test_one_owner(self):
        self.assertIsNone(d.acquire(self.path))
        owner = d.acquire(self.path)  # held: the owner is returned
        self.assertEqual((owner["host"], owner["pid"]), (socket.gethostname(), os.getpid()))
        d.release(self.path)
        self.assertFalse(self.path.exists())
        self.assertIsNone(d.acquire(self.path))

    def test_stale_lock_is_taken_over(self):
        self.path.mkdir(parents=True)
        dead = 2 ** 22 + 12345  # no such process
        (self.path / "owner.json").write_text(json.dumps({"host": socket.gethostname(), "pid": dead}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(d.acquire(self.path))
        self.assertEqual(json.loads((self.path / "owner.json").read_text())["pid"], os.getpid())
        other = {"host": "another-node", "pid": 1, "slurm_job": None}
        self.assertFalse(d.stale(other))  # no way to tell: it waits


class MadeOnce(unittest.TestCase):
    """make_run: a run is made under its lock, resumed from what its file answers, and skipped once complete."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        out = Path(self.tmp.name)
        ids = out / "ids.txt"
        ids.write_text("1\n2\n3\n")
        self.run = d.Run("R99", ids=ids, what="test")
        self.patches = [mock.patch.object(d, "OUT", out), mock.patch.object(d, "SMOKE", out / "smoke"),
                        mock.patch.object(d, "LOCKS", out / "locks"), mock.patch.object(d, "git", return_value="c0ffee"),
                        mock.patch.object(d, "gpu_name", return_value="test GPU")]
        for p in self.patches:
            p.start()
        self.calls = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def fake_eval(self, answer):
        def run_eval(run, smoke=False):
            self.calls.append(run.name)
            have, _ = d.answered(run.out(smoke))
            with open(run.out(smoke), "a") as f:
                for q in answer:
                    if q not in have:
                        f.write(json.dumps({"id": q, "prediction": "A"}) + "\n")
            return 0, 1.0, 2.5
        return run_eval

    def test_once(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(d, "run_eval", self.fake_eval([1, 2])), self.assertRaises(SystemExit):
                d.make_run(self.run)  # stopped half-way: an error, the lock released
            self.assertFalse(d.lock_path(self.run).exists())
            with mock.patch.object(d, "run_eval", self.fake_eval([1, 2, 3])):
                self.assertEqual(d.make_run(self.run), "ran")  # resumed
                self.assertEqual(d.make_run(self.run), "done")  # complete: not run again
        self.assertEqual(self.calls, ["R99", "R99"])
        self.assertEqual(d.answered(self.run.out()), ({1, 2, 3}, 0))
        events = [json.loads(line) for line in (d.OUT / "run_log.jsonl").read_text().splitlines()]
        self.assertEqual([e["event"] for e in events], ["start", "failed", "start", "done"])
        self.assertEqual((events[-1]["answered_before"], events[-1]["answered_after"]), (2, 3))

    def test_locked_by_another_job(self):
        d.LOCKS.mkdir(parents=True)
        path = d.lock_path(self.run)
        path.mkdir()
        (path / "owner.json").write_text(json.dumps({"host": "another-node", "pid": 1}))
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(d, "run_eval", self.fake_eval([1, 2, 3])):
            self.assertEqual(d.make_run(self.run)["host"], "another-node")
            with self.assertRaises(SystemExit):
                d.make_runs([self.run], wait=False)
        self.assertEqual(self.calls, [])

    def test_cut_off_last_line(self):
        out = self.run.out()
        out.write_text(json.dumps({"id": 1}) + "\n" + '{"id": 2, "predic')
        self.assertEqual(d.answered(out), ({1}, 0))  # the cut line is not counted
        with contextlib.redirect_stdout(io.StringIO()):
            d.repair_last_line(out)
        self.assertEqual(out.read_text(), json.dumps({"id": 1}) + "\n")
        self.assertEqual(len(list(out.parent.glob(out.name + ".cut-*"))), 1)
        out.write_text(json.dumps({"id": 1}) + "\n" + json.dumps({"id": 2}))  # whole, without its newline
        d.repair_last_line(out)
        self.assertEqual(out.read_text().splitlines(), [json.dumps({"id": 1}), json.dumps({"id": 2})])
        self.assertTrue(out.read_text().endswith("\n"))
        out.write_text('{"id": 1\n' + json.dumps({"id": 2}) + "\n")  # a bad line that is not the last: stop
        with self.assertRaises(SystemExit):
            d.answered(out)

    def test_twice_is_an_error(self):
        out = self.run.out()
        out.write_text("".join(json.dumps({"id": q}) + "\n" for q in (1, 1, 2)))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            d.make_run(self.run)


class OneEnvironment(unittest.TestCase):
    """check_environment: the first job records the code and packages; a later one that differs stops."""

    def test_recorded_then_compared(self):
        record = {"commit": "a", "code_trees": {"src": "t1"}, "python": "3.12", "packages_sha256": "p", "torch": "2",
                  "transformers": "5", "kernels": {"causal_conv1d": True, "flash_linear_attention": True}, "gpu": "G"}
        clean = mock.Mock(stdout="")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(d, "OUT", Path(tmp)), \
                mock.patch.object(d.subprocess, "run", return_value=clean), \
                contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(d, "environment", return_value=(record, ["x==1"])):
                d.check_environment()
                self.assertEqual(json.loads((Path(tmp) / "environment.json").read_text())["code_trees"], {"src": "t1"})
                d.check_environment()  # the same: fine
            # committing results moves the commit but not the code's trees: fine
            with mock.patch.object(d, "environment", return_value=({**record, "commit": "b"}, ["x==1"])):
                d.check_environment()
            for change in ({"code_trees": {"src": "t2"}}, {"packages_sha256": "q"},
                           {"kernels": {"causal_conv1d": False, "flash_linear_attention": True}}, {"gpu": None}):
                with mock.patch.object(d, "environment", return_value=({**record, **change}, ["x==1"])):
                    with self.assertRaises(SystemExit, msg=change):
                        d.check_environment()
            with mock.patch.object(d, "environment", return_value=(record, ["x==1"])), \
                    mock.patch.object(d.subprocess, "run", return_value=mock.Mock(stdout=" M src/x.py\n")):
                with self.assertRaises(SystemExit):  # uncommitted code
                    d.check_environment()


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


class Upright(unittest.TestCase):
    def test_cameras_see_the_same(self):
        """A point and its upright image project to the same pixel with the old and the new extrinsics."""
        rng = np.random.default_rng(0)
        ext = np.stack([np.hstack([rotation(i), rng.normal(size=(3, 1))]) for i in range(4)])
        frame = {"rotation": rotation(9), "origin": rng.normal(size=3)}
        new = build.upright_cameras(ext, frame)
        points = rng.normal(size=(50, 3))
        upright = (points - frame["origin"]) @ frame["rotation"].T
        for e, n in zip(ext, new):
            self.assertTrue(np.allclose(points @ e[:, :3].T + e[:, 3], upright @ n[:, :3].T + n[:, 3]))
        self.assertTrue(np.allclose(build.camera_centres(new),
                                    (build.camera_centres(ext) - frame["origin"]) @ frame["rotation"].T))

    def test_direction_rule(self):
        """The upright rule on the (x, y) floor is the registered rule on camera 0's (x, z), for the same room seen in
        both frames: upright x = camera x, y = camera z (forward), z = -camera y (up)."""
        sys.path.insert(0, str(build.FORMATS_DIR))
        import explore_sheets as es
        to_upright = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
        rng = np.random.default_rng(1)
        for _ in range(500):
            by, facing, target = rng.normal(size=(3, 3)) * 3
            for t in ("object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"):
                self.assertEqual(build.upright_direction_word(t, *(to_upright @ p for p in (by, facing, target))),
                                 es.direction_word(t, by, facing, target), t)
        # standing at the origin facing north (+y), a point to the east (+x) is to the right
        self.assertEqual(build.upright_direction_word("object_rel_direction_hard", np.zeros(3), np.array([0, 1, 0]),
                                                      np.array([1, 1, 0])), "front-right")

    def test_heights_along_z(self):
        """upright_height is relations_v4.gravity_and_height when the cameras' down is exactly -z."""
        import relations_v4 as rv4
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scene_dir = tmp / "run" / "s__1" / build.LABEL / "scene"
            scene_dir.mkdir(parents=True)
            level = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # camera y (down) is world -z
            rng = np.random.default_rng(2)
            ext = np.stack([np.hstack([level @ rotation_about_z(a), rng.normal(size=(3, 1))])
                            for a in np.linspace(0, 3, 16)])
            K = np.tile(np.array([[20.0, 0, 8], [0, 20.0, 6], [0, 0, 1]]), (16, 1, 1))
            np.savez(scene_dir / "cameras.npz", extrinsic=ext.astype(np.float32), intrinsic=K.astype(np.float32))
            (scene_dir / "adapter_report.json").write_text(json.dumps({"selected_frames": list(range(16))}))
            (tmp / "dense" / "s" / "1").mkdir(parents=True)
            np.save(tmp / "dense" / "s" / "1" / "depth.npy", rng.uniform(1, 3, (16, 12, 16)).astype(np.float16))
            np.save(tmp / "dense" / "s" / "1" / "depth_conf.npy", rng.uniform(1, 5, (16, 12, 16)).astype(np.float16))
            g, h = rv4.gravity_and_height([tmp / "run"], tmp / "dense", "s/1")
            g2, h2 = build.upright_height([tmp / "run"], tmp / "dense", "s/1")
        self.assertTrue(np.allclose(g, g2, atol=1e-6))
        self.assertAlmostEqual(h, h2, places=5)


class Analysis(unittest.TestCase):
    """analysis.py's scores and comparisons on made-up runs of every question type."""

    def runs(self):
        import pandas as pd
        from mvp.benchmarks.vsibench import MCA_QUESTION_TYPES, NA_QUESTION_TYPES, task_of
        rng = np.random.default_rng(0)
        rows = []
        for i, t in enumerate(sorted(MCA_QUESTION_TYPES + NA_QUESTION_TYPES) * 30):
            rows.append({"id": i, "question_type": t, "task": task_of(t), "dataset": "scannet",
                         "ground_truth": "B" if t in MCA_QUESTION_TYPES else "2", "prediction": "B"})
        a = pd.DataFrame(rows).set_index("id")
        a["score"] = rng.uniform(0, 1, len(a)).round(1)
        b = a.copy()
        b["score"] = np.clip(a["score"] + 0.1, 0, 1)
        return {"A": a, "B": b}

    def test_scores_and_comparisons(self):
        import analysis as an
        from mvp.benchmarks.vsibench import summarize
        runs = self.runs()
        self.assertAlmostEqual(an.macro(runs["A"]), summarize(runs["A"].reset_index())["overall"])
        boot = an.Bootstrap(runs, n=500)
        row, = an.compare(runs, boot, [("B", "A")])
        self.assertAlmostEqual(row["Difference"], an.macro(runs["B"]) - an.macro(runs["A"]))
        lo, hi = row["95% interval"]
        self.assertTrue(lo <= row["Difference"] <= hi)
        self.assertEqual(row["Holm p"], row["p"])  # a family of one
        self.assertEqual(row["Better"] + row["Worse"] + row["Same"], len(runs["A"]))
        self.assertEqual(row["Verdict"], "helps")  # +~9 points, every changed question better
        self.assertEqual(an.verdict(1.5, 0.001, "overall"), "equal")
        self.assertEqual(an.verdict(4.0, 0.001, "task"), "equal")
        self.assertEqual(an.verdict(-6.0, 0.001, "task"), "hurts")
        self.assertEqual(an.verdict(3.0, 0.2, "overall"), "unclear")
        # the bootstrap's macro is summarize's on the data itself: each resample's mean is near it
        self.assertAlmostEqual(float(np.mean(boot.macro("A"))), an.macro(runs["A"]), delta=1.0)


def rotation_about_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


if __name__ == "__main__":
    unittest.main()
