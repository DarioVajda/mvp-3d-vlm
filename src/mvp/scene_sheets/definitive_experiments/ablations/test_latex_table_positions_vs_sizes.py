"""Tests of latex_table_positions_vs_sizes.py on a made-up conditions csv and build record (no data beyond the
repository):

  the conditions' two csv rows merged, the scores and tasks chosen and their order, each column's questions
  (relative direction's three types summed, the scores' left-out task, the tasks with 30 or more), room size left out
  without questions, the marks (ties shared, none on a task under 30 questions, none with --no-marks), every row's cell
  count, and the stops (a csv and a record of different subsets, a record that does not add up, no csv).

  python -m unittest discover -s src/mvp/scene_sheets/definitive_experiments/ablations -p "test_latex_table_positions_vs_sizes.py"
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latex_table_positions_vs_sizes as pt  # noqa: E402

SCORE_COLUMNS = [
    "per question (primary)",
    "per question, without object size",
    "per question, without counting",
    "tasks with 30 questions or more",
]
TASK_COLUMNS = [
    "Count",
    "Abs. dist.",
    "Obj. size",
    "Rel. dist.",
    "Rel. dir.",
    "Route",
    "Order",
]
HEADER = ["ID", "Condition", *SCORE_COLUMNS, "Overall", *TASK_COLUMNS, "Parsed %"]
# Count, Abs. dist., Obj. size, Rel. dist., Rel. dir., Route, Order
TASK_VALUES = {
    "A": [45.0, 32.0, 33.0, 25.0, 50.0, 25.0, 41.0],
    "B": [88.0, 31.0, 36.0, 25.0, 49.0, 25.0, 47.0],
    "C": [88.0, 35.0, 35.0, 25.0, 48.0, 37.5, 44.0],
    "D": [87.0, 34.0, 47.0, 25.0, 50.0, 37.5, 45.0],
    "E": [88.0, 34.0, 48.0, 25.0, 49.0, 25.0, 43.0],
    "F": [99.0, 32.0, 55.0, 25.0, 48.0, 25.0, 32.0],
}
PER_QUESTION = {"A": 39.2, "B": 46.9, "C": 47.2, "D": 50.8, "E": 50.6, "F": 52.6}
NAMES = {
    "A": "pipeline sheet as built (R9)",
    "B": "repeats removed",
    "C": "gold positions",
    "D": "gold sizes",
    "E": "gold positions and sizes",
    "F": "gold sheet (R3)",
}
TASKS_30 = [
    "obj_appearance_order",
    "object_abs_distance",
    "object_counting",
    "object_rel_direction",
    "object_size_estimation",
]
BY_TYPE = {
    "obj_appearance_order": 216,
    "object_abs_distance": 456,
    "object_counting": 331,
    "object_rel_direction_easy": 95,
    "object_rel_direction_hard": 178,
    "object_rel_direction_medium": 186,
    "object_rel_distance": 8,
    "object_size_estimation": 634,
    "route_planning": 8,
}


def tasks_30(values):
    """The tasks-30 score of a row of TASK_VALUES: the mean of Count, Abs. dist., Obj. size, Rel. dir. and Order."""
    return sum(values[i] for i in (0, 1, 2, 4, 6)) / 5


class Table(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.record = self.dir / "build.json"
        self.write_record()
        with (self.dir / f"{pt.NAME}_conditions.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for c, v in TASK_VALUES.items():  # the scores' rows, then analysis.py's
                p = PER_QUESTION[c]
                w.writerow(
                    [c, NAMES[c], p, p + 1, p - 1, tasks_30(v)]
                    + [""] * (len(HEADER) - 6)
                )
            for c, v in TASK_VALUES.items():
                w.writerow([c, NAMES[c], "", "", "", "", 40.0, *v, 100.0])

    def tearDown(self):
        self.tmp.cleanup()

    def write_record(self, by_type=BY_TYPE, subset=2112, tasks=TASKS_30):
        self.record.write_text(
            json.dumps(
                {"by_question_type": by_type, "subset": subset, "tasks_30": tasks}
            )
        )

    def table(self, **kwargs):
        return pt.table(analysis_dir=self.dir, record=self.record, **kwargs)

    @staticmethod
    def rows(text):
        """The tabular's rows after the header: the questions, then each condition's."""
        lines = [x for x in text.splitlines() if x.endswith(r"\\")]
        return [x.removesuffix(r" \\").split(" & ") for x in lines[1:]]

    def test_default(self):
        text = self.table()
        header = next(
            x for x in text.splitlines() if x.startswith(r"\textbf{Condition}")
        )
        self.assertIn(
            r"\makecell{\textbf{Per}\\\textbf{question}} & \makecell{\textbf{Tasks}\\\textbf{$\geq$30}} & "
            r"\makecell{\textbf{Obj.}\\\textbf{Count}}",
            header,
        )
        self.assertNotIn("Room", header)  # no questions in the subset
        self.assertEqual(header.count(" & "), 9)
        rows = self.rows(text)
        self.assertEqual(len(rows), 1 + 6)
        self.assertTrue(all(len(r) == 10 for r in rows))
        # the subset; the tasks with 30 or more; then Count, Abs. dist., Obj. size, Rel. dist., Rel. dir. (summed),
        # Route, Order
        self.assertEqual(
            rows[0],
            [r"\textit{Questions}"]
            + [
                rf"\textit{{{n}}}"
                for n in ["2,112", "2,096", "331", "456", "634", "8", "459", "8", "216"]
            ],
        )
        self.assertEqual([r[0] for r in rows[1:]], list(pt.LABELS.values()))
        self.assertEqual(
            rows[6][:4],
            ["Gold sheet", r"\textbf{52.60}", r"\textbf{53.20}", r"\textbf{99.00}"],
        )
        self.assertEqual(
            rows[4][1:3], [r"\underline{50.80}", r"\underline{52.60}"]
        )  # + gold sizes
        # Count: the tie at 88 shares the underline
        self.assertEqual(
            [r[3] for r in rows[1:]],
            [
                "45.00",
                r"\underline{88.00}",
                r"\underline{88.00}",
                "87.00",
                r"\underline{88.00}",
                r"\textbf{99.00}",
            ],
        )
        # Route (8 questions): 37.50 not marked; Rel. dist.: all equal
        self.assertEqual(
            [r[8] for r in rows[1:]],
            ["25.00", "25.00", "37.50", "37.50", "25.00", "25.00"],
        )
        self.assertEqual({r[6] for r in rows[1:]}, {"25.00"})
        self.assertIn(r"\label{tab:scene-sheet-ablation}", text)
        self.assertIn(
            r"\caption{Pipeline positions vs.\ sizes. \textit{Per question}: the mean of every question's score; "
            r"\textit{Tasks $\geq$30}: VSI-Bench's overall (the mean of the task scores) over the tasks with 30 "
            r"questions or more. \textbf{Bold} and \underline{underlined} mark the best and second best results in "
            r"each column.}",
            text,
        )

    def test_options(self):
        text = self.table(
            scores=["without-size", "without-counting", "per-question"],
            tasks=["obj-size", "count"],
            decimals=1,
            marks=False,
            label="tab:x",
            tabcolsep=4,
        )
        rows = self.rows(text)
        self.assertTrue(all(len(r) == 6 for r in rows))
        # the scores in their order; the tasks in tab:vsibench's
        self.assertEqual(
            rows[0][1:],
            [
                r"\textit{1,478}",
                r"\textit{1,781}",
                r"\textit{2,112}",
                r"\textit{331}",
                r"\textit{634}",
            ],
        )
        self.assertEqual(
            rows[1], ["Pipeline sheet", "40.2", "38.2", "39.2", "45.0", "33.0"]
        )
        self.assertNotIn(r"\textbf", "".join(" ".join(r) for r in rows))
        self.assertNotIn(r"\underline", "".join(" ".join(r) for r in rows))
        self.assertIn(r"\setlength{\tabcolsep}{4pt}", text)
        self.assertIn(r"\label{tab:x}", text)
        self.assertIn(
            r"\textit{Per q.\ w/o Size}: the per-question mean without object size;",
            text,
        )
        self.assertNotIn("Bold", text)
        self.assertIn(r"\caption{C.}", self.table(caption_text="C."))

    def test_no_tasks(self):
        rows = self.rows(self.table(tasks=[]))
        self.assertTrue(all(len(r) == 3 for r in rows))
        self.assertIn(
            "Room", self.table(tasks=["room-size"])
        )  # named: shown, without questions
        self.assertIn(r"\textit{0}", self.table(tasks=["room-size"]))

    def test_stops(self):
        self.write_record(tasks=TASKS_30[:-1])  # tasks-30 is not the mean of these
        with self.assertRaises(SystemExit):
            self.table()
        self.write_record(subset=2000)
        with self.assertRaises(SystemExit):
            self.table()
        self.write_record()
        (self.dir / f"{pt.NAME}_conditions.csv").unlink()
        with self.assertRaises(SystemExit):
            self.table()


if __name__ == "__main__":
    unittest.main()
