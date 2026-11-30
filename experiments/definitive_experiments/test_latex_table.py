"""Tests of latex_table.py on made-up analysis files (no data beyond the repository):

  the marks (bold best, underlined second, ties share or the first row only, none when all equal; one of each per
  column over the table, experiment 5's Overall left out; or per experiment), experiment 2's results.csv under the
  conditions' names, experiment 5's two rows per ID merged, experiment 6's labels, and every row's cell count.

  python -m unittest discover -s experiments/definitive_experiments -p "test_latex_table.py"
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latex_table as lt  # noqa: E402

TASKS = ["Count", "Abs. dist.", "Obj. size", "Room size", "Rel. dist.", "Rel. dir.", "Route", "Order"]
HEADER = ["ID", "Condition", "Overall", "Without counting", "Debiased", *TASKS, "Parsed %"]


def write(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def full_row(c, name, v):
    return [c, name, v, v, v, *[v] * len(TASKS), 100.0]


class Marks(unittest.TestCase):
    def test_marks(self):
        self.assertEqual(lt.mark_column([1.0, 3.0, 2.0, None], 2), {1: r"\textbf", 2: r"\underline"})
        # ties on the printed value share a mark; the next value down is second
        self.assertEqual(lt.mark_column([33.678, 33.681, 34.2, 31.0], 2),
                         {0: r"\underline", 1: r"\underline", 2: r"\textbf"})
        # once: only the first row with each value
        self.assertEqual(lt.mark_column([5.0, 7.0, 5.0, 7.0], 2, once=True), {0: r"\underline", 1: r"\textbf"})
        self.assertEqual(lt.mark_column([5.0, 5.0, None], 2), {})


class Table(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write(self.dir / "1_conditions.csv", HEADER, [full_row("A", "video only", 40.0),
                                                      full_row("B", "+ gold sheet, csv", 60.0)])
        write(self.dir / "2_results.csv", ["", "condition", "name", "overall", "no_counting", "object_counting"],
              [[0, "A", "video only", 43.32, 43.79, 40.07], [1, "B", "+ gold sheet", 48.93, 41.82, 98.67]])
        # experiment 5: each ID twice, the second time with only the computing score
        write(self.dir / "5_conditions.csv", ["ID", "Condition", "Overall", "Abs. dist.", "Computing"],
              [["A", "video only, direct", 46.8, 34.6, ""], ["F1", "+ gold sheet, concise CoT", 80.9, 91.2, ""],
               ["A", "", "", 34.6, 46.8], ["F1", "", "", 91.2, 80.9]])
        write(self.dir / "6_conditions.csv", HEADER, [full_row("S2D", "Qwen3.5-2B", 48.9),
                                                      full_row("S4D", "Qwen3.5-4B", 55.0),
                                                      full_row("S9D", "Qwen3.5-9B", 60.0)])

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def body(text):
        return [x for x in text.splitlines() if x.endswith(r"\\") and not x.startswith(r"\multicolumn")]

    def test_table(self):
        """The default: one bold and one underline per column over the whole table."""
        text = lt.table(["1", "2", "5", "6"], self.dir)
        body = self.body(text)
        self.assertEqual(len(body), 1 + 2 + 2 + 2 + 3)  # the header and each experiment's conditions
        self.assertTrue(all(x.count(" & ") == 9 for x in body))
        self.assertEqual(text.count(r"\midrule"), 4)
        self.assertEqual(text.count(r"\multicolumn{10}{l}{\textit{Experiment"), 4)
        for j in range(1, 10):
            cells = [x.removesuffix(r" \\").split(" & ")[j] for x in body[1:]]
            self.assertEqual(sum(c.startswith(r"\textbf") for c in cells), 1, j)
            self.assertEqual(sum(c.startswith(r"\underline") for c in cells), 1, j)
        # 60 is experiment 1's B and 6's S9D: only the first is marked
        self.assertIn(r"+ sheet, CSV & \textbf{60.00} & \underline{60.00} & \underline{60.00} & \textbf{60.00} &", text)
        self.assertIn(r"Qwen3.5-9B + sheet & 60.00 & 60.00 & 60.00 & 60.00 &", text)
        self.assertIn(r"Qwen3.5-4B + sheet & \underline{55.00} &", text)
        self.assertIn(r"+ sheet & 48.93 & \textbf{98.67} & -- &", text)  # experiment 2's renamed columns
        # experiment 5: merged; its Overall not ranked, its tasks ranked
        self.assertIn(r"+ sheet, concise CoT & 80.90 & -- & \textbf{91.20} & --", text)
        self.assertIn(r"\label{tab:scene_sheets}", text)
        self.assertIn("is not ranked with the others", text)
        self.assertIn("results in each column.}", text)

    def test_experiment(self):
        """--rank experiment: each experiment its own marks, ties shared."""
        text = lt.table(["1", "2", "5", "6"], self.dir, rank="experiment")
        self.assertIn(r"+ sheet, CSV & \textbf{60.00} & \textbf{60.00}", text)
        self.assertIn(r"Video only & \underline{40.00} &", text)
        self.assertIn(r"Qwen3.5-9B + sheet & \textbf{60.00} & \textbf{60.00}", text)
        self.assertIn(r"+ sheet, concise CoT & \textbf{80.90} & -- & \textbf{91.20} & --", text)
        self.assertIn(r"Video only & \underline{46.80} & -- & \underline{34.60}", text)
        self.assertIn("within each experiment.}", text)
        self.assertNotIn("not ranked", text)

    def test_options(self):
        text = lt.table(["1", "6"], self.dir, extra=["without-counting", "debiased"], decimals=1, label="tab:x",
                        caption_text="C.", tabcolsep=4)
        self.assertIn(r"\setlength{\tabcolsep}{4pt}", text)
        self.assertIn(r"\multicolumn{12}{l}", text)
        self.assertIn(r"Video only & 40.0 & 40.0 & 40.0", text)
        self.assertIn(r"Qwen3.5-2B + sheet & 48.9", text)
        self.assertIn(r"\caption{C.}", text)
        self.assertNotIn(r"\textbf{", lt.table(["1"], self.dir, rank="none").split(r"\midrule")[1])

    def test_missing(self):
        with self.assertRaises(SystemExit):
            lt.table(["3"], self.dir)

if __name__ == "__main__":
    unittest.main()
