"""Tests of 7_latex_table.py on a made-up simplified report (no data beyond the repository):

  the tables' names (a section's first table its number, the next ones b, c, ...), the prose's rows, a shared n in the
  title, the statistics left out (rows with nothing left go), "-" as "--", integers and halves, the minus sign, the
  other tables' own columns and order, the selection (sections 5 and 8 only when named, 3b always last), every
  row's cell count, the shares' % signs, the split into tables of at most --max-rows rows (between blocks, a block cut
  only when longer than a table), and the rows of measures arranged (shares last, the rows with the same cells shown
  together).

  python -m unittest discover -s src/mvp/scene_sheets/definitive_experiments -p "test_7_latex_table.py"
"""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
lt = importlib.import_module("7_latex_table")

REPORT = r"""# Experiment 7: sheet statistics (simplified)

Sheets root `x`: 3 scenes, 1234 questions, 9 scene × class pairs, 7 pipeline rows matched one to one to gold objects.

### 1. The sheets as the model sees them (per question)

n = 1234 for every row.

| Measure | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: |
| pipeline rows | 3.759 | 3 | 1 | 8 |
| pipeline rows of named objects | 3.337 | 2 | 0 | 7 |
| empty sheet (%) | 5.8 | - | - | - |

### 2. Object sizes (matched objects; pipeline over gold)

n = 7 for every row.

| Measure | median | p10 | p90 |
| --- | ---: | ---: | ---: |
| longest side ratio | 0.745 | 0.486 | 1.795 |

The relations' trimmed boxes (10th-90th percentile of each object's points) against gold:

n = 7 for every row.

| Measure | median | p10 | p90 |
| --- | ---: | ---: | ---: |
| trimmed: height ratio | 0.544 | 0.058 | 1.094 |

### 3. Detection (per question and named class)

| Measure | n | mean |
| --- | ---: | ---: |
| every named object found (%) | 1100 | 59.2 |

Named objects found: 78.1% of 2900 (question, named class) pairs.

The classes found least often (scenes with the class in gold, at least 10):

| Class | Scenes | Found in (%) |
| --- | ---: | ---: |
| ceiling light | 29 | 10.3 |

### 4. Counts and matching (per scene × named class with gold objects)

| Measure | n | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| \|rows − gold\| | 9 | 1.457 | 1 | 0 | 3 |
| gold missed | 9 | 0.791 | 0 | - | - |

### 5. Alignment, scale and the upright frame (per scene)

Yaw, translation and scale; 2 of 3 scenes aligned (at least 3 matches from two classes or more).

| Measure | n | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| priors estimate / gold-fitted | 2 | - | 0.922 | 0.644 | 1.507 |

### 8. Fixed rules reading only the sheet (VSI-Bench's score ×100; 0 where the rule does not apply)

| Question type | n | Pipeline: applies | Pipeline: score | Gold: score |
| --- | ---: | ---: | ---: | ---: |
| obj_appearance_order | 618 | 47.7 | 31.2 | – |
| object_counting | 565 | 89.4 | 31.0 | 99.0 |

### 9. Breakdowns

Mean (n), by dataset:

| Measure | all | arkitscenes | scannet | scannetpp |
| --- | ---: | ---: | ---: | ---: |
| empty sheet (%) | 5.8 (1234) | 7.0 (400) | 2.9 (500) | 8.6 (334) |

| Measure | all | arkitscenes | scannet | scannetpp |
| --- | ---: | ---: | ---: | ---: |
| gold missed | 0.791 (9) | 0.513 (3) | – | 1.495 (2) |

By the gold object's size:

| Measure | all | small (< 0.5 m) | medium (0.5-1.5 m) | large (>= 1.5 m) |
| --- | ---: | ---: | ---: | ---: |
| held out: position error (m) | 0.590 (7) | 0.418 (2) | 0.585 (3) | 0.700 (2) |

Problems found while reading the sheets (`7.md` lists each): 24.
"""


# REPORT's tables but 5 and 8, the breakdowns among them (off by default), 3b named where REPORT has it
NAMED = ["1", "2", "2b", "3", "3b", "4", "9", "9b", "9c"]


class Table(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "7_simplified.md"
        self.path.write_text(REPORT)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def body(text):
        return [x for x in text.splitlines() if x.endswith(r"\\") and not x.startswith(r"\multicolumn")]

    def test_read(self):
        tables, meta = lt.read(self.path)
        self.assertEqual([t["id"] for t in tables], ["1", "2", "2b", "3", "3b", "4", "5", "8", "9", "9b", "9c"])
        self.assertEqual(meta, {"scenes": 3, "questions": 1234})
        by_id = {t["id"]: t for t in tables}
        self.assertEqual(by_id["1"]["n"], 1234)
        self.assertIsNone(by_id["3"]["n"])
        self.assertEqual(by_id["3"]["rows"][-1], {"Measure": "named objects found (%)", "n": "2900", "mean": "78.1"})
        self.assertEqual(by_id["5"]["rows"][0], {"Measure": "scenes aligned (%)", "n": "3", "mean": "66.7"})
        self.assertEqual(by_id["4"]["rows"][0]["Measure"], "|rows − gold|")
        self.assertEqual([t["kind"] for t in tables],
                         ["stats", "stats", "stats", "stats", "classes", "stats", "stats", "rules", "groups", "groups", "groups"])

    @staticmethod
    def tables(text):
        """Each table environment's rows (every line of its tabular)."""
        return [[x for x in part.splitlines() if x.endswith(r"\\")] for part in text.split(r"\begin{table}")[1:]]

    def test_default(self):
        """Every table but the scale, the classes found least often, the fixed rules and the breakdowns, without p10
        and p90, in one table (15 rows); 3b (last) and the breakdowns when named."""
        text = lt.table(path=self.path)
        body = self.body(text)
        self.assertEqual([len(t) for t in self.tables(text)], [15])
        for absent in ("Rules answering", "Metric scale", "Mean by", "Object classes found least often"):
            self.assertNotIn(absent, text)
        self.assertTrue(all(x.count(" & ") == 4 for x in body))  # n, mean, median, percentage
        self.assertEqual(text.count(r"\midrule"), 5)
        self.assertIn(r"\textbf{Measure} & \textbf{$n$} & \textbf{Mean} & \textbf{Median} & \textbf{Percentage} \\",
                      text)
        self.assertNotIn("p10", text)
        self.assertIn(r"\textit{Pipeline sheets ($n$ = 1,234)}", text)
        self.assertIn(r"Objects in the sheet &  & 3.76 & 3 &  \\", text)  # an integer stays one
        self.assertIn(r"Questions with an empty sheet &  &  &  & 5.8\% \\", text)  # a share: under Percentage, with %
        self.assertIn(r"Longest side &  & -- & 0.75 &  \\", text)  # 0.745 rounds up
        self.assertIn(r"Named objects found & 2900 &  &  & 78.1\% \\", text)
        self.assertIn(r"Absolute count error & 9 & 1.46 & 1 &  \\", text)
        self.assertIn(r"Gold objects missed in pipeline & 9 & 0.79 & 0 &  \\", text)  # a sparse count: mean and median
        self.assertEqual(lt.number("-0.297", 2), "$-$0.30")  # the minus sign in math mode
        self.assertEqual(lt.number("-0.001", 2), "0.00")  # but not on a zero
        self.assertIn(r"\label{tab:sheet_statistics}", text)
        self.assertIn(rf"\caption{{{lt.CAPTION}}}", text)
        # 3b and the breakdowns, named: 3b last, the breakdowns' mean and n
        text = lt.table(NAMED, self.path)
        self.assertIn(r"\textit{Object classes found least often (classes in the gold sheets of at least 10 scenes)}", text)
        self.assertIn(r"Ceiling light & 29 & 10.3\% &  &  \\", text)
        titles = [x for x in text.splitlines() if x.startswith(r"\multicolumn")]
        self.assertIn("Object classes found least often", titles[-1])  # 3b last, though named before 4
        self.assertTrue(all(x.count(" & ") == 4 for x in self.body(text)))  # the breakdowns' four columns
        self.assertIn(r"Questions with an empty sheet & 5.8\% {\scriptsize (1234)} & 7.0\% {\scriptsize (400)}", text)
        self.assertIn(r"Gold objects missed in pipeline & 0.79 {\scriptsize (9)} & 0.51 {\scriptsize (3)} & -- & 1.50",
                      text)
        self.assertEqual(lt.group_cell("–", 2, True, share=True), "--")  # no % on a number taken out
        self.assertIn(r"\makecell{\textbf{Small}\\\textbf{($<$0.5\,m)}}", text)
        # 9c is the size breakdown here, not 9c's usual by-dataset table: the title follows the columns
        self.assertIn(r"\textit{Mean by dataset: counting and matching}", text)
        self.assertIn(r"\textit{Mean by the size of the gold object (its longest side)}", text)

    def test_rules(self):
        """Named, the fixed rules come in: their own header, tab:vsibench's order, "–" as --."""
        text = lt.table(["1", "8"], self.path)
        rules = text.split(r"\textit{Rules answering")[1]
        self.assertLess(rules.index("Obj. count"), rules.index("Appr. order"))
        self.assertIn(r"Appr. order & 618 & 47.7\% & 31.2 & -- \\", text)  # applies is a share, the score not
        self.assertIn(r"\makecell{\textbf{Pipeline:}\\\textbf{rule applies}}", text)
        self.assertIn(r"\makecell{\textbf{Gold:}\\\textbf{score}} \\", text)
        self.assertIn(r"Objects in the sheet &  & 3.76 & 3 &  \\", text)  # padded to the rules' width

    def test_split(self):
        """At most 8 rows a table: the tables end between blocks."""
        text = lt.table(NAMED, self.path, max_rows=8)
        tables = self.tables(text)
        self.assertEqual([len(t) for t in tables], [7, 6, 7, 7, 4])  # [1, 2] [2b, 3] [4, 9] [9b, 9c] [3b]
        self.assertNotIn("continued", text)
        self.assertEqual(text.count(r"\textit{"), 9)  # each block's title once
        self.assertEqual(text.count(r"\toprule"), 5)
        for k in range(2, 6):
            self.assertIn(rf"\label{{tab:sheet_statistics_{k}}}", text)
        self.assertIn(r"\label{tab:sheet_statistics}", text)
        captions = [x for x in text.splitlines() if x.startswith(r"\caption")]
        self.assertEqual(captions, [rf"\caption{{{lt.CAPTION}}}"]
                         + [r"\caption{Continuation from Table~\ref{tab:sheet_statistics}.}"] * 4)
        # the top header only over statistics tables: [9b, 9c] are breakdowns
        self.assertIn(r"\textbf{Measure} &  &  &  &  \\", text.split(r"\begin{table}")[4])
        # Percentage only in a table with a share in its statistics tables: [4, 9] has none (9 is a breakdown)
        self.assertIn(r"\textbf{Measure} & \textbf{$n$} & \textbf{Mean} & \textbf{Median} &  \\",
                      text.split(r"\begin{table}")[3])
        self.assertEqual(text.count("Percentage"), 2)  # [1, 2], [2b, 3]

    def test_cut(self):
        """A block longer than a table is cut, its title repeated; 0 rows: one table; fewer than 4: an error."""
        text = lt.table(["1", "2"], self.path, max_rows=4)
        self.assertEqual([len(t) for t in self.tables(text)], [4, 3, 3])
        self.assertIn(r"\textit{Pipeline sheets ($n$ = 1,234), continued}", text)
        self.assertEqual(len(self.tables(lt.table(path=self.path, max_rows=0))), 1)
        with self.assertRaises(SystemExit):
            lt.table(path=self.path, max_rows=3)

    def test_arrange(self):
        """Shares last; the rows with the same cells shown together, each kind where its first row was."""
        self.path.write_text(r"""### 7. The relations

| Measure | n | mean | median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MRA of the stated distance (%) | 5 | 37.1 | - | - | - |
| stated − gold closest-point (m) | 5 | 0.033 | 0.165 | -1.768 | 1.408 |
| gold missed | 5 | 0.791 | - | - | - |
| closest-point gap error (m) | 5 | 0.906 | 0.460 | 0.037 | 2.367 |
| closest object right (%) | 4 | 49.5 | - | - | - |

### 9. Breakdowns

| Measure | all | arkitscenes | scannet | scannetpp |
| --- | ---: | ---: | ---: | ---: |
| count equal (%) | 33.2 (9) | 37.5 (3) | 34.7 (4) | 25.8 (2) |
| gold missed | 0.791 (9) | 0.513 (3) | – | 1.495 (2) |
| false rows | 0.745 (9) | 0.505 (3) | 0.939 (4) | 0.698 (2) |
| gold split | 0.251 (9) | 0.241 (3) | – | 0.165 (2) |
""")
        body = self.body(lt.table(["7", "9"], self.path))[1:]
        self.assertEqual([x.split(" & ")[0] for x in body if not x.startswith(" &")], [
            r"Stated distance $-$ gold distance (m)", "Error of the closest-point distance (m)",
            "Gold objects missed in pipeline", "Stated distance, VSI-Bench MRA", "Stated closest object correct",
            "Gold objects missed in pipeline", "Gold objects duplicated in pipeline",
            "Pipeline objects with no gold counterpart", "Scenes where pipeline object counts are exactly right",
        ])

    def test_stats(self):
        """Every statistic; without n and the mean (the shares stay, under Percentage); without the percentage too
        (the shares, nothing left, go)."""
        text = lt.table(["1", "4"], self.path, drop_stats=[])
        self.assertIn(r"\textbf{p10} & \textbf{p90} & \textbf{Percentage} \\", text)
        self.assertIn(r"Objects in the sheet &  & 3.76 & 3 & 1 & 8 &  \\", text)
        self.assertIn(r"Absolute count error & 9 & 1.46 & 1 & 0 & 3 &  \\", text)
        text = lt.table(["1", "8", "9"], self.path, drop_stats=["n", "mean", "percentage"])
        self.assertEqual(text.count("Questions with an empty sheet"), 1)  # only the breakdown's
        self.assertNotIn("Percentage", text)
        self.assertNotIn("$n$", text)
        self.assertIn(r"Objects in the sheet & 3 & 1 & 8 &  \\", text)  # padded to the breakdown's width
        self.assertIn(r"Questions with an empty sheet &  &  &  & 5.8\% \\",
                      lt.table(["1"], self.path, drop_stats=["n", "mean"]))
        self.assertIn(r"Obj. count & 89.4\% & 31.0 & 99.0 &  \\", text)  # the rules lose their n
        self.assertIn(r"Questions with an empty sheet & 5.8\% & 7.0\% & 2.9\% & 8.6\% \\", text)  # the breakdowns too

    def test_selection(self):
        text = lt.table(["4", "1"], self.path, decimals=1, label_text="tab:x", caption_text="C.", tabcolsep=4)
        self.assertLess(text.index("Counting and matching"), text.index(r"\textit{Pipeline sheets"))
        self.assertEqual(text.count(r"\midrule"), 2)
        self.assertIn(r"\setlength{\tabcolsep}{4pt}", text)
        self.assertIn(r"Objects in the sheet &  & 3.8 & 3 &  \\", text)
        self.assertIn(r"\caption{C.}", text)
        text = lt.table(["1", "2"], self.path, max_rows=6, label_text="tab:x", caption_text="C.")
        self.assertIn(r"\caption{Continuation from Table~\ref{tab:x}.}", text)  # the next tables keep theirs
        self.assertIn(r"\label{tab:x}", text)
        self.assertNotIn("Breakdowns", lt.table(path=self.path, without=["9", "9b"]))
        text = lt.table(["3b", "4", "1"], self.path)  # 3b last, whatever the order asked for
        self.assertLess(text.index("Counting and matching"), text.index(r"\textit{Pipeline sheets"))
        self.assertLess(text.index(r"\textit{Pipeline sheets"), text.index("Object classes found least often"))
        self.assertIn("Metric scale", lt.table(["5"], self.path))  # off by default, in when named
        with self.assertRaises(SystemExit):
            lt.table(["6"], self.path)
        with self.assertRaises(SystemExit):
            lt.table(path=Path(self.tmp.name) / "none.md")


if __name__ == "__main__":
    unittest.main()
