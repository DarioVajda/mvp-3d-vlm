r"""The ablation positions vs sizes (positions_vs_sizes.md) as one LaTeX table for the report, in latex_table.py's
style: one row per condition (A-F), the scores and the tasks as columns, each column's number of questions under the
header, the best and second best value of each column in bold and underlined.

  python src/mvp/scene_sheets/definitive_experiments/ablations/latex_table_positions_vs_sizes.py
  ... latex_table_positions_vs_sizes.py --scores per-question without-size tasks-30 --tasks count obj-size -o t.tex

Reads experiments/results/zeroshot/vsibench/definitive/analysis/ablation_positions_vs_sizes_conditions.csv
(analysis_positions_vs_sizes.py: each condition's scores and task scores, on two rows, merged) and the build's record
(ablation_positions_vs_sizes/build.json: the subset's questions per question type and its tasks with 30 or more).

  --scores   the scores, in this order (default: per-question tasks-30):
               per-question       the mean of every question's score (the ablation's primary)
               without-size       the same without object size
               without-counting   the same without counting
               tasks-30           VSI-Bench's overall (the mean of the task scores) over the tasks with 30 questions
                                  or more
  --tasks    the tasks after them, in tab:vsibench's order, relative direction's three question types one task
             (default: every task with subset questions, so all but room size; none: no task column)

The Questions row gives the questions each column scores. The tasks with fewer than 30 questions (relative distance
and route planning, 8 each) are not marked: a question moves their score by 12.5 points. The csv and the record must
be of the same subset (tasks-30 the mean of the record's tasks in every row); else it stops.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import latex_table as lt  # noqa: E402  (definitive_experiments/latex_table.py: the report's scene-sheet table)

NAME = "ablation_positions_vs_sizes"
ANALYSIS = lt.ANALYSIS  # where <NAME>_conditions.csv is
RECORD = lt.REPO / f"experiments/results/zeroshot/vsibench/definitive/{NAME}/build.json"
MIN_TASK = 30  # positions_vs_sizes.MIN_TASK: the record's tasks_30

# --scores: (column of the conditions csv, header, name in the caption, what it is, the task its n leaves out)
SCORES = {
    "per-question": (
        "per question (primary)",
        lt.head("Per", "question"),
        "Per question",
        "the mean of every question's score",
        None,
    ),
    "without-size": (
        "per question, without object size",
        lt.head("Per q.", "w/o Size"),
        r"Per q.\ w/o Size",
        "the per-question mean without object size",
        "object_size_estimation",
    ),
    "without-counting": (
        "per question, without counting",
        lt.head("Per q.", "w/o Count"),
        r"Per q.\ w/o Count",
        "the per-question mean without counting",
        "object_counting",
    ),
    "tasks-30": (
        f"tasks with {MIN_TASK} questions or more",
        lt.head("Tasks", rf"$\geq${MIN_TASK}"),
        rf"Tasks $\geq${MIN_TASK}",
        f"VSI-Bench's overall (the mean of the task scores) over the tasks with {MIN_TASK} questions or more",
        None,
    ),
}
DEFAULT_SCORES = ["per-question", "tasks-30"]

# --tasks: (key, VSI-Bench's task, column of the conditions csv), in tab:vsibench's order; the headers are
# latex_table.TASKS'
TASKS = [
    ("count", "object_counting", "Count"),
    ("abs-dist", "object_abs_distance", "Abs. dist."),
    ("obj-size", "object_size_estimation", "Obj. size"),
    ("room-size", "room_size_estimation", "Room size"),
    ("rel-dist", "object_rel_distance", "Rel. dist."),
    ("rel-dir", "object_rel_direction", "Rel. dir."),
    ("route", "route_planning", "Route"),
    ("order", "obj_appearance_order", "Order"),
]

# Each condition's row label (positions_vs_sizes.md, Conditions); C-E are B's rows with gold's numbers
LABELS = {
    "A": "Pipeline sheet",
    "B": "Repeats removed",
    "C": "+ gold positions",
    "D": "+ gold sizes",
    "E": r"+ gold positions \& sizes",
    "F": "Gold sheet",
}


def read_record(path):
    """The subset's questions per task ({task: n}, relative direction's three types summed) and its tasks with
    MIN_TASK questions or more."""
    if not path.is_file():
        sys.exit(
            f"{path} is not there: it is the ablation's build record (positions_vs_sizes.py build)"
        )
    record = json.loads(path.read_text())
    per_task = {}
    for qtype, n in record["by_question_type"].items():
        task = (
            "object_rel_direction"
            if qtype.startswith("object_rel_direction")
            else qtype
        )
        per_task[task] = per_task.get(task, 0) + n
    if sum(per_task.values()) != record["subset"]:
        sys.exit(
            f"{path}: its questions per type add up to {sum(per_task.values())}, not its subset's {record['subset']}"
        )
    return per_task, record["tasks_30"]


def read_conditions(analysis_dir):
    path = analysis_dir / f"{NAME}_conditions.csv"
    if not path.is_file():
        sys.exit(f"{path} is not there: run analysis_positions_vs_sizes.py first")
    return lt.read_conditions(analysis_dir, NAME)


def check(rows, tasks_30):
    """Every row's tasks-30 score is the mean of its record's tasks: the csv and the record are of one subset."""
    column = SCORES["tasks-30"][0]
    names = {task: c for _, task, c in TASKS}
    for r in rows:
        parts = [lt.number(r, names[t]) for t in tasks_30]
        value = lt.number(r, column)
        if (
            value is None
            or None in parts
            or abs(sum(parts) / len(parts) - value) > 1e-6
        ):
            sys.exit(
                f"condition {r['ID']}: the csv's {column!r} is not the mean of build.json's tasks_30 "
                f"({', '.join(tasks_30)}): run analysis_positions_vs_sizes.py again on this build"
            )


def caption(scores, marks):
    """The title, what each score column is, and the marks."""
    text = [
        r"Pipeline positions vs.\ sizes.",
        "; ".join(rf"\textit{{{SCORES[s][2]}}}: {SCORES[s][3]}" for s in scores) + ".",
    ]
    if marks:
        text.append(
            r"\textbf{Bold} and \underline{underlined} mark the best and second best results in each column."
        )
    return " ".join(text)


def table(
    scores=DEFAULT_SCORES,
    tasks=None,
    analysis_dir=ANALYSIS,
    record=RECORD,
    decimals=2,
    marks=True,
    label="tab:scene-sheet-ablation",
    caption_text=None,
    tabcolsep=None,
):
    """The LaTeX table: the scores in their order, then the tasks (tasks: their keys; None: every task with subset
    questions)."""
    per_task, tasks_30 = read_record(Path(record))
    rows = read_conditions(Path(analysis_dir))
    check(rows, tasks_30)
    missing = [
        SCORES[s][0]
        for s in scores
        if any(lt.number(r, SCORES[s][0]) is None for r in rows)
    ]
    if missing:
        sys.exit(
            f"the conditions csv has no {', '.join(map(repr, missing))} for every condition"
        )

    total = sum(per_task.values())
    heads = dict(lt.TASKS)
    columns = []  # (csv column, header, questions, marked)
    for s in scores:
        column, head, _, _, left_out = SCORES[s]
        if s == "tasks-30":
            n = sum(per_task.get(t, 0) for t in tasks_30)
        else:
            n = total - per_task.get(left_out, 0)
        columns.append((column, head, n, True))
    for key, task, column in TASKS:
        if (key in tasks) if tasks is not None else per_task.get(task, 0) > 0:
            columns.append(
                (column, heads[column], per_task.get(task, 0), task in tasks_30)
            )

    values = [[lt.number(r, c) for c, _, _, _ in columns] for r in rows]
    marked = {}  # (row, column): macro
    for j, (_, _, _, ranked) in enumerate(columns):
        if marks and ranked:
            for i, m in lt.mark_column([v[j] for v in values], decimals).items():
                marked[(i, j)] = m

    lines = [r"\begin{table}[htbp]", r"\small"]
    if tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep:g}pt}}")
    lines += [
        r"\centering",
        r"\begin{tabular}{l " + " ".join("c" * len(columns)) + "}",
        r"\toprule",
        " & ".join([lt.head("Condition")] + [h for _, h, _, _ in columns]) + r" \\",
        " & ".join(
            [r"\textit{Questions}"] + [rf"\textit{{{n:,}}}" for _, _, n, _ in columns]
        )
        + r" \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows):
        cells = [LABELS.get(r["ID"]) or lt.escape(r.get("Condition") or r["ID"])]
        for j, v in enumerate(values[i]):
            cell = "--" if v is None else f"{v:.{decimals}f}"
            cells.append(f"{marked[(i, j)]}{{{cell}}}" if (i, j) in marked else cell)
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption_text if caption_text is not None else caption(scores, marks)}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--scores",
        nargs="+",
        default=DEFAULT_SCORES,
        choices=list(SCORES),
        help=f"the scores, in the table's order (default: {' '.join(DEFAULT_SCORES)})",
    )
    ap.add_argument(
        "--tasks",
        nargs="*",
        choices=[k for k, _, _ in TASKS],
        help="the tasks after the scores, in tab:vsibench's order (default: every task with subset questions; "
        "none given: no task column)",
    )
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=ANALYSIS,
        help=f"where {NAME}_conditions.csv is",
    )
    ap.add_argument(
        "--record", type=Path, default=RECORD, help="the ablation's build.json"
    )
    ap.add_argument(
        "--decimals",
        type=int,
        default=2,
        help="digits after the point (tab:vsibench: 2)",
    )
    ap.add_argument(
        "--no-marks",
        action="store_true",
        help="no bold or underline",
    )
    ap.add_argument(
        "--tabcolsep",
        type=float,
        help="the space on each side of a column, in pt (LaTeX's default: 6)",
    )
    ap.add_argument("--label", default="tab:scene-sheet-ablation")
    ap.add_argument("--caption", help="replaces the generated caption")
    ap.add_argument(
        "-o", "--output", type=Path, help="write the table here as well as to stdout"
    )
    args = ap.parse_args()
    if len(set(args.scores)) != len(args.scores):
        ap.error("a score is named twice")
    text = table(
        args.scores,
        args.tasks,
        args.analysis_dir,
        args.record,
        args.decimals,
        not args.no_marks,
        args.label,
        args.caption,
        args.tabcolsep,
    )
    sys.stdout.write(text)
    if args.output:
        args.output.write_text(text)
        print(f"% wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
