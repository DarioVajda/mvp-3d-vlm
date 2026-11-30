r"""The definitive experiments' conditions as one LaTeX table for the report, in the style of its tab:vsibench: one row
per condition, a titled block per experiment, the blocks divided by \midrule, the best and second best value of each
column in bold and underlined.

  python experiments/definitive_experiments/latex_table.py 1 2 3 4 5          # add 6 once `analysis.py 6` has run
  ... latex_table.py 1 3 --extra without-counting debiased --decimals 1 -o table.tex

Reads results/zeroshot/vsibench/definitive/analysis/<n>_conditions.csv (analysis.py: experiments 1, 3, 4, 5 and 6) or,
for experiment 2, 2_results.csv (drop_excluded.py, through make_table.py). Experiment 5 writes each condition twice
(its second rows hold the computing score): the two are merged. Its Overall is the computing score, on its 2,494
computing questions, and it has no other task, so the rest of its row is "--".

A run shared by several experiments gives the same row in each of them (README.md section 4). The marks are given on
the values as printed, and a column whose values are all equal gets none:
  --rank experiment (default)   each experiment its own best and second best in each column; ties share a mark.
  --rank table                  one bold and one underline per column over the whole table: the best and the second
                                best value, each on the first row that has it (a run repeated in several experiments,
                                or a tie, is marked once). Experiment 5's Overall, Without counting and Debiased (the
                                mean of its three computing tasks) are not ranked against the others'; its task
                                columns are.
  --rank none                   no marks.
"""

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ANALYSIS = REPO / "results/zeroshot/vsibench/definitive/analysis"


def head(*words):
    """A header cell as tab:vsibench writes them: bold, one word per line."""
    cells = [rf"\textbf{{{w}}}" for w in words]
    return cells[0] if len(cells) == 1 else r"\makecell{" + r"\\".join(cells) + "}"


# (column of <n>_conditions.csv, header), in tab:vsibench's order
TASKS = [
    ("Count", head("Obj.", "Count")),
    ("Abs. dist.", head("Abs.", "Dist.")),
    ("Obj. size", head("Obj.", "Size")),
    ("Room size", head("Room", "Size")),
    ("Rel. dist.", head("Rel.", "Dist.")),
    ("Rel. dir.", head("Rel.", "Dir.")),
    ("Route", head("Route", "Plan")),
    ("Order", head("Appr.", "Order")),
]
EXTRA = {
    "without-counting": ("Without counting", head("w/o", "Count")),
    "debiased": ("Debiased", head("Debiased")),
}

# 2_results.csv's columns (make_table.py) under <n>_conditions.csv's names
RESULTS_KEYS = {
    "condition": "ID",
    "name": "Condition",
    "overall": "Overall",
    "no_counting": "Without counting",
    "object_counting": "Count",
    "object_abs_distance": "Abs. dist.",
    "object_size_estimation": "Obj. size",
    "room_size_estimation": "Room size",
    "object_rel_distance": "Rel. dist.",
    "object_rel_direction": "Rel. dir.",
    "route_planning": "Route",
    "obj_appearance_order": "Order",
}

# Each block's title names its sheet (gold or pipeline), so that the row labels stay as narrow as tab:vsibench's
# (about 25 characters at most: the table fills the text width as it is).
TITLES = {
    "1": "Scene-sheet formats (gold sheet)",
    "2": "Gold sheet and relations",
    "3": r"Pipeline sheet vs.\ video",
    "4": "Camera path (pipeline sheet)",
    "5": "Concise CoT (gold sheet; computing tasks only)",
    "6": "Model size (gold sheet)",
}

# Each condition's row label (README.md section 3); a condition missing here takes the csv's Condition.
LABELS = {
    "1": {
        "A": "Video only",
        "B": "+ sheet, CSV",
        "C": "+ sheet, Markdown",
        "D": "+ sheet, JSON",
        "E": "+ sheet, text",
    },
    "2": {
        "A": "Video only",
        "B": "+ sheet",
        "C": "+ sheet + relations",
        "D": "Sheet only",
        "E": "Sheet + relations only",
    },
    "3": {
        "A": "Video only",
        "B": "+ sheet",
        "C": "+ sheet + relations",
        "D": "Sheet only",
        "E": "Sheet + relations only",
    },
    "4": {
        "A": "Video only",
        "B": "+ objects, CSV",
        "C": "+ objects + cameras, CSV",
        "D": "+ objects, text",
        "E": "+ objects + cameras, text",
        "F": "+ narrative walk",
    },
    "5": {
        "A": "Video only",
        "C": "+ sheet",
        "E": "+ sheet + relations",
        "F1": "+ sheet, concise CoT",
    },
    "6": {
        "S2D": "Qwen3.5-2B + sheet",
        "S4D": "Qwen3.5-4B + sheet",
        "S9D": "Qwen3.5-9B + sheet",
    },
}

# Columns that mean something else in an experiment, left out when the whole table is ranked: experiment 5's are the
# mean of its three computing tasks, not of the eight.
UNRANKED = {"5": {"Overall", "Without counting", "Debiased"}}

LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape(text):
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in text)


def read_conditions(analysis_dir, experiment):
    """The experiment's conditions in the csv's order, as {column: text}; rows sharing an ID are merged."""
    path, rename = analysis_dir / f"{experiment}_conditions.csv", {}
    if not path.is_file():
        path, rename = analysis_dir / f"{experiment}_results.csv", RESULTS_KEYS
    if not path.is_file():
        sys.exit(
            f"experiment {experiment}: neither {experiment}_conditions.csv nor {experiment}_results.csv in "
            f"{analysis_dir}; run `analysis.py {experiment}` first"
        )
    rows = {}
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            r = {rename.get(k, k): v for k, v in raw.items()}
            row = rows.setdefault(r["ID"], {})
            for k, v in r.items():
                if v not in ("", None):
                    row.setdefault(k, v)
    if not rows:
        sys.exit(f"experiment {experiment}: {path} has no rows")
    return list(rows.values())


def number(row, column):
    v = row.get(column)
    return None if v in (None, "") else float(v)


def mark_column(values, decimals, once=False):
    """{position: macro} for one column: the best printed value in bold, the second best underlined. Ties share the
    mark, or with once only the first position that has the value gets it."""
    shown = {
        i: float(f"{v:.{decimals}f}") for i, v in enumerate(values) if v is not None
    }
    order = sorted(set(shown.values()), reverse=True)
    if len(order) < 2:
        return {}
    out, marked = {}, set()
    for i, v in shown.items():  # in the table's order
        if v in order[:2] and not (once and v in marked):
            out[i] = r"\textbf" if v == order[0] else r"\underline"
            marked.add(v)
    return out


def caption(experiments, rank, decimals):
    text = [
        "VSI-Bench results of the scene-sheet experiments: zero-shot Qwen3.5-2B"
        + (" (experiment~6: the size in the row)" if "6" in experiments else "")
        + ", 16 frames, on 5,125 of the 5,130 questions"
        + ("." if "5" not in experiments else "")
    ]
    if "5" in experiments:
        text.append("(2,494 for Experiment~5).")
    if rank != "none":
        within = " within each experiment" if rank == "experiment" else ""
        text.append(
            rf"\textbf{{Bold}} and \underline{{underlined}} mark the best and second best results in each "
            rf"column{within}."
        )
    return " ".join(text)


def table(
    experiments,
    analysis_dir=ANALYSIS,
    extra=(),
    decimals=2,
    rank="experiment",
    label="tab:scene_sheets",
    caption_text=None,
    tabcolsep=None,
):
    columns = [("Overall", head("Overall"))] + [EXTRA[e] for e in extra] + TASKS
    blocks = []  # (experiment, [(label, [value per column])])
    for e in experiments:
        rows = read_conditions(analysis_dir, e)
        blocks.append(
            (
                e,
                [
                    (
                        LABELS.get(e, {}).get(r["ID"])
                        or escape(r.get("Condition") or r["ID"]),
                        [number(r, c) for c, _ in columns],
                    )
                    for r in rows
                ],
            )
        )

    # the marks: over every row of the table, once per column, or per experiment
    groups = [[(b, i) for i in range(len(rows))] for b, (_, rows) in enumerate(blocks)]
    if rank == "table":
        groups = [[cell for g in groups for cell in g]]
    marks = {}
    for g in groups if rank != "none" else []:
        for j, (column, _) in enumerate(columns):
            values = [
                None
                if rank == "table"
                and len(blocks) > 1
                and column in UNRANKED.get(blocks[b][0], ())
                else blocks[b][1][i][1][j]
                for b, i in g
            ]
            for k, m in mark_column(values, decimals, once=rank == "table").items():
                marks[(*g[k], j)] = m

    ncol = len(columns) + 1
    lines = [r"\begin{table}[htbp]", r"\small"]
    if tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep:g}pt}}")
    lines += [
        r"\centering",
        r"\begin{tabular}{l " + " ".join("c" * len(columns)) + "}",
        r"\toprule",
        " & ".join([head("Condition")] + [h for _, h in columns]) + r" \\",
    ]
    for b, (e, rows) in enumerate(blocks):
        lines += [
            r"\midrule",
            rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{Experiment {e}: {TITLES.get(e, '')}}}}} \\",
        ]
        for i, (name, values) in enumerate(rows):
            cells = [name]
            for j, v in enumerate(values):
                cell = "--" if v is None else f"{v:.{decimals}f}"
                cells.append(
                    f"{marks[(b, i, j)]}{{{cell}}}" if (b, i, j) in marks else cell
                )
            lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption_text if caption_text is not None else caption(experiments, rank, decimals)}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "experiments",
        nargs="+",
        choices=sorted(LABELS),
        help="the experiments, in the table's order",
    )
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=ANALYSIS,
        help="where the <n>_conditions.csv files are",
    )
    ap.add_argument(
        "--extra",
        nargs="+",
        default=[],
        choices=sorted(EXTRA),
        help="columns to add after Overall (experiment 2 has no debiased score: its cells are --); "
        "with them the table is wider than the text: narrow it with --tabcolsep 4",
    )
    ap.add_argument(
        "--tabcolsep",
        type=float,
        help="the space on each side of a column, in pt (LaTeX's default: 6)",
    )
    ap.add_argument(
        "--decimals",
        type=int,
        default=2,
        help="digits after the point (tab:vsibench: 2)",
    )
    ap.add_argument(
        "--rank",
        choices=["experiment", "table", "none"],
        default="experiment",
        help="bold and underline: per column within each experiment (default), once per column over "
        "the whole table, or none",
    )
    ap.add_argument("--label", default="tab:scene_sheets")
    ap.add_argument("--caption", help="replaces the generated caption")
    ap.add_argument(
        "-o", "--output", type=Path, help="write the table here as well as to stdout"
    )
    args = ap.parse_args()
    if len(set(args.experiments)) != len(args.experiments):
        ap.error("an experiment is named twice")
    text = table(
        args.experiments,
        args.analysis_dir,
        args.extra,
        args.decimals,
        args.rank,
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
