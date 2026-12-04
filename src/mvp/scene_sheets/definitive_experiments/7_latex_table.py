r"""Experiment 7's sheet statistics as one LaTeX table for the report, in latex_table.py's style: a titled block per
table of 7_simplified.md (7_analysis_simplifyer.py), the blocks divided by \midrule, one row per measure. No marks.

  python src/mvp/scene_sheets/definitive_experiments/7_latex_table.py               # all but 3b, 5, 6, 8 and 9-9e, without p10 and p90
  ... 7_latex_table.py 1 3 4 5 8 -o sheet_statistics.tex                   # these tables only, in this order
  ... 7_latex_table.py --max-rows 0                                        # one table, however long
  ... 7_latex_table.py --without 9 9b 9c 9d 9e --drop-stats p10 p90 n      # all but the breakdowns, and no n
  ... 7_latex_table.py --drop-stats                                        # every statistic

The tables are named after 7_simplified.md's sections: a section's first table takes its number, the next ones add b,
c, ... (TITLES). The statistics tables (n, mean, median, p10, p90, percentage) share the top header; a share's (%)
number goes under Percentage, the column there only when a table has a share. --drop-stats leaves statistics out
(default: p10 and p90), and a row with nothing left to show goes. The other tables (3b, 8 and the
breakdowns 9 to 9e) give their own columns under their title. Two numbers from the prose become rows: section 3's named
objects found (over every question and named class) and section 5's scenes aligned. A table whose rows share one n
gives it in its title. "--" marks a number the simplified report took out, or one that does not apply. In a table of
measures (not 3b's classes or 8's question types), the shares (%) come last, and the rows with the same cells shown
(e.g. only the mean) sit together. Every share's number carries its % sign, so a share's row label has no (%).
3b (LAST) comes after every other table, whatever the order asked for.

3b (the classes found least often), sections 5 (the scale), 6 (the positions), 8 (the fixed rules) and 9 (the
breakdowns, 9 to 9e) are left out unless named. A table longer than --max-rows rows (default: 45, about a page) goes
on in a next table, labelled <label>_2, _3, ..., whose caption refers back to the first. The split falls between
blocks, so that each block stays on one page; only a block longer than a table of its own is cut.
"""

import argparse
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SIMPLIFIED = (
    REPO / "experiments/results/zeroshot/vsibench/definitive/sheet_statistics/7_simplified.md"
)
STATS = [
    "n",
    "mean",
    "median",
    "p10",
    "p90",
    "percentage",
]  # percentage: a share's (%) mean
MISSING = {"-", "–", ""}
MAX_ROWS = 45  # rows of a table before the next one starts: about a page at \small, with the caption
MIN_ROWS = 4
DEFAULT_OFF = {
    "5",
    "6",
    "8",
    "9",
    "9b",
    "9c",
    "9d",
    "9e",
    "3b",
}  # tables left out unless named: the classes found least often, the scale, the positions, the fixed rules and
# the breakdowns
LAST = [
    "3b"
]  # tables that come after every other one, whatever the order asked for: the classes found least often
PERCENT_COLUMNS = {
    "Found in (%)",
    "Pipeline: applies",
    "Gold: applies",
}  # the other tables' columns of shares
# The first table's; the next ones refer back to it. It defines what the titles and labels rely on: the ratios, the
# percentages, "near" and "matched" (sheet_statistics.py's matching), and "--"
CAPTION = "Comparison of the pipeline and gold sheets."


def head(*words):
    """A header cell as tab:vsibench writes them: bold, one word per line."""
    cells = [rf"\textbf{{{w}}}" for w in words]
    return cells[0] if len(cells) == 1 else r"\makecell{" + r"\\".join(cells) + "}"


STAT_HEADS = {
    "n": head("$n$"),
    "mean": head("Mean"),
    "median": head("Median"),
    "p10": head("p10"),
    "p90": head("p90"),
    "percentage": head("Percentage"),
}

# Each table's title (LaTeX) and what its rows are; a table whose rows share one n adds it. A reader of the report
# knows the scene sheets, gold and pipeline sheets, rows (one per object) and the precomputed relations; the caption
# gives the rest (CAPTION)
TITLES = {
    "1": ("Pipeline sheets", None),
    "2": ("Box size of matched objects, pipeline / gold", None),
    "2b": (
        r"Boxes trimmed to the 10th--90th percentile of points for the relations experiment, pipeline / gold",
        None,
    ),
    "3": (
        "Detection of the objects a question names (found: at least one row of the class)",
        None,
    ),
    "3b": ("Object classes found least often", None),
    "4": ("Counting and matching", "per scene and class named in a question"),
    "5": (
        "Metric scale, pipeline estimate / scale fitted by aligning to gold",
        "per scene",
    ),
    "6": (
        "Object positions, rigidly aligned to gold without the object's class",
        "matched objects",
    ),
    "6b": (
        r"Distance between two objects, pipeline vs.\ gold",
        "classes with one gold object each",
    ),
    "7": (
        "Precomputed relations in the pipeline sheets against gold",
        "questions given relations",
    ),
    "8": ("Rules answering from the sheet alone (no model), VSI-Bench score", None),
    "9": ("Mean by dataset: detection and empty sheets", None),
    "9b": ("Mean by dataset: counting and matching", None),
    "9c": ("Mean by dataset: box size and position", None),
    "9d": ("Mean by the size of the gold object (its longest side)", None),
    "9e": ("Mean by the number of frames (of 16) the object was detected in", None),
}
# A breakdown's groups (a column of its header) and the start of its title, its whole title when its own does not
# start so
GROUPED_BY = {
    "arkitscenes": "Mean by dataset",
    "small (< 0.5 m)": "Mean by the size of the gold object (its longest side)",
    "1 frame": "Mean by the number of frames (of 16) the object was detected in",
}

# Each measure's row label (7_simplified.md's name without " (%)"); a measure missing here keeps its own name. A
# share's label names its cases, since its percentage is the share of them
LABELS = {
    "pipeline rows": "Objects in the sheet",
    "pipeline rows of named objects": "Objects named in the question",
    "empty sheet": "Questions with an empty sheet",
    "longest side ratio": "Longest side",
    "height ratio": "Height",
    "shorter horizontal ratio": "Shorter horizontal side",
    "volume ratio": "Volume",
    "over 1.5x (longest side)": r"Boxes with longest side over 1.5$\times$ gold's",
    "trimmed: longest side ratio": "Longest side",
    "trimmed: height ratio": "Height",
    "trimmed: shorter horizontal ratio": "Shorter horizontal side",
    "every named object found": "Questions with every named object found",
    "named objects found": "Named objects found",
    "|rows − gold|": "Absolute count error",
    "count equal": "Scenes where pipeline object counts are exactly right",
    "gold missed": "Gold objects missed in pipeline",
    "gold split": "Gold objects duplicated in pipeline",
    "false rows": "Pipeline objects with no gold counterpart",
    "merged rows": "Pipeline objects that correspond to more than one gold object",
    "scenes aligned": "Scenes aligned to gold",
    "median (used) estimate / gold-fitted": "Scale used (median of the estimates below)",
    "priors estimate / gold-fitted": "From typical object sizes",
    "room height estimate / gold-fitted": r"From room height (2.5\,m)",
    "door height estimate / gold-fitted": r"From door height (2.0\,m)",
    "floor found": "Scenes with the floor found",
    "held out: position error (m)": "Distance to the gold centre after alignment (m)",
    "held out: horizontal error (m)": "Horizontal distance to the gold centre (m)",
    "held out: vertical error (m)": "Vertical distance to the gold centre (m)",
    "held out, scale fitted: position error (m)": "Distance to the gold centre, scale also fitted (m)",
    "centre distance relative error": "Relative error of the centre distance",
    "closest-point gap error (m)": "Error of the closest-point distance (m)",
    "MRA of the stated distance": "Stated distance, VSI-Bench MRA",
    "stated − gold closest-point (m)": r"Stated distance $-$ gold distance (m)",
    "closest object right": "Stated closest object correct",
    "direction right": "Stated direction correct",
}

# Section 8's question types, in tab:vsibench's order; a type missing here comes last, under its own name
RULES = [
    ("object_counting", "Obj. count"),
    ("object_abs_distance", "Abs. dist."),
    ("object_size_estimation", "Obj. size"),
    ("object_rel_distance", "Rel. dist."),
    ("object_rel_direction_easy", "Rel. dir. (easy)"),
    ("object_rel_direction_medium", "Rel. dir. (medium)"),
    ("object_rel_direction_hard", "Rel. dir. (hard)"),
    ("obj_appearance_order", "Appr. order"),
]

# The other tables' columns (7_simplified.md's header) as header cells
COLUMN_HEADS = {
    "n": head("$n$"),
    "Pipeline: applies": head("Pipeline:", "rule applies"),
    "Pipeline: score": head("Pipeline:", "score"),
    "Gold: applies": head("Gold:", "rule applies"),
    "Gold: score": head("Gold:", "score"),
    "Scenes": head("Scenes with", "class in gold"),
    "Found in (%)": head("Found in", r"(\% of these)"),
    "all": head("All"),
    "arkitscenes": head("ARKit-", "Scenes"),
    "scannet": head("ScanNet"),
    "scannetpp": head("ScanNet++"),
    "small (< 0.5 m)": head("Small", r"($<$0.5\,m)"),
    "medium (0.5-1.5 m)": head("Medium", r"(0.5--1.5\,m)"),
    "large (>= 1.5 m)": head("Large", r"($\geq$1.5\,m)"),
    "1 frame": head("1 frame"),
    "2-3 frames": head("2--3", "frames"),
    "4-7 frames": head("4--7", "frames"),
    "8-16 frames": head("8--16", "frames"),
}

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
    "−": "$-$",
    "×": r"$\times$",
    "–": "--",
    "≥": r"$\geq$",
    "≤": r"$\leq$",
    "<": r"$<$",
    ">": r"$>$",
    "|": r"$|$",
}


def escape(text):
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in text)


# ---------------------------------------------------------------------------- reading 7_simplified.md


def split_row(line):
    """The cells of a markdown table row, their escaped bars unescaped."""
    return [
        c.strip().replace("\\|", "|")
        for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]
    ]


def kind(header):
    if header[0] == "Measure" and header[1:2] == ["all"]:
        return "groups"
    if header[0] == "Measure" and set(header[1:]) <= set(STATS):
        return "stats"
    return {"Class": "classes", "Question type": "rules"}.get(header[0], "other")


def read(path=SIMPLIFIED):
    """7_simplified.md's tables in order, as [{"id", "kind", "header", "rows" (each {column: cell}), "n" (the rows'
    shared n or None), "note"}], and {"scenes", "questions"}."""
    path = Path(path)
    if not path.is_file():
        sys.exit(f"{path} is not there: run 7_analysis_simplifyer.py first")
    lines = path.read_text().splitlines()
    tables, extra, meta, count = [], {}, {}, {}
    section, shared, least, i = "", None, None, 0
    while i < len(lines):
        line = lines[i]
        if m := re.match(r"### (\d+)\.", line):
            section = m.group(1)
        elif m := re.match(r"n = (\d+) for every row\.", line):
            shared = int(m.group(1))
        elif (m := re.search(r"(\d+) scenes, (\d+) questions", line)) and not meta:
            meta = {"scenes": int(m.group(1)), "questions": int(m.group(2))}
        elif m := re.match(r"Named objects found: ([\d.]+)% of (\d+)", line):
            row = {
                "Measure": "named objects found (%)",
                "n": m.group(2),
                "mean": m.group(1),
            }
            extra.setdefault(section, []).append((False, row))
        elif m := re.search(r"(\d+) of (\d+) scenes aligned", line):
            a, b = int(m.group(1)), int(m.group(2))
            row = {
                "Measure": "scenes aligned (%)",
                "n": str(b),
                "mean": f"{100 * a / b:.1f}",
            }
            extra.setdefault(section, []).append((True, row))
        elif (m := re.search(r"at least (\d+)\)", line)) and line.startswith(
            "The classes found least often"
        ):
            least = int(m.group(1))
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            header = split_row(lines[i])
            k = count.get(section, 0)
            count[section] = k + 1
            tables.append(
                {
                    "id": section + ("" if k == 0 else "bcdefghijk"[k - 1]),
                    "kind": kind(header),
                    "header": header,
                    "rows": [dict(zip(header, split_row(x))) for x in lines[i + 2 : j]],
                    "n": shared,
                    "note": f"classes in the gold sheets of at least {least} scenes"
                    if kind(header) == "classes" and least
                    else None,
                }
            )
            shared = None
            i = j
            continue
        i += 1
    for t in tables:  # the prose's rows go in their section's first table
        for front, row in extra.pop(t["id"], []):
            t["rows"].insert(0 if front else len(t["rows"]), row)
    if not tables:
        sys.exit(f"{path} has no tables")
    return tables, meta


# ---------------------------------------------------------------------------- cells


def number(cell, decimals):
    """A cell as printed in the table: "--" for a number taken out, at most `decimals` digits after the point (an
    integer stays one; halves round up, from the number as 7_simplified.md prints it), a minus sign in math mode."""
    cell = (cell or "").strip()
    if cell in MISSING:
        return "--"
    m = re.fullmatch(r"(-?)\d+(?:\.(\d+))?", cell)
    if not m:
        return escape(cell)
    value = abs(Decimal(cell)).quantize(
        Decimal(1).scaleb(-min(len(m.group(2) or ""), decimals)), ROUND_HALF_UP
    )
    return ("$-$" if m.group(1) and value else "") + f"{value:f}"


def percent(cell):
    """A share's cell with its % sign ("--" stays as it is)."""
    return cell if cell == "--" else cell + r"\%"


def group_cell(cell, decimals, with_n, share=False):
    """A breakdown's "mean (n)" cell; a share's mean with its % sign."""
    m = re.fullmatch(r"(\S+) \((\d+)\)", (cell or "").strip())
    value = number(m.group(1) if m else cell, decimals)
    value = percent(value) if share else value
    return (
        rf"{value} {{\scriptsize ({m.group(2)})}}"
        if m and with_n and value != "--"
        else value
    )


def measure(cell):
    """A row's measure without " (%)", and whether it is a share."""
    return (cell[:-4], True) if cell.endswith(" (%)") else (cell, False)


def label(cell):
    """A measure's row label; a share's has no (%), its numbers carry the % sign."""
    name = measure(cell)[0]
    return LABELS.get(name) or escape(name[:1].upper() + name[1:])


def title(t, shown):
    name, note = TITLES.get(t["id"], (f"Table {t['id']}", None))
    if (
        t["kind"] == "groups"
    ):  # a breakdown's title must name its groups, wherever the table sits
        by = next((v for k, v in GROUPED_BY.items() if k in t["header"]), "By group")
        name = name if name.startswith(by) else by
    parts = [t["note"] or note] if (t["note"] or note) else []
    if t["n"] is not None and "n" in shown:
        parts.append(f"$n$ = {t['n']:,}")
    return name + (f" ({'; '.join(parts)})" if parts else "")


# ---------------------------------------------------------------------------- the blocks


def arrange(rows):
    """The rows of a table of measures, [(share, label, cells)] -> [(label, cells)]: the shares (%) last, and the rows
    with the same cells shown (not "--") next to each other, each kind where its first row was; otherwise in the
    report's order."""
    kinds = {}
    for share, _, cells in rows:
        kinds.setdefault((share, tuple(c not in ("--", "") for c in cells)), len(kinds))
    ordered = sorted(
        rows,
        key=lambda r: (r[0], kinds[(r[0], tuple(c not in ("--", "") for c in r[2]))]),
    )
    return [(name, cells) for _, name, cells in ordered]


def block(t, shown, decimals):
    """(sub-header cells or None, [(label, cells)]) of one table; the rows of measures arranged (arrange)."""
    if t["kind"] == "stats":
        rows = []
        for r in t["rows"]:
            share = measure(r["Measure"])[1]
            cells = []
            for s in shown:
                if s == "n":
                    cells.append(
                        "" if t["n"] is not None else number(r.get(s), decimals)
                    )
                elif s == "percentage":  # a share's mean; blank for the other rows
                    cells.append(
                        percent(number(r.get("mean"), decimals)) if share else ""
                    )
                else:  # a share's other cells are blank: its number is its percentage
                    cells.append("" if share else number(r.get(s), decimals))
            if any(c not in ("--", "") for s, c in zip(shown, cells) if s != "n"):
                rows.append((share, label(r["Measure"]), cells))
        return None, arrange(rows)
    columns = [c for c in t["header"][1:] if not (c == "n" and "n" not in shown)]
    sub = [COLUMN_HEADS.get(c) or head(escape(c)) for c in columns]

    def cell(r, c):  # a cell of the other tables; a share's with its % sign
        value = number(r.get(c), decimals)
        return percent(value) if c in PERCENT_COLUMNS else value

    if t["kind"] == "groups":
        rows = []
        for r in t["rows"]:
            share = measure(r["Measure"])[1]
            cells = [
                group_cell(r.get(c), decimals, "n" in shown, share) for c in columns
            ]
            if any(c != "--" for c in cells):
                rows.append((share, label(r["Measure"]), cells))
        return sub, arrange(rows)
    if t["kind"] == "rules":
        order = {k: i for i, (k, _) in enumerate(RULES)}
        names = dict(RULES)
        ordered = sorted(
            t["rows"], key=lambda r: order.get(r["Question type"], len(order))
        )
        return sub, [
            (
                names.get(r["Question type"]) or escape(r["Question type"]),
                [cell(r, c) for c in columns],
            )
            for r in ordered
        ]
    first = t["header"][0]  # classes and anything else: the first column names the row
    return sub, [
        (
            escape(r[first][:1].upper() + r[first][1:]),
            [cell(r, c) for c in columns],
        )
        for r in t["rows"]
    ]


def split(blocks, max_rows):
    """The blocks as tables of at most max_rows rows each (every line of the tabular: the header, the titles, the
    sub-headers and the measures), [[(table, sub-header, rows, continued)]]. A table ends before the block that would
    overflow it, so that a block stays whole on one page; only a block too long for a table of its own is cut, its
    title (", continued") and sub-header repeated. No max_rows: one table."""
    if not max_rows:
        return [[(t, sub, rows, False) for t, sub, rows in blocks]]
    parts, used = [[]], 1  # the table's header
    for t, sub, rows in blocks:
        heading = 1 + (sub is not None)
        if parts[-1] and used + heading + len(rows) > max_rows:
            parts.append([])
            used = 1
        continued = False
        while rows:
            take = max_rows - used - heading
            parts[-1].append((t, sub, rows[:take], continued))
            used += heading + len(rows[:take])
            rows, continued = rows[take:], True
            if rows:
                parts.append([])
                used = 1
    return parts


def render(part, shown, caption_text, label_text, tabcolsep):
    """One table environment of the blocks in part; the Percentage column only when a share of its statistics tables
    needs it."""
    stats = any(t["kind"] == "stats" for t, _, _, _ in part)
    keep = list(range(len(shown)))  # the statistics columns of this table
    if "percentage" in shown:
        p = shown.index("percentage")
        if not any(
            cells[p]
            for t, _, rows, _ in part
            if t["kind"] == "stats"
            for _, cells in rows
        ):
            keep.remove(p)
    part = [
        (
            t,
            sub,
            [(name, [cells[i] for i in keep]) for name, cells in rows]
            if t["kind"] == "stats"
            else rows,
            c,
        )
        for t, sub, rows, c in part
    ]
    width = max(
        [len(keep) if stats else 0]
        + [len(cells) for _, _, rows, _ in part for _, cells in rows]
    )
    ncol = width + 1

    def line(cells):
        return " & ".join(cells + [""] * (ncol - len(cells))) + r" \\"

    lines = [r"\begin{table}[htbp]", r"\small"]
    if tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep:g}pt}}")
    lines += [
        r"\centering",
        r"\begin{tabular}{l " + " ".join("c" * width) + "}",
        r"\toprule",
        line(
            [head("Measure")] + ([STAT_HEADS[shown[i]] for i in keep] if stats else [])
        ),
    ]
    for t, sub, rows, continued in part:
        name = title(t, shown) + (", continued" if continued else "")
        lines += [r"\midrule", rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{name}}}}} \\"]
        if sub:
            lines.append(line([""] + sub))
        lines += [line([name] + cells) for name, cells in rows]
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption_text}}}",
        rf"\label{{{label_text}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def table(
    tables=None,
    path=SIMPLIFIED,
    without=(),
    drop_stats=("p10", "p90"),
    decimals=2,
    label_text="tab:sheet_statistics",
    caption_text=None,
    tabcolsep=None,
    max_rows=MAX_ROWS,
):
    """The LaTeX of the tables (default: all but DEFAULT_OFF), split into tables of at most max_rows rows (none: one
    table); the first takes label_text, the next ones label_text_2, _3, ..."""
    if max_rows and max_rows < MIN_ROWS:
        sys.exit(
            f"--max-rows: at least {MIN_ROWS} (a header, a title, a sub-header and a row), or 0 for one table"
        )
    parsed, _ = read(path)
    by_id = {t["id"]: t for t in parsed}
    unknown = [x for x in [*(tables or []), *without] if x not in by_id]
    if unknown:
        sys.exit(
            f"not tables of {path}: {' '.join(unknown)} (its tables: {' '.join(by_id)})"
        )
    shown = [s for s in STATS if s not in drop_stats]
    order = [
        x
        for x in tables or by_id
        if (tables or x not in DEFAULT_OFF) and x not in without
    ]
    order = [x for x in order if x not in LAST] + [x for x in order if x in LAST]
    blocks = []  # (table, sub-header, rows)
    for x in order:
        sub, rows = block(by_id[x], shown, decimals)
        if rows:
            blocks.append((by_id[x], sub, rows))
    if not blocks:
        sys.exit("no table left to show")
    out = []
    for k, part in enumerate(split(blocks, max_rows)):
        if k == 0:
            text = CAPTION if caption_text is None else caption_text
        else:
            text = rf"Continuation from Table~\ref{{{label_text}}}."
        out.append(
            render(
                part,
                shown,
                text,
                label_text if k == 0 else f"{label_text}_{k + 1}",
                tabcolsep,
            )
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="tables: " + "; ".join(f"{k} {v[0]}" for k, v in TITLES.items()),
    )
    ap.add_argument(
        "tables",
        nargs="*",
        help="the tables, in the table's order (default: all but "
        + " ".join(sorted(DEFAULT_OFF))
        + ", in the report's)",
    )
    ap.add_argument("--without", nargs="+", default=[], help="tables to leave out")
    ap.add_argument(
        "--drop-stats",
        nargs="*",
        default=["p10", "p90", "n"],
        choices=STATS,
        help="statistics to leave out of the statistics tables (default: p10 p90; none: every one); n also "
        "goes from the other tables and the titles",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=SIMPLIFIED,
        help="7_analysis_simplifyer.py's report",
    )
    ap.add_argument(
        "--decimals",
        type=int,
        default=2,
        help="at most this many digits after the point (default: 2)",
    )
    ap.add_argument(
        "--tabcolsep",
        type=float,
        help="the space on each side of a column, in pt (LaTeX's default: 6)",
    )
    ap.add_argument(
        "--max-rows",
        type=int,
        default=MAX_ROWS,
        help=f"rows a table can have before the next one starts (default: {MAX_ROWS}; 0: one table). "
        "Tables end between blocks, so that each block stays on one page; only a block longer than a "
        "table is cut",
    )
    ap.add_argument(
        "--label",
        default="tab:sheet_statistics",
        help="the first table's; the next ones add _2, _3, ...",
    )
    ap.add_argument(
        "--caption",
        help=f'the first table\'s caption (default: "{CAPTION}"); the next ones say "Continuation from Table~\\ref{{<label>}}."',
    )
    ap.add_argument(
        "-o", "--output", type=Path, help="write the table here as well as to stdout"
    )
    args = ap.parse_args()
    if len(set(args.tables)) != len(args.tables):
        ap.error("a table is named twice")
    text = table(
        args.tables,
        args.input,
        args.without,
        args.drop_stats,
        args.decimals,
        args.label,
        args.caption,
        args.tabcolsep,
        args.max_rows,
    )
    sys.stdout.write(text)
    if args.output:
        args.output.write_text(text)
        print(f"% wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
