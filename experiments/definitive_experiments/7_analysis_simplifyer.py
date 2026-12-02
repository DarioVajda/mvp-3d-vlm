"""Experiment 7: a simplified copy of sheet_statistics.py's report (7.md), without the measures of little interest.

  python experiments/definitive_experiments/7_analysis_simplifyer.py [--input 7.md] [--output 7_simplified.md]

It only takes things out of 7.md and computes nothing. What goes:
  - whole rows: the measures in DROP (redundant with another row, context, the alignment's internals, checks that
    passed);
  - std, everywhere: p10 and p90 show the spread, and most measures are skewed;
  - shares (%): all but the mean, which is the share (the rest of a yes/no measure is 0 or 100);
  - ratios: the mean (2x and 0.5x average to 1.25, not 1);
  - counts that are almost always 0 (SPARSE_COUNTS): all but the mean;
  - the classes found least often in fewer than MIN_SCENES scenes, and that table's "Rows − gold, mean";
  - section 8's "Gold: applies"; section 9's "± std" and the columns in DROP_COLUMNS;
  - the paragraphs in DROP_PARAGRAPHS (they explain rows taken out), and the prose in TEXT that describes them;
  - the problems list, replaced by a count.
A number taken out is written "-". A row or a column left with nothing but "-" is taken out, and a table whose rows
all have the same n gives it once above the table. Medians and percentiles of counts are written as integers when they
are (3.000 -> 3).
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHEET_STATISTICS = REPO / "results/zeroshot/vsibench/definitive/sheet_statistics"
DASH = "-"
STATS = ["mean", "std", "median", "p10", "p90"]
MIN_SCENES = 10  # a class in fewer scenes is left out of the classes found least often

DROP = {  # section: the measures taken out whole (as the tables name them, without " (%)")
    1: {"gold rows", "rows − gold rows (signed)", "|rows − gold rows|"},
    2: {"gold longest side (m)", "longest side difference (m)", "longer horizontal ratio",
        "trimmed: longer horizontal ratio", "trimmed: volume ratio", "trimmed: over 1.5x (longest side)"},
    3: {"named classes", "named found", "missed, gold has the class", "missed, gold lacks the class"},
    4: {"gold objects", "pipeline rows", "centre spread across the scene's sheets (m)"},
    5: {"candidate pairs", "alignment matches", "alignment classes", "fitted scale (gold m per pipeline m)",
        "tilt between the ups (deg)", "floor normal vs cameras' up (deg)", "camera height (m)"},
    6: {"position error (m)", "horizontal error (m)", "vertical error (m)", "gold distance (m)",
        "centre distance error (m)"},
    7: {"relative error", "agrees with gold's rule"},
    9: {"pipeline rows"},
}
DROP_COLUMNS = {"Rows − gold, mean", "Gold: applies", "8-16 frames"}
DROP_PARAGRAPHS = ["The centre spread:"]
TEXT = [  # (old, new) in the prose, which would otherwise describe what was taken out
    (", or of all classes, or held out", ", or held out"),
    ("Mean ± std (n), by dataset:", "Mean (n), by dataset:"),
]
SPARSE_COUNTS = {"gold missed", "gold split", "false rows", "merged rows"}
COUNTS = {"pipeline rows", "pipeline rows of named objects", "gold rows", "rows − gold rows (signed)",
          "|rows − gold rows|", "named classes", "named found", "missed, gold has the class",
          "missed, gold lacks the class", "gold objects", "rows − gold (signed)", "|rows − gold|", "gold missed",
          "gold split", "false rows", "merged rows", "candidate pairs", "alignment matches", "alignment classes"}
NOTE = ("Simplified by `7_analysis_simplifyer.py` from `7.md`: the measures of little interest are taken out. "
        f"A number taken out is written \"{DASH}\". Std is left out everywhere, shares (%) keep only the mean (the "
        "share), ratios lose their mean, and counts that are almost always 0 keep only the mean. A table whose rows "
        "all have the same n gives it above the table.")


# ---------------------------------------------------------------------------- cells

def split_row(line):
    """The cells of a markdown table row (escaped bars stay inside their cell)."""
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def join_row(cells):
    return "| " + " | ".join(cells) + " |"


def measure(cell):
    """A row's measure as sheet_statistics.py names it: bars unescaped, " (%)" left off; and whether it is a share."""
    name = cell.replace("\\|", "|")
    return (name[:-4], True) if name.endswith(" (%)") else (name, False)


def is_ratio(name):
    return name.endswith(" ratio") or name.endswith("/ gold-fitted") or name.startswith("fitted scale")


def as_int(cell):
    """3.000 -> 3; anything else unchanged."""
    return str(int(float(cell))) if re.fullmatch(r"-?\d+\.0+", cell) else cell


def is_dash(cell):
    return cell in (DASH, "–", "")


# ---------------------------------------------------------------------------- tables

def drop_columns(header, align, rows, names):
    keep = [i for i, h in enumerate(header) if h not in names]
    return [header[i] for i in keep], [align[i] for i in keep], [[r[i] for i in keep] for r in rows]


def stats_table(section, header, align, rows, seen):
    """Measure | n | mean | std | median | p10 | p90."""
    col = {h: i for i, h in enumerate(header)}
    out = []
    for row in rows:
        name, share = measure(row[0])
        if name in DROP.get(section, ()):
            seen.add((section, name))
            continue
        keep = {"mean"} if share or name in SPARSE_COUNTS else set(STATS) - {"std"} - ({"mean"} if is_ratio(name) else set())
        for s in STATS:
            if s not in keep or is_dash(row[col[s]]):
                row[col[s]] = DASH
        if name in COUNTS:
            for s in ("median", "p10", "p90"):
                row[col[s]] = as_int(row[col[s]])
        if not all(is_dash(row[col[s]]) for s in STATS):
            out.append(row)
    empty = {header[i] for i in range(2, len(header)) if out and all(is_dash(r[i]) for r in out)}
    header, align, out = drop_columns(header, align, out, empty)
    note = None
    ns = {r[1] for r in out}
    if len(out) >= 2 and len(ns) == 1:
        note = f"n = {ns.pop()} for every row."
        header, align, out = drop_columns(header, align, out, {"n"})
    return header, align, out, note


def group_table(section, header, align, rows, seen):
    """Measure | all | <groups>, each cell mean ± std (n): the std goes, and a ratio's mean."""
    out = []
    for row in rows:
        name, share = measure(row[0])
        if name in DROP.get(section, ()):
            seen.add((section, name))
            continue
        cells = [row[0]] + [DASH if is_dash(c) or (is_ratio(name) and not share) else re.sub(r" ± \S+", "", c)
                            for c in row[1:]]
        if not all(is_dash(c) for c in cells[1:]):
            out.append(cells)
    header, align, out = drop_columns(header, align, out, DROP_COLUMNS)
    return header, align, out, None


def classes_table(header, align, rows):
    """Class | Scenes | Found in (%) | Rows − gold, mean: classes in MIN_SCENES scenes or more."""
    scenes = header.index("Scenes")
    out = []
    for row in rows:
        if float(row[scenes]) >= MIN_SCENES:
            row[scenes] = as_int(row[scenes])
            out.append(row)
    header, align, out = drop_columns(header, align, out, DROP_COLUMNS)
    return header, align, out, None


def table(section, lines, seen):
    header, align, rows = split_row(lines[0]), split_row(lines[1]), [split_row(x) for x in lines[2:]]
    if header[0] == "Measure" and "std" in header:
        header, align, rows, note = stats_table(section, header, align, rows, seen)
    elif header[0] == "Measure" and header[1] == "all":
        header, align, rows, note = group_table(section, header, align, rows, seen)
    elif header[0] == "Class":
        header, align, rows, note = classes_table(header, align, rows)
    else:
        header, align, rows = drop_columns(header, align, rows, DROP_COLUMNS)
        note = None
    if not rows:
        return []
    return ([note, ""] if note else []) + [join_row(header), join_row(align)] + [join_row(r) for r in rows]


# ---------------------------------------------------------------------------- the report

def problems_summary(bullets):
    """The problems list as a count of each kind ("<where> <class>: <folder> <what>")."""
    kinds = Counter(m.group(1) if (m := re.match(r"- .+?: \S+ (.+)$", b)) else b[2:] for b in bullets)
    return ([f"Problems found while reading the sheets (`7.md` lists each): {sum(kinds.values())}.", ""]
            + [f"- {n} × a sheet folder that {k}" for k, n in kinds.most_common()])


def simplify(text):
    """The simplified report, and the measures in DROP that were not found in text."""
    lines = text.splitlines()
    out, seen, section, i = [], set(), 0, 0
    while i < len(lines):
        line = lines[i]
        if m := re.match(r"### (\d+)\.", line):
            section = int(m.group(1))
        if line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out += table(section, lines[i:j], seen)
            i = j
            continue
        if line.startswith("Problems found while reading the sheets"):
            bullets = [x for x in lines[i + 1:] if x.startswith("- ")]
            out += problems_summary(bullets)
            break
        if any(line.startswith(p) for p in DROP_PARAGRAPHS):
            i += 1
            continue
        if line.startswith("# "):
            line += " (simplified)"
        if line.startswith("Sheets root"):
            line = line.replace(" Every measure: n, mean, std, median, 10th and 90th percentile; shares in %.", "")
            line += "\n\n" + NOTE
        if line.startswith("The classes found least often"):
            line = re.sub(r"at least \d+", f"at least {MIN_SCENES}", line)
        for old, new in TEXT:
            if old in line:
                line = line.replace(old, new)
                seen.add(old)
        out.append(line)
        i += 1
    missing = sorted(f"section {s}: {n}" for s, names in DROP.items() for n in names if (s, n) not in seen)
    missing += [f"the text {old!r}" for old, _ in TEXT if old not in seen]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).rstrip() + "\n", missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(SHEET_STATISTICS / "7.md"), help="sheet_statistics.py's report")
    ap.add_argument("--output", default=str(SHEET_STATISTICS / "7_simplified.md"))
    args = ap.parse_args()
    text, missing = simplify(Path(args.input).read_text())
    for m in missing:
        print(f"[7_analysis_simplifyer] not in the report, nothing taken out: {m}", file=sys.stderr)
    Path(args.output).write_text(text)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
