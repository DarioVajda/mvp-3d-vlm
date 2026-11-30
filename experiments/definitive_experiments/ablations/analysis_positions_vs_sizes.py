"""The ablation's analysis (positions_vs_sizes.md, Metrics and analysis): A (R9) and F (R3), definitive.py's runs read on
the subset's questions, and B-E (R23-R26), with the build's records (positions_vs_sizes.py build), into the Results
block.

  PYTHONPATH=src python experiments/definitive_experiments/ablations/analysis_positions_vs_sizes.py [--write-file]

Writes results/zeroshot/vsibench/definitive/analysis/ablation_positions_vs_sizes.md, ..._conditions.csv and
..._comparisons.csv; --write-file also puts the block between positions_vs_sizes.md's make_table markers. Every run must
answer exactly its questions, once each (R9 and R3 the 5,125 analysed ones, R23-R26 the subset); else it stops.

Scores, ×100, on the subset's questions:
  per question (primary)     the mean of every question's score (accuracy, MRA), every question weighing the same,
                             counting included
  without object size        the same without object size, whose answer only the sizes can change
  without counting           the same without counting
  tasks with 30 or more      VSI-Bench's overall (the mean of the task scores, relative direction one task) over the
                             tasks with at least 30 subset questions (the build's record)
Comparisons, each question by question (analysis.py's: the sign test with ties left out, Holm, the paired bootstrap of
10,000 resamples within question type, seed 0): the primary D - C (one test); the first family (Holm) C - B, D - B,
E - B, F - E and the second (Holm) B - A, C - A, D - A, E - A, on each score; descriptive: the interaction E - C - D + B,
every comparison per task, B - A where repeats were removed and on counting, A and B where their prompts are the same
(the noise of other batches and another commit), D - C without the scenes listed as far off, F - A against R3 - R9 on
the 5,125. A difference matters from 2 points on a score (5 on a task) with its (Holm) p below 0.05 (analysis.verdict).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analysis as an  # noqa: E402  (definitive_experiments/analysis.py)
import definitive as d  # noqa: E402
import sheet_statistics as st  # noqa: E402

sys.path.insert(0, str(HERE))
import positions_vs_sizes as pvs  # noqa: E402

from mvp.reporting.compare_runs import holm, paired, sign_test  # noqa: E402

NAMES = {"A": "pipeline sheet as built (R9)", "B": "repeats removed", "C": "gold positions", "D": "gold sizes",
         "E": "gold positions and sizes", "F": "gold sheet (R3)"}
PRIMARY = [("D", "C")]
FIRST = [("C", "B"), ("D", "B"), ("E", "B"), ("F", "E")]
SECOND = [("B", "A"), ("C", "A"), ("D", "A"), ("E", "A")]
SIZE, COUNT = "object_size_estimation", "object_counting"


# ---------------------------------------------------------------------------- scores

def scopes(types, tasks_30):
    """(label, kind, selection): micro scores select question types, the macro one tasks."""
    types = sorted(types)
    return [("per question (primary)", "micro", types),
            ("per question, without object size", "micro", [t for t in types if t != SIZE]),
            ("per question, without counting", "micro", [t for t in types if t != COUNT]),
            (f"tasks with {pvs.MIN_TASK} questions or more", "macro", list(tasks_30))]


def in_scope(run, kind, sel):
    return run["question_type"].isin(sel) if kind == "micro" else run["task"].isin(sel)


def score(run, kind, sel):
    if kind == "micro":
        return 100 * float(run.loc[in_scope(run, kind, sel), "score"].mean())
    return an.macro(run, sel)


def micro_boot(boot, c, types):
    """Each resample's per-question mean over types: the per-type means weighed by their questions (the bootstrap draws
    within type, so every resample has the same counts)."""
    n = {t: int((boot.types == t).sum()) for t in types if t in boot.means[c]}
    return sum(k * boot.means[c][t] for t, k in n.items()) / sum(n.values())


def boot_score(boot, c, kind, sel):
    return micro_boot(boot, c, sel) if kind == "micro" else boot.macro(c, sel)


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def compare(runs, boot, pairs, scope, family=True, task_scope=False):
    """Each (other, reference) as other - reference on the scope's score, with the sign test on its questions, Holm
    over the pairs when family, the bootstrap interval and the verdict (analysis.verdict)."""
    label, kind, sel = scope
    rows = []
    for other, ref in pairs:
        a, b = runs[ref], runs[other]
        m = in_scope(a, kind, sel)
        better, worse, same = paired(a["score"][m], b["score"][m])
        diff = score(b, kind, sel) - score(a, kind, sel)
        rows.append({"Comparison": f"{other} − {ref}", "Scope": label, "n": int(m.sum()), "Difference": diff,
                     "95% interval": interval(boot_score(boot, other, kind, sel) - boot_score(boot, ref, kind, sel)),
                     "Better": better, "Worse": worse, "Same": same, "p": sign_test(better, worse)})
    if family:
        for r, p in zip(rows, holm([r["p"] for r in rows])):
            r["Holm p"] = p
    for r in rows:
        r["Verdict"] = an.verdict(r["Difference"], r.get("Holm p"), "task" if task_scope else "overall")
    return rows


def compare_on(runs, pairs, label, ids):
    """Descriptive comparisons on some questions (ids): the per-question mean, the sign test, a bootstrap on them."""
    ids = sorted(ids)
    if not ids:
        return [{"Comparison": f"{o} − {r}", "Scope": label, "n": 0} for o, r in pairs]
    part = {c: run.loc[ids] for c, run in runs.items()}
    boot = an.Bootstrap(part)
    return compare(part, boot, pairs, (label, "micro", sorted(part["A"]["question_type"].unique())), family=False)


# ---------------------------------------------------------------------------- the analysis

def load():
    """{condition: predictions on the subset}, and A's and F's on the 5,125."""
    pvs.register()
    subset = d.read_ids(pvs.SUBSET_IDS)
    runs, full = {}, {}
    for c, name in pvs.CONDITIONS.items():
        run = d.RUNS[name]
        frame = an.load_run(run.out(), run.expected_ids(), f"{c} ({name})")
        if c in ("A", "F"):
            full[c] = frame
        runs[c] = frame.loc[subset]
    return runs, full


def per_task(runs, pairs):
    """Every comparison per task (the mean score of its questions): rows for the CSV and a table of differences."""
    a = runs["A"]
    rows, table = [], []
    for task in [t for t in an.TASK_NAMES if (a["task"] == t).any()]:
        m = a["task"] == task
        line = {"Task": an.TASK_NAMES[task], "n": int(m.sum())}
        for other, ref in pairs:
            better, worse, same = paired(runs[ref]["score"][m], runs[other]["score"][m])
            diff = 100 * float(runs[other]["score"][m].mean() - runs[ref]["score"][m].mean())
            rows.append({"Comparison": f"{other} − {ref}", "Scope": f"task: {an.TASK_NAMES[task]}", "n": int(m.sum()),
                         "Difference": diff, "Better": better, "Worse": worse, "Same": same,
                         "p": sign_test(better, worse)})
            line[f"{other} − {ref}"] = diff
        table.append(line)
    cols = ["Task", "n"] + [f"{o} − {r}" for o, r in pairs]
    return rows, an.md_table(table, cols, {c: (lambda v: f"{v:+.1f}") for c in cols[2:]})


def scores_table(runs, the_scopes):
    rows = [{"ID": c, "Condition": NAMES[c], **{label: score(run, kind, sel) for label, kind, sel in the_scopes}}
            for c, run in runs.items()]
    return rows, an.md_table(rows, ["ID", "Condition"] + [s[0] for s in the_scopes])


def interaction(runs, boot, the_scopes):
    rows = []
    for label, kind, sel in the_scopes:
        w = {"E": 1, "C": -1, "D": -1, "B": 1}
        diff = sum(k * score(runs[c], kind, sel) for c, k in w.items())
        values = sum(k * boot_score(boot, c, kind, sel) for c, k in w.items())
        rows.append({"Comparison": "E − C − D + B", "Scope": label, "Difference": diff, "95% interval": interval(values),
                     "p": float(min(1.0, 2 * min((values <= 0).mean(), (values >= 0).mean())))})
    return rows


def noise(runs, questions):
    """A and B on the subset's questions without repeats, whose prompts are the same: what other batches and another
    commit change by themselves."""
    same = [i for i in runs["A"].index if questions.loc[i, "repeats removed"] == 0]
    a, b = runs["A"].loc[same], runs["B"].loc[same]
    better, worse, ties = paired(a["score"], b["score"])
    return {"questions": len(same), "same prompt tokens %": 100 * float((a["n_prompt_tokens"] == b["n_prompt_tokens"])
                                                                         .mean()) if same else None,
            "other reply %": 100 * float((a["prediction"].astype(str) != b["prediction"].astype(str)).mean())
            if same else None, "B − A": 100 * float(b["score"].mean() - a["score"].mean()) if same else None,
            "better": better, "worse": worse, "p": sign_test(better, worse)}


def changes_section(questions, pairs):
    """What the ablation changed: the subset per question type, the repeats removed, and the pairs' terms."""
    rows = []
    for t, part in questions.groupby("question_type"):
        inside = part[part["in subset"]]
        far = pairs[(pairs["question_type"] == t) & (pairs["position term (m)"] > pvs.FAR)]
        rows.append({"Question type": t, "Questions": len(part), "In the subset": len(inside),
                     "With repeats removed": int((inside["repeats removed"] > 0).sum()),
                     "Repeats removed": int(inside["repeats removed"].sum()),
                     "Pairs": int((pairs["question_type"] == t).sum()),
                     f"Pairs over {pvs.FAR:g} m apart": len(far)})
    cols = list(rows[0]) if rows else []
    return ["The subset and what the ablation changed, per question type (pairs: a subset question's paired rows; "
            "apart: the position term):", "", an.md_table(rows, cols, {c: str for c in cols[1:]}), "",
            "The pairs, and what gold's values replace (the size ratios are the pipeline's over gold's):", "",
            st.stats_table(pairs, ["dissimilarity (m)", "position term (m)", "size term (m)",
                                   "moved by gold positions (m)", "longest side ratio", "height ratio",
                                   "over 1.5x (longest side)"], {"over 1.5x (longest side)": 100})]


def analyse():
    runs, full = load()
    record = json.loads(pvs.RECORD.read_text())
    questions = pd.read_csv(pvs.ABL_OUT / "questions.csv").set_index("id")
    pairs = pd.read_csv(pvs.ABL_OUT / "pairs.csv", dtype={"track_id": str, "gold track_id": str})
    the_scopes = scopes(runs["A"]["question_type"].unique(), record["tasks_30"])
    boot = an.Bootstrap(runs)
    score_rows, score_text = scores_table(runs, the_scopes)
    primary, first, second = [], [], []
    for scope in the_scopes:  # D - C: the primary test on the first score, one test of its own on each other
        row, = compare(runs, boot, PRIMARY, scope, family=False)
        row["Holm p"] = row["p"]
        row["Verdict"] = an.verdict(row["Difference"], row["p"], "overall")
        primary.append(row)
        first += compare(runs, boot, FIRST, scope)
        second += compare(runs, boot, SECOND, scope)
    inter = interaction(runs, boot, the_scopes)
    task_rows, task_text = per_task(runs, PRIMARY + FIRST + SECOND)
    repeats = questions.index[questions["repeats removed"].fillna(0) > 0].intersection(runs["A"].index)
    counting = runs["A"].index[runs["A"]["question_type"] == COUNT]
    far = set(record["scenes_far_off"])
    near = [i for i in runs["A"].index if questions.loc[i, "scene"] not in far]
    extra = (compare_on(runs, [("B", "A")], "questions with repeats removed", repeats)
             + compare_on(runs, [("B", "A")], "counting", counting)
             + compare_on(runs, PRIMARY, f"without the {len(far)} scenes far off", near))
    gap = [{"Comparison": "F − A", "Scope": "the subset", "per question": score(runs["F"], "micro", the_scopes[0][2])
            - score(runs["A"], "micro", the_scopes[0][2]), "VSI-Bench overall": an.macro(runs["F"]) - an.macro(runs["A"])},
           {"Comparison": "R3 − R9", "Scope": f"the {len(full['A']):,} analysed questions",
            "per question": 100 * float(full["F"]["score"].mean() - full["A"]["score"].mean()),
            "VSI-Bench overall": an.macro(full["F"]) - an.macro(full["A"])}]
    n = noise(runs, questions)
    rows, text = an.common_sections(runs, NAMES, an.debiased_ids())
    cols = ["Comparison", "Scope", "n", "Difference", "95% interval", "Better", "Worse", "Same", "p", "Holm p",
            "Verdict"]
    fmts = {"Difference": lambda v: f"{v:+.1f}", "p": an.p_fmt, "Holm p": an.p_fmt}
    table = lambda r: an.md_table(r, cols, fmts)  # noqa: E731
    out = [f"The scores (×100) on the {len(runs['A'])} subset questions; the tasks with {pvs.MIN_TASK} questions or more: "
           f"{', '.join(an.TASK_NAMES[t] for t in record['tasks_30'])}.", "", score_text, "",
           "D − C, gold sizes against gold positions: the primary test on the per-question score (first row); on "
           "each other score a test of its own, not part of the primary.", "", table(primary), "",
           "First family (Holm over C − B, D − B, E − B and F − E, on each score):", "", table(first), "",
           "Second family (Holm over B − A, C − A, D − A and E − A, on each score; A is R9 as made, in other batches "
           "and at another commit):", "", table(second), "",
           "The interaction E − C − D + B (0: the two effects add up), with its bootstrap interval and p:", "",
           an.md_table(inter, ["Comparison", "Scope", "Difference", "95% interval", "p"], fmts), "",
           "Every comparison per task (the mean score of its questions; descriptive):", "", task_text, "",
           "Descriptive: B − A where repeats were removed and on counting; D − C without the scenes whose pairs' median "
           f"position term is over {pvs.FAR:g} m ({', '.join(sorted(far)) or 'none'}).", "", table(extra), "",
           f"A and B on the {n['questions']} subset questions without repeats, whose prompts are the same: "
           f"{an.fmt(n['same prompt tokens %'])}% have the same prompt tokens, {an.fmt(n['other reply %'])}% another "
           f"reply; B − A {an.fmt(n['B − A'], '+.1f')} ({n['better']} better, {n['worse']} worse, p "
           f"{an.p_fmt(n['p'])}). This is what other batches and another commit change by themselves.", "",
           "The gap: F − A on the subset against R3 − R9 on every analysed question (experiment 3's runs):", "",
           an.md_table(gap, ["Comparison", "Scope", "per question", "VSI-Bench overall"],
                       {"per question": lambda v: f"{v:+.1f}", "VSI-Bench overall": lambda v: f"{v:+.1f}"}), "",
           "The conditions as analysis.py reports them (overall: the mean of the tasks present, however few their "
           "questions):", ""] + text + [""] + changes_section(questions.reset_index(), pairs)
    comps = primary + first + second + inter + extra + task_rows
    return out, score_rows + rows, comps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-file", action="store_true", help="also replace positions_vs_sizes.md's make_table block")
    args = ap.parse_args()
    record = json.loads(pvs.RECORD.read_text()) if pvs.RECORD.is_file() else {}
    if not pvs.SUBSET_IDS.is_file() or d.sha256(pvs.SUBSET_IDS) != record.get("subset_sha256"):
        d.fail([f"{pvs.SUBSET_IDS} is not the subset {pvs.RECORD} records"], "the ablation's subset")
    text, rows, comps = analyse()
    out_dir = d.OUT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    block = "\n".join([f"Written by `ablations/analysis_positions_vs_sizes.py` from {an.rel(d.OUT)} (A R9, B–E "
                       f"R23–R26, F R3) on the subset ({an.rel(pvs.SUBSET_IDS)}, SHA-256 "
                       f"`{d.sha256(pvs.SUBSET_IDS)[:12]}…`).", ""] + text)
    stem = out_dir / "ablation_positions_vs_sizes"
    Path(f"{stem}.md").write_text("# Ablation: pipeline positions vs pipeline sizes\n\n" + block + "\n")
    pd.DataFrame(rows).to_csv(f"{stem}_conditions.csv", index=False)
    pd.DataFrame(comps).to_csv(f"{stem}_comparisons.csv", index=False)
    print(block)
    print(f"\nwrote {stem}.md")
    if args.write_file:
        an.write_experiment_file(pvs.NAME, block)


if __name__ == "__main__":
    main()
