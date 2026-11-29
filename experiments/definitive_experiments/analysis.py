"""The definitive experiments' analyses (README.md 2.7 and section 3): each reads the shared runs in
results/zeroshot/vsibench/definitive/ (definitive.RUNS) and writes its Results block.

  PYTHONPATH=src python experiments/definitive_experiments/analysis.py 1          # or 3, 4, 5, 6
  ... analysis.py 3 --write-file      # also put the block between the experiment file's make_table markers

Writes results/zeroshot/vsibench/definitive/analysis/<n>.md, <n>_conditions.csv and <n>_comparisons.csv (experiment 5
also errors.csv and the reasoning-check sample). Every run must answer exactly its questions, once each; else it stops.

What every table reports (README.md 2.7): VSI-Bench's overall (the mean of the 8 task scores, relative direction's three
types one task), without counting, the debiased overall (test_debiased.parquet's questions), per task, per question
type and per dataset; the parse rate under the final-answer rule; input tokens (n_prompt_tokens: mean, median); reply
length (median, 90th percentile) and the share at 2,048 tokens; on multiple choice the share of each letter and the
accuracy where the truth is not B. CoT runs add the cut-off replies that loop, the score with cut-off replies counted
wrong, and the reasoning check. Each comparison is question by question: better / worse / same, an exact two-sided sign
test with ties left out, Holm at 0.05 within its family, and a paired bootstrap 95% interval (10,000 resamples of the
questions within each question type, seed 0). A condition helps (hurts) only if it differs by at least 2 points overall
(5 on a task or a group of tasks) with Holm p below 0.05; closer than that is "equal"; otherwise "unclear".
"""
import argparse
import functools
import importlib.util
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import definitive as d  # noqa: E402

from mvp.benchmarks import scene_sheet as ss  # noqa: E402
from mvp.benchmarks.vsibench import (MCA_QUESTION_TYPES, NA_QUESTION_TYPES, TASKS, final_letter, final_number,  # noqa: E402
                                     mean_relative_accuracy, summarize)
from mvp.reporting.compare_runs import holm, paired, parse_rate, sign_test  # noqa: E402

SEED, B = 0, 10_000
LIMIT = 2048
SMALLEST = {"overall": 2.0, "task": 5.0}  # the smallest difference that matters (README.md 2.7)
COMPUTING = ["object_abs_distance", "object_rel_distance", "object_size_estimation"]
DISTANCE = ["object_abs_distance", "object_rel_distance"]
DIR_ROUTE = ["object_rel_direction", "route_planning"]
METRIC = ["object_abs_distance", "object_size_estimation", "room_size_estimation"]
FULL_METHOD = ["object_abs_distance", "object_rel_distance", "object_rel_direction", "route_planning"]  # H3: C's
TASK_NAMES = {"object_counting": "Count", "object_abs_distance": "Abs. dist.", "object_size_estimation": "Obj. size",
              "room_size_estimation": "Room size", "object_rel_distance": "Rel. dist.",
              "object_rel_direction": "Rel. dir.", "route_planning": "Route", "obj_appearance_order": "Order"}
FRAME_TIME = re.compile(r"(?<![\d:])\d{1,2}:\d{2}(?![\d:])")  # mm:ss (the structured-cot pilot's loop rule)
NARRATES, REPEATS = 10, 0.25
GOLD_TWINS = d.GOLD_TWINS  # experiment 2's runs, at 0f7c5f2
GOLD_TWIN_FILES = d.GOLD_TWIN_FILES
START, END = "<!-- make_table:start -->", "<!-- make_table:end -->"


def rel(path):
    """A path relative to the repository where it is inside it."""
    path = Path(path)
    return path.relative_to(d.REPO) if path.is_relative_to(d.REPO) else path


@functools.lru_cache(maxsize=None)
def load_module(name, path):
    """Another experiment's script as a module (its folder's name would clash: several are make_table.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------- loading

def load_run(path, ids, what):
    """Predictions indexed by id, checked to answer exactly ids, once each."""
    if not Path(path).is_file():
        raise SystemExit(f"{what}: {path} is missing; run it first (definitive.py run)")
    run = pd.read_json(path, lines=True)
    twice = int(run["id"].duplicated().sum())
    missing, extra = set(ids) - set(run["id"]), set(run["id"]) - set(ids)
    if twice or missing or extra:
        raise SystemExit(f"{what}: {len(missing)} questions missing, {len(extra)} not its own, {twice} answered twice "
                         f"({path})" + (f": {d.extra_ids_note(extra)}" if extra else ""))
    return run.set_index("id").sort_index()


def load(conditions):
    """{condition: predictions} for {condition: run name}."""
    return {c: load_run(d.RUNS[r].out(), d.RUNS[r].expected_ids(), f"{c} ({r})") for c, r in conditions.items()}


def debiased_ids():
    path = d.VSI / "test_debiased.parquet"
    return set(pd.read_parquet(path, columns=["id"])["id"].astype(int)) if path.is_file() else None


# ---------------------------------------------------------------------------- scores

def macro(run, tasks=None, mask=None):
    """summarize's overall over the tasks given (all present by default), on the questions in mask (all by default)."""
    run = run if mask is None else run[mask.reindex(run.index).fillna(False).astype(bool)]
    if not len(run):
        return None
    s = summarize(run.reset_index())
    keys = [t for t in (tasks or TASKS) if t in s]
    return float(np.mean([s[t] for t in keys])) if keys else None


def no_counting(run):
    return [t for t in TASKS if t != "object_counting" and (run["task"] == t).any()]


def task_scores(run):
    return {t: v for t, v in summarize(run.reset_index()).items() if t != "overall"}


def letters(run):
    """Share of each final letter among multiple-choice answers, and the accuracy where the truth is not B."""
    mc = run[run["question_type"].isin(MCA_QUESTION_TYPES)]
    read = mc["prediction"].map(final_letter)
    out = {f"{x} %": 100 * float((read == x).mean()) for x in "ABCD"}
    not_b = mc["ground_truth"] != "B"
    out["right where truth not B %"] = 100 * float((read[not_b] == mc["ground_truth"][not_b]).mean())
    out["right where truth B %"] = 100 * float((read[~not_b] == "B").mean())
    return out


def loop_measures(run):
    """CoT: replies cut off at the limit, the share of those that loop (10 or more mm:ss times, or a last 2,000
    characters that zlib compresses below a quarter), and the overall with cut-off replies counted wrong."""
    cut = run["hit_token_limit"].astype(bool) if "hit_token_limit" in run else run["n_new_tokens"] >= LIMIT
    text = run["prediction"][cut].astype(str)
    ratio = text.map(lambda p: len(zlib.compress(p[-2000:].encode())) / max(1, len(p[-2000:].encode())))
    loops = (text.map(lambda p: len(FRAME_TIME.findall(p)) >= NARRATES) | (ratio < REPEATS))
    wrong = run.copy()
    wrong.loc[cut, "score"] = 0.0
    return {"cut off": int(cut.sum()), "cut off that loop %": 100 * float(loops.mean()) if len(loops) else 0.0,
            "overall, cut off counted wrong": macro(wrong)}


def reasoning_check(run, root=d.GOLD_ROOT):
    """The share of replies that name a gold sheet row (an id such as chair_2) or copy one of its numbers
    (structured-cot make_table.py's rule)."""
    mt = load_module("structured_cot_make_table", d.REPO / "experiments/2026-11-19-structured-cot/make_table.py")
    names = copies = 0
    for q, r in run.iterrows():
        ids, values = mt.sheet_facts(q, Path(root))
        named, copied = mt.names_row(str(r["prediction"]), ids), mt.copies_number(str(r["prediction"]), values)
        names += named
        copies += named or copied
    return {"names a sheet row %": 100 * names / len(run), "names a row or copies a number %": 100 * copies / len(run)}


def condition_row(c, name, run, debiased):
    tok, new = run["n_prompt_tokens"], run["n_new_tokens"]
    row = {"ID": c, "Condition": name, "Overall": macro(run), "Without counting": macro(run, no_counting(run)),
           "Debiased": macro(run, mask=pd.Series(run.index.isin(debiased), index=run.index)) if debiased else None}
    row.update({TASK_NAMES[t]: v for t, v in task_scores(run).items()})
    row.update({"Parsed %": 100 * parse_rate(run.reset_index()), "Input tokens, mean": float(tok.mean()),
                "Input tokens, median": float(tok.median()), "Reply tokens, median": float(new.median()),
                "Reply tokens, p90": float(new.quantile(0.9)),
                "At the limit %": 100 * float((new >= LIMIT).mean())})
    return row


# ---------------------------------------------------------------------------- the bootstrap and the comparisons

class Bootstrap:
    """Paired resamples of the questions within each question type (the same for every condition): per condition, each
    question type's mean score in each of B resamples, from which any macro score over a group of tasks follows."""

    def __init__(self, runs, ids=None, n=B, seed=SEED):
        first = next(iter(runs.values()))
        ids = sorted(ids if ids is not None else first.index)
        self.types = first.loc[ids, "question_type"]
        rng = np.random.default_rng(seed)
        scores = {c: 100 * run.loc[ids, "score"].to_numpy(float) for c, run in runs.items()}  # x100, as summarize
        self.means = {c: {} for c in runs}
        for t in sorted(self.types.unique()):
            idx = np.flatnonzero(self.types.values == t)
            draw = idx[rng.integers(0, len(idx), size=(n, len(idx)))]
            for c in runs:
                self.means[c][t] = scores[c][draw].mean(axis=1)

    def macro(self, c, tasks=None):
        per_task = []
        for task in tasks or TASKS:
            types = [t for t in self.means[c] if (t.startswith(task) if task == "object_rel_direction" else t == task)]
            if types:
                per_task.append(np.mean([self.means[c][t] for t in types], axis=0))
        return np.mean(per_task, axis=0)

    def interval(self, a, b, tasks=None, weights=None):
        """95% interval (and two-sided bootstrap p) of b - a, or of sum(w * condition) for weights."""
        diff = (sum(w * self.macro(c, tasks) for c, w in weights.items()) if weights
                else self.macro(b, tasks) - self.macro(a, tasks))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        return float(lo), float(hi), float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))


def verdict(diff, holm_p, scope):
    smallest = SMALLEST["overall" if scope in ("overall", "without counting") else "task"]
    if diff is None or holm_p is None:
        return ""
    if abs(diff) < smallest:
        return "equal"
    if holm_p < 0.05:
        return "helps" if diff > 0 else "hurts"
    return "unclear"


def compare(runs, boot, pairs, scope="overall", tasks=None, mask=None, family=True):
    """Each (other, reference) pair as other - reference on the scope's score (macro over tasks, on the questions in
    mask), with the sign test on those questions, Holm over the pairs when family, the bootstrap interval and the
    verdict."""
    rows = []
    for other, ref in pairs:
        a, b = runs[ref], runs[other]
        m = mask.reindex(a.index).fillna(False).astype(bool) if mask is not None else pd.Series(True, index=a.index)
        if tasks:
            m &= a["task"].isin(tasks)
        better, worse, same = paired(a["score"][m], b["score"][m])
        diff = (macro(b, tasks, m) or 0) - (macro(a, tasks, m) or 0)
        lo, hi, _ = boot.interval(ref, other, tasks) if mask is None else (None, None, None)
        rows.append({"Comparison": f"{other} − {ref}", "Scope": scope, "Difference": diff, "95% interval":
                     (lo, hi) if lo is not None else None, "Better": better, "Worse": worse, "Same": same,
                     "p": sign_test(better, worse)})
    if family and rows:
        for r, p in zip(rows, holm([r["p"] for r in rows])):
            r["Holm p"] = p
    for r in rows:
        r["Verdict"] = verdict(r["Difference"], r.get("Holm p"), scope)
    return rows


# ---------------------------------------------------------------------------- tables

def fmt(v, spec=".1f"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, tuple):
        return f"[{v[0]:+.1f}, {v[1]:+.1f}]"
    if isinstance(v, float):
        return f"{v:{spec}}"
    return str(v)


def p_fmt(p):
    return "–" if p is None else f"{p:.3g}"


def md_table(rows, columns, formats=None):
    formats = formats or {}
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join("---" if i < 2 else "---:" for i, _ in enumerate(columns)) + "|"]
    for r in rows:
        cells = []
        for c in columns:
            v = r.get(c)
            cells.append(formats[c](v) if c in formats else fmt(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


COMPARISON_COLUMNS = ["Comparison", "Scope", "Difference", "95% interval", "Better", "Worse", "Same", "p", "Holm p",
                      "Verdict"]
COMPARISON_FORMATS = {"Difference": lambda v: f"{v:+.1f}", "p": p_fmt, "Holm p": p_fmt}


def comparison_table(rows):
    return md_table(rows, COMPARISON_COLUMNS, COMPARISON_FORMATS)


def conditions_table(rows):
    cols = ["ID", "Condition", "Overall", "Without counting", "Debiased"] + list(TASK_NAMES.values()) + [
        "Parsed %", "Input tokens, mean", "Input tokens, median", "Reply tokens, median", "Reply tokens, p90",
        "At the limit %"]
    cols = [c for c in cols if any(c in r for r in rows)]
    return md_table(rows, cols, {c: (lambda v: fmt(v, ".0f")) for c in cols if "tokens" in c})


def type_table(runs):
    first = next(iter(runs.values()))
    rows = []
    for t in sorted(first["question_type"].unique()):
        m = first["question_type"] == t
        rows.append({"Question type": t, "n": int(m.sum()),
                     **{c: 100 * float(r.loc[m[m].index, "score"].mean()) for c, r in runs.items()}})
    return md_table(rows, ["Question type", "n"] + list(runs))


def dataset_table(runs):
    first = next(iter(runs.values()))
    rows = []
    for ds in sorted(first["dataset"].unique()):
        m = first["dataset"] == ds
        rows.append({"Dataset": ds, "n": int(m.sum()), **{c: macro(r, mask=m) for c, r in runs.items()}})
    return md_table(rows, ["Dataset", "n"] + list(runs))


def letters_table(runs):
    rows = [{"ID": c, **letters(r)} for c, r in runs.items()]
    return md_table(rows, ["ID", "A %", "B %", "C %", "D %", "right where truth B %", "right where truth not B %"])


def common_sections(runs, names, debiased):
    rows = [condition_row(c, names[c], r, debiased) for c, r in runs.items()]
    text = [f"Scores ×100 on each condition's {len(next(iter(runs.values())))} questions; overall: the mean of the "
            f"tasks present (relative direction's three types one task); debiased: test_debiased.parquet's questions.",
            "", conditions_table(rows), "", "Per question type:", "", type_table(runs), "",
            "Per dataset (the overall on each dataset's questions):", "", dataset_table(runs), "",
            "Multiple choice: the share of each letter answered, and the accuracy by truth:", "", letters_table(runs)]
    return rows, text


def cot_section(runs, conditions, sheet_runs=()):
    rows = []
    for c in conditions:
        r = {"ID": c, **loop_measures(runs[c])}
        if c in sheet_runs:
            r.update(reasoning_check(runs[c]))
        rows.append(r)
    cols = ["ID", "cut off", "cut off that loop %", "overall, cut off counted wrong", "names a sheet row %",
            "names a row or copies a number %"]
    return md_table(rows, [c for c in cols if any(c in r for r in rows)], {"cut off": str})


# ---------------------------------------------------------------------------- the experiments

def experiment_1(debiased):
    names = {"A": "video only", "B": "+ gold sheet, csv", "C": "+ gold sheet, markdown table", "D": "+ gold sheet, json",
             "E": "+ gold sheet, text"}
    runs = load({"A": "R1", "B": "R3", "C": "R6", "D": "R7", "E": "R8"})
    boot = Bootstrap(runs)
    rows, text = common_sections(runs, names, debiased)
    tokens = []
    for c in "BCDE":
        extra = runs[c]["n_prompt_tokens"] - runs["A"]["n_prompt_tokens"]
        tokens.append({"ID": c, "Format": names[c].split(", ")[1], "Sheet tokens, mean": float(extra.mean()),
                       "median": float(extra.median()), "max": float(extra.max())})
    primary = compare(runs, boot, [(c, "A") for c in "BCDE"])
    pairs = [(b, a) for i, a in enumerate("BCDE") for b in "BCDE"[i + 1:]]
    secondary = compare(runs, boot, pairs)
    primary_nc = compare(runs, boot, [(c, "A") for c in "BCDE"], "without counting", no_counting(runs["A"]))
    secondary_nc = compare(runs, boot, pairs, "without counting", no_counting(runs["A"]))
    gains = {c: r["Difference"] for c, r in zip("BCDE", primary)}
    best, worst = max(gains, key=gains.get), min(gains, key=gains.get)
    spread = gains[best] - gains[worst]
    text += ["", "Sheet tokens: n_prompt_tokens over video only's, per question (the sheet and its line break):", "",
             md_table(tokens, ["ID", "Format", "Sheet tokens, mean", "median", "max"],
                      {k: (lambda v: fmt(v, ".0f")) for k in ("Sheet tokens, mean", "median", "max")}),
             "", "Primary family (Holm over the four): each format − video only.", "", comparison_table(primary + primary_nc),
             "", "Secondary family (Holm over the six pairs of formats).", "", comparison_table(secondary + secondary_nc),
             "", f"Spread between the best and the worst format: {spread:+.1f} ({best} {gains[best]:+.1f}, {worst} "
             f"{gains[worst]:+.1f}); the best format's gain over A: {gains[best]:+.1f}. The hypothesis is proved wrong "
             f"if the spread is at least the gain: {'yes' if spread >= gains[best] else 'no'}."]
    return text, rows, primary + secondary + primary_nc + secondary_nc


def relation_errors(runs, relations_of, source):
    """For distance questions with a relation: abs distance, the stated distance against the truth (median relative
    error, MRA, share within 25%); rel distance, the stated closest object right."""
    a = runs["A"]
    abs_rows, rel_rows = [], []
    for q, r in a.iterrows():
        text = relations_of(q)
        if not text:
            continue
        if r["question_type"] == "object_abs_distance":
            m = re.search(r"Closest-point distance between the .+? and the .+?: ([\d.]+) m\.", text)
            if m:
                v, t = float(m.group(1)), float(r["ground_truth"])
                abs_rows.append((abs(v - t) / t, mean_relative_accuracy(v, t)))
        elif r["question_type"] == "object_rel_distance":
            m = re.search(r"Closest to the .+?: (.+?)\.$", text, re.M)
            if m and isinstance(r["options"], list):
                letter = {o.split(".", 1)[1].strip(): o.split(".", 1)[0].strip() for o in r["options"]}.get(m.group(1))
                rel_rows.append(letter == r["ground_truth"])
    row = {"Relations": source, "Abs. dist. with a distance": len(abs_rows),
           "median relative error": float(np.median([e for e, _ in abs_rows])) if abs_rows else None,
           "MRA of the stated distance": 100 * float(np.mean([s for _, s in abs_rows])) if abs_rows else None,
           "within 25 %": 100 * float(np.mean([e <= 0.25 for e, _ in abs_rows])) if abs_rows else None,
           "Rel. dist. with a closest object": len(rel_rows),
           "closest object right %": 100 * float(np.mean(rel_rows)) if rel_rows else None}
    return row


def experiment_3(debiased):
    names = {"A": "video only", "B": "+ pipeline sheet", "C": "+ pipeline sheet + relations",
             "D": "pipeline sheet only", "E": "pipeline sheet + relations only"}
    runs = load({"A": "R1", "B": "R9", "C": "R11", "D": "R12", "E": "R13"})
    boot = Bootstrap(runs)
    rows, text = common_sections(runs, names, debiased)
    first = compare(runs, boot, [("B", "A"), ("C", "B")])
    h1 = compare(runs, boot, [("C", "A")], "distance questions (H1)", DISTANCE, family=False)
    h2 = compare(runs, boot, [("C", "A")], "relative direction (H2)", ["object_rel_direction"], family=False)
    # H3, the full method: C's answers on the four types the sheet is meant for, A's elsewhere
    full = runs["A"].copy()
    use_c = full["task"].isin(FULL_METHOD)
    full.loc[use_c, "score"] = runs["C"].loc[use_c, "score"]
    runs_full = {**runs, "full": full}
    boot_full = Bootstrap(runs_full)
    better, worse, same = paired(runs["A"]["score"], full["score"])
    lo, hi, p_boot = boot_full.interval("A", "full")
    h3 = {"Comparison": "full method − A", "Scope": "overall (H3)", "Difference": macro(full) - macro(runs["A"]),
          "95% interval": (lo, hi), "Better": better, "Worse": worse, "Same": same, "p": p_boot}
    for r, p in zip([h2[0], h3], holm([h2[0]["p"], h3["p"]])):
        r["Holm p"] = p
        r["Verdict"] = verdict(r["Difference"], p, "task" if r is h2[0] else "overall")
    h1[0]["Holm p"] = h1[0]["p"]  # one primary test, no correction (prereg_batch2_A.md)
    h1[0]["Verdict"] = verdict(h1[0]["Difference"], h1[0]["p"], "task")
    second = compare(runs, boot, [("B", "D"), ("E", "C"), ("D", "A")])
    nc = compare(runs, boot, [("B", "A"), ("C", "B"), ("B", "D"), ("E", "C"), ("D", "A")], "without counting",
                 no_counting(runs["A"]), family=False)
    text += ["", "First family (Holm over B − A and C − B); H1 (C − A on the distance questions: one test, no "
             "correction) and H2 with H3 (Holm over the two), as prereg_batch2_A.md; H3's p is the two-sided bootstrap "
             "p.", "", comparison_table(first + h1 + h2 + [h3]),
             "", "Second family (Holm over B − D, E − C and D − A).", "", comparison_table(second),
             "", "Without counting (descriptive).", "", comparison_table(nc)]
    # the third family: pipeline − gold, against experiment 2's runs
    twins = {}
    for c, stem in GOLD_TWIN_FILES.items():
        path = GOLD_TWINS / f"{stem}.jsonl"
        if path.is_file():
            twins[c] = load_run(path, d.analysed_ids(), f"gold twin {c}")
    if len(twins) == 5:
        both = {**{c: r for c, r in runs.items()}, **{f"gold {c}": r for c, r in twins.items()}}
        boot_twins = Bootstrap(both)
        third = compare(both, boot_twins, [(c, f"gold {c}") for c in "BCDE"])
        per_type = []
        for t in sorted(runs["A"]["question_type"].unique()):
            m = runs["A"]["question_type"] == t
            per_type.append({"Question type": t, "n": int(m.sum()),
                             **{f"{c} − gold {c}": 100 * float(runs[c].loc[m, "score"].mean()
                                                               - twins[c].loc[m, "score"].mean()) for c in "BCDE"}})
        text += ["", "Third family (Holm over the four): pipeline − gold, against experiment 2's runs "
                 f"({rel(GOLD_TWINS)}, made at 0f7c5f2: another commit and environment, stated as a "
                 "caveat).", "", comparison_table(third), "", "Per question type:", "",
                 md_table(per_type, ["Question type", "n"] + [f"{c} − gold {c}" for c in "BCDE"],
                          {f"{c} − gold {c}": (lambda v: f"{v:+.1f}") for c in "BCDE"})]
    else:
        third = []
        text += ["", f"Third family not computed: experiment 2's runs are not all in {GOLD_TWINS}."]
    # which questions get relations, and how good the stated ones are
    pipe_rel = ss.relations_file(str(d.PIPE_ROOT))
    coverage = []
    for t in sorted(runs["A"]["question_type"].unique()):
        ids = runs["A"].index[runs["A"]["question_type"] == t]
        coverage.append({"Question type": t, "n": len(ids),
                         "pipeline_v4 %": 100 * float(np.mean([q in pipe_rel for q in ids])),
                         "gold %": 100 * float(np.mean([bool(ss.relations(q, d.GOLD_ROOT)) for q in ids]))})
    errors = [relation_errors(runs, lambda q: pipe_rel.get(q, ""), "pipeline_v4"),
              relation_errors(runs, lambda q: ss.relations(q, d.GOLD_ROOT), "gold")]
    text += ["", "Questions with relations, per question type:", "",
             md_table(coverage, ["Question type", "n", "pipeline_v4 %", "gold %"]), "",
             "The stated relations against VSI-Bench's answers (distance questions with a relation):", "",
             md_table(errors, list(errors[0]), {"median relative error": lambda v: fmt(v, ".3f")})]
    return text, rows, first + h1 + h2 + [h3] + second + nc + third


def number_answers(run, qs):
    return run.loc[qs, "prediction"].map(lambda p: final_number(str(p)))


def copied_numbers(answer_text, values):
    """A numeric answer, written with 2 or more decimals, equal to one of values at its precision
    (2026-11-20-camera/analysis_metres.copied)."""
    m = re.findall(r"-?\d+\.\d{2,}", str(answer_text).splitlines()[-1] if str(answer_text).strip() else "")
    if not m:
        return False
    a = m[-1]
    dec = min(len(a.split(".")[1]), ss.DECIMALS)
    return any(round(v, dec) == round(float(a), dec) for v in values)


def experiment_4(debiased):
    names = {"A": "video only", "B": "obj_csv", "C": "cam_csv", "D": "obj_text", "E": "cam_text", "F": "narrative"}
    runs = load({"A": "R1", "B": "R9", "C": "R14", "D": "R10", "E": "R15", "F": "R16"})
    boot = Bootstrap(runs)
    rows, text = common_sections(runs, names, debiased)
    for r, (c, run) in zip(rows, runs.items()):
        r["Direction and route"] = macro(run, DIR_ROUTE)
        r["Metric tasks"] = macro(run, METRIC)
    primary = [("C", "B"), ("E", "D"), ("F", "D")]
    secondary = [("F", "E")] + [(c, "A") for c in "BCDEF"]
    a = runs["A"]
    not_b = (a["ground_truth"] != "B") | ~a["question_type"].isin(MCA_QUESTION_TYPES)
    comps = (compare(runs, boot, primary) + compare(runs, boot, primary, "direction and route", DIR_ROUTE)
             + compare(runs, boot, primary, "direction and route, truth not B", DIR_ROUTE, not_b, family=False)
             + compare(runs, boot, secondary) + compare(runs, boot, secondary, "direction and route", DIR_ROUTE))
    mc = a.index[a["question_type"].isin(MCA_QUESTION_TYPES)]
    always = {x: 100 * float((a.loc[mc, "ground_truth"] == x).mean()) for x in "ABCD"}
    letter_rows = [{"ID": c, **letters(r)} for c, r in runs.items()]
    medians = []
    for t in ["object_counting", "object_abs_distance", "object_size_estimation", "room_size_estimation"]:
        qs = a.index[a["task"] == t]
        medians.append({"Task": TASK_NAMES[t], "true median": float(a.loc[qs, "ground_truth"].astype(float).median()),
                        **{c: float(np.nanmedian(number_answers(r, qs).astype(float))) for c, r in runs.items()}})
    copies = []
    numeric = a.index[a["question_type"].isin(NA_QUESTION_TYPES)]
    room_values, away_values = {}, {}
    for q in numeric:  # the numbers of the sheet's `room` rows, and the narrative's camera-to-object distances
        objects = ss.load_objects(q, "pipeline", d.PIPE_ROOT, vggt_root=d.VGGT_ROOT)
        room_values[q] = [float(o[k]) for o in objects if o["label"] == "room" for k in ss.POSITION + ss.EXTENT]
        walk = ss.render_sheet(q, "pipeline", "narrative", d.PIPE_ROOT, vggt_root=d.VGGT_ROOT, metric_scale="sheet")
        away_values[q] = [float(x) for x in re.findall(r"(\d+\.\d{3}) metres away", walk)]
    for c, r in runs.items():
        if c == "A":
            continue
        room = sum(copied_numbers(r.loc[q, "prediction"], room_values[q]) for q in numeric)
        away = sum(copied_numbers(r.loc[q, "prediction"], away_values[q]) for q in numeric) if c == "F" else None
        copies.append({"ID": c, "numeric answers": len(numeric), "equal to a room row's number": room,
                       "equal to a camera-to-object distance": away})
    text += ["", "Groups: direction and route (the mean of relative direction and route planning) and the metric tasks "
             "(absolute distance, object size, room size):", "",
             md_table(rows, ["ID", "Condition", "Overall", "Direction and route", "Metric tasks"]),
             "", "Primary family (C − B, E − D, F − D) and secondary family (F − E and every condition − A), Holm within "
             "each family and score; the primary's direction-and-route gains also where the truth is not B "
             "(descriptive).", "", comparison_table(comps),
             "", f"Multiple choice by letter (always answering one letter would score: "
             + ", ".join(f"{x} {v:.1f}" for x, v in always.items()) + "):", "",
             md_table(letter_rows, ["ID", "A %", "B %", "C %", "D %", "right where truth B %",
                                    "right where truth not B %"]),
             "", "The median numeric answer per numeric task, against the true median:", "",
             md_table(medians, ["Task", "true median"] + list(runs)),
             "", "Numeric answers (2 or more decimals) equal to a number the sheet states:", "",
             md_table(copies, ["ID", "numeric answers", "equal to a room row's number",
                               "equal to a camera-to-object distance"])]
    return text, rows, comps


def experiment_5(debiased, out_dir):
    names = {"A": "video only, direct", "B": "video only, CoT", "C": "+ gold sheet, direct", "D": "+ gold sheet, CoT",
             "E": "+ gold sheet + relations, direct", "F1": "+ gold sheet, concise CoT (computing questions)"}
    runs = load({"A": "R1", "B": "R2", "C": "R3", "D": "R4", "E": "R5"})
    f1 = load({"F1": "R17"})["F1"]
    boot = Bootstrap(runs)
    rows, text = common_sections(runs, {c: names[c] for c in runs}, debiased)
    family = compare(runs, boot, [("D", "C"), ("B", "A"), ("E", "D")])
    descriptive = compare(runs, boot, [("E", "C")], family=False)
    # (D - C) - (B - A): the per-question contrast, its sign test and bootstrap interval
    contrast = (runs["D"]["score"] - runs["C"]["score"]) - (runs["B"]["score"] - runs["A"]["score"])
    lo, hi, _ = boot.interval(None, None, weights={"D": 1, "C": -1, "B": -1, "A": 1})
    diff = (macro(runs["D"]) - macro(runs["C"])) - (macro(runs["B"]) - macro(runs["A"]))
    interaction = {"Comparison": "(D − C) − (B − A)", "Scope": "overall", "Difference": diff, "95% interval": (lo, hi),
                   "Better": int((contrast > 0).sum()), "Worse": int((contrast < 0).sum()),
                   "Same": int((contrast == 0).sum()), "p": sign_test(int((contrast > 0).sum()),
                                                                     int((contrast < 0).sum()))}
    nc = compare(runs, boot, [("D", "C"), ("B", "A"), ("E", "D"), ("E", "C")], "without counting",
                 no_counting(runs["A"]), family=False)
    comp = compare(runs, boot, [("D", "C"), ("B", "A"), ("E", "D"), ("E", "C")], "computing", COMPUTING, family=False)
    text += ["", "One family (Holm over D − C, the primary comparison, B − A and E − D); descriptive: E − C and "
             "(D − C) − (B − A); each also without counting and on the computing tasks (descriptive).", "",
             comparison_table(family + descriptive + [interaction] + nc + comp),
             "", "CoT runs: cut-off replies, those that loop, the overall with cut-off replies counted wrong, and the "
             "reasoning check (gold-sheet runs):", "", cot_section({**runs, "F1": f1}, ["B", "D", "F1"], {"D", "F1"})]
    # F1 on the analysed computing questions (computing_ids.txt), with A, C, D and E on the same questions
    ids = list(f1.index)
    sub = {c: runs[c].loc[ids] for c in "ACDE"}
    sub["F1"] = f1
    boot_f1 = Bootstrap(sub)
    f1_primary = compare(sub, boot_f1, [("F1", "D")], "computing", COMPUTING, family=False)
    f1_primary[0]["Holm p"] = f1_primary[0]["p"]
    f1_primary[0]["Verdict"] = verdict(f1_primary[0]["Difference"], f1_primary[0]["p"], "computing")
    f1_family = compare(sub, boot_f1, [("F1", "C"), ("F1", "E"), ("F1", "A")], "computing", COMPUTING)
    per_task = []
    for t in COMPUTING:
        per_task += compare(sub, boot_f1, [("F1", "D"), ("F1", "C"), ("F1", "E"), ("F1", "A")], TASK_NAMES[t], [t],
                            family=False)
    f1_rows = [{"ID": c, "Computing": macro(r, COMPUTING), **{TASK_NAMES[t]: v for t, v in task_scores(r).items()},
                "Parsed %": 100 * parse_rate(r.reset_index()), "Reply tokens, median": float(r["n_new_tokens"].median()),
                "Reply tokens, p90": float(r["n_new_tokens"].quantile(0.9)),
                "At the limit %": 100 * float((r["n_new_tokens"] >= LIMIT).mean())} for c, r in sub.items()]
    text += ["", f"Concise CoT (F1) on the {len(ids)} computing questions, with A, C, D and E on the same questions "
             "(the computing score: the mean of the three tasks):", "",
             md_table(f1_rows, ["ID", "Computing", "Abs. dist.", "Rel. dist.", "Obj. size", "Parsed %",
                                "Reply tokens, median", "Reply tokens, p90", "At the limit %"],
                      {k: (lambda v: fmt(v, ".0f")) for k in ("Reply tokens, median", "Reply tokens, p90")}),
             "", "F1 − D (primary, one test) and one family (Holm over F1 − C, F1 − E, F1 − A), on the computing "
             "score; then per task (descriptive).", "", comparison_table(f1_primary + f1_family + per_task)]
    # errors.csv (the concise-math-cot flags) and the 20 wrong D answers to label by hand
    cm = load_module("concise_math_cot_analysis", d.REPO / "experiments/2026-11-25-concise-math-cot/analysis.py")
    errors = cm.error_rows({"D": sub["D"], "F1": f1}, d.GOLD_ROOT, ("D", "F1"))
    errors.to_csv(out_dir / "5_errors.csv", index=False)
    mt = load_module("structured_cot_make_table", d.REPO / "experiments/2026-11-19-structured-cot/make_table.py")
    sample, n_wrong = mt.wrong_sample(runs["D"])
    mt.write_sample(sample, n_wrong, Path(d.GOLD_ROOT), out_dir / "5_reasoning_sample.md",
                    out_dir / "5_reasoning_labels.csv")
    labels = out_dir / "5_reasoning_labels.csv"
    if not labels.exists():
        pd.DataFrame({"id": sample.index, "label": "", "notes": ""}).to_csv(labels, index=False)
    text += ["", f"errors.csv: {rel(out_dir / '5_errors.csv')} (one row per D and F1 reply on the "
             f"computing questions). Reasoning check by hand: {len(sample)} of the {n_wrong} wrong D answers on the "
             f"computing tasks (seed 0) in 5_reasoning_sample.md, to label in 5_reasoning_labels.csv with one of: "
             + "; ".join(mt.LABELS) + "."]
    return text, rows + f1_rows, family + descriptive + [interaction] + nc + comp + f1_primary + f1_family + per_task


def experiment_6(debiased):
    names = {"S2D": "Qwen3.5-2B", "S4D": "Qwen3.5-4B", "S9D": "Qwen3.5-9B"}
    runs = load({"S2D": "R3", "S4D": "R20", "S9D": "R22"})
    boot = Bootstrap(runs)
    rows, text = common_sections(runs, names, debiased)
    pairs = [("S4D", "S2D"), ("S9D", "S4D"), ("S9D", "S2D")]
    comps = (compare(runs, boot, pairs) + compare(runs, boot, pairs, "without counting", no_counting(runs["S2D"]),
                                                  family=False)
             + compare(runs, boot, pairs, "computing", COMPUTING, family=False))
    events = d.read_jsonl(d.OUT / "run_log.jsonl") if (d.OUT / "run_log.jsonl").is_file() else []
    cost = []
    for c, r in {"S2D": "R3", "S4D": "R20", "S9D": "R22"}.items():
        done = [e for e in events if e.get("run") == r and e.get("event") == "done"]
        cost.append({"ID": c, "GPU": ", ".join(sorted({str(e.get("gpu")) for e in done})) or "–",
                     "minutes": sum(e["seconds"] for e in done) / 60 if done else None,
                     "peak GPU memory, GB": max((e["peak_gpu_gb"] or 0) for e in done) if done else None})
    text += ["", "One family (Holm over the three sizes' differences); without counting and on the computing tasks "
             "(descriptive).", "", comparison_table(comps), "", "Measured cost (run_log.jsonl):", "",
             md_table(cost, ["ID", "GPU", "minutes", "peak GPU memory, GB"])]
    return text, rows, comps


EXPERIMENTS = {"1": experiment_1, "3": experiment_3, "4": experiment_4, "5": experiment_5, "6": experiment_6}


def excluded_sentence():
    """The Results blocks' note on the questions left out (README.md 2.3)."""
    return (f"on the {len(d.analysed_ids()):,} analysed questions: the {len(d.excluded_ids())} questions of "
            f"{', '.join(d.excluded_scenes())} are left out (no pipeline_v4 sheets; README.md 2.3).")


def write_experiment_file(experiment, block):
    path = HERE / d.EXPERIMENTS[experiment]["file"]
    text = path.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{path} has no {START} / {END} markers: paste the block by hand")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(head + START + "\n" + block + "\n" + END + tail)
    print(f"wrote the Results block into {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--write-file", action="store_true", help="also replace the experiment file's make_table block")
    args = ap.parse_args()
    out_dir = d.OUT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    debiased = debiased_ids()
    fn = EXPERIMENTS[args.experiment]
    text, rows, comps = fn(debiased, out_dir) if args.experiment == "5" else fn(debiased)
    e = d.EXPERIMENTS[args.experiment]
    block = "\n".join([f"Written by `analysis.py {args.experiment}` from {rel(d.OUT)} "
                       f"(runs {', '.join(e['runs'])}), {excluded_sentence()}", ""] + text)
    (out_dir / f"{args.experiment}.md").write_text(f"# Experiment {args.experiment}: {e['name']}\n\n" + block + "\n")
    pd.DataFrame(rows).to_csv(out_dir / f"{args.experiment}_conditions.csv", index=False)
    pd.DataFrame(comps).to_csv(out_dir / f"{args.experiment}_comparisons.csv", index=False)
    print(block)
    print(f"\nwrote {out_dir / (args.experiment + '.md')}")
    if args.write_file:
        write_experiment_file(args.experiment, block)


if __name__ == "__main__":
    main()
