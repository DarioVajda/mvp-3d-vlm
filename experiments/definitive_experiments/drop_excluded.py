"""Take the excluded scenes' questions (README.md 2.3, excluded_scenes.json) out of the runs made before the exclusion,
then recalculate every analysis whose runs are complete.

  PYTHONPATH=src python experiments/definitive_experiments/drop_excluded.py              # files, then analyses
  ... drop_excluded.py --dry-run         # only say what would change
  ... drop_excluded.py --no-analysis     # only the files
  ... drop_excluded.py --write-file      # also put each Results block into its experiment file

The runs: every run of definitive.RUNS in DEF_OUT (results/zeroshot/vsibench/definitive), and experiment 2's five runs in
DEF_GOLD_TWINS (results/zeroshot/vsibench/gold_sheet_relations_full; experiment 3's gold twins). For each prediction
file that answers an excluded question:

  - the excluded questions' lines move, byte for byte, to <its folder>/excluded/<its name> (kept, never deleted);
  - the file keeps every other line byte for byte and in its order (written to a temporary file, read back and checked
    by SHA-256, then moved into place);
  - <name>_summary.json gets the eval's scores on the questions left (mvp.benchmarks.vsibench.summarize, as the eval
    computes them), their number "n", and "excluded": the scenes, the questions taken out and the scores before.

A run whose lock is held (being made) is left alone: run the script again once it is done. Running it again changes
nothing. Then the analyses, each only if all its runs answer exactly their questions:

  experiments 1, 3, 4, 5, 6   analysis.py <n>: results/zeroshot/vsibench/definitive/analysis/<n>.md and its CSVs
  experiment 2                experiments/2026-11-19-gold-sheet-relations/make_table.py on the analysed questions:
                              analysis/2.md and analysis/2_results.csv. Its README and results.csv, the record of the
                              analysis on all 5,130 questions, are not touched
  experiment 7                nothing, if its statistics cover exactly the analysed questions (pipeline_v4's root holds
                              no other); otherwise it says to build pipeline_v4 again and rerun it (README.md 6.9)
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import definitive as d  # noqa: E402

START, END = "<!-- make_table:start -->", "<!-- make_table:end -->"
ARCHIVE = "excluded"  # the folder, next to each run's file, that keeps the lines taken out


def log(message):
    d.log(message)


# ---------------------------------------------------------------------------- files

def parse(path):
    """[(line bytes, id, record)] of a prediction file. Stops on a line that is not whole JSON: a run being written,
    or cut off by a kill (definitive.py run moves such a last line aside)."""
    out = []
    for i, line in enumerate(Path(path).read_bytes().split(b"\n")):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            out.append((line, int(record["id"]), record))
        except (ValueError, KeyError, TypeError):
            raise SystemExit(f"{path}: line {i + 1} is not a whole prediction; if its run was stopped, "
                             f"`definitive.py run` moves a cut-off last line aside first. Nothing was changed")
    return out


def write_verified(path, data):
    """Write data to path through a temporary file, read back and checked by SHA-256 before it replaces path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".drop-tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
        tmp.unlink()
        raise SystemExit(f"{tmp}: the bytes read back differ from those written; {path} is unchanged. Check the "
                         f"machine's memory and run the script again")
    os.replace(tmp, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
        raise SystemExit(f"{path}: the file read back differs from the one written; restore it from git")


def joined(lines):
    return b"".join(line + b"\n" for line in lines)


def summary_path(path):
    return Path(path).with_name(Path(path).stem + "_summary.json")


def new_summary(old, kept, removed, scenes, archive):
    """The eval's summary on the kept records: the old one's settings, the new scores and n, and what was removed."""
    import pandas as pd
    from mvp.benchmarks.vsibench import summarize
    scores = summarize(pd.DataFrame(kept))
    before = old.get("excluded", {}).get("before") or {**summarize(pd.DataFrame(kept + removed)),
                                                         "n": len(kept) + len(removed)}
    taken = sorted(set(old.get("excluded", {}).get("questions", [])) | {int(r["id"]) for r in removed})
    out = {k: scores.get(k, v) for k, v in old.items() if k != "excluded"}
    out.update({k: v for k, v in scores.items() if k not in out})
    out["n"] = len(kept)
    out["excluded"] = {"scenes": scenes, "questions": taken, "moved_to": f"{ARCHIVE}/{archive.name}",
                       "note": "the questions of the scenes left out of every experiment (README.md 2.3), taken out "
                               "by drop_excluded.py after the run; the scores above are on the questions left",
                       "before": before}
    return out


def drop(path, excluded, scenes, dry_run=False):
    """Take the excluded questions out of one prediction file and its summary. Returns a report dict."""
    path = Path(path)
    rows = parse(path)
    removed = [r for r in rows if r[1] in excluded]
    kept = [r for r in rows if r[1] not in excluded]
    archive = path.parent / ARCHIVE / path.name
    report = {"file": path, "before": len(rows), "removed": len(removed), "after": len(kept), "summary": None}
    spath = summary_path(path)
    old = json.loads(spath.read_text()) if spath.is_file() else None
    stale = old is not None and old.get("n") != len(kept) and archive.is_file() and not removed
    if not removed and not stale:
        return report
    if dry_run:
        report["summary"] = "would be recalculated" if old is not None else None
        return report
    if removed:
        # the lines taken out, kept next to the run: added to what an earlier pass moved, never replacing it
        earlier = parse(archive) if archive.is_file() else []
        have = {q: line for line, q, _ in earlier}
        for line, q, _ in removed:
            if q in have and have[q] != line:
                raise SystemExit(f"{archive} already holds another answer to question {q}: stop and report")
        new = [line for line, q, _ in removed if q not in have]
        write_verified(archive, joined([line for line, _, _ in earlier] + new))
        write_verified(path, joined([line for line, _, _ in kept]))
    if old is not None:
        gone = [rec for _, _, rec in parse(archive)]  # every answer taken out, by this pass or an earlier one
        summary = new_summary(old, [rec for _, _, rec in kept], gone, scenes, archive)
        write_verified(spath, (json.dumps(summary, indent=1) + "\n").encode())
        report["summary"] = (old.get("overall"), summary["overall"])
    return report


# ---------------------------------------------------------------------------- the runs

def prediction_files():
    """[(label, path, definitive.Run or None)]: the shared runs in DEF_OUT, then experiment 2's in DEF_GOLD_TWINS."""
    files = [(run.name, run.out(), run) for run in d.RUNS.values()]
    files += [(f"exp. 2 {c}", d.GOLD_TWINS / f"{stem}.jsonl", None) for c, stem in d.GOLD_TWIN_FILES.items()]
    return files


def drop_all(dry_run=False):
    excluded, scenes = set(d.excluded_ids()), sorted(d.excluded_scenes())
    log(f"the excluded scenes {', '.join(scenes)}: {len(excluded)} questions (README.md 2.3, "
        f"{d.EXCLUDED_SCENES.name})" + (" -- dry run, nothing is written" if dry_run else ""))
    reports = []
    for label, path, run in prediction_files():
        if not path.is_file():
            continue
        if run is not None and d.lock_path(run).is_dir():
            log(f"{label}: being made ({d.lock_path(run)} is held): left alone, run this again once it is done")
            reports.append({"file": path, "skipped": True})
            continue
        report = drop(path, excluded, scenes, dry_run)
        reports.append(report)
        if report["removed"] or report["summary"]:
            change = ""
            if isinstance(report["summary"], tuple):
                before, after = report["summary"]
                change = f"; overall {before:.2f} -> {after:.2f}" if before is not None else f"; overall {after:.2f}"
            elif report["summary"]:
                change = f"; summary {report['summary']}"
            log(f"{label}: {report['before']} answers, {report['removed']} excluded "
                f"{'would move' if dry_run else 'moved'} to {ARCHIVE}/, {report['after']} left{change}")
            if run is not None and not dry_run and report["removed"]:
                d.log_event({"event": "excluded", "run": run.name, "tag": run.tag, "removed": report["removed"],
                             "answered_after": report["after"], "scenes": scenes})
        else:
            log(f"{label}: {report['after']} answers, none excluded")
    return reports


def complete(path, expected):
    have, twice = d.answered(path)
    return path.is_file() and have == set(expected) and not twice


# ---------------------------------------------------------------------------- the analyses

def run_script(cmd, what):
    log(f"{what}: $ {' '.join(str(c) for c in cmd)}")
    status = subprocess.run([str(c) for c in cmd], cwd=d.REPO, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": str(d.REPO / "src")})
    if status.returncode:
        print((status.stdout + status.stderr)[-3000:])
        log(f"{what}: FAILED ({status.returncode})")
        return False
    for line in (status.stdout.strip().splitlines() or [""])[-2:]:
        log(f"{what}: {line}")
    return True


def replace_block(path, block):
    """Put block between the make_table markers of path."""
    text = Path(path).read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{path} has no {START} / {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    Path(path).write_text(head + START + "\n" + block + "\n" + END + tail)


def experiment_2(out_dir, write_file):
    """make_table.py on experiment 2's runs, on the analysed questions, into analysis/2.md and 2_results.csv."""
    problems = d.twin_problems()
    if problems:
        log("experiment 2: not recalculated: " + "; ".join(problems[:3]))
        return None
    problems = d.check_gold_root()  # its relations break-down reads the gold sheets (built here if missing)
    if problems:
        log("experiment 2: not recalculated, the gold sheets: " + "; ".join(problems))
        return False
    md = out_dir / "2.md"
    if not md.is_file() or START not in md.read_text():
        twins = d.GOLD_TWINS.relative_to(d.REPO) if d.GOLD_TWINS.is_relative_to(d.REPO) else d.GOLD_TWINS
        md.write_text("# Experiment 2: gold sheet and relations, on the analysed questions\n\n"
                      f"Its five runs (`{twins}`) without the excluded scenes' questions (README.md 2.3), analysed by "
                      "its own `make_table.py`. The analysis on all 5,130 questions stays in its README and "
                      f"results.csv.\n\n{START}\n{END}\n")
    ok = run_script([sys.executable, d.GOLD_DIR / "make_table.py", "--results", d.GOLD_TWINS, "--ids", d.ANALYSED_IDS,
                     "--sheets-root", d.GOLD_ROOT, "--readme", md, "--csv", out_dir / "2_results.csv"],
                    "experiment 2")
    if ok and write_file:
        block = md.read_text().split(START, 1)[1].split(END, 1)[0].strip("\n")
        replace_block(HERE / "2_gold_sheet_relations.md", block)
        log(f"experiment 2: wrote the Results block into {HERE / '2_gold_sheet_relations.md'}")
    return ok


def experiment_7():
    """Experiment 7 reads pipeline_v4's root, which holds the analysed questions only: nothing to take out, but its
    statistics must cover exactly those questions (a root built before 2026-11-29 lacks scannetpp/7831862f02)."""
    path = d.OUT / "sheet_statistics" / "questions.csv"
    if not path.is_file():
        log("experiment 7: no statistics yet (run_7_sheet_statistics.sh)")
        return None
    with open(path, newline="") as f:
        ids = {int(r["id"]) for r in csv.DictReader(f)}
    analysed = set(d.analysed_ids())
    if ids != analysed:
        log(f"experiment 7: its statistics cover {len(ids)} questions, {len(analysed - ids)} analysed ones missing and "
            f"{len(ids - analysed)} not analysed: build pipeline_v4 again and run run_7_sheet_statistics.sh "
            f"(README.md 6.9)")
        return "to redo"
    log(f"experiment 7: its statistics cover exactly the {len(ids)} analysed questions: nothing to recalculate")
    return True


def analyses(write_file):
    out_dir = d.OUT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for n in ("1", "3", "4", "5", "6"):
        runs = [d.RUNS[r] for r in d.EXPERIMENTS[n]["runs"]]
        missing = [r.name for r in runs if not complete(r.out(), r.expected_ids())]
        if missing:
            log(f"experiment {n}: not all its runs are complete ({', '.join(missing)}): no analysis yet")
            results[n] = None
            continue
        results[n] = run_script([sys.executable, HERE / "analysis.py", n] + (["--write-file"] if write_file else []),
                                f"experiment {n}")
    results["2"] = experiment_2(out_dir, write_file)
    results["7"] = experiment_7()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="say what would change, write nothing")
    ap.add_argument("--no-analysis", action="store_true", help="only take the questions out of the files")
    ap.add_argument("--write-file", action="store_true", help="also put each Results block into its experiment file")
    args = ap.parse_args()
    if str(d.REPO / "src") not in sys.path:
        sys.path.insert(0, str(d.REPO / "src"))
    reports = drop_all(args.dry_run)
    wrong = []
    for label, path, run in prediction_files():
        expected = set(run.expected_ids() if run else d.analysed_ids())
        have, twice = d.answered(path) if path.is_file() else (set(), 0)
        if (have - expected) and not args.dry_run and not any(r.get("skipped") for r in reports if r["file"] == path):
            wrong.append(f"{label}: {len(have - expected)} answers to questions that are not its own ({path})")
    if wrong:
        for w in wrong:
            print("FAIL:", w)
        raise SystemExit("answers to other questions than the analysed ones remain: stop and report")
    if args.dry_run or args.no_analysis:
        return
    results = analyses(args.write_file)
    failed = [n for n, ok in results.items() if ok is False]
    redo = [n for n, ok in results.items() if ok == "to redo"]
    done = [n for n, ok in results.items() if ok is True]
    log(f"analyses recalculated: {', '.join(sorted(done)) or 'none'}"
        + (f"; to run again (README.md 6.9): experiment {', '.join(sorted(redo))}" if redo else "")
        + (f"; FAILED: {', '.join(sorted(failed))}" if failed else ""))
    if failed or redo:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
