"""Tables of the forward-only study, from the records of fusion_conditions.py. Login node, no model.

  Test 1  accuracy of every model on the sampled questions (clean), and the paired differences between models:
          questions that only one of the two models answers correctly, and the accuracy difference
  Test 2  per geometry model and condition: the change of the margin against the clean run, m_condition - m_clean
          (signed, not normalised), and the answers that change from correct to wrong and from wrong to correct
  Test 3  the anchor/facing swap pairs (pairs.json): the share of pairs with both questions answered correctly.
          Pairs with an entry in the column "exclude" of the pair sheet (--sheet, default pairs_sheet.csv) are left
          out; --all-pairs ignores the column, which reproduces the table of all pairs from a reviewed sheet.
          Aligned pairs: when the records of fusion_conditions.py --set aligned exist, every one of them is checked
          against pairs_aligned.json (prompt hash, options as presented, correct letter, letter -> direction mapping,
          same video, frames and number of input tokens as the printed question). Only if all of them pass, the pairs
          marked for option reordering are admitted: the sheet pairs_sheet_aligned_v1.csv is written with their mark
          cleared, and the table of all pairs with a common option order is reported next to the table as printed.
  Checks  clean and off against the phase 1 records (patch_tokens.py), and the picks against the benchmark predictions
          of the evaluation (generate) of the same checkpoint

Intervals: 95% percentile bootstrap over videos (--draws resamples of the videos with replacement, seed 0), since the
questions about one video are not independent.

The report records how it was made under "provenance": the command, the commit, and the SHA-256 of this script, of
the fixed inputs (donors, pairs, pair sheet), of the manifest that the job wrote before it ran (manifest/) and of
every record file read. Two reports are the same analysis of the same records when these agree.

  python -m mvp.mechanistic_interpretability.behaviour.fusion_report --out results/explainability/forward_conditions
  python -m mvp.mechanistic_interpretability.behaviour.fusion_report --sheet pairs_sheet_reviewed.csv --report report_reviewed.json     # after the review
  python -m mvp.mechanistic_interpretability.behaviour.fusion_report --runs 2B_v10_xa3_qknu_s1 2B_v9_fmix_additive_s1 2B_v9_fmix_lora_s1 --report report_s1.json
"""
import argparse, csv, glob, hashlib, json, os, re, subprocess, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT

MODELS = {"2B_v10_xa3_qknu": "SpaceTime-VLM", "2B_v9_fmix_additive": "additive", "2B_v9_fmix_lora": "LoRA-only"}
DEFAULT = [f"{m}_s0" for m in MODELS]
DONORS = ["donor1", "donor2", "donor3"]


class Names:
    """Model name of a run directory <model>_s<training seed>; the seed is shown when it is not 0."""
    def get(self, run, default=None):
        mt = re.fullmatch(r"(.+)_s(\d+)", run)
        if not mt or mt.group(1) not in MODELS:
            return default
        return MODELS[mt.group(1)] + ("" if mt.group(2) == "0" else f" (seed {mt.group(2)})")


NAMES = Names()


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(out, run, kind):
    """{question id: record} of one run and question set ("sample" or "partners")."""
    recs = [json.loads(l) for f in sorted(glob.glob(f"{out}/{run}/{kind}_shard*.jsonl")) for l in open(f)]
    assert len({r["id"] for r in recs}) == len(recs), f"{run} {kind}: a question twice"
    return {r["id"]: r for r in recs}


def bootstrap(videos, stat, draws, seed=0):
    """95% percentile interval of stat(indices of the questions) when the videos are resampled with replacement."""
    by_video = {}
    for i, v in enumerate(videos):
        by_video.setdefault(v, []).append(i)
    groups = [np.array(g) for g in by_video.values()]
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])) for _ in range(draws)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def correct(rec, cond="clean"):
    return rec["runs"][cond]["pick"] == rec["gt"]


def aligned_pairs(args, out, pairs, S, P, A):
    """Test 3 on all pairs with a common option order. Question 1 of a pair is always as printed. Question 2 is as
    printed where the benchmark already prints the option list of question 1, and otherwise the record of the rerun
    with that option list (--set aligned). The rerun records are validated first; a failed validation leaves the
    marked pairs excluded and is reported."""
    man = json.load(open(f"{out}/{args.aligned}"))
    raw = open(f"{ROOT}/{man['sheet']}", "rb").read()
    assert hashlib.sha256(raw).hexdigest() == man["sheet_sha256"], f"{man['sheet']} is not the sheet that {args.aligned} was made from"
    sheet = {int(r["pair"]): r for r in csv.DictReader(raw.decode("utf-8").splitlines())}
    assert [(int(r["id_1"]), int(r["id_2"])) for r in sheet.values()] == pairs
    rerun = {e["pair"]: e for e in man["rerun"]}
    assert len(rerun) + len(man["as_printed"]) == len(pairs) == man["pairs"]
    assert sorted(rerun) == sorted(k for k, r in sheet.items() if r["exclude"].strip()), "the marked pairs are not the pairs to rerun"
    letter = lambda option: option.strip()[0]
    direction = lambda options: {letter(o): o.strip()[1:].lstrip(". ").strip().lower() for o in options}
    res = {"manifest": args.aligned, "reviewed_sheet": man["sheet"], "pairs": len(pairs), "rerun": len(rerun), "as_printed": len(man["as_printed"]),
           "validation": {}, "models": {}, "paired": {}, "against_printed": {}}
    print(f"\nTest 3 with a common option order. {len(pairs)} pairs: {len(man['as_printed'])} as printed, {len(rerun)} with question 2 rerun")

    # -------- validation of the rerun records: prompt provenance and letter -> direction mapping
    for run in A:
        rec, bad = {**S[run], **P.get(run, {})}, []
        for k, e in rerun.items():
            a, row = A[run].get(e["id"]), sheet[k]
            q1, q2 = rec.get(e["id_1"]), rec.get(e["id"])
            l2d = e["letter_to_direction"]
            checks = {
                "record": a is not None and q1 is not None and q2 is not None,
                "prompt_sha256": a is not None and a.get("prompt_sha256") == e["prompt_sha256"] != e["prompt_sha256_printed"],
                "options_as_presented": a is not None and a.get("options") == e["options"] and direction(e["options"]) == l2d,
                "options_of_question_1": " | ".join(e["options"]) == row["options_1"] and " | ".join(e["options_printed"]) == row["options_2"],
                "correct_letter": a is not None and a["gt"] == e["ground_truth"] and l2d[e["ground_truth"]] == e["direction"]
                                  and direction(e["options_printed"])[e["gt_printed"]] == e["direction"] and row["answer_2"].split(". ", 1)[1].strip().lower() == e["direction"],
                "letters_scored": a is not None and sorted(a["runs"]["clean"]["logits"]) == sorted(l2d),
                "question_1": q1 is not None and q1["gt"] == letter(row["answer_1"]) and l2d[q1["gt"]] != e["direction"],
                "printed_question_2": q2 is not None and q2["gt"] == e["gt_printed"],
                "same_inputs": a is not None and q2 is not None and all(a[f] == q2[f] for f in ("video", "frame_indices", "n_input_tokens")),
                "pair_number": a is not None and a.get("pair") == k}
            bad += [(k, name) for name, ok in checks.items() if not ok]
        res["validation"][run] = {"records": len(A[run]), "expected": len(rerun), "failed": [list(b) for b in bad]}
        print(f"  {NAMES.get(run, run):14s} validation of {len(A[run])}/{len(rerun)} rerun records: " + ("all checks pass" if not bad else f"FAILED {bad[:8]}"))
    res["admitted"] = sorted(A) == sorted(S) and all(not v["failed"] and v["records"] == v["expected"] for v in res["validation"].values())
    if not res["admitted"]:
        print("  the marked pairs stay excluded: not every model has validated records")
        return res

    # -------- the sheet with the marks cleared, the same file for every model and seed
    fields = list(next(iter(sheet.values()))) + ["options_2_printed", "answer_2_printed", "aligned_prompt_sha256"]
    path = f"{out}/{args.aligned_sheet}"
    rows = []
    # the note keeps the wording of the frozen v1 sheets, written when this script was src/mvp/explain/forward_report.py
    for k, r in sheet.items():
        e = rerun.get(k)
        rows.append({**r, "options_2_printed": r["options_2"], "answer_2_printed": r["answer_2"], "aligned_prompt_sha256": e["prompt_sha256"] if e else ""}
                    if not e else
                    {**r, "exclude": "", "note": "Question 2 presented with the option list of question 1; correct letter remapped by direction (pairs_aligned.json). "
                                                 "Rerun records validated (forward_report.py).",
                     "options_2": " | ".join(e["options"]), "answer_2": f"{e['ground_truth']}. {e['direction']}",
                     "options_2_printed": r["options_2"], "answer_2_printed": r["answer_2"], "aligned_prompt_sha256": e["prompt_sha256"]})
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    assert all(r["options_1"] == r["options_2"] and not r["exclude"].strip() for r in rows), "the aligned sheet is not consistent"
    if os.path.exists(path):
        assert open(path, newline="").read() == buf.getvalue(), f"{path} exists with other content: a changed sheet needs a new version name"
    else:
        open(path, "w", newline="").write(buf.getvalue())
    res["aligned_sheet"] = args.aligned_sheet

    # -------- the table
    diff = np.array([sheet[k]["difficulty"] for k in sheet])
    both_by_run = {}
    for run in A:
        rec = {**S[run], **P.get(run, {})}
        second = lambda k, p: A[run][p[1]] if k in rerun else rec[p[1]]
        a = np.array([correct(rec[p[0]]) for p in pairs])
        b = np.array([correct(second(k, p)) for k, p in zip(sheet, pairs)])
        b0 = np.array([correct(rec[p[1]]) for p in pairs])
        pv = [rec[p[0]]["video"] for p in pairs]
        both, both0 = a & b, a & b0
        ci = bootstrap(pv, lambda ix: both[ix].mean(), args.draws)
        # the 80 reruns: does the model point to the same direction when only the order of the options changes?
        kept_dir = sum(direction(e["options_printed"])[rec[e["id"]]["runs"]["clean"]["pick"]] == e["letter_to_direction"][A[run][e["id"]]["runs"]["clean"]["pick"]]
                       for e in rerun.values())
        r2 = np.array([k in rerun for k in sheet])
        row = {"both_correct": int(both.sum()), "one_correct": int((a ^ b).sum()), "none_correct": int((~a & ~b).sum()),
               "share_both": float(both.mean()), "ci95": ci, "question_accuracy": float(np.concatenate([a, b]).mean()),
               "same_letter": int(sum(rec[p[0]]["runs"]["clean"]["pick"] == second(k, p)["runs"]["clean"]["pick"] for k, p in zip(sheet, pairs))),
               "by_difficulty": {d: {"pairs": int((diff == d).sum()), "both_correct": int(both[diff == d].sum())} for d in ("easy", "medium", "hard")},
               "question_2_of_reruns": {"correct_printed": int(b0[r2].sum()), "correct_aligned": int(b[r2].sum()),
                                        "correct_to_wrong": int((b0 & ~b)[r2].sum()), "wrong_to_correct": int((~b0 & b)[r2].sum()),
                                        "same_direction_picked": int(kept_dir), "of": int(r2.sum())}}
        res["models"][run] = row
        both_by_run[run] = (both, pv)
        d = both.astype(float) - both0
        res["against_printed"][run] = {"both_correct_printed": int(both0.sum()), "difference": float(d.mean()),
                                       "ci95": bootstrap(pv, lambda ix: d[ix].mean(), args.draws),
                                       "gained": int((both & ~both0).sum()), "lost": int((~both & both0).sum())}
        q, ap = row["question_2_of_reruns"], res["against_printed"][run]
        print(f"  {NAMES.get(run, run):14s} both correct {row['both_correct']}/{len(pairs)} = {row['share_both']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]; "
              f"one {row['one_correct']}, none {row['none_correct']}; same letter in both {row['same_letter']}; "
              + ", ".join(f"{d_} {v['both_correct']}/{v['pairs']}" for d_, v in row["by_difficulty"].items()))
        print(f"  {'':14s} as printed {ap['both_correct_printed']}/{len(pairs)}, aligned minus printed {ap['difference']:+.3f} [{ap['ci95'][0]:+.3f}, {ap['ci95'][1]:+.3f}] "
              f"(pairs gained {ap['gained']}, lost {ap['lost']}); question 2 of the {q['of']} reruns: correct {q['correct_printed']} printed, {q['correct_aligned']} aligned, "
              f"correct->wrong {q['correct_to_wrong']}, wrong->correct {q['wrong_to_correct']}, same direction picked {q['same_direction_picked']}")
    runs = list(both_by_run)
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            (x, pv), (y, _) = both_by_run[runs[i]], both_by_run[runs[j]]
            ci = bootstrap(pv, lambda ix: x[ix].mean() - y[ix].mean(), args.draws)
            row = {"only_first": int((x & ~y).sum()), "only_second": int((~x & y).sum()), "difference": float(x.mean() - y.mean()), "ci95": ci}
            res["paired"][f"{runs[i]} - {runs[j]}"] = row
            print(f"  {NAMES.get(runs[i], runs[i])} minus {NAMES.get(runs[j], runs[j])}: {row['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; "
                  f"pairs with both correct only in the first {row['only_first']}, only in the second {row['only_second']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/forward_conditions")
    ap.add_argument("--runs", nargs="+", default=DEFAULT)
    ap.add_argument("--sheet", default="pairs_sheet.csv", help="pair sheet in --out; rows with an entry under exclude are left out")
    ap.add_argument("--all-pairs", action="store_true", help="ignore the column exclude of the sheet")
    ap.add_argument("--report", default="report.json", help="file name of the report in --out")
    ap.add_argument("--aligned", default="pairs_aligned.json", help="manifest of the option-aligned questions in --out (align_options.py)")
    ap.add_argument("--aligned-sheet", default="pairs_sheet_aligned_v1.csv", help="sheet written in --out once the aligned records are validated")
    ap.add_argument("--aligned-manifest", default="results/explainability/patch_donor/manifest",
                    help="manifest written when the aligned reruns were queued (head.txt, sha256.txt, ...)")
    ap.add_argument("--phase1", default="results/explainability/patch_both_v10")
    ap.add_argument("--draws", type=int, default=10000)
    args = ap.parse_args()
    out = f"{ROOT}/{args.out}"
    S = {run: load(out, run, "sample") for run in args.runs}
    P = {run: load(out, run, "partners") for run in args.runs}
    S, P = {r: v for r, v in S.items() if v}, {r: v for r, v in P.items() if v}
    ids = sorted(next(iter(S.values())))
    for run, recs in S.items():
        assert sorted(recs) == ids, f"{run}: {len(recs)} of {len(ids)} sampled questions"
    first = next(iter(S.values()))
    videos = [first[i]["video"] for i in ids]
    report = {"questions": len(ids), "videos": len(set(videos)), "draws": args.draws}
    print(f"{len(ids)} questions on {len(set(videos))} videos; models: {[NAMES.get(r, r) for r in S]}")

    # ------------------------------------------------------------------ Test 1: paired accuracy (clean)
    C = {run: np.array([correct(S[run][i]) for i in ids]) for run in S}
    report["test1"] = {"accuracy": {}, "paired": {}}
    print("\nTest 1. Accuracy on the sampled questions, clean")
    for run in S:
        ci = bootstrap(videos, lambda ix, c=C[run]: c[ix].mean(), args.draws)
        report["test1"]["accuracy"][run] = {"correct": int(C[run].sum()), "accuracy": float(C[run].mean()), "ci95": ci}
        print(f"  {NAMES.get(run, run):14s} {C[run].sum():3d}/{len(ids)} = {C[run].mean():.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]")
    runs = list(S)
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            x, y = C[runs[a]], C[runs[b]]
            ci = bootstrap(videos, lambda ix: x[ix].mean() - y[ix].mean(), args.draws)
            row = {"only_first": int((x & ~y).sum()), "only_second": int((~x & y).sum()), "both": int((x & y).sum()),
                   "neither": int((~x & ~y).sum()), "difference": float(x.mean() - y.mean()), "ci95": ci}
            report["test1"]["paired"][f"{runs[a]} - {runs[b]}"] = row
            print(f"  {NAMES.get(runs[a], runs[a])} minus {NAMES.get(runs[b], runs[b])}: {row['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; "
                  f"correct only in the first {row['only_first']}, only in the second {row['only_second']}, both {row['both']}, neither {row['neither']}")

    # ------------------------------------------------------------------ Test 2: geometry conditions
    report["test2"] = {}
    for run in S:
        conds = [c for c in next(iter(S[run].values()))["runs"] if c != "clean"]
        if not conds:
            continue
        m = {c: np.array([S[run][i]["runs"][c]["margin"] for i in ids]) for c in ["clean"] + conds}
        ok = {c: np.array([correct(S[run][i], c) for i in ids]) for c in ["clean"] + conds}
        print(f"\nTest 2. {NAMES.get(run, run)}: margin change against clean (m_condition - m_clean); clean mean margin "
              f"{m['clean'].mean():+.2f}, accuracy {ok['clean'].mean():.3f}")
        rows = {}
        for c in conds:
            d = m[c] - m["clean"]
            ci = bootstrap(videos, lambda ix: d[ix].mean(), args.draws)
            acc = ok[c].astype(float) - ok["clean"]
            rows[c] = {"mean": float(d.mean()), "ci95": ci, "median": float(np.median(d)), "sd": float(d.std(ddof=1)),
                       "lower": int((d < 0).sum()), "higher": int((d > 0).sum()), "accuracy": float(ok[c].mean()),
                       "accuracy_change": float(acc.mean()), "accuracy_change_ci95": bootstrap(videos, lambda ix: acc[ix].mean(), args.draws),
                       "correct_to_wrong": int((ok["clean"] & ~ok[c]).sum()), "wrong_to_correct": int((~ok["clean"] & ok[c]).sum()),
                       "pick_changed": int(sum(S[run][i]["runs"][c]["pick"] != S[run][i]["runs"]["clean"]["pick"] for i in ids))}
        if all(c in conds for c in DONORS):                       # the three donors together: per question, the mean of the three
            d = np.mean([m[c] - m["clean"] for c in DONORS], 0)
            rows["donors_mean"] = {"mean": float(d.mean()), "ci95": bootstrap(videos, lambda ix: d[ix].mean(), args.draws),
                                   "median": float(np.median(d)), "sd": float(d.std(ddof=1)), "lower": int((d < 0).sum()), "higher": int((d > 0).sum()),
                                   "accuracy": float(np.mean([ok[c].mean() for c in DONORS])),
                                   "accuracy_change": float(np.mean([ok[c].mean() for c in DONORS]) - ok["clean"].mean()),
                                   "accuracy_change_ci95": bootstrap(videos, lambda ix: np.mean([ok[c][ix].mean() for c in DONORS]) - ok["clean"][ix].mean(), args.draws),
                                   "correct_to_wrong": int(sum((ok["clean"] & ~ok[c]).sum() for c in DONORS)),
                                   "wrong_to_correct": int(sum((~ok["clean"] & ok[c]).sum() for c in DONORS)),
                                   "pick_changed": int(sum(rows[c]["pick_changed"] for c in DONORS))}
        if "off" in conds and "donors_mean" in rows:              # geometry of another video against no geometry, per question
            dm = np.mean([m[c] for c in DONORS], 0) - m["off"]
            da = lambda ix: np.mean([ok[c][ix].mean() for c in DONORS]) - ok["off"][ix].mean()
            rows["donors_mean"]["against_off"] = {"margin": float(dm.mean()), "margin_ci95": bootstrap(videos, lambda ix: dm[ix].mean(), args.draws),
                                                  "accuracy": float(da(np.arange(len(ids)))), "accuracy_ci95": bootstrap(videos, da, args.draws)}
            r = rows["donors_mean"]["against_off"]
            print(f"  donors (mean of three) minus off: margin {r['margin']:+.2f} [{r['margin_ci95'][0]:+.2f}, {r['margin_ci95'][1]:+.2f}], "
                  f"accuracy {r['accuracy']:+.3f} [{r['accuracy_ci95'][0]:+.3f}, {r['accuracy_ci95'][1]:+.3f}]")
        for c, r in rows.items():
            print(f"  {c:12s} mean {r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  median {r['median']:+.2f}  sd {r['sd']:.2f}  "
                  f"lower/higher {r['lower']}/{r['higher']}  accuracy {r['accuracy']:.3f} ({r['accuracy_change']:+.3f} "
                  f"[{r['accuracy_change_ci95'][0]:+.3f}, {r['accuracy_change_ci95'][1]:+.3f}])  correct->wrong {r['correct_to_wrong']}  "
                  f"wrong->correct {r['wrong_to_correct']}  pick changed {r['pick_changed']}")
        report["test2"][run] = {"clean": {"mean_margin": float(m["clean"].mean()), "accuracy": float(ok["clean"].mean())}, "conditions": rows}

    # ------------------------------------------------------------------ Test 3: swap pairs
    pairs = [tuple(p) for p in json.load(open(f"{out}/pairs.json"))["pairs"]]
    sheet = list(csv.DictReader(open(f"{out}/{args.sheet}", newline="")))
    assert [(int(r["id_1"]), int(r["id_2"])) for r in sheet] == pairs, f"{args.sheet} does not list the pairs of pairs.json"
    marked = [p for p, r in zip(pairs, sheet) if r["exclude"].strip()]
    kept = pairs if args.all_pairs else [p for p in pairs if p not in marked]
    report["test3"] = {"pairs": len(pairs), "sheet": args.sheet, "marked_in_sheet": len(marked), "all_pairs": args.all_pairs,
                       "excluded": len(pairs) - len(kept), "excluded_pairs": [list(p) for p in pairs if p not in kept], "kept": len(kept), "models": {}}
    print(f"\nTest 3. Swap pairs: {len(pairs)}, marked in {args.sheet} {len(marked)}, excluded {len(pairs) - len(kept)}, kept {len(kept)}")
    both_by_run = {}
    for run in S:
        if run not in P:
            continue
        rec = {**S[run], **P[run]}
        assert all(q in rec for p in kept for q in p), f"{run}: a pair question without an answer"
        a = np.array([correct(rec[p[0]]) for p in kept])
        b = np.array([correct(rec[p[1]]) for p in kept])
        pv = [rec[p[0]]["video"] for p in kept]
        assert all(rec[p[0]]["video"] == rec[p[1]]["video"] for p in kept)
        both = a & b
        ci = bootstrap(pv, lambda ix: both[ix].mean(), args.draws)
        row = {"both_correct": int(both.sum()), "one_correct": int((a ^ b).sum()), "none_correct": int((~a & ~b).sum()),
               "share_both": float(both.mean()), "ci95": ci, "question_accuracy": float(np.concatenate([a, b]).mean()),
               "same_letter": int(sum(rec[p[0]]["runs"]["clean"]["pick"] == rec[p[1]]["runs"]["clean"]["pick"] for p in kept))}
        report["test3"]["models"][run] = row
        both_by_run[run] = (both, pv)
        print(f"  {NAMES.get(run, run):14s} both correct {row['both_correct']}/{len(kept)} = {row['share_both']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]; "
              f"one {row['one_correct']}, none {row['none_correct']}; accuracy over the {2 * len(kept)} questions {row['question_accuracy']:.3f}")

    report["test3"]["paired"] = {}
    runs3 = list(both_by_run)
    for i in range(len(runs3)):
        for j in range(i + 1, len(runs3)):
            (x, pv), (y, _) = both_by_run[runs3[i]], both_by_run[runs3[j]]
            ci = bootstrap(pv, lambda ix: x[ix].mean() - y[ix].mean(), args.draws)
            row = {"only_first": int((x & ~y).sum()), "only_second": int((~x & y).sum()), "difference": float(x.mean() - y.mean()), "ci95": ci}
            report["test3"]["paired"][f"{runs3[i]} - {runs3[j]}"] = row
            print(f"  {NAMES.get(runs3[i], runs3[i])} minus {NAMES.get(runs3[j], runs3[j])}: {row['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; "
                  f"pairs with both correct only in the first {row['only_first']}, only in the second {row['only_second']}")

    # ------------------------------------------------------------------ Test 3 with a common option order
    A = {run: load(out, run, "aligned") for run in S}
    A = {run: v for run, v in A.items() if v}
    aligned_files = []
    if A and os.path.exists(f"{out}/{args.aligned}"):
        report["test3_aligned"] = aligned_pairs(args, out, pairs, S, P, A)
        aligned_files = [f"{out}/{args.aligned}", f"{ROOT}/{report['test3_aligned']['reviewed_sheet']}"]
        aligned_files += [f"{out}/{args.aligned_sheet}"] if report["test3_aligned"]["admitted"] else []
        aligned_files += sorted(f for run in A for f in glob.glob(f"{out}/{run}/aligned_shard*.jsonl"))
        man_dir = f"{ROOT}/{args.aligned_manifest}"
        assert os.path.exists(f"{man_dir}/head.txt"), f"no manifest of the aligned reruns in {man_dir}"
        aligned_files += sorted(glob.glob(f"{man_dir}/*.txt"))

    # ------------------------------------------------------------------ checks
    report["checks"] = {"phase1": {}, "benchmark": {}}
    print("\nChecks")
    allq = {run: {**S[run], **P.get(run, {})} for run in S}
    ref = next(iter(allq.values()))
    same_inputs = {run: sum(q in ref and ref[q]["frame_indices"] == r["frame_indices"] and ref[q]["n_input_tokens"] == r["n_input_tokens"]
                            and ref[q]["video"] == r["video"] for q, r in recs.items()) for run, recs in allq.items()}
    report["checks"]["same_inputs_as_first_model"] = {run: [same_inputs[run], len(allq[run])] for run in allq}
    print("  same video, frame indices and number of input tokens as the first model:",
          {NAMES.get(run, run): f"{same_inputs[run]}/{len(allq[run])}" for run in allq})
    donors = {run: sum(S[run][i].get("donors") == first[i].get("donors") for i in ids) for run in S if "donor1" in next(iter(S[run].values()))["runs"]}
    report["checks"]["same_donors_as_first_model"] = donors
    print("  same donor videos as the first model:", {NAMES.get(run, run): f"{n}/{len(ids)}" for run, n in donors.items()})
    for run in S:
        old = {}
        for f in sorted(glob.glob(f"{ROOT}/{args.phase1}/{run}/patch_shard*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                old[r["id"]] = r
        if old and "off" in next(iter(S[run].values()))["runs"]:
            common = [i for i in ids if i in old]
            d_on = max(abs(S[run][i]["runs"]["clean"]["margin"] - old[i]["m_on"]) for i in common)
            d_off = max(abs(S[run][i]["runs"]["off"]["margin"] - old[i]["m_off"]) for i in common)
            picks = [i for i in common if S[run][i]["runs"]["clean"]["pick"] != old[i]["pick_on"] or S[run][i]["runs"]["off"]["pick"] != old[i]["pick_off"]]
            exact = [i for i in common if S[run][i]["runs"]["clean"]["margin"] == old[i]["m_on"] and S[run][i]["runs"]["off"]["margin"] == old[i]["m_off"]]
            report["checks"]["phase1"][run] = {"questions": len(common), "identical": len(exact), "max_abs_clean": d_on, "max_abs_off": d_off,
                                               "picks_different": picks, "not_identical": sorted(set(common) - set(exact))}
            print(f"  {NAMES.get(run, run)} against phase 1 ({len(common)} questions): both margins identical to the last bit in {len(exact)}; "
                  f"largest |margin difference| clean {d_on:.3g}, off {d_off:.3g}; questions with a different pick {picks}")
        bench = f"{ROOT}/results/train/{run}/branches/step5750/eval/vsi_f32_full.jsonl"
        pred = {r["id"]: r for r in map(json.loads, open(bench))}
        rec = {**S[run], **P.get(run, {})}
        same = sum(str(pred[i]["prediction"]).strip()[:1].upper() == rec[i]["runs"]["clean"]["pick"] for i in rec)
        frames = sum(pred[i]["frame_indices"] == rec[i]["frame_indices"] for i in rec)
        differ = sorted(i for i in rec if str(pred[i]["prediction"]).strip()[:1].upper() != rec[i]["runs"]["clean"]["pick"])
        report["checks"]["benchmark"][run] = {"questions": len(rec), "same_answer": same, "same_frames": frames, "answer_differs": differ,
                                              "largest_abs_margin_where_answer_differs": max([abs(rec[i]["runs"]["clean"]["margin"]) for i in differ] or [0.0]),
                                              "benchmark_accuracy_sample": float(np.mean([pred[i]["score"] for i in ids]))}
        print(f"  {NAMES.get(run, run)} against the benchmark predictions (generated in batches): same answer {same}/{len(rec)} "
              f"(largest |margin| where it differs {report['checks']['benchmark'][run]['largest_abs_margin_where_answer_differs']:.2f}), "
              f"same frames {frames}/{len(rec)}; benchmark accuracy on the sampled questions {np.mean([pred[i]['score'] for i in ids]):.3f}")
    rel = lambda path: os.path.relpath(path, ROOT)
    files = [f"{out}/{name}" for name in ("donors.json", "pairs.json", args.sheet)]
    files += sorted(f for run in S for kind in ("sample", "partners") for f in glob.glob(f"{out}/{run}/{kind}_shard*.jsonl"))
    files += sorted(glob.glob(f"{out}/manifest/*.txt"))
    files += aligned_files
    files = [f for f in files if os.path.basename(f) != "report_sha256.txt"]        # written after the report, about the report
    head = f"{out}/manifest/head.txt"
    report["provenance"] = {
        "command": "python -m mvp.mechanistic_interpretability.behaviour.fusion_report " + " ".join(sys.argv[1:]),
        "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "script_sha256": sha256(__file__),
        "job_commit": open(head).read().strip() if os.path.exists(head) else None,
        "aligned_job_commit": open(f"{ROOT}/{args.aligned_manifest}/head.txt").read().strip() if aligned_files else None,
        "aligned_manifest": args.aligned_manifest if aligned_files else None,
        "sha256": {rel(f): sha256(f) for f in files}}
    json.dump(report, open(f"{out}/{args.report}", "w"), indent=1)
    print("written:", f"{out}/{args.report}")


if __name__ == "__main__":
    main()
