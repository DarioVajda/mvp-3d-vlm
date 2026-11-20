"""Tables of the forward-only study, from the records of forward_conditions.py. Login node, no model.

  Test 1  accuracy of every model on the sampled questions (clean), and the paired differences between models:
          questions that only one of the two models answers correctly, and the accuracy difference
  Test 2  per geometry model and condition: the change of the margin against the clean run, m_condition - m_clean
          (signed, not normalised), and the answers that change from correct to wrong and from wrong to correct
  Test 3  the anchor/facing swap pairs (pairs.json): the share of pairs with both questions answered correctly.
          Pairs with an entry in the column "exclude" of the pair sheet (--sheet, default pairs_sheet.csv) are left
          out; --all-pairs ignores the column, which reproduces the table of all pairs from a reviewed sheet.
  Checks  clean and off against the phase 1 records (patch_both.py), and the picks against the benchmark predictions
          of the evaluation (generate) of the same checkpoint

Intervals: 95% percentile bootstrap over videos (--draws resamples of the videos with replacement, seed 0), since the
questions about one video are not independent.

The report records how it was made under "provenance": the command, the commit, and the SHA-256 of this script, of
the fixed inputs (donors, pairs, pair sheet), of the manifest that the job wrote before it ran (manifest/) and of
every record file read. Two reports are the same analysis of the same records when these agree.

  python -m mvp.explain.forward_report --out results/forward_conditions
  python -m mvp.explain.forward_report --sheet pairs_sheet_reviewed.csv --report report_reviewed.json     # after the review
  python -m mvp.explain.forward_report --runs 2B_v10_xa3_qknu_s1 2B_v9_fmix_additive_s1 2B_v9_fmix_lora_s1 --report report_s1.json
"""
import argparse, csv, glob, hashlib, json, os, re, subprocess, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.explain import ROOT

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/forward_conditions")
    ap.add_argument("--runs", nargs="+", default=DEFAULT)
    ap.add_argument("--sheet", default="pairs_sheet.csv", help="pair sheet in --out; rows with an entry under exclude are left out")
    ap.add_argument("--all-pairs", action="store_true", help="ignore the column exclude of the sheet")
    ap.add_argument("--report", default="report.json", help="file name of the report in --out")
    ap.add_argument("--phase1", default="results/patch_both_v10")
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
    files = [f for f in files if os.path.basename(f) != "report_sha256.txt"]        # written after the report, about the report
    head = f"{out}/manifest/head.txt"
    report["provenance"] = {
        "command": "python -m mvp.explain.forward_report " + " ".join(sys.argv[1:]),
        "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "script_sha256": sha256(__file__),
        "job_commit": open(head).read().strip() if os.path.exists(head) else None,
        "sha256": {rel(f): sha256(f) for f in files}}
    json.dump(report, open(f"{out}/{args.report}", "w"), indent=1)
    print("written:", f"{out}/{args.report}")


if __name__ == "__main__":
    main()
