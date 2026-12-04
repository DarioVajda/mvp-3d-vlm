"""The option-aligned prompts of the anchor/facing swap pairs, written before any model runs on them. No GPU, no model.

A swap pair is two questions about one video with the anchor and the facing object exchanged (construct_vsi_pairs_standing_facing_objects.py). The
benchmark prints the options of the two questions in its own orders, so in most pairs the same letter stands for
different directions. The reviewed sheet (pairs_sheet_reviewed.csv: column `exclude` = yes) marks those pairs. For each
of them, question 1 stays as printed and question 2 is presented with the options of question 1, letter for letter;
its correct letter is the letter that the direction of its benchmark answer has in that order. Nothing else of the
prompt changes. The pairs without the mark already have equal option lists and are listed as they are.

  pairs_aligned.json   per marked pair: the question to rerun (id_2), its options as printed and as presented, the
                       correct letter before and after, the letter -> direction mapping, and the SHA-256 of the two
                       prompts (benchmarks.vsibench.build_prompt). fusion_conditions.py --set aligned reads it, and
                       fusion_report.py checks every record against it before the pair is admitted.

  python -m mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.align_options --sheet results/explainability/forward_conditions/pairs_sheet_reviewed.csv
"""
import argparse, csv, hashlib, json, sys
sys.path.insert(0, "src")
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects import answer_text

sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()


def letters(options):
    """{letter: direction text} of an option list such as ['A. back-left', ...]."""
    out = {o.strip()[0]: o.strip()[1:].lstrip(". ").strip().lower() for o in options}
    assert len(out) == len(options), options
    return out


def aligned(d1, d2):
    """Question 2 with the option list of question 1: (options, correct letter)."""
    l1, l2 = letters(d1["options"]), letters(d2["options"])
    assert sorted(l1) == sorted(l2) and sorted(l1.values()) == sorted(l2.values()) and len(set(l1.values())) == len(l1), (d1["options"], d2["options"])
    hit = [a for a, text in l1.items() if text == answer_text(d2)]
    assert len(hit) == 1, (d2["id"], d1["options"])
    return list(d1["options"]), hit[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="results/explainability/forward_conditions/pairs_sheet_reviewed.csv")
    ap.add_argument("--out", default="results/explainability/forward_conditions/pairs_aligned.json")
    args = ap.parse_args()
    raw = open(f"{ROOT}/{args.sheet}", "rb").read()
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    df = load_vsibench("full")
    by_id = {int(d["id"]): d for d in df[df["id"].isin({int(r[k]) for r in rows for k in ("id_1", "id_2")})].to_dict("records")}
    rerun, as_printed = [], []
    for r in rows:
        d1, d2 = by_id[int(r["id_1"])], by_id[int(r["id_2"])]
        assert " | ".join(d1["options"]) == r["options_1"] and " | ".join(d2["options"]) == r["options_2"], r["pair"]
        assert d1["video_path"] == d2["video_path"] and answer_text(d1) != answer_text(d2), r["pair"]
        same = letters(d1["options"]) == letters(d2["options"])
        marked = r["exclude"].strip().lower() == "yes"
        assert marked != same, (r["pair"], "the mark must be on exactly the pairs with different option orders")
        if not marked:
            as_printed.append({"pair": int(r["pair"]), "id_1": int(d1["id"]), "id_2": int(d2["id"]), "difficulty": r["difficulty"]})
            continue
        options, gt = aligned(d1, d2)
        new = {**d2, "options": options, "ground_truth": gt}
        assert answer_text(new) == answer_text(d2) and gt != str(d1["ground_truth"]).strip()[0]
        assert build_prompt(new).replace("\n".join(options), "\n".join(d2["options"])) == build_prompt(d2), "only the option lines may change"
        rerun.append({"pair": int(r["pair"]), "id": int(d2["id"]), "id_1": int(d1["id"]), "difficulty": r["difficulty"],
                      "direction": answer_text(d2), "options_printed": list(d2["options"]), "gt_printed": str(d2["ground_truth"]).strip()[0],
                      "options": options, "ground_truth": gt, "letter_to_direction": letters(options),
                      "prompt_sha256_printed": sha(build_prompt(d2)), "prompt_sha256": sha(build_prompt(new))})
    assert len({e["id"] for e in rerun}) == len(rerun), "a question is the second of two marked pairs"
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/datasets/vsi_pairs_standing_facing_objects/align_options.py", "sheet": args.sheet, "sheet_sha256": hashlib.sha256(raw).hexdigest(),
               "pairs": len(rows), "rerun": rerun, "as_printed": as_printed}, open(f"{ROOT}/{args.out}", "w"), indent=1)
    by = lambda es: {k: sum(e["difficulty"] == k for e in es) for k in ("easy", "medium", "hard")}
    moved = sum(e["ground_truth"] != e["gt_printed"] for e in rerun)
    print(f"{len(rows)} pairs: {len(rerun)} to rerun {by(rerun)} (correct letter changes in {moved}), {len(as_printed)} as printed {by(as_printed)}")
    print("written:", f"{ROOT}/{args.out}")


if __name__ == "__main__":
    main()
