"""The questions of the fusion-off, activation-patching and attention tests: 211 VSI-Bench relative-direction questions
(70 of each difficulty, drawn with seed 0, and question 3584), and the 97 partner questions outside that sample that
complete the standing/facing pairs (vsi_pairs_standing_facing_objects). No model.

Selection, as in the runs: activation_patching.patch_tokens.sample(df, 70, [3584]) over the three
object_rel_direction types; the partners from construct_vsi_pairs_standing_facing_objects.swap_pairs.
Checks: the sampled ids are the ids of the patching records (results/explainability/patch_both_v10/2B_v10_xa3_qknu_s0) and the partners
are the partners of results/explainability/forward_conditions/pairs.json.

Output patching_questions.csv next to this file: one row per question (role sample or partner).
  PYTHONPATH=src .venv/bin/python -m mvp.mechanistic_interpretability.datasets.patching_questions.construct_patching_questions
"""
import csv, glob, json, os
from mvp.benchmarks.vsibench import load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_text import TYPES
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample
from mvp.mechanistic_interpretability.datasets.vsi_pairs_standing_facing_objects.construct_vsi_pairs_standing_facing_objects import swap_pairs

PER_TYPE, ADD = 70, [3584]
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patching_questions.csv")


def main():
    df = load_vsibench("full")
    docs = sample(df, PER_TYPE, ADD)
    ids = {int(d["id"]) for d in docs}
    rel = df[df["question_type"].isin(TYPES)].to_dict("records")
    pairs, by_id = swap_pairs(rel, ids)
    partners = sorted({q for p in pairs for q in p if q not in ids})
    patched = {json.loads(l)["id"] for p in glob.glob(f"{ROOT}/results/explainability/patch_both_v10/2B_v10_xa3_qknu_s0/patch_shard*.jsonl") for l in open(p)}
    assert ids == patched, f"sample differs from the patching records: {len(ids ^ patched)} ids"
    assert partners == json.load(open(f"{ROOT}/results/explainability/forward_conditions/pairs.json"))["partners_outside_sample"]
    rows = [("sample", d) for d in docs] + [("partner", by_id[q]) for q in partners]
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "role", "dataset", "scene", "video", "question_type", "question", "options", "answer"])
        for role, d in rows:
            w.writerow([int(d["id"]), role, d["dataset"], d["scene_name"], os.path.relpath(d["video_path"], ROOT), d["question_type"],
                        " ".join(d["question"].split()), " | ".join(d["options"]), str(d["ground_truth"]).strip()])
    print(f"{len(docs)} sampled questions, {len(partners)} partners -> {os.path.relpath(CSV, ROOT)}")


if __name__ == "__main__":
    main()
