"""The orientation-subspace dataset: every ReVSI-32 relative-direction question that says "facing the <F>" and has four
quadrant options (318 questions in 102 rooms), each paired with itself on the video mirrored left-right, where its
correct quadrant swaps left and right. The pairs are the inputs of the DAS fit of Q (das_method), the RGB x geometry
2x2 (rgb_geometry_2_by_2) and the cross-attention masks (attention_tests.fusion_attention_masks). The mirroring is done
at run time (every frame flipped); nothing here is shown to a model.

Built from, in order (both written before any model ran):
  revsi_labels.py   geometric labels of the ReVSI-32 questions          -> results/explainability/revsi/labels.json, pairs.json, audit.json
  room_split.py     rooms, and the discovery / confirmation split        -> results/explainability/revsi/split.json
and the prompt plan of shared.states.plan, which every run of the pipeline reads. Check: the pairs are those of the
stored runs (results/explainability/revsi/states/<run>/records.jsonl, and the pair list of the 2x2 run).

Output orientation_subspace_dataset.csv next to this file: one row per pair.
  PYTHONPATH=src .venv/bin/python -m mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.construct_orientation_subspace_dataset
"""
import csv, json, os
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.shared.states import plan

PREP = "results/explainability/revsi"
CHECK_RUN = "2B_v10_xa3_qknu_s0"
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orientation_subspace_dataset.csv")


def main():
    rows = plan(PREP)
    split = json.load(open(f"{ROOT}/{PREP}/split.json"))
    room_of = {s: k for k, v in split["rooms"].items() for s in v["scenes"]}
    by = {(r["id"], r["condition"]): (k, r) for k, r in enumerate(rows) if r["kind"] == "direction"}
    ids = sorted({i for i, c in by if c == "original"})
    assert all((i, "mirrored") in by for i in ids)
    recs = [json.loads(l) for l in open(f"{ROOT}/{PREP}/states/{CHECK_RUN}/records.jsonl")]
    stored = sorted({tuple(p) for p in json.load(open(f"{ROOT}/{PREP}/rgbgeo_v1/{CHECK_RUN}/conditions.json"))["head"]["pairs"]})
    assert stored == sorted((by[(i, "original")][0], by[(i, "mirrored")][0]) for i in ids), "pairs differ from the stored runs"
    assert all(recs[k]["id"] == r["id"] and recs[k]["gt"] == r["gt"] for k, r in enumerate(rows))
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "question_id", "dataset", "scene", "room", "split", "video", "question", "options",
                    "answer_original", "letter_original", "answer_mirrored", "letter_mirrored"])
        for n, i in enumerate(ids):
            o, m = by[(i, "original")][1], by[(i, "mirrored")][1]
            w.writerow([n, i, o["dataset"], o["scene"], room_of[o["scene"]], split["scenes"][o["scene"]], os.path.relpath(o["video"], ROOT),
                        " ".join(o["question"].split()), " | ".join(o["options"]), o["quadrant"], o["gt"], m["quadrant"], m["gt"]])
    parts = [split["scenes"][by[(i, "original")][1]["scene"]] for i in ids]
    rooms = {room_of[by[(i, "original")][1]["scene"]] for i in ids}
    print(f"{len(ids)} pairs in {len(rooms)} rooms ({parts.count('discovery')} discovery, {parts.count('confirmation')} confirmation)"
          f" -> {os.path.relpath(CSV, ROOT)}")


if __name__ == "__main__":
    main()
