"""Run offline from any directory with Python 3.8 or newer."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
QUADRANTS = {"front-left", "front-right", "back-left", "back-right"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_files():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        file = ROOT / filename
        require(ROOT in file.resolve().parents and filename not in paths, "Invalid path: " + filename)
        require(digest(file) == expected, "Checksum mismatch: " + filename)
        paths.add(filename)
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
             if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts}
    require(files == paths, "Manifest/file mismatch: " + str(files ^ paths))
    audit = json.loads((INPUTS / "revsi_heading_confirmation_audit.json").read_text())
    for file, key in ((INPUTS / "split.json", "input_split_sha256"),
                      (INPUTS / "revsi_heading_confirmation.csv", "confirmation_csv_sha256"),
                      (ROOT / "reference/selection/revsi_heading_candidates.csv", "input_candidate_csv_sha256")):
        require(digest(file) == audit[key], "Selection audit disagrees for " + file.name)
    print("OK: {} files match the archive manifest and selection audit.".format(len(files)))


def verify_room(row, split, partition):
    room = split["rooms"][row["room_id"]]
    require(room["partition"] == partition and row["scene_id"] in room["scenes"]
            and room["dataset"] == row["dataset"] and split["scenes"][row["scene_id"]] == partition,
            "Wrong room, dataset or partition for scene " + row["scene_id"])


def verify_pairs(split):
    rows = records(INPUTS / "revsi_heading_confirmation.csv")
    pairs = {r["pair_id"]: r for r in rows}
    require(len(rows) == len(pairs) == 46, "Duplicate or missing heading pair")
    counts = Counter((r["room_id"], r["pair_type"]) for r in rows)
    require(len({r["room_id"] for r in rows}) == 7 and max(counts.values()) <= 8, "Invalid room distribution")
    require(Counter(r["pair_type"] for r in rows) == {"side-only": 20, "front/back-only": 26}, "Wrong axis counts")
    for r in rows:
        verify_room(r, split, "confirmation")
        require({r["option_" + letter] for letter in "ABCD"} == QUADRANTS, "Invalid options")
        axes = []
        for index in ("1", "2"):
            q = r["quadrant_" + index]
            require(r["option_" + r["answer_letter_" + index]] == q, "Wrong answer letter in " + r["pair_id"])
            require(float(r["angular_margin_" + index + "_deg"]) >= 35, "Angular margin below threshold")
            axes.append(q.split("-"))
        front_changed = axes[0][0] != axes[1][0]
        side_changed = axes[0][1] != axes[1][1]
        require(front_changed == (r["pair_type"] == "front/back-only")
                and side_changed == (r["pair_type"] == "side-only"), "Unexpected changed axis")
    mirrors = records(INPUTS / "revsi_heading_mirror_shortcut_test.csv")
    seen = set()
    for r in mirrors:
        p = pairs[r["pair_id"]]
        i = r["heading_index"]
        condition = r["video_condition"]
        require(i in {"1", "2"} and condition in {"original", "horizontal_reflection_all_frames"}, "Unknown row")
        key = (r["pair_id"], i, condition)
        require(key not in seen, "Duplicate reflection row")
        seen.add(key)
        require(r["question"] == p["prompt_" + i] and r["room_id"] == p["room_id"] and
                r["scene_id"] == p["scene_id"], "Mirror prompt or scene mismatch")
        require(all(r["option_" + a] == p["option_" + a] for a in "ABCD"), "Mirror option order mismatch")
        front, side = p["quadrant_" + i].split("-")
        if condition != "original":
            side = {"left": "right", "right": "left"}[side]
        expected = front + "-" + side
        require((r["expected_front_back"], r["expected_side"], r["expected_quadrant"],
                 r["option_" + r["correct_letter"]]) == (front, side, expected, expected), "Wrong mirror answer")
    require(len(seen) == 4 * len(pairs), "Incomplete four-condition sets")
    print("OK: 46 heading pairs and all 184 original/reflected inputs across seven rooms.")
    return rows


def verify_colour(pairs):
    membership = defaultdict(set)
    labels = {}
    for p in pairs:
        for i in ("1", "2"):
            key = (p["dataset"], p["scene_id"], p["anchor_id"], p["facing_" + i + "_id"], p["target_id"])
            membership[key].add(p["pair_id"])
            value = (p["room_id"], p["anchor"], p["facing_" + i], p["target"], p["quadrant_" + i])
            require(labels.setdefault(key, value) == value, "Heading contexts disagree")
    rows = records(INPUTS / "revsi_colour_direction_contexts.csv")
    seen = set()
    for r in rows:
        key = tuple(r[k] for k in ("dataset", "scene_id", "anchor_id", "facing_id", "target_id"))
        require(key in membership and key not in seen, "Unrecognised or duplicate colour context")
        seen.add(key)
        require(set(r["source_pair_ids"].split("|")) == membership[key], "Colour provenance disagreement")
        require(tuple(r[k] for k in ("room_id", "anchor", "facing", "target", "direction_label")) == labels[key],
                "Colour context role mismatch")
        prefix = "If I am standing by the {anchor} and facing the {facing}, consider the {target}.\nWhat is its ".format(**r)
        for task in ("colour", "direction"):
            require(r[task + "_prompt"] == prefix + task + "?\nAnswer:", "Prompt mismatch")
        require(r["colour_label"] == "" and r["colour_label_status"] == "unverified", "Unverified ground truth")
    require(len(rows) == len(seen) == len(membership) == 86 and len({r["context_id"] for r in rows}) == 86,
            "Incomplete context inventory")
    require(len({(r["scene_id"], r["target_id"]) for r in rows}) == 26, "Wrong target count")
    print("OK: 86 paired colour/direction contexts, 26 scene–target instances, 172 prompts per checkpoint.")


def verify_published(split):
    rows = records(INPUTS / "published_direction_index.csv")
    lookup = {r["published_id"]: r for r in rows}
    require(len(lookup) == len(rows) == 607, "Wrong published ID count")
    require(Counter(r["wording"] for r in rows) == {"toward": 318, "away": 289}, "Wrong wording composition")
    held_out = []
    matched = 0
    for r in rows:
        verify_room(r, split, r["partition"])
        guess = "front" if r["wording"] == "toward" else "back"
        require(r["correct_quadrant"] in QUADRANTS and r["wording_guess"] == guess, "Invalid quadrant or prior")
        require(int(r["wording_exception"]) == (r["correct_quadrant"].split("-")[0] != guess),
                "Wrong exception indicator")
        if r["partition"] == "confirmation":
            held_out.append(r)
        if r["matched_opposite_wording_id"]:
            other = lookup[r["matched_opposite_wording_id"]]
            require(other["matched_opposite_wording_id"] == r["published_id"] and other["wording"] != r["wording"]
                    and all(r[k] == other[k] for k in ("scene_id", "anchor_id", "facing_id", "target_id")),
                    "Invalid toward/away partner")
            matched += 1
    require(matched == 78 and len(held_out) == 232 and sum(int(r["wording_exception"]) for r in held_out) == 23,
            "Wrong held-out wording or reciprocal partner count")
    print("OK: 607 published IDs, 39 reciprocal pairs, 23 wording exceptions among 232 confirmation items.")


if __name__ == "__main__":
    try:
        verify_files()
        split = json.loads((INPUTS / "split.json").read_text())
        verify_colour(verify_pairs(split))
        verify_published(split)
    except (ValueError, KeyError, OSError) as error:
        sys.exit("Preflight failed: " + str(error))
    print("CPU handoff check passed. Continue with the repository and checkpoint smoke checks in agent/RUNBOOK.md.")
