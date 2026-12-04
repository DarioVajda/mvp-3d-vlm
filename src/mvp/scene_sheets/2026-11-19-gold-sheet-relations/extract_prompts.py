"""Each VSI-Bench question's SAM 3 prompts, as the scene-sheet reports take them."""
import argparse
import contextlib
import json
import sys
from collections import Counter
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[4] / "src/mvp/openvocab_adapter"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="VSI-Bench's test.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(ADAPTER))
    import question_scene_sheet as qss
    with open(args.questions) as f:
        rows = sorted(map(json.loads, f), key=lambda r: int(r["id"]))
    modes = Counter()
    with open(args.out, "w") as out:
        for i, row in enumerate(rows, 1):
            with contextlib.redirect_stdout(sys.stderr):
                prompts, mode = qss.extract_prompts(row["question"])
            modes[mode] += 1
            out.write(json.dumps({"id": int(row["id"]), "prompts": prompts, "prompt_mode": mode}) + "\n")
            if i % 500 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    print(f"{len(rows)} questions -> {args.out}; prompt modes {dict(modes)}")


if __name__ == "__main__":
    main()
