"""Splits the 55 broad-scan questions (split.json, one question per discovery video) into the 30 questions of the head
screen and the 25 questions of its discovery-stage validation. Login node; no model. Run once, before the head screen.

Rule (fixed before any head was patched)
  1. per dataset d with n_d of the 55 questions, the quota of the screen is 30 * n_d / 55, rounded by largest remainder:
     every dataset gets the floor, and the questions that are left go to the datasets with the largest remainders; a tie
     of remainders goes to the dataset with more questions, then to the dataset name;
  2. within a dataset the questions are ordered by the question hash stored in split.json
     (sha256("<date>|question|<video id>|<question id>"), ties by question id) and the first `quota` are the screen;
  3. the other questions of the dataset are the validation part.
The 37 confirmation videos of split.json are not touched.

  python -m mvp.mechanistic_interpretability.activation_patching.head_screen_prep        writes results/explainability/patch_donor/head_screen.json
"""
import argparse, hashlib, json, os, sys
from collections import Counter
from fractions import Fraction
sys.path.insert(0, "src")
from mvp.explain import ROOT

N_SCREEN = 30


def quotas(n, total):
    """Largest-remainder quotas of `total` over the datasets with n[d] questions (exact arithmetic)."""
    share = {d: Fraction(total * n[d], sum(n.values())) for d in n}
    quota = {d: share[d].numerator // share[d].denominator for d in n}
    order = sorted(n, key=lambda d: (-(share[d] - quota[d]), -n[d], d))
    for d in order[:total - sum(quota.values())]:
        quota[d] += 1
    return quota, {d: str(share[d]) for d in n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="results/explainability/patch_donor/split.json")
    ap.add_argument("--out", default="results/explainability/patch_donor/head_screen.json")
    args = ap.parse_args()
    out = f"{ROOT}/{args.out}"
    assert not os.path.exists(out), f"{args.out} exists: the split of the head screen is made once"
    split = json.load(open(f"{ROOT}/{args.split}"))
    Q = split["broad_scan"]["questions"]
    assert len(Q) == 55 and len({q["video"] for q in Q}) == 55 and sorted(q["id"] for q in Q) == sorted(split["broad_scan"]["ids"])
    assert all(split["videos"][q["video"]]["partition"] == "discovery" for q in Q)
    n = Counter(q["dataset"] for q in Q)
    quota, share = quotas(n, N_SCREEN)
    parts = {"screen": [], "validation": []}
    for d in sorted(n):
        mine = sorted((q for q in Q if q["dataset"] == d), key=lambda q: (q["sha256"], q["id"]))
        parts["screen"] += mine[:quota[d]]
        parts["validation"] += mine[quota[d]:]
    assert len(parts["screen"]) == N_SCREEN and len(parts["validation"]) == len(Q) - N_SCREEN
    count = lambda P, key: dict(sorted(Counter(q[key] for q in P).items()))
    report = {"rule": "see src/mvp/mechanistic_interpretability/activation_patching/head_screen_prep.py", "split": args.split, "split_sha256": hashlib.sha256(open(f"{ROOT}/{args.split}", "rb").read()).hexdigest(),
              "questions_per_dataset": dict(sorted(n.items())), "exact_share_of_the_screen": share, "quota_of_the_screen": quota}
    for name, P in parts.items():
        P = sorted(P, key=lambda q: q["id"])
        report[name] = {"ids": [q["id"] for q in P], "videos": [q["video"] for q in P], "dataset": count(P, "dataset"),
                        "difficulty": count(P, "difficulty"), "direction": count(P, "direction")}
    json.dump(report, open(out, "w"), indent=1)
    for name in parts:
        r = report[name]
        print(f"{name}: {len(r['ids'])} questions, datasets {r['dataset']}, difficulty {r['difficulty']}, direction {r['direction']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
