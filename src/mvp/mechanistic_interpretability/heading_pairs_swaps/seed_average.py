"""Seed-averaged summaries of the heading report (CPU; reads its report.json only)."""
import itertools, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT

OUT = "experiments/results/explainability/revsi/seedavg_v1"
MODELS = {"SpaceTime-VLM": ("2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1"), "LoRA-only": ("2B_v9_fmix_lora_s0", "2B_v9_fmix_lora_s1")}


def signflip(v):
    """Exact two-sided sign-flip test of the mean of v against zero."""
    v = np.array([x for x in v if np.isfinite(x)])
    n = len(v)
    if n == 0:
        return None
    S = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    k = int((np.abs(S @ v) >= abs(v.sum()) - 1e-12).sum())
    return {"n": n, "k": k, "p": k / 2 ** n, "min_p": 2 / 2 ** n}


def avg(s0, s1):
    """Seed-averaged summary of two nest() results (dicts with 'rooms' and 'mean'); None if either is missing."""
    if not s0 or not s1:
        return None
    rooms = sorted(set(s0["rooms"]) & set(s1["rooms"]))
    v = np.array([(s0["rooms"][r] + s1["rooms"][r]) / 2 for r in rooms])
    seeds = [s0["mean"], s1["mean"]]
    return {"mean": float(v.mean()), "rooms_above_zero": int((v > 0).sum()), "n_rooms": len(rooms), "room_values": dict(zip(rooms, map(float, v))),
            "test": signflip(v), "seeds": seeds, "seed_mean": float(np.mean(seeds)), "seed_sd": float(np.std(seeds, ddof=1))}


def main():
    H = json.load(open(f"{ROOT}/experiments/results/explainability/revsi/heading_v1/report/report.json"))["runs"]
    out = {"rule": "see src/mvp/mechanistic_interpretability/heading_pairs_swaps/seed_average.py", "heading": {}}

    hp = lambda run, where, cond, ptype, key: H[run]["patch"].get(where, {}).get("conditions", {}).get(cond, {}).get(ptype, {}).get("all", {}).get(key)
    HEAD = [("on/original", "q/das/target", "side-only", "eff_S"), ("on/original", "q/rand/target", "side-only", "eff_S"),
            ("on/original", "q/das/facing", "side-only", "eff_S"), ("on/original", "q/whole/facing", "side-only", "eff_S"),
            ("on/original", "q/das/joint", "side-only", "eff_S"), ("on/original", "o/das", "side-only", "eff_S"),
            ("on/original", "q/das/facing", "front/back-only", "eff_F"), ("off/original", "q/das/facing", "side-only", "eff_S"),
            ("off/original", "q/whole/facing", "side-only", "eff_S")]
    for m, (a, b) in MODELS.items():
        out["heading"][m] = {f"{w}|{c}|{t}|{k}": avg(hp(a, w, c, t, k), hp(b, w, c, t, k)) for w, c, t, k in HEAD}
        out["heading"][m] = {k: v for k, v in out["heading"][m].items() if v}

    os.makedirs(f"{ROOT}/{OUT}", exist_ok=True)
    json.dump(out, open(f"{ROOT}/{OUT}/report.json", "w"), indent=1)
    print(f"-> {OUT}/report.json")


if __name__ == "__main__":
    main()
