"""The heading table of the paper (tab:heading)."""
import json, os
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps import heading_report as R

MODELS = {"SpaceTime-VLM": "2B_v10_xa3_qknu", "Additive": "2B_v9_fmix_additive"}
ROWS = [("Q at the facing name", "on", "q/das/facing"), ("principal directions at the facing name", "on", "q/pca/facing"),
        ("random subspaces at the facing name", "on", "q/rand/facing"), ("Q at the facing name, fusion off", "off", "q/das/facing"),
        ("Q at the target's name", "on", "q/das/target"), ("whole state at the facing name", "on", "q/whole/facing")]
NO_EDIT = "q/identity/target"
OUT = "experiments/results/explainability/paper_figs/heading_table.json"


def row(H, fus, name):
    """[log-odds shift L/R, F/B, share on the other side L/R, F/B] of one edit, room means of one seed."""
    f = H.cj["fusion"].index(fus)
    U = H.units(f, 0, name)
    a = H.summary(U, ("eff_S", "side_to_src"), H.ptype == "side-only")
    b = H.summary(U, ("eff_F", "fb_to_src"), H.ptype == "front/back-only")
    return np.array([a["eff_S"]["mean"], b["eff_F"]["mean"], a["side_to_src"]["mean"], b["fb_to_src"]["mean"]])


def main():
    I = json.load(open(f"{ROOT}/{R.OUT}/select/items.json"))
    out = {"rule": "see src/mvp/mechanistic_interpretability/heading_pairs_swaps/heading_tables.py", "models": {}}
    for model, run in MODELS.items():
        Hs = [R.Heading(f"{run}_s{s}", I, f"{ROOT}/{R.OUT}") for s in (0, 1)]
        out["models"][model] = {}
        print(f"{model}: log-odds shift L/R F/B | switched (pp vs no edit) L/R F/B   [seed 0 ; seed 1]")
        for label, fus, name in ROWS:
            per_seed = []
            for H in Hs:
                v, base = row(H, fus, name), row(H, fus, NO_EDIT)
                per_seed.append(np.r_[v[:2], 100 * (v[2:] - base[2:])])
            per_seed = np.array(per_seed)
            m = per_seed.mean(0)
            out["models"][model][label] = {"logodds_lr": m[0], "logodds_fb": m[1], "switched_pp_lr": m[2], "switched_pp_fb": m[3],
                                           "seeds": per_seed.tolist()}
            print(f"  {label:42s} {m[0]:+.2f} {m[1]:+.2f} | {m[2]:+4.0f} {m[3]:+4.0f}   [" +
                  " ; ".join(" ".join(f"{x:+.2f}" for x in r) for r in per_seed) + "]")
    os.makedirs(os.path.dirname(f"{ROOT}/{OUT}"), exist_ok=True)
    json.dump(out, open(f"{ROOT}/{OUT}", "w"), indent=1, default=float)
    print("->", OUT)


if __name__ == "__main__":
    main()
