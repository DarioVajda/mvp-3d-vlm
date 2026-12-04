"""Aggregate the broad module map and the fine module x row x layer maps (patch_donor.py, patch_contrast.py records).
Login node, numpy only. Writes aggregate.json next to this file.

Scores (raw logit units, from the stored option logits at t):
  C (donor):  m = z_y - logsumexp_{a != y} z_a, y the benchmark answer.
              R = m(D <- C_S) - m(D)   (clean component inserted into a donor run; > 0 restores)
              L = m(C) - m(C <- D_S)   (donor component inserted into the clean run; > 0 disrupts)
              averaged over the three donors within a question, then over questions.
  A, B:       d = z_ans(a) - z_ans(b) in the one option list of the case.
              b<-a: d(b <- a_S) - d(b)   (> 0: the component of run a moves run b towards a's answer)
              a<-b: d(a) - d(a <- b_S)   (> 0: the component of run b moves run a away from a's answer)
Cell status: verified zero (no-op: stored source and recipient values equal, or a prefix row within tolerance;
effect 0 by construction, not run), n/a (row not alignable in a case, or module absent). A cell's mean is over the
cases where it is run or a no-op; n per cell is stored. Intervals: 95% percentile bootstrap over source videos
(10,000 draws, seed 0); in these discovery sets every case has its own video, so this is a bootstrap over cases.
"""
import glob, json, os
import numpy as np

ROOT = "/shared/workspace/povejmo/math/projects/mvp/.worktrees/interpretability"
RUNS = {"2B_v10_xa3_qknu_s0": "SpaceTime-VLM", "2B_v9_fmix_additive_s0": "additive"}
DRAWS = 10000


def lse(x):
    m = max(x); return m + np.log(sum(np.exp(v - m) for v in x))


def margin(z, y):
    return z[y] - lse([v for i, v in enumerate(z) if i != y])


def boot(vals, groups):
    """mean and 95% interval over groups (videos)."""
    vals, groups = np.asarray(vals, float), np.asarray(groups)
    u = np.unique(groups)
    per = np.array([vals[groups == g].mean() for g in u])
    w = np.array([(groups == g).sum() for g in u])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(u), (DRAWS, len(u)))
    means = (per[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return float(vals.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def records(run, pattern):
    files = [f for f in sorted(glob.glob(f"{ROOT}/results/patch_donor/{run}/{pattern}")) if "smoke" not in f]
    return [json.loads(l) for f in files for l in open(f)]


def broad(run):
    """{direction: {site|mask: per-question score}}, question videos, gap m(C) - mean_k m(D_k)."""
    R = records(run, "broad_shard*of*.jsonl")
    scores, vids, gap = {"R": {}, "L": {}}, [], []
    for q in R:
        y = q["letters"].index(q["gt"])
        m = {k: margin(v["z"], y) for k, v in q["baseline"].items()}
        donors = sorted(k for k in m if k != "clean")
        gap.append(m["clean"] - np.mean([m[k] for k in donors]))
        acc = {}
        for r in q["rows"]:
            key = f"{r['site']}|{r['mask']}"
            mp = margin(r["z"], y)
            if r["dir"] == "D<-C":
                acc.setdefault(("R", key), []).append(mp - m[r["donor"]])
            else:
                acc.setdefault(("L", key), []).append(m["clean"] - mp)
        for (d, key), v in acc.items():
            assert len(v) == len(donors), (q["id"], d, key, len(v))
            scores[d].setdefault(key, []).append(float(np.mean(v)))
        vids.append(q["video"])
    out = {"n": len(R), "gap": boot(gap, vids), "cells": {}}
    for d in scores:
        for key, v in scores[d].items():
            assert len(v) == len(R)
            mean, ci = boot(v, vids)
            out["cells"][f"{d}|{key}"] = {"mean": mean, "ci": ci, "share_pos": float(np.mean(np.array(v) > 0))}
    return out


def fine(run, contrast):
    R = records(run, f"fine_{contrast}_shard*of*.jsonl")
    per = {}          # (dirkind, site, row) -> list of (video, value)
    rows_n, skipped, noop_only = {}, {}, {}
    invariant = [c["case"] for c in R if contrast != "C" and "b" not in c["answers"]]
    R = [c for c in R if c["case"] not in invariant]        # changed-label cases only; invariant ones reported apart
    for c in R:
        L = c["letters"]
        base = {s: v["z"] for s, v in c["baseline"].items()}
        if contrast == "C":
            y = L.index(c["answers"]["ref"])
            score = lambda z: margin(z, y)
            kind = lambda tag: "R" if tag.endswith("<-clean") else "L"
            def eff(tag, z):
                rcp, src = tag.split("<-")
                return score(z) - score(base[rcp]) if kind(tag) == "R" else score(base["clean"]) - score(z)
        else:
            ia, ib = L.index(c["answers"]["a"]), L.index(c["answers"]["b"])
            score = lambda z: z[ia] - z[ib]
            kind = lambda tag: tag
            def eff(tag, z):
                return score(z) - score(base["b"]) if tag == "b<-a" else score(base["a"]) - score(z)
        acc = {}
        for cell in c["cells"]:
            acc.setdefault((kind(cell["dir"]), cell["site"], cell["row"]), []).append(eff(cell["dir"], cell["z"]))
        nn = {}
        for nz in c["noop"]:
            key = (kind(nz["dir"]), nz["site"], nz["row"])
            acc.setdefault(key, []).append(0.0)
            nn[key] = nn.get(key, 0) + 1
        ndir = {}
        for tag in c["directions"]:
            ndir[kind(tag)] = ndir.get(kind(tag), 0) + 1
        for key, v in acc.items():
            assert len(v) == ndir[key[0]], (c["case"], key, len(v), ndir[key[0]])     # every donor present
            per.setdefault(key, []).append((c["video"], float(np.mean(v))))
            if nn.get(key, 0) == ndir[key[0]]:                                         # a no-op for every donor of the case
                noop_only.setdefault(key, []).append(1)
        for tag, rs in c["skipped"].items():
            for row, why in rs.items():
                skipped.setdefault(f"{kind(tag)}|{row}", {}).setdefault(why, 0)
                skipped[f"{kind(tag)}|{row}"][why] += 1
    cells = {}
    for (d, site, row), v in per.items():
        vids, vals = zip(*v)
        mean, ci = boot(vals, vids)
        n_noop = len(noop_only.get((d, site, row), []))
        cells[f"{d}|{site}|{row}"] = {"mean": mean, "ci": ci, "n": len(vals), "n_noop": n_noop,
                                       "share_pos": float(np.mean(np.array(vals) > 0))}
    rows = sorted({k.split("|")[2] for k in cells})
    return {"n_cases": len(R), "n_videos": len({c["video"] for c in R}), "cells": cells, "skipped": skipped, "rows": rows,
            "failed": [c["case"] for c in R if c["failed"]], "invariant_excluded": invariant}


if __name__ == "__main__":
    out = {"broad": {}, "fine": {}}
    for run in RUNS:
        out["broad"][run] = broad(run)
        for con in ["C", "A", "B_reflection"]:
            out["fine"].setdefault(con, {})[run] = fine(run, con)
            f = out["fine"][con][run]
            print(run, con, f["n_cases"], "cases", f["n_videos"], "videos", len(f["cells"]), "cells", "failed", f["failed"], "skipped", f["skipped"])
        print(run, "broad gap", out["broad"][run]["gap"])
    json.dump(out, open(f"{ROOT}/results/figures/module_maps/aggregate.json", "w"))
