"""Report of the learned subspaces at the upstream sites of das_method.py (no GPU; reads
results/explainability/revsi/upstream/<site>/<run>/). A follow-up to the interchange map and the final-site subspaces
(interchange_report.py), whose terms and outcomes are used here.

Terms (those of das_method.py and interchange_report.py, plus)
  baseline      the unedited pass from the start of the site in the condition's option order ("base", "o<j>/base")
  direction     to_src: side-only mirror pairs (baselines of the condition's order), the pick becomes the source's baseline
                pick; apart/to_dir: natural sources, the pick becomes the source's pick
  letter        to_letter: the pick becomes the quadrant that the recipient's prompt (in the condition's order) prints next to
                the letter of the source's pick in the source's printed order. For a mirror source in order 0 it equals
                to_src; for orders 1..3 and natural sources the two differ (natural: apart/* keep the pairs where they do)
  keep_fb       all recipients: the pick keeps the front/back half of the baseline pick
  unchanged / lr / fb / diag   natural sources, pairs whose two baseline picks are both correct (diagonally opposite)
Families: <head>/<source>[/<align>] as in das_method; "natural" pools the up to K_NAT sources of a recipient; "o123/"
pools the three re-ordered prompts; "rand" pools the random subspaces; "star" is k* of the run and site (das.json).
Estimates: [point, lower, upper, recipients with a value, denominator]; 95% intervals from 2,000 room-bootstrap resamples.
Subsets: disc, conf (confirmation rooms are held out from subspace fitting, the choice of k and the choice of the site
layer); /joint, /front, /back, /<dataset>.

  python -m mvp.mechanistic_interpretability.das.das_report [--out results/explainability/revsi/upstream] [--runs ...]
"""
import argparse, json, os, re, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import KS, N_RAND
from mvp.mechanistic_interpretability.mirror_layer_map.interchange_report import NAT_OUT, load
from mvp.mechanistic_interpretability.shared.readouts import RUNS
from mvp.mechanistic_interpretability.shared.states import plan
from mvp.mechanistic_interpretability.shared.steering import ORDERS, QUADS, orders
from mvp.mechanistic_interpretability.shared.steering_report import SHORT, Boot, subsets
from mvp.mechanistic_interpretability.das.das_method import SITES, line_quads

WIDE = ("disc", "conf")
per_k = lambda n: re.search(r"/k\d+/", n) is not None                     # a metric of one subspace dimension
base_of = lambda c: (f"o{c['order']}/" if c["order"] else "") + "base"


def values(S, rows):
    """{metric name: (numerator [recipients], denominator [recipients])} for every condition and pooled family."""
    ix, pick, na, R = S["ix"], S["pick"], S["na"], len(S["lab"])
    fb, right = lambda q: q // 2, lambda q: q % 2
    f8 = lambda x: x.astype(np.float64)
    pool = lambda V, k, v: V.__setitem__(k, (V[k][0] + v[0], V[k][1] + v[1]) if k in V else v)
    LQ = np.array([[line_quads(o) for o in orders(rows[r]["options"])] for r in S["row"]])       # [recipients, orders, letters]
    assert (LQ[:, 0] == S["letter_quad"]).all()
    letter_of = lambda r, q: (LQ[r, 0] == q[:, None]).argmax(1)            # letter (order 0) of quadrant q of recipients r
    V, mir, ar = {}, S["mirror"], np.arange(R)
    for o in range(ORDERS):
        pb = pick[:, ix[(f"o{o}/" if o else "") + "base"]]
        p = "" if not o else f"o{o}/"
        V[f"{p}base/acc"] = (f8(pb == S["lab"]), np.ones(R))
        V[f"{p}base/side_acc"] = (f8(right(pb) == right(S["lab"])), np.ones(R))
        V[f"{p}base/side_only"] = (f8((fb(pb) == fb(pb[mir])) & (right(pb) != right(pb[mir]))), np.ones(R))
    pb0 = pick[:, ix["base"]]
    for k, c in enumerate(S["C"]):
        if c["kind"] == "base":
            continue
        n, ok, o = c["name"], ~na[:, k], c["order"]
        pb, pk = pick[:, ix[base_of(c)]], pick[:, k]
        if c["source"] == "mirror":
            ps = pb[mir]
            el = ok & (fb(pb) == fb(ps)) & (right(pb) != right(ps))
            by_letter = LQ[ar, o, letter_of(mir, pb0[mir])]                # the source's order-0 letter, read in the recipient's order
            new = {"to_src": (f8(el & (pk == ps)), f8(el)), "keep_fb": (f8(ok & (fb(pk) == fb(pb))), f8(ok)),
                   "to_letter": (f8(el & (pk == by_letter)), f8(el))}
            fam = n
        else:
            j = S["natural"][:, c["k"]]
            ok = ok & (j >= 0)
            jj = np.where(j >= 0, j, 0)
            ps = np.where(j >= 0, pb0[jj], -1)
            el = ok & (pb == S["lab"]) & (ps == S["lab"][jj]) & (ps == (pb ^ 3))
            by_letter = LQ[ar, o, letter_of(jj, ps)]
            apart = el & (by_letter != ps)
            new = {"to_letter": (f8(el & (pk == by_letter)), f8(el)),
                   "apart/to_letter": (f8(apart & (pk == by_letter)), f8(apart)), "apart/to_dir": (f8(apart & (pk == ps)), f8(apart))}
            for out, x in zip(NAT_OUT, (0, 1, 2, 3)):
                new[out] = (f8(el & (pk == (pb ^ x))), f8(el))
            fam = n.replace(f"natural{c['k']}", "natural")
        for m, v in new.items():
            V[f"{n}/{m}"] = v
            if fam != n:
                pool(V, f"{fam}/{m}", v)
    for name in [n for n in V if n.startswith("o1/") and not n.startswith("o1/base")]:   # the three re-ordered prompts, pooled
        V[f"o123/{name[3:]}"] = tuple(sum(V[f"o{o}/{name[3:]}"][i] for o in range(1, ORDERS)) for i in (0, 1))
    for name in [n for n in V if n.startswith("rand0/")]:                  # the random subspaces, pooled
        V["rand/" + name[6:]] = tuple(sum(V[f"rand{r}/" + name[6:]][i] for r in range(N_RAND)) for i in (0, 1))
    tag = f"/k{S['das']['k_star']}/"
    for name in [n for n in V if tag in n]:                                # aliases at k*
        V[name.replace(tag, "/star/")] = V[name]
    return V


def report(args):
    rows = plan(args.prep)
    Ss, Vs, Ms, E = {}, {}, {}, {}
    for site in SITES:
        for r in args.runs:
            if not os.path.exists(os.path.join(ROOT, args.out, site, r, "done.npy")):
                continue
            S = Ss[site, r] = load(r, os.path.join(args.out, site), args.prep)
            Vs[site, r], Ms[site, r] = values(S, rows), subsets(S)
            E[site, r] = {}
            for sub, mask in Ms[site, r].items():
                B = Boot(S["room"], mask)
                names = [n for n in Vs[site, r] if sub in WIDE or not per_k(n)]
                E[site, r][sub] = {}
                for n in names:
                    e = B.est(Vs[site, r][n])
                    E[site, r][sub][n] = None if e is None else e + [float(np.nansum(Vs[site, r][n][1][mask]))]
    diffs = {}
    for (site, a) in Ss:                                                   # SpaceTime-VLM minus LoRA only, per seed (options site)
        b = a.replace("2B_v10_xa3_qknu", "2B_v9_fmix_lora")
        if "qknu" not in a or (site, b) not in Ss:
            continue
        mask = Ms[site, a]["conf"]
        assert (mask == Ms[site, b]["conf"]).all()
        B = Boot(Ss[site, a]["room"], mask)
        diffs[f"{site}/s{a[-1]}"] = {n: B.diff(Vs[site, a][n], Vs[site, b][n]) for n in Vs[site, a]
                                     if n in Vs[site, b] and (not per_k(n) or n.startswith("das/k") and n.endswith(("/mirror/to_src", "/natural/text/lr")))}
    out = os.path.join(ROOT, args.out)
    info = {f"{site}/{r}": {"layer": S["meta"]["layer"], "layer_shares_discovery": S["meta"]["layer_shares_discovery"], "k_star": S["das"]["k_star"],
                            "cv_score": S["das"]["score"], "cv_acc": S["das"]["acc"], "cv_n": S["das"]["n"], "checks": S["meta"]["checks"],
                            "seconds": S["meta"]["seconds"], "das_seconds": S["das"]["seconds"], "rev": S["meta"]["rev"],
                            "train": [{k: h[k] for k in ("epoch", "seconds", "loss_final", "acc_final", "loss_folds", "acc_folds")} for h in S["das"]["train"]]}
            for (site, r), S in Ss.items()}
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/das/das_report.py", "runs": args.runs, "info": info,
               "estimates": {f"{s}/{r}": e for (s, r), e in E.items()}, "diff_qknu_minus_lora": diffs}, open(f"{out}/report.json", "w"))

    T = []
    w = lambda s="": T.append(s)
    f = lambda e, pct=False: (" --" if pct else "    --    ") if e is None else (f"{100 * e[0]:3.0f}" if pct else f"{e[0]:5.2f} [{e[1]:4.2f},{e[2]:4.2f}]")
    g = lambda key, sub, n: E[key][sub].get(n)
    n_of = lambda e: "-" if e is None else str(round(e[4]))
    w("Learned subspaces at the upstream sites (question tokens, option lines): follow-up to the interchange map (see the module docstring)")
    w()
    w("1. Site layers (chosen on discovery rooms), checks and unedited performance (conf)")
    for key, S in Ss.items():
        site, r = key
        c, m = S["meta"]["checks"], S["meta"]
        md = lambda k: "--" if c.get(k) is None else f"{c[k]['median']:.3f}/{c[k]['max']:.3f}"
        w(f"  {site:8s} {SHORT(r):8s} layer {m['layer']} (discovery whole-state share {max(m['layer_shares_discovery']):.3f}); site tokens {m['site_tokens']}; "
          f"base vs stored {md('base_vs_stored_max_abs')}, same pick {c['base_same_pick']:.3f}, vs record {md('base_vs_record_max_abs')}, "
          f"whole vs interchange {md('whole_vs_interchange_max_abs')}, edited full vs cached {md('edited_full_vs_cached_max_abs')}, grad vs no-grad "
          f"{c['grad_vs_nograd_max_abs']:.3f}; {m['seconds'] / 60:.0f} min (subspaces {S['das']['seconds'] / 60:.0f})")
        w(f"  {'':17s} acc {f(g(key, 'conf', 'base/acc'))} side acc {f(g(key, 'conf', 'base/side_acc'))} side-only pairs {f(g(key, 'conf', 'base/side_only'))}"
          f"  n {n_of(g(key, 'conf', 'base/acc'))}")
    w()
    w("2. Choice of k on discovery rooms: out-of-fold share of examples whose pick becomes the target (m mirror, n natural), k*")
    for key, S in Ss.items():
        d = S["das"]
        w(f"  {key[0]:8s} {SHORT(key[1]):8s} k* {d['k_star']}; examples {d['n']}: " + "  ".join(
            f"{k}: {d['score'][str(k)]:.2f} (m {d['acc']['mirror'][str(k)]:.2f}" + ("" if not d["n"]["natural"] else f", n {d['acc']['natural'][str(k)]:.2f}") + ")" for k in KS))
    w()
    for sub in ("conf", "conf/joint", "disc"):
        w(f"3. {sub}: mirror source, printed order: to_src keep_fb (n) | re-ordered prompts (orders 1-3 pooled): to_src | to_letter (n), "
          "per alignment at the options site")
        for key in Ss:
            site = key[0]
            w(f"  {site} {SHORT(key[1])}  k* {Ss[key]['das']['k_star']}")
            heads = [("whole state", "whole"), ("das k*", "das/star")] + ([("das k* out-of-fold", "dascv/star")] if sub == "disc" else []) + \
                    [("pca at k*", "pca/star"), ("random at k*", "rand/star")]
            for lab, h in heads:
                s = f"    {lab:20s} {f(g(key, sub, h + '/mirror/to_src'))} {f(g(key, sub, h + '/mirror/keep_fb'))} ({n_of(g(key, sub, h + '/mirror/to_src'))})"
                for al in (("",) if site == "question" else ("/slot", "/text")):
                    m = f"o123/{h}/mirror{al}"
                    if g(key, sub, m + "/to_src") is not None:
                        s += f" | {al[1:] or 'same'}: {f(g(key, sub, m + '/to_src'))} | {f(g(key, sub, m + '/to_letter'))} ({n_of(g(key, sub, m + '/to_src'))})"
                w(s)
        w()
    w("4. Options site, natural sources (conf): outcomes unchanged / lr / fb / diag | where letter and direction differ: to_dir | to_letter (pairs)")
    for key in [k for k in Ss if k[0] == "options"]:
        w(f"  {SHORT(key[1])}")
        for lab, h in [("whole state", "whole"), ("das k*", "das/star"), ("pca at k*", "pca/star"), ("random at k*", "rand/star")]:
            for al in ("slot", "text"):
                nm = f"{h}/natural/{al}" if h in ("whole", "das/star") else f"{h}/natural0/{al}"
                if g(key, "conf", nm + "/diag") is None:
                    continue
                w(f"    {lab:14s} {al:4s} " + " ".join(f(g(key, 'conf', f'{nm}/{o}')) for o in NAT_OUT)
                  + f" ({n_of(g(key, 'conf', nm + '/diag'))}) | {f(g(key, 'conf', nm + '/apart/to_dir'))} | {f(g(key, 'conf', nm + '/apart/to_letter'))}"
                  f" ({n_of(g(key, 'conf', nm + '/apart/to_dir'))})")
    w()
    w("5. By k, conf, mirror source printed order: to_src (percent) | re-ordered, slot alignment at the options site: to_src / to_letter (percent)")
    for key in Ss:
        w(f"  {key[0]} {SHORT(key[1])}")
        al = "" if key[0] == "question" else "/slot"
        for b in ("das", "pca", "rand"):
            w(f"    {b:5s} " + "   ".join(f"k{k}: {f(g(key, 'conf', f'{b}/k{k}/mirror/to_src'), 1)}"
                                         + (f" | {f(g(key, 'conf', f'o123/das/k{k}/mirror{al}/to_src'), 1)}/{f(g(key, 'conf', f'o123/das/k{k}/mirror{al}/to_letter'), 1)}" if b == "das" else "")
                                         for k in KS))
    w()
    w("6. Subsets of the confirmation rooms: whole state and das at k*, mirror source, printed order: to_src (keep_fb)")
    for key in Ss:
        w(f"  {key[0]} {SHORT(key[1])}")
        for sub in [s for s in Ms[key] if s.startswith("conf")]:
            w(f"    {sub:22s} acc {f(g(key, sub, 'base/acc'))} | whole {f(g(key, sub, 'whole/mirror/to_src'))} ({f(g(key, sub, 'whole/mirror/keep_fb'))}) | "
              f"das {f(g(key, sub, 'das/star/mirror/to_src'))} ({f(g(key, sub, 'das/star/mirror/keep_fb'))}) n {n_of(g(key, sub, 'whole/mirror/to_src'))}")
    w()
    w("7. Options site, SpaceTime-VLM minus LoRA only, same seed, conf (k* may differ between the runs)")
    fd = lambda e: "    --    " if e is None else f"{e[0]:+5.2f} [{e[1]:+5.2f},{e[2]:+5.2f}]"
    for s, d in diffs.items():
        w(f"  {s}")
        for n in ("base/acc", "whole/mirror/to_src", *(f"das/k{k}/mirror/to_src" for k in KS), "o123/das/star/mirror/text/to_src",
                  *(f"das/k{k}/natural/text/lr" for k in KS), "whole/natural/text/apart/to_dir"):
            w(f"    {n:36s} {fd(d.get(n))}")
    open(f"{out}/report.txt", "w").write("\n".join(T) + "\n")
    print("\n".join(T))
    print(f"-> {out}/report.json, report.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi/upstream")
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    report(ap.parse_args())


if __name__ == "__main__":
    main()
