"""Report of the interchange map and the learned subspaces of interchange.py (no GPU; reads
results/explainability/revsi/interchange/<run>/). A follow-up to the two-site test reported by steering_report.py.

Terms (those of interchange.py, plus)
  p, LO_LR      softmax of the four letter logits of a pass in quadrant order; LO_LR = log P(right) - log P(left)
  pick          the quadrant of largest p; its side and its front/back half
  baseline      the unedited cached pass that starts at the same token and uses the same option order as the condition
                ("base" for conditions that start at v, "q/base" at qend, "t/base" of the order at t)
  source        mirror: the other member of the recipient's mirror pair (same prompt tokens, flipped video);
                natural: an original-video question of another room whose label is the diagonally opposite quadrant
  side-only pair   a mirror pair whose two baseline picks have the same front/back half and different sides
Per-recipient outcomes (means over recipients; frac_LR is a ratio of sums)
  to_src        side-only pairs: the pick becomes the source's baseline pick
  keep_fb       all recipients: the pick keeps the front/back half of the baseline pick
  frac_LR       change of LO_LR towards the source's baseline LO_LR, as a share of the distance to it
  to_letter     option orders 1..3, side-only pairs: the pick becomes the quadrant that this order prints next to the
                letter the source picked in order 0 (the edit carries states of order-0 passes; to_src asks for the
                source's quadrant instead, and the two differ in every order but 0)
  unchanged / lr / fb / diag   natural sources, pairs whose two baseline picks are both correct (so diagonally opposite):
                the pick stays, changes side only, changes front/back only, changes both (= the source's pick).
                "natj": recipient and source correct in all four runs. Pooled over the up to three sources of a recipient
                ("natural"), or the first source alone ("natural0", the only one the control subspaces were run with).
  to_letter     natural sources, the same pairs: the pick becomes the quadrant that the recipient's prompt prints next
                to the letter of the source's baseline pick (the two prompts order their options independently)
  apart/to_letter, apart/to_dir   the pairs among them where that quadrant is not the source's: the pick becomes the
                quadrant of the source's letter, or the source's quadrant (two exclusive outcomes on the same pairs)
  o123/...      a metric pooled over the three re-ordered recipient prompts (orders 1..3)
  by/<d>/<o>    the four outcomes among the pairs where that quadrant is the recipient's own (d = unchanged), its side
                flip (lr), its front/back flip (fb) or the source's quadrant (diag): a state that holds the answer
                letter predicts o = d, one that holds the direction predicts o = diag in every row
Families
  seg/<s>/L<l>, pos/<p>/L<l>, joint/<set>/L<l>   res@l of the source at those text positions replaces the recipient's
  visual/L<l>   res@l of the source at every position of the visual block (all layers above l follow)
  vread/L<l>    layer l alone reads the source's visual block (its cached keys and values or recurrent state)
  final/<src>/full   the whole final-site state of the source
  das/<axis>/k<k>/<src>   only its component in the subspace fitted for that axis on all discovery pairs
  dascv/...     the same with the subspace fitted without the fold of the recipient's room (discovery recipients)
  rand, pca, union   control subspaces of the same k: random, the top principal directions of the discovery states,
                and the span of the LR and FB subspaces (2k dimensions)
  "star"        the k* of the axis, chosen by interchange.das_select on discovery rooms before the main pass
  opt/own, opt/src, opt/other   position-aligned view of pos/<p>: the five tokens of the option line that holds the
                recipient's baseline pick, the source's baseline pick, and the mean of the two remaining lines
Estimates in report.json: [point, lower, upper, recipients of the subset with a value, denominator]; the "n" printed is the
denominator (eligible recipients for mirror sources, eligible pairs for natural sources).
Intervals: 95%, 2,000 bootstrap resamples of rooms; differences between the two models of a seed use the same resamples.
Subsets: disc, conf (confirmation rooms are held out from subspace fitting and from the choice of k); /joint: recipients
all four runs answer correctly; /front, /back: half of the baseline pick; /<dataset>.

  python -m mvp.mechanistic_interpretability.mirror_layer_map.interchange_report [--out results/explainability/revsi/interchange] [--runs ...]
"""
import argparse, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import DAS_AXES, KS, N_LAYERS, N_RAND, SEGS_Q, SEGS_V, TAIL
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import letters
from mvp.mechanistic_interpretability.shared.readouts import AXES, RUNS
from mvp.mechanistic_interpretability.shared.states import plan
from mvp.mechanistic_interpretability.shared.steering import K_NAT, ORDERS, QUADS
from mvp.mechanistic_interpretability.shared.steering_report import HALF, SHORT, Boot, subsets

OPT0, OPT_LEN, N_OPT = 5, 5, 4                                             # tail position of "A"; tokens per option line
OPT_TOKENS = ("letter", ".", "front/back word", "left/right word", "newline")
NAT_OUT = ("unchanged", "lr", "fb", "diag")
ROWS_V = ("visual", "vread", *(f"seg/{s}" for s in SEGS_V), "joint/question", "joint/text_not_t", "joint/text")
ROWS_Q = ("pos/0", *(f"seg/{s}" for s in SEGS_Q), "joint/tail_not_t", "joint/tail", f"pos/{TAIL - 1}")
LAYERS = {"visual": range(-1, N_LAYERS - 1)}                               # every other family: range(N_LAYERS)


def load(run, out, prep):
    d = os.path.join(ROOT, out, run)
    C, rec = json.load(open(f"{d}/conditions.json")), json.load(open(f"{d}/recipients.json"))
    assert np.load(f"{d}/done.npy").all(), f"{run}: unfinished"
    assert C["quadrants"] == list(QUADS) and [r["row"] for r in rec] == C["recipients"]
    L = np.load(f"{d}/logits.npy").astype(np.float64)                      # [recipients, conditions, 4]
    na = np.isnan(L[..., 0])
    Lz = np.where(na[..., None], 0.0, L)
    P = np.exp(Lz - Lz.max(-1, keepdims=True))
    P /= P.sum(-1, keepdims=True)
    pick = np.where(na, -1, Lz.argmax(-1))
    S = {"run": run, "C": C["conditions"], "ix": {n: i for i, n in enumerate(C["names"])}, "pick": pick, "na": na,
         "meta": json.load(open(f"{d}/meta.json")), "das": json.load(open(f"{d}/das.json")),
         "lo": {ax: np.where(na, np.nan, np.log(P[..., HALF[ax]].sum(-1)) - np.log(P[..., ~HALF[ax]].sum(-1))) for ax in AXES},
         "half": {ax: np.where(na, np.nan, HALF[ax][pick]) for ax in AXES}}
    at = {r["row"]: n for n, r in enumerate(rec)}
    S["lab"] = np.array([QUADS.index(r["quadrant"]) for r in rec])
    S["mirror"] = np.array([at[r["mirror"][0]] for r in rec])
    S["natural"] = np.array([[at.get(j, -1) for j in r["natural"]] + [-1] * (K_NAT - len(r["natural"])) for r in rec])   # -1: not run (--limit)
    S["natural_joint"] = np.array([list(r.get("natural_all_correct", [])) + [False] * (K_NAT - len(r["natural"])) for r in rec])
    for k in ("room", "partition", "dataset", "condition", "id", "row"):
        S[k] = np.array([r[k] for r in rec])
    S["joint"] = np.array([all(r["correct"].values()) for r in rec])
    rows = plan(prep)
    S["letter_quad"] = np.array([[QUADS.index(letters(rows[r["row"]]["options"])[a]) for a in "ABCD"] for r in rec])   # order 0
    assert (np.sort(S["letter_quad"], 1) == np.arange(4)).all()
    return S


def base_name(c):
    return {"v": "base", "q": "q/base"}.get(c["start"], (f"o{c['order']}/" if c["order"] else "") + "t/base")


def values(S):
    """{metric name: (numerator [recipients], denominator [recipients])} for every condition and aligned family."""
    ix, pick, na, lo, R = S["ix"], S["pick"], S["na"], S["lo"]["LR"], len(S["lab"])
    fb, right = lambda q: q // 2, lambda q: q % 2
    V, mir = {}, S["mirror"]
    f8 = lambda x: x.astype(np.float64)
    pool = lambda a, b: (a[0] + b[0], a[1] + b[1])
    for b in {base_name(c) for c in S["C"]}:
        pb = pick[:, ix[b]]
        V[f"{b}/acc"] = (f8(pb == S["lab"]), np.ones(R))
        V[f"{b}/side_acc"] = (f8(right(pb) == right(S["lab"])), np.ones(R))
        V[f"{b}/fb_acc"] = (f8(fb(pb) == fb(S["lab"])), np.ones(R))
        ps = pb[mir]
        V[f"{b}/side_only"] = (f8((fb(pb) == fb(ps)) & (right(pb) != right(ps))), np.ones(R))
    for k, c in enumerate(S["C"]):
        if c["kind"] == "base":
            continue
        n, b, ok = c["name"], ix[base_name(c)], ~na[:, k]
        pb, pk = pick[:, b], pick[:, k]
        if c.get("source", "mirror") == "mirror":
            ps = pb[mir]
            el = ok & (fb(pb) == fb(ps)) & (right(pb) != right(ps))
            V[f"{n}/to_src"] = (f8(el & (pk == ps)), f8(el))
            V[f"{n}/keep_fb"] = (f8(ok & (fb(pk) == fb(pb))), f8(ok))
            dist = np.where(ok, lo[mir, b] - lo[:, b], 0.0)
            V[f"{n}/frac_LR"] = (np.where(ok, (lo[:, k] - lo[:, b]) * np.sign(dist), 0.0), np.abs(dist))
            if c["order"] and c["kind"] in ("final", "das"):               # the source state is that of an order-0 pass
                ps0 = pick[mir, ix["t/base"]]
                js = (S["letter_quad"] == ps0[:, None]).argmax(1)
                by_letter = S["letter_quad"][np.arange(R), (js + c["order"]) % N_OPT]
                V[f"{n}/to_letter"] = (f8(el & (pk == by_letter)), f8(el))
        else:
            j = S["natural"][:, c["k"]]
            ok = ok & (j >= 0)
            ps = np.where(j >= 0, pick[j, ix["t/base"]] if c["order"] else pb[j], -1)    # the source state is that of an order-0 pass
            el = ok & (pb == S["lab"]) & (ps == S["lab"][j]) & (ps == (pb ^ 3))
            elj = el & S["joint"] & S["natural_joint"][:, c["k"]]
            fam = n.replace(f"natural{c['k']}", "natural")
            js = (S["letter_quad"][j] == ps[:, None]).argmax(1)            # the letter of the source's pick, in the source's prompt
            by_letter = S["letter_quad"][np.arange(R), (js + c["order"]) % N_OPT]    # what the recipient's prompt prints next to that letter
            apart = el & (by_letter != (pb ^ 3))
            new = {"to_letter": (f8(el & (pk == by_letter)), f8(el)),
                   "apart/to_letter": (f8(apart & (pk == by_letter)), f8(apart)), "apart/to_dir": (f8(apart & (pk == (pb ^ 3))), f8(apart))}
            for o, x in zip(NAT_OUT, (0, 1, 2, 3)):
                new[o] = (f8(el & (pk == (pb ^ x))), f8(el))
                new[f"natj/{o}"] = (f8(elj & (pk == (pb ^ x))), f8(elj))
                for d, y in zip(NAT_OUT, (0, 1, 2, 3)):
                    eld = el & (by_letter == (pb ^ y))
                    new[f"by/{d}/{o}"] = (f8(eld & (pk == (pb ^ x))), f8(eld))
            for m, v in new.items():
                if not m.startswith("natj/"):
                    V[f"{n}/{m}"] = v
                V[f"{fam}/{m}"] = pool(V[f"{fam}/{m}"], v) if f"{fam}/{m}" in V else v
    for name in [n for n in V if n.startswith("o1/")]:                     # the three re-ordered prompts, pooled
        V[f"o123/{name[3:]}"] = tuple(sum(V[f"o{o}/{name[3:]}"][i] for o in range(1, ORDERS)) for i in (0, 1))
    for kk in KS:                                                          # the random subspaces, pooled
        for sn, ms in (("mirror", ("to_src", "keep_fb", "frac_LR")), ("natural0", NAT_OUT)):
            for mt in ms:
                parts = [V[f"rand{r}/k{kk}/{sn}/{mt}"] for r in range(N_RAND)]
                V[f"rand/k{kk}/{sn}/{mt}"] = (sum(p[0] for p in parts), sum(p[1] for p in parts))
    star = S["das"]["k_star"]
    for name in list(V):                                                   # aliases at the k* of each axis
        for ax in DAS_AXES:
            tag = f"/k{star[ax]}/"
            if tag not in name:
                continue
            head = name.split(tag)[0]
            if head.split("/")[-2:] in (["das", ax], ["dascv", ax]):
                V[name.replace(tag, "/star/")] = V[name]
            elif head.split("/")[-1] in ("rand", "pca", "union"):
                V[name.replace(tag, f"/star{ax}/")] = V[name]
    pb = pick[:, ix["q/base"]]                                             # the option lines, aligned to the picks
    own, src_ = (S["letter_quad"] == pb[:, None]).argmax(1), (S["letter_quad"] == pb[mir][:, None]).argmax(1)
    el = (fb(pb) == fb(pb[mir])) & (right(pb) != right(pb[mir]))
    for l in range(N_LAYERS):
        for t, tn in enumerate(OPT_TOKENS):
            hit = np.zeros((N_OPT, R))
            for o in range(N_OPT):
                k = ix[f"pos/{OPT0 + OPT_LEN * o + t}/L{l}"]
                hit[o] = el & (pick[:, k] == pb[mir])
            ar = np.arange(R)
            V[f"opt/own/{tn}/L{l}/to_src"] = (hit[own, ar], f8(el))
            V[f"opt/src/{tn}/L{l}/to_src"] = (hit[src_, ar], f8(el))
            V[f"opt/other/{tn}/L{l}/to_src"] = ((hit.sum(0) - hit[own, ar] - hit[src_, ar]) / 2, f8(el))
    return V


WIDE = ("disc", "conf")                                                    # the subsets every metric is estimated on


def report(args):
    Ss = {r: load(r, args.out, args.prep) for r in args.runs}
    S0 = Ss[args.runs[0]]
    assert all((S["row"] == S0["row"]).all() for S in Ss.values())
    Vs = {r: values(S) for r, S in Ss.items()}
    Ms = {r: subsets(S) for r, S in Ss.items()}
    E = {r: {} for r in Ss}
    boots = {}
    for r, S in Ss.items():
        for sub, mask in Ms[r].items():
            B = boots[r, sub] = Boot(S["room"], mask)
            names = [n for n in Vs[r] if sub in WIDE or not n.startswith(("pos/", "opt/"))]
            E[r][sub] = {n: B.est(Vs[r][n]) for n in names}
            for n, e in E[r][sub].items():                                 # fifth entry: the denominator (eligible recipients or pairs)
                if e is not None:
                    e.append(float(np.nansum(Vs[r][n][1][mask])))
    diffs = {}
    for a in args.runs:                                                    # SpaceTime-VLM minus LoRA only, per seed
        b = a.replace("2B_v10_xa3_qknu", "2B_v9_fmix_lora")
        if "qknu" not in a or b not in Ss:
            continue
        for sub in ("conf", "disc"):
            mask = Ms[a][sub]                                              # the partition: the same recipients in both runs
            assert (mask == Ms[b][sub]).all()
            B = Boot(S0["room"], mask)
            diffs.setdefault(f"s{a[-1]}", {})[sub] = {n: B.diff(Vs[a][n], Vs[b][n]) for n in Vs[a]
                                                      if n in Vs[b] and not n.startswith(("pos/", "opt/")) and "/star" not in n}
    out = os.path.join(ROOT, args.report_out or args.out)
    os.makedirs(out, exist_ok=True)
    info = {r: {"k_star": S["das"]["k_star"], "cv_score": S["das"]["score"], "cv_acc": S["das"]["acc"], "cv_n": S["das"]["n"],
                "train": [{k: h[k] for k in ("epoch", "loss_final", "acc_final", "loss_folds", "acc_folds")} for h in S["das"]["train"]],
                "checks": S["meta"]["checks"], "seconds": S["meta"]["seconds"], "rev": S["meta"]["rev"], "pairs": S["meta"]["pairs"],
                "straddling_tokens": S["meta"]["straddling_tokens"]} for r, S in Ss.items()}
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/mirror_layer_map/interchange_report.py", "runs": args.runs, "info": info, "estimates": E, "diff_qknu_minus_lora": diffs},
              open(f"{out}/report.json", "w"))

    T = []
    w = lambda s="": T.append(s)
    f = lambda e, pct=False: (" --" if pct else "    --    ") if e is None else (f"{e[0]:5.2f} [{e[1]:4.2f},{e[2]:4.2f}]" if not pct else f"{100 * e[0]:3.0f}")
    g = lambda r, sub, n: E[r][sub].get(n)
    n_of = lambda e: "-" if e is None else str(round(e[4]))               # eligible recipients (mirror) or pairs (natural)
    pairs = lambda r, sub, n: n_of(g(r, sub, n))
    w("Interchange map and learned subspaces at the final site: follow-up to the two-site test (see the module docstring for terms)")
    w(f"runs: {', '.join(args.runs)}")
    w()
    w("1. Checks (max abs difference of letter logits unless stated) and unedited performance")
    for r, S in Ss.items():
        c = S["meta"]["checks"]
        md = lambda k: "--" if c[k] is None else f"{c[k]['median']:.3f}/{c[k]['max']:.3f}"
        w(f"  {SHORT(r):8s} cached base vs stored (median/max) {md('base_vs_stored_max_abs')}, same pick {c['base_same_pick']:.3f}; q base vs base {md('q_base_vs_base')}; "
          f"t base vs base {md('t_base_vs_base')}; joint text vs visual of source {md('joint_text_vs_visual_of_source')}; final-site state rel. {md('final_site_rel_diff')}; "
          f"final/mirror/full vs steering job {md('final_full_vs_steer')}; edited full vs cached {md('edited_full_vs_cached')}; "
          f"full base vs stored {md('full_base_vs_stored')}; grad vs no-grad pass {c['grad_vs_nograd_max_abs']:.3f}; {S['meta']['seconds'] / 60:.0f} min")
    for sub in ("disc", "conf", "conf/joint"):
        w(f"  unedited, {sub}:")
        for r in Ss:
            w(f"    {SHORT(r):8s} quadrant acc {f(g(r, sub, 'base/acc'))}  side acc {f(g(r, sub, 'base/side_acc'))}  front/back acc {f(g(r, sub, 'base/fb_acc'))}  "
              f"side-only pairs {f(g(r, sub, 'base/side_only'))}  n {n_of(g(r, sub, 'base/acc'))}")
    w()
    w("2. Choice of k on discovery rooms (out-of-fold share of examples whose pick becomes the target; score = mean of mirror and natural)")
    for r, S in Ss.items():
        d = S["das"]
        w(f"  {SHORT(r):8s} k* {d['k_star']}; examples {d['n']}; final-fit training loss by k, first -> last epoch: "
          + " ".join(f"{np.mean(a):.2f}->{np.mean(b):.2f}" for a, b in zip(d["train"][0]["loss_final"], d["train"][-1]["loss_final"])))
        for ax in DAS_AXES:
            w(f"      {ax:2s} k: " + "  ".join(f"{k}: {d['score'][ax][str(k)]:.2f} (m {d['acc']['mirror'][ax][str(k)]:.2f}, n {d['acc']['natural'][ax][str(k)]:.2f})" for k in KS))
    w()
    for sub in ("conf", "conf/joint", "disc"):
        w(f"3. Final site, {sub}: mirror sources (to_src on side-only pairs, keep_fb) | natural sources (shares of the four outcomes, to_letter, eligible pairs). "
          "Second block of a run: the subspace of each axis and the control subspaces at its k*, natural columns with the first source only")
        for r in Ss:
            w(f"  {SHORT(r)}  k* {Ss[r]['das']['k_star']}")
            rows = [("whole state", "final/mirror/full", "final/natural/full")] + \
                   [(f"das {ax} k*", f"das/{ax}/star/mirror", f"das/{ax}/star/natural") for ax in DAS_AXES]
            if sub == "disc":
                rows += [(f"das {ax} k* out-of-fold", f"dascv/{ax}/star/mirror", f"dascv/{ax}/star/natural") for ax in DAS_AXES]
            for lab, m, n in rows:
                w(f"    {lab:24s} to_src {f(g(r, sub, m + '/to_src'))} keep_fb {f(g(r, sub, m + '/keep_fb'))} n {n_of(g(r, sub, m + '/to_src')):>3s} | "
                  + " ".join(f"{o} {f(g(r, sub, n + '/' + o))}" for o in NAT_OUT) + f" to_letter {f(g(r, sub, n + '/to_letter'))} pairs {pairs(r, sub, n + '/diag')}")
            for ax in DAS_AXES:
                for lab, m in [(f"das {ax} k*", f"das/{ax}/star")] + [(f"{b} at k*_{ax}", f"{b}/star{ax}") for b in ("rand", "pca", "union")]:
                    w(f"    {lab:24s} to_src {f(g(r, sub, m + '/mirror/to_src'))} {'':24s}     | "
                      + " ".join(f"{o} {f(g(r, sub, m + '/natural0/' + o))}" for o in NAT_OUT) + f" n {n_of(g(r, sub, m + '/natural0/diag'))}")
        w()
    w("3b. Final site, confirmation, natural sources by what the recipient's prompt prints next to the source's letter (rows): "
      "unchanged / lr / fb / diag (percent), (eligible pairs). A letter code predicts the row's own outcome, a direction code predicts diag")
    for r in Ss:
        w(f"  {SHORT(r)}")
        for lab, n in [("whole state", "final/natural/full")] + [(f"das {ax} k*", f"das/{ax}/star/natural") for ax in DAS_AXES] + \
                      [(f"pca at k*_{ax}", f"pca/star{ax}/natural0") for ax in DAS_AXES[:1]]:
            w(f"    {lab:14s} " + "   ".join(f"{d}: " + "/".join(f(g(r, "conf", f"{n}/by/{d}/{o}"), 1) for o in NAT_OUT) + f" ({pairs(r, 'conf', f'{n}/by/{d}/diag')})"
                                           for d in NAT_OUT) + f"   to_letter {f(g(r, 'conf', n + '/to_letter'))}")
    w()
    w("4. By k, confirmation: mirror to_src | natural0 lr / fb / diag (percent)")
    for r in Ss:
        w(f"  {SHORT(r)}")
        for b in [f"das/{ax}" for ax in DAS_AXES] + ["rand", "pca", "union"]:
            w(f"    {b:8s} " + "   ".join(f"k{k}: {f(g(r, 'conf', f'{b}/k{k}/mirror/to_src'), 1)} | " + "/".join(f(g(r, "conf", f"{b}/k{k}/natural0/{o}"), 1) for o in NAT_OUT[1:]) for k in KS))
    w()
    w("5. Discovery, by k: final fit (in sample) vs out-of-fold: mirror to_src | natural lr / fb / diag (percent)")
    for r in Ss:
        w(f"  {SHORT(r)}")
        for ax in DAS_AXES:
            for b in ("das", "dascv"):
                w(f"    {b + '/' + ax:9s} " + "   ".join(f"k{k}: {f(g(r, 'disc', f'{b}/{ax}/k{k}/mirror/to_src'), 1)} | " + "/".join(f(g(r, "disc", f"{b}/{ax}/k{k}/natural/{o}"), 1) for o in NAT_OUT[1:]) for k in KS))
    w()
    w("6. Option orders, confirmation, mirror sources (states of order-0 passes): to_src | to_letter")
    for r in Ss:
        w(f"  {SHORT(r)}")
        for lab, m in [("whole state", "final/mirror/full")] + [(f"das {ax} k*", f"das/{ax}/star/mirror") for ax in DAS_AXES]:
            w(f"    {lab:12s} " + "   ".join(f"order {o}: {f(g(r, 'conf', ('o%d/' % o if o else '') + m + '/to_src'))}" + (f" | {f(g(r, 'conf', 'o%d/' % o + m + '/to_letter'))}" if o else "") for o in range(ORDERS)))
    w("6b. Letter against direction where the two disagree, confirmation: mirror sources with the recipient's options re-ordered (orders 1-3 pooled; "
      "to_src | to_letter, pairs) and natural sources (apart/to_dir | apart/to_letter, pairs; order 0, then orders 1-3 pooled)")
    for r in Ss:
        w(f"  {SHORT(r)}")
        for lab, m in [("whole state", "final/{}/full")] + [(f"das {ax} k*", "das/%s/star/{}" % ax) for ax in DAS_AXES]:
            mi, na_ = "o123/" + m.format("mirror"), m.format("natural")
            w(f"    {lab:12s} mirror {f(g(r, 'conf', mi + '/to_src'))} | {f(g(r, 'conf', mi + '/to_letter'))} ({pairs(r, 'conf', mi + '/to_src')})   natural "
              + "   ".join(f"{f(g(r, 'conf', pre + na_ + '/apart/to_dir'))} | {f(g(r, 'conf', pre + na_ + '/apart/to_letter'))} ({pairs(r, 'conf', pre + na_ + '/apart/to_dir')})"
                           for pre in ("", "o123/")))
    w()
    for mt, title in (("to_src", "to_src on side-only pairs"), ("frac_LR", "frac_LR")):
        w(f"7. The map, confirmation, {title} (percent), by layer of the replaced state")
        for r in Ss:
            w(f"  {SHORT(r)}   layer " + " ".join(f"{l:3d}" for l in range(-1, N_LAYERS)) + "   (-1: the embeddings)")
            for row in ROWS_V + ROWS_Q:
                ls = LAYERS.get(row, range(N_LAYERS))
                w(f"    {row:17s} " + " ".join(f(g(r, "conf", f"{row}/L{l}/{mt}"), 1) if l in ls else "   " for l in range(-1, N_LAYERS)))
        w()
    w("8. The 46 positions from qend to t, confirmation, to_src (percent); option lines occupy positions 5-24, five tokens each")
    for r in Ss:
        w(f"  {SHORT(r)}   layer " + " ".join(f"{l:3d}" for l in range(N_LAYERS)))
        for p in range(TAIL):
            w(f"    pos {p:2d}           " + " ".join(f(g(r, "conf", f"pos/{p}/L{l}/to_src"), 1) for l in range(N_LAYERS)))
        for who in ("own", "src", "other"):
            for tn in OPT_TOKENS:
                w(f"    opt/{who:5s} {tn[:9]:9s} " + " ".join(f(g(r, "conf", f"opt/{who}/{tn}/L{l}/to_src"), 1) for l in range(N_LAYERS)))
    w()
    w("9. Subsets of the confirmation rooms: whole state and das at k*")
    subs = [s for s in Ms[args.runs[0]] if s.startswith("conf")]
    for r in Ss:
        w(f"  {SHORT(r)}")
        for sub in subs:
            w(f"    {sub:22s} acc {f(g(r, sub, 'base/acc'))} | whole to_src {f(g(r, sub, 'final/mirror/full/to_src'))} | LR to_src {f(g(r, sub, 'das/LR/star/mirror/to_src'))} "
              f"keep_fb {f(g(r, sub, 'das/LR/star/mirror/keep_fb'))} | nat: LR lr {f(g(r, sub, 'das/LR/star/natural/lr'))} FB fb {f(g(r, sub, 'das/FB/star/natural/fb'))} "
              f"Q diag {f(g(r, sub, 'das/Q/star/natural/diag'))} n {n_of(g(r, sub, 'das/LR/star/mirror/to_src'))}/{n_of(g(r, sub, 'das/Q/star/natural/diag'))}")
    w()
    w("10. SpaceTime-VLM minus LoRA only, same seed, confirmation (k as given: k* may differ between the runs)")
    fd = lambda e: "    --    " if e is None else f"{e[0]:+5.2f} [{e[1]:+5.2f},{e[2]:+5.2f}]"
    for s, d in diffs.items():
        w(f"  seed {s}")
        for n in ("base/acc", "final/mirror/full/to_src", *(f"final/natural/full/{o}" for o in NAT_OUT),
                  *(f"das/LR/k{k}/mirror/to_src" for k in KS), *(f"das/Q/k{k}/natural/diag" for k in KS),
                  *(f"visual/L{l}/to_src" for l in (0, 3, 7, 11, 15)), *(f"joint/tail_not_t/L{l}/to_src" for l in (7, 11, 15, 19))):
            w(f"    {n:34s} {fd(d['conf'].get(n))}")
    open(f"{out}/report.txt", "w").write("\n".join(T) + "\n")
    print("\n".join(T))
    print(f"-> {out}/report.json, report.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi/interchange")
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--report-out", default=None, help="write report.json / report.txt here instead of --out (runs are read from --out)")
    report(ap.parse_args())


if __name__ == "__main__":
    main()
