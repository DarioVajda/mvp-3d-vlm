"""Report of the interventions of steering.py (no GPU; reads results/explainability/revsi/steer/<run>/).

Terms (those of steering.py, plus)
  p            softmax of the four letter logits of a pass, in quadrant order (the four options only)
  P(right)     p_FR + p_BR; P(front) = p_FL + p_FR
  LO_LR, LO_FB log P(right) - log P(left); log P(front) - log P(back)
  pick         the quadrant of largest p; its side and its front/back half
  baseline     the unedited cached pass of the same option order
  away         steering of strength a > 0 against the baseline pick: alpha = +a for a baseline pick on the left (LR axis)
               or at the back (FB axis), -a otherwise; "with" is the opposite sign
Per-recipient outcomes (means over recipients; ratios are ratios of sums)
  switch       the pick changes half on the steered axis            keep   it keeps its half on the other axis
  sel          switch and keep: the selective outcome               with   the pick changes under steering "with"
  shift        change of LO on the steered axis in the steered direction (nats)
  cross        absolute change of LO on the other axis (nats)
  slope d>m    (LO_m(alpha = +1) - LO_m(alpha = -1)) / 2 when steering along u_d: nats per class gap
  frac_ax      transfer: change of LO_ax towards the source's baseline LO_ax, as a share of the distance to it
  to_src       mirror transfer, pairs whose two baseline picks differ in side only: the pick becomes the source's pick
  unchanged / lr / fb / diag   natural transfer from a source of the diagonally opposite quadrant, pairs whose two
               baseline picks are both correct ("nat": in this run; "natj": recipient and source correct in all four
               runs): the pick stays, changes side only, changes front/back only, changes both
  side_acc, fb_acc, shrink_ax  removal: accuracy of the pick's half against the label; LO_ax after removal in the
               direction of the baseline LO_ax as a share of |baseline LO_ax| (1: no effect, 0: gone, < 0: reversed)
Strength a* (per run, site, method and axis): the a of largest sel on discovery recipients, smallest a on ties; every
confirmation headline is at a*. Intervals: 95%, 2,000 bootstrap resamples of rooms; differences between the two models of
a seed use the same resamples (identical recipients).
Subsets: disc, conf (partition); /joint: recipients all four runs answer correctly; /front, /back: half of the
baseline pick; /<dataset>.

  python -m mvp.mechanistic_interpretability.shared.steering_report [--out results/explainability/revsi/steer]
"""
import argparse, collections, json, os, sys, warnings
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.shared.question_states import PARTNER
from mvp.mechanistic_interpretability.shared.readouts import AXES, BOOT, RUNS, SEED
from mvp.mechanistic_interpretability.shared.steering import ALPHAS, K_NAT, N_CTRL, ORDERS, QUADS, SCAN_ALPHAS, SETS

RIGHT = np.array([q.endswith("right") for q in QUADS])
FRONT = np.array([q.startswith("front") for q in QUADS])
HALF = {"LR": RIGHT, "FB": FRONT}
OTHER = {"LR": "FB", "FB": "LR"}
A_POS = tuple(a for a in ALPHAS if a > 0)
SHORT = lambda r: r.replace("2B_v10_xa3_", "").replace("2B_v9_fmix_", "")


def load(run, out):
    d = os.path.join(ROOT, out, run)
    C, rec = json.load(open(f"{d}/conditions.json")), json.load(open(f"{d}/recipients.json"))
    assert np.load(f"{d}/done.npy").all(), f"{run}: unfinished"
    assert C["quadrants"] == list(QUADS)
    L = np.load(f"{d}/logits.npy").astype(np.float64)                      # [recipients, conditions, 4]
    na = np.isnan(L[..., 0])
    Lz = np.where(na[..., None], 0.0, L)
    P = np.exp(Lz - Lz.max(-1, keepdims=True))
    P /= P.sum(-1, keepdims=True)
    pick = np.where(na, -1, Lz.argmax(-1))
    S = {"run": run, "ix": {n: i for i, n in enumerate(C["names"])}, "pick": pick, "na": na, "meta": json.load(open(f"{d}/meta.json")),
         "prob": {ax: np.where(na, np.nan, P[..., HALF[ax]].sum(-1)) for ax in AXES},
         "lo": {ax: np.where(na, np.nan, np.log(P[..., HALF[ax]].sum(-1)) - np.log(P[..., ~HALF[ax]].sum(-1))) for ax in AXES},
         "half": {ax: np.where(na, np.nan, HALF[ax][pick]) for ax in AXES},
         "mass": np.load(f"{d}/mass.npy")}
    at = {r["row"]: n for n, r in enumerate(rec)}
    S["lab"] = np.array([QUADS.index(r["quadrant"]) for r in rec])
    S["mirror"] = np.array([at[r["mirror"][0]] for r in rec])
    S["natural"] = np.array([[at[j] for j in r.get("natural", [])] + [-1] * (K_NAT - len(r.get("natural", []))) for r in rec])
    S["natural_joint"] = np.array([list(r.get("natural_all_correct", [])) + [False] * (K_NAT - len(r.get("natural", []))) for r in rec])
    for k in ("room", "partition", "dataset", "condition", "id"):
        S[k] = np.array([r[k] for r in rec])
    S["joint"] = np.array([all(r["correct"].values()) for r in rec])
    return S


def values(S):
    """{metric: per-recipient array, or (numerator, denominator) for a ratio of sums}; NaN where it does not apply."""
    ix, pick, lo, H, lab = S["ix"], S["pick"], S["lo"], S["half"], S["lab"]
    R = len(pick)
    rr = np.arange(R)
    nan = lambda ok, x: np.where(ok, np.asarray(x, np.float64), np.nan)
    V = {}

    def steer(tag, fmt, base, alphas=A_POS):
        """Counter-steering: fmt(ax, alpha) lists the condition names (several for the control directions)."""
        b = ix[base]
        for ax in AXES:
            o, left = OTHER[ax], H[ax][:, b] == 0                          # baseline pick in the negative half
            for a in alphas:
                acc = collections.defaultdict(list)
                for n_pos, n_neg in zip(fmt(ax, a), fmt(ax, -a)):
                    c, w = np.where(left, ix[n_pos], ix[n_neg]), np.where(left, ix[n_neg], ix[n_pos])
                    ok = pick[rr, c] >= 0
                    sw, keep = H[ax][rr, c] != H[ax][:, b], H[o][rr, c] == H[o][:, b]
                    acc["switch"].append(nan(ok, sw)), acc["keep"].append(nan(ok, keep)), acc["sel"].append(nan(ok, sw & keep))
                    acc["shift"].append(np.where(left, 1.0, -1.0) * (lo[ax][rr, c] - lo[ax][:, b]))
                    acc["cross"].append(np.abs(lo[o][rr, c] - lo[o][:, b]))
                    acc["with"].append(nan(ok, pick[rr, w] != pick[:, b]))
                for k, v in acc.items():
                    V[f"{tag}/{ax}/{a:g}/{k}"] = np.mean(v, 0)
            if fmt(ax, 1.0)[0] in ix:
                for m in AXES:
                    V[f"{tag}/slope/{ax}>{m}"] = np.mean([(lo[m][:, ix[p]] - lo[m][:, ix[n]]) / 2 for p, n in zip(fmt(ax, 1.0), fmt(ax, -1.0))], 0)

    def transfer(tag, site, meth, pre=""):
        b, src = ix[pre + "base"], S["mirror"]
        el = (H["LR"][:, b] != H["LR"][src, b]) & (H["FB"][:, b] == H["FB"][src, b])   # the two baseline picks differ in side only
        d = lo["LR"][src, b] - lo["LR"][:, b]
        for s in (*SETS, "full"):
            name = pre + (f"{site}/mirror/full" if s == "full" else f"{site}/mirror/{meth}/{s}")
            if name not in ix:
                continue
            c = ix[name]
            V[f"{tag}/{s}/frac_LR"] = (np.sign(d) * (lo["LR"][:, c] - lo["LR"][:, b]), np.abs(d))
            V[f"{tag}/{s}/cross"] = np.abs(lo["FB"][:, c] - lo["FB"][:, b])
            V[f"{tag}/{s}/to_src"] = nan(el, pick[:, c] == pick[src, b])
            sw, keep = H["LR"][:, c] != H["LR"][:, b], H["FB"][:, c] == H["FB"][:, b]
            V[f"{tag}/{s}/switch"], V[f"{tag}/{s}/keep"], V[f"{tag}/{s}/sel"] = nan(el, sw), nan(el, keep), nan(el, sw & keep)
            V[f"{tag}/{s}/changed"] = (pick[:, c] != pick[:, b]).astype(float)

    def natural(tag, site, meth, ks, pre=""):
        b = ix[pre + "base"]
        for s in (*SETS, "full"):
            for var in ("nat", "natj"):
                cat, fr = collections.defaultdict(list), {ax: ([], []) for ax in AXES}
                for k in ks:
                    name = pre + (f"{site}/natural{k}/full" if s == "full" else f"{site}/natural{k}/{meth}/{s}")
                    c, src = ix[name], np.maximum(S["natural"][:, k], 0)
                    ok = (S["natural"][:, k] >= 0) & (pick[:, c] >= 0) & (pick[:, b] == lab) & (pick[src, b] == lab[src])
                    if var == "natj":
                        ok &= S["joint"] & S["natural_joint"][:, k]
                    ds, df = H["LR"][:, c] != H["LR"][:, b], H["FB"][:, c] != H["FB"][:, b]
                    for key, x in (("unchanged", ~ds & ~df), ("lr", ds & ~df), ("fb", ~ds & df), ("diag", ds & df)):
                        cat[key].append(nan(ok, x))
                    for ax in AXES:
                        d = lo[ax][src, b] - lo[ax][:, b]
                        fr[ax][0].append(nan(ok, np.sign(d) * (lo[ax][:, c] - lo[ax][:, b]))), fr[ax][1].append(nan(ok, np.abs(d)))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    for key, v in cat.items():
                        V[f"{tag}.{var}/{s}/{key}"] = np.nanmean(v, 0)
                    for ax in AXES:
                        V[f"{tag}.{var}/{s}/frac_{ax}"] = tuple(np.where(np.isnan(x).all(0), np.nan, np.nansum(x, 0)) for x in map(np.array, fr[ax]))

    def remove(tag, site, meth, target):
        b = ix["base"]
        for s in SETS:
            c = ix[f"{site}/remove_{target}/{meth}/{s}"]
            for ax, key in (("LR", "side"), ("FB", "fb")):
                V[f"{tag}/{s}/{key}_acc"] = (H[ax][:, c] == HALF[ax][lab]).astype(float)
                V[f"{tag}/{s}/shrink_{ax}"] = (np.sign(lo[ax][:, b]) * lo[ax][:, c], np.abs(lo[ax][:, b]))
            V[f"{tag}/{s}/changed"] = (pick[:, c] != pick[:, b]).astype(float)

    for o in range(ORDERS):
        pre = f"o{o}/" if o else ""
        b = ix[pre + "base"]
        V[f"base.o{o}/acc"] = (pick[:, b] == lab).astype(float)
        V[f"base.o{o}/side_acc"], V[f"base.o{o}/fb_acc"] = (H["LR"][:, b] == RIGHT[lab]).astype(float), (H["FB"][:, b] == FRONT[lab]).astype(float)
        V[f"base.o{o}/same_pick_as_o0"] = (pick[:, b] == pick[:, ix["base"]]).astype(float)
        V[f"base.o{o}/mass"] = S["mass"][:, b].astype(np.float64)
        steer(f"site.dom.o{o}", lambda ax, a, pre=pre: [f"{pre}site/steer/{ax}/dom/{a:+g}"], pre + "base")
        transfer(f"site.dom.o{o}.mirror", "site", "dom", pre)
        natural(f"site.dom.o{o}", "site", "dom", range(K_NAT) if o == 0 else [0], pre)
    steer("site.logistic.o0", lambda ax, a: [f"site/steer/{ax}/logistic/{a:+g}"], "base")
    transfer("site.logistic.o0.mirror", "site", "logistic")
    natural("site.logistic.o0", "site", "logistic", range(K_NAT))
    for fam in ("perm", "cov"):
        steer(f"site.{fam}.o0", lambda ax, a, fam=fam: [f"site/{fam}{i}/{ax}/{a:+g}" for i in range(N_CTRL)], "base")
    for site in ("comparison", "final"):
        steer(f"{site}.dom.o0", lambda ax, a, site=site: [f"{site}/steer/{ax}/dom/{a:+g}"], "base")
        transfer(f"{site}.dom.o0.mirror", site, "dom")
        remove(f"{site}.dom.remove_mean", site, "dom", "mean")
    for meth in ("dom", "logistic"):
        for target in ("mean", "mid"):
            remove(f"site.{meth}.remove_{target}", "site", meth, target)
    for l in sorted({int(n.split("/")[0][4:]) for n in ix if n.startswith("scan")}):
        steer(f"scan{l}.dom.o0", lambda ax, a, l=l: [f"scan{l}/steer/{ax}/dom/{a:+g}"], "base", tuple(a for a in SCAN_ALPHAS if a > 0))
    # the mean of the four option orders (site, dom)
    for k in [k for k in V if k.startswith("site.dom.o0")]:
        ks = [k.replace(".o0", f".o{o}") for o in range(ORDERS)]
        if all(x in V for x in ks) and ".nat" not in k:
            V[k.replace(".o0", ".oall")] = tuple(np.mean([V[x][j] for x in ks], 0) for j in range(2)) if isinstance(V[k], tuple) else np.mean([V[x] for x in ks], 0)
    return V


STAR_OWN = ("site.dom.o0", "site.logistic.o0", "comparison.dom.o0", "final.dom.o0")
STAR_SITE = tuple(f"site.{x}" for x in ("perm.o0", "cov.o0", "dom.o1", "dom.o2", "dom.o3", "dom.oall"))   # at the a* of site.dom.o0


def add_star(S, V):
    """Chooses a* on discovery recipients and adds the metrics <tag>/<axis>/star/<outcome>."""
    disc, star = S["partition"] == "discovery", {}
    for tag in STAR_OWN + STAR_SITE:
        for ax in AXES:
            if tag in STAR_OWN:
                rate = {a: np.nanmean(V[f"{tag}/{ax}/{a:g}/sel"][disc]) for a in A_POS}
                star[tag, ax] = max(A_POS, key=lambda a: (rate[a], -a))
            else:
                star[tag, ax] = star["site.dom.o0", ax]
            for k in ("switch", "keep", "sel", "shift", "cross", "with"):
                V[f"{tag}/{ax}/star/{k}"] = V[f"{tag}/{ax}/{star[tag, ax]:g}/{k}"]
    for ax in AXES:
        for fam in ("perm", "cov"):
            V[f"site.dom.o0/{ax}/star/sel_minus_{fam}"] = V[f"site.dom.o0/{ax}/star/sel"] - V[f"site.{fam}.o0/{ax}/star/sel"]
    return {f"{t}/{ax}": a for (t, ax), a in star.items()}


def subsets(S):
    part, front = S["partition"], S["half"]["FB"][:, S["ix"]["base"]]
    M = {}
    for p, name in (("disc", "discovery"), ("conf", "confirmation")):
        M[p] = part == name
        M[f"{p}/joint"] = M[p] & S["joint"]
        M[f"{p}/front"], M[f"{p}/back"] = M[p] & (front == 1), M[p] & (front == 0)
        M[f"{p}/original"], M[f"{p}/mirrored"] = M[p] & (S["condition"] == "original"), M[p] & (S["condition"] == "mirrored")
    M["conf/joint/front"], M["conf/joint/back"] = M["conf/joint"] & (front == 1), M["conf/joint"] & (front == 0)
    for ds in sorted(set(S["dataset"])):
        M[f"conf/{ds}"] = M["conf"] & (S["dataset"] == ds)
    return M


class Boot:
    """Room bootstrap on a subset of the recipients; the resamples depend on the subset's rooms only."""

    def __init__(self, rooms, mask):
        self.mask = mask
        self.u, self.inv = np.unique(rooms[mask], return_inverse=True)
        if len(self.u):
            k = np.random.default_rng(SEED).integers(0, len(self.u), (BOOT, len(self.u)))
            self.W = np.stack([np.bincount(x, minlength=len(self.u)) for x in k]).astype(np.float64)
        else:
            self.W = np.zeros((BOOT, 0))

    def sums(self, v):
        num, den = v if isinstance(v, tuple) else (v, np.ones(len(v)))
        num, den = num[self.mask], den[self.mask]
        ok = ~np.isnan(num) & ~np.isnan(den)
        return np.bincount(self.inv[ok], num[ok], len(self.u)), np.bincount(self.inv[ok], den[ok], len(self.u)), int(ok.sum())

    def draws(self, v):
        s, c, n = self.sums(v)
        if n == 0 or c.sum() == 0:
            return None, None, 0
        with np.errstate(invalid="ignore", divide="ignore"):
            return s.sum() / c.sum(), (self.W @ s) / (self.W @ c), n

    def est(self, v):
        """[point, lower, upper, recipients]"""
        p, b, n = self.draws(v)
        return None if n == 0 else [float(p), *map(float, np.nanpercentile(b, [2.5, 97.5])), n]

    def diff(self, va, vb):
        (pa, ba, na), (pb, bb, nb) = self.draws(va), self.draws(vb)
        return None if not na or not nb else [float(pa - pb), *map(float, np.nanpercentile(ba - bb, [2.5, 97.5])), na, nb]


def curves(S, mask):
    """Mean P(right), P(front), LO_LR, LO_FB of the subset at every signed strength: {family: {axis steered: {alpha: {...}}}}."""
    ix = S["ix"]
    fams = {"site.dom": lambda ax, a: [f"site/steer/{ax}/dom/{a:+g}"], "site.logistic": lambda ax, a: [f"site/steer/{ax}/logistic/{a:+g}"],
            "comparison.dom": lambda ax, a: [f"comparison/steer/{ax}/dom/{a:+g}"], "final.dom": lambda ax, a: [f"final/steer/{ax}/dom/{a:+g}"],
            "site.perm": lambda ax, a: [f"site/perm{i}/{ax}/{a:+g}" for i in range(N_CTRL)], "site.cov": lambda ax, a: [f"site/cov{i}/{ax}/{a:+g}" for i in range(N_CTRL)]}
    out = {}
    for tag, fmt in fams.items():
        out[tag] = {}
        for ax in AXES:
            out[tag][ax] = {}
            for a in sorted({0.0, *ALPHAS}):
                cs = [ix[n] for n in (["base"] if a == 0 else fmt(ax, a))]
                out[tag][ax][f"{a:g}"] = {**{f"P_{m}": float(np.mean([S["prob"][m][mask, c].mean() for c in cs])) for m in AXES},
                                          **{f"LO_{m}": float(np.mean([S["lo"][m][mask, c].mean() for c in cs])) for m in AXES}}
    return out


HEAD = ["base.o0/acc", "base.o0/side_acc", "base.o0/fb_acc",
        *[f"site.dom.o0/{ax}/star/{k}" for ax in AXES for k in ("sel", "switch", "keep", "shift", "cross", "sel_minus_perm", "sel_minus_cov")],
        *[f"site.dom.oall/{ax}/star/sel" for ax in AXES], *[f"site.logistic.o0/{ax}/star/sel" for ax in AXES],
        *[f"site.dom.o0/slope/{a}>{b}" for a in AXES for b in AXES],
        *[f"site.dom.o0.mirror/{s}/{k}" for s in ("LR", "full") for k in ("frac_LR", "to_src", "sel")],
        "site.dom.o0.natj/LR/lr", "site.dom.o0.natj/FB/fb", "site.dom.o0.natj/both/diag", "site.dom.o0.natj/full/diag",
        "site.dom.o0.natj/LR/frac_LR", "site.dom.o0.natj/LR/frac_FB", "site.dom.o0.natj/FB/frac_FB", "site.dom.o0.natj/FB/frac_LR",
        "site.dom.remove_mean/LR/side_acc", "site.dom.remove_mean/LR/shrink_LR", "site.dom.remove_mean/FB/fb_acc", "site.dom.remove_mean/FB/shrink_FB",
        *[f"{s}.dom.o0/{ax}/star/sel" for s in ("comparison", "final") for ax in AXES],
        *[f"{s}.dom.o0.mirror/LR/{k}" for s in ("comparison", "final") for k in ("frac_LR", "to_src")]]


def report(args):
    Ss = {r: load(r, args.out) for r in RUNS}
    ref = Ss[RUNS[0]]
    assert all((S["id"] == ref["id"]).all() and (S["condition"] == ref["condition"]).all() and (S["room"] == ref["room"]).all() for S in Ss.values())
    Vs, star, T, cur = {}, {}, {}, {}
    for r, S in Ss.items():
        Vs[r] = values(S)
        star[r] = add_star(S, Vs[r])
        T[r] = {}
        for sub, mask in subsets(S).items():
            bt = Boot(S["room"], mask)
            T[r][sub] = {k: bt.est(v) for k, v in Vs[r].items()}
        cur[r] = {sub: curves(S, mask) for sub, mask in subsets(S).items() if sub in ("disc", "conf", "conf/joint")}
    diff = {}
    for a, b in PARTNER.items():
        if a not in RUNS[:2]:
            continue
        diff[a] = {}
        for sub in ("conf", "conf/joint", "disc"):
            ma, mb = subsets(Ss[a])[sub], subsets(Ss[b])[sub]
            assert (ma == mb).all()
            bt = Boot(Ss[a]["room"], ma)
            diff[a][sub] = {k: bt.diff(Vs[a][k], Vs[b][k]) for k in Vs[a] if k in Vs[b]}
    lines = []
    P = lambda s="": lines.append(s)

    def fmt(e, ci=True, d=2, n=False):
        if e is None:
            return "-"
        return (f"{e[0]:.{d}f} [{e[1]:.{d}f}, {e[2]:.{d}f}]" if ci else f"{e[0]:.{d}f}") + (f" n{e[3]}" if n else "")

    def tab(title, rows, sub="conf", ci=True, n=False, w=24):
        """rows: (label, metric) or (label, metric, subset)."""
        P(f"\n{title}" + (f"  [{sub}]" if sub else ""))
        P("  " + " " * 40 + "".join(f"{SHORT(r):>{w}s}" for r in RUNS))
        for row in rows:
            label, key, s = (*row, sub)[:3]
            P(f"  {label:40s}" + "".join(f"{fmt(T[r][s].get(key), ci, n=n):>{w}s}" for r in RUNS))

    P("Interventions at the frozen end-of-question site (ReVSI-32, four-option toward prompts; terms in steering_report.py)")
    P("Columns: " + ", ".join(f"{SHORT(r)} = {r}" for r in RUNS))
    P("\n0. Set-up and checks")
    for r, S in Ss.items():
        me, ck = S["meta"], S["meta"]["checks"]
        P(f"  {SHORT(r)}: " + ", ".join(f"{s} {v['key']}@{'qend' if v['pos'] == 0 else 'preopt' if v['pos'] == 4 else 't'}" for s, v in me["sites"].items() if not s.startswith("scan"))
          + f"; recipients disc {int((S['partition'] == 'discovery').sum())} conf {int((S['partition'] == 'confirmation').sum())}"
          + f"; cached baseline vs stored full pass: max |logit diff| median {ck['cached_base_vs_stored_max_abs']['median']:.3f} max {ck['cached_base_vs_stored_max_abs']['max']:.3f},"
          + f" same pick {ck['cached_base_same_pick']:.3f}; edited full pass vs cached, max {ck['edited_full_vs_cached_max_abs']:.3f}")
        P(f"      class gap g (site): " + " ".join(f"{k} {v:.2f}" for k, v in me["gap"]["site"].items()) + "; cos " + " ".join(
            f"{k} {v:+.2f}" for k, v in me["cos"].items() if not isinstance(v, list)))
        P(f"      a*: " + " ".join(f"{k} {v:g}" for k, v in star[r].items() if k.split("/")[0] in STAR_OWN))
    tab("1. Unpatched performance (cached baseline pass)", [("quadrant accuracy, discovery", "base.o0/acc", "disc"), ("quadrant accuracy", "base.o0/acc"),
        ("side accuracy", "base.o0/side_acc"), ("front/back accuracy", "base.o0/fb_acc"), ("probability on the four letters", "base.o0/mass"),
        *[(f"quadrant accuracy, option order {o}", f"base.o{o}/acc") for o in range(1, ORDERS)],
        *[(f"same pick as printed order, order {o}", f"base.o{o}/same_pick_as_o0") for o in range(1, ORDERS)]], n=True, w=28)
    for ax, title in (("LR", "2. Steering along u_LR at the site (primary)"), ("FB", "3. Steering along u_FB at the site (exploratory)")):
        P(f"\n{title}")
        tab(f"{ax}: selective outcome (sel) by strength a, steering away from the baseline pick", [
            (f"{name} a={a:g}", f"site.{tag}.o0/{ax}/{a:g}/sel") for tag, name in (("dom", "u dom"), ("logistic", "u logistic"), ("perm", "control perm"), ("cov", "control cov"))
            for a in A_POS], "disc", ci=False)
        tab(f"{ax}: the same on confirmation (descriptive; a* is chosen on discovery)", [
            (f"{name} a={a:g}", f"site.{tag}.o0/{ax}/{a:g}/sel") for tag, name in (("dom", "u dom"), ("perm", "control perm"), ("cov", "control cov")) for a in A_POS], ci=False)
        for sub in ("conf", "conf/joint"):
            tab(f"{ax}: at a*", [*[(f"u dom: {k}", f"site.dom.o0/{ax}/star/{k}") for k in ("switch", "keep", "sel", "with", "shift", "cross")],
                                 ("u logistic: sel", f"site.logistic.o0/{ax}/star/sel"), ("control perm: sel", f"site.perm.o0/{ax}/star/sel"),
                                 ("control cov: sel", f"site.cov.o0/{ax}/star/sel"), ("control perm: shift", f"site.perm.o0/{ax}/star/shift"),
                                 ("control cov: shift", f"site.cov.o0/{ax}/star/shift"),
                                 ("u dom - control perm: sel", f"site.dom.o0/{ax}/star/sel_minus_perm"), ("u dom - control cov: sel", f"site.dom.o0/{ax}/star/sel_minus_cov")], sub)
        tab(f"{ax}: at a*, by the front/back half of the baseline pick", [
            (f"{h}: {k}", f"site.dom.o0/{ax}/star/{k}", f"conf/{h}") for h in ("front", "back") for k in ("switch", "keep", "sel")]
            + [(f"{h}, all runs correct: sel", f"site.dom.o0/{ax}/star/sel", f"conf/joint/{h}") for h in ("front", "back")]
            + [(f"discovery {h}: sel", f"site.dom.o0/{ax}/star/sel", f"disc/{h}") for h in ("front", "back")], "", n=True, w=28)
        tab(f"{ax}: at a*, by option order, video and dataset (sel)", [(f"option order {o}", f"site.dom.o{o}/{ax}/star/sel") for o in range(ORDERS)]
            + [("mean of the four orders", f"site.dom.oall/{ax}/star/sel"), ("original video", f"site.dom.o0/{ax}/star/sel", "conf/original"),
               ("mirrored video", f"site.dom.o0/{ax}/star/sel", "conf/mirrored")]
            + [(ds, f"site.dom.o0/{ax}/star/sel", f"conf/{ds}") for ds in sorted(set(ref["dataset"]))], n=True, w=28)
        tab(f"{ax}: slopes at alpha = +-1 (nats per class gap)", [(f"{name}: {ax}>{m}", f"site.{tag}.o0/slope/{ax}>{m}") for tag, name in (
            ("dom", "u dom"), ("logistic", "u logistic"), ("perm", "control perm"), ("cov", "control cov")) for m in (ax, OTHER[ax])])
    P("\n4. Mirror transfer: projections copied from the same question on the mirrored video (side exchanged, front/back kept)")
    for tag, name in (("site.dom.o0", "site, u dom"), ("site.logistic.o0", "site, u logistic"), ("site.dom.oall", "site, u dom, mean of the four option orders"),
                      ("comparison.dom.o0", "comparison site, u dom"), ("final.dom.o0", "final site, u dom")):
        for sub in (("conf", "conf/joint") if tag == "site.dom.o0" else ("conf",)):
            tab(name, [(f"{s}: {k}", f"{tag}.mirror/{s}/{k}") for s in (*SETS, "full") for k in ("frac_LR", "to_src", "sel", "cross", "changed")
                       if f"{tag}.mirror/{s}/{k}" in Vs[RUNS[0]]], sub)
    P("\n5. Natural transfer: projections copied from a prompt of the diagonally opposite quadrant (original videos, other rooms)")
    for tag, name in (("site.dom.o0", "site, u dom"), ("site.logistic.o0", "site, u logistic")):
        for var, sub in ((("natj", "conf"), ("nat", "conf"), ("natj", "disc"), ("natj", "conf/front"), ("natj", "conf/back"), ("natj", "disc/back")) if tag == "site.dom.o0" else (("natj", "conf"),)):
            tab(f"{name}; pairs correct in {'all four runs' if var == 'natj' else 'this run'}", [
                (f"{s}: {k}", f"{tag}.{var}/{s}/{k}") for s in (*SETS, "full") for k in ("unchanged", "lr", "fb", "diag", "frac_LR", "frac_FB")], sub, n=True, w=28)
    P("\n6. Removal: projections set to the discovery mean (mean) or to the midpoint of the class means (mid), at the named site")
    tab("baseline", [("side accuracy", "base.o0/side_acc"), ("front/back accuracy", "base.o0/fb_acc")])
    for tag, name in (("site.dom.remove_mean", "site, u dom, mean"), ("site.dom.remove_mid", "site, u dom, mid"), ("site.logistic.remove_mean", "site, u logistic, mean"),
                      ("site.logistic.remove_mid", "site, u logistic, mid"), ("comparison.dom.remove_mean", "comparison site, u dom, mean"), ("final.dom.remove_mean", "final site, u dom, mean")):
        tab(name, [(f"{s}: {k}", f"{tag}/{s}/{k}") for s in SETS for k in ("side_acc", "fb_acc", "shrink_LR", "shrink_FB", "changed")])
    P("\n7. Steering at the comparison site (res at preopt) and the final site (mix@15 at t), at their own a*")
    for site in ("comparison", "final"):
        tab(site, [(f"{ax}: {k}", f"{site}.dom.o0/{ax}/star/{k}") for ax in AXES for k in ("switch", "keep", "sel", "shift", "cross")]
            + [(f"{ax}>{m} slope", f"{site}.dom.o0/slope/{ax}>{m}") for ax in AXES for m in AXES])
    P("\n8. Layer scan at qend (discovery recipients, u dom fitted at each layer; descriptive): sel LR / sel FB")
    for r in RUNS:
        layers = sorted({int(k.split(".")[0][4:]) for k in Vs[r] if k.startswith("scan")})
        P(f"  {SHORT(r)}  " + "  ".join(f"a={a:g}" + "".join(
            f" L{l}:" + "/".join(fmt(T[r]["disc"].get(f"scan{l}.dom.o0/{ax}/{a:g}/sel"), ci=False) for ax in AXES) for l in layers)
            + f" site:" + "/".join(fmt(T[r]["disc"].get(f"site.dom.o0/{ax}/{a:g}/sel"), ci=False) for ax in AXES) for a in SCAN_ALPHAS if a > 0))
    P("\n9. SpaceTime-VLM minus LoRA-only, same seed, identical recipients (paired room bootstrap); each model at its own site and a*")
    for a, d in diff.items():
        for sub in ("conf", "conf/joint"):
            P(f"  {SHORT(a)} - {SHORT(PARTNER[a])}  [{sub}]")
            for k in HEAD:
                e = d[sub].get(k)
                if e is not None:
                    P(f"    {k:44s} {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]   ({fmt(T[a][sub][k], ci=False)} vs {fmt(T[PARTNER[a]][sub][k], ci=False)}; n {e[3]}, {e[4]})")
    out = os.path.join(ROOT, args.out)
    open(f"{out}/report.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/shared/steering_report.py", "runs": RUNS, "a_star": star, "table": T, "difference": diff, "curves": cur,
               "checks": {r: S["meta"]["checks"] for r, S in Ss.items()}}, open(f"{out}/report.json", "w"))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi/steer")
    report(ap.parse_args())


if __name__ == "__main__":
    main()
