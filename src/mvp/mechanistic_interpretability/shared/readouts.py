"""Linear readouts of left/right and front/back from the saved decoder states of ReVSI-32 (states.py), fitted on
discovery rooms and scored on confirmation rooms of the frozen split (room_split.py). No GPU; numpy only.

Examples. Fitting uses the four-option toward questions of discovery rooms, on the original and the mirrored video
(states kind "direction"; the mirrored copy has side exchanged and front/back kept). Labels are geometric
(revsi_labels: the published answer), not the model's pick:
  LR axis   y = 1 for right, 0 for left
  FB axis   y = 1 for front, 0 for back
so a positive score means right (LR) or front (FB).

Sites (one state vector per prompt):
  L7_target    res@7 at the last token of the target name in "is the <T> to my" (after the facing instruction, before
               the options)                                                                     primary
  L15_attn_t   mix@15 (softmax self-attention output of layer 15, before the residual addition) at the last prompt
               position t                                                                       primary
  sweep        res@l at the target and at t for l = 0..23, mix@l at the target and at t for l in 3, 7, 11, 15, 19, 23
               (point estimates only)

Readouts, both oriented by construction (positive = right / front):
  logistic     L2-regularised logistic regression on the centred states x - m (m the discovery mean), classes weighted
               to equal total weight. Penalty (lambda/2)|w|^2 with lambda = a * mean_i |x_i - m|^2, a chosen from
               A_GRID by 5-fold cross-validation over discovery rooms (balanced log-loss; a room's original and mirrored
               prompts in one fold), then refitted on all of discovery. Solved by Newton's method in the span of the
               training states (the L2 solution lies there). Direction u = w / |w|.
  dom          difference of class means, u = (mu_1 - mu_0) / |mu_1 - mu_0| (mllp's language-vector baseline), with the
               threshold halfway between the projected class means.
Scores on a prompt: logistic, the decision value; dom, (x - m).u - threshold. Prediction: score > 0.

Metrics on confirmation (original and mirrored separately and pooled): accuracy, balanced accuracy, recall of each
class, AUC; for LR also split by front and back recipients, and the mirror-pair rate (the original and mirrored prompt
of a question both classified correctly). 95% intervals: 2,000 bootstrap resamples of confirmation rooms (seed 0).
Chance for balanced accuracy is 0.5; the majority-class rule ("front" on every toward question) has balanced accuracy
0.5 and accuracy 279/318 overall. Permutation null: the logistic readout refitted on 100 label permutations of
discovery (seed 0; labels permuted across rooms, a room's mirrored prompt keeping the permuted label rule of its
original: side flipped, front/back kept), its confirmation balanced accuracy recorded.

Further checks (confirmation rooms):
  pick        agreement of the readout with the model's own pick (its side or front/back), and accuracy against the
              geometric label on the prompts the model answers wrongly (does the readout follow the answer or the
              geometry?)
  away        the readouts applied to the away questions (original video): agreement with the away label and with the
              label the toward instruction would give (side and front/back both flipped)
  neutral     the readouts applied to the target name in the size (main) and counting (secondary) questions about the
              same object, which ask no direction: accuracy against the matched direction question's label (0.5
              expected if the readout reads the question's frame rather than the object or the video)
  geometry    cos(u_LR, u_FB) at each site and method; the natural scale of each direction: mean and standard deviation
              of (x - m).u over discovery, overall and per class (for choosing steering strengths later)

Output results/explainability/revsi/readouts/<run>/: directions.npz (u, m, threshold and scale per site, axis and method; frozen),
metrics.json (primary sites, with intervals), sweep.json, scores.jsonl (per-prompt scores at the primary sites).

  python -m mvp.mechanistic_interpretability.shared.readouts --run 2B_v10_xa3_qknu_s0
"""
import argparse, collections, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT

SOFT = [3, 7, 11, 15, 19, 23]
A_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
FOLDS, BOOT, PERMS, SEED = 5, 2000, 100, 0
AXES = {"LR": ("side", "right"), "FB": ("front_back", "front")}


def sites(d):
    """{site name: (array file, index)}; primary sites first."""
    out = {"L7_target": ("res_target_last", 7), "L15_attn_t": ("mix_last", SOFT.index(15))}
    for l in range(24):
        out[f"res{l}_target"] = ("res_target_last", l)
        out[f"res{l}_t"] = ("res_last", l)
    for j, l in enumerate(SOFT):
        out[f"attn{l}_target"] = ("mix_target_last", j)
        out[f"attn{l}_t"] = ("mix_last", j)
    return out


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


class Logistic:
    """L2 logistic regression on centred states, solved in the span of the training states."""

    def __init__(self, X, y, a, w=None):
        self.m = X.mean(0)
        Xc = X - self.m
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        keep = S > S[0] * 1e-7
        self.V = Vt[keep].T                                                    # d x r
        Z = U[:, keep] * S[keep]
        n = len(y)
        w = np.ones(n) if w is None else w
        lam = a * float((Xc ** 2).sum(1).mean())
        beta, b = np.zeros(Z.shape[1]), 0.0
        obj = lambda beta, b: float((w * (np.logaddexp(0, Z @ beta + b) - y * (Z @ beta + b))).sum() + 0.5 * lam * beta @ beta)
        cur = obj(beta, b)
        for _ in range(100):
            p = sigmoid(Z @ beta + b)
            g = np.r_[Z.T @ (w * (p - y)) + lam * beta, (w * (p - y)).sum()]
            s = w * p * (1 - p)
            H = np.zeros((len(beta) + 1,) * 2)
            H[:-1, :-1] = (Z * s[:, None]).T @ Z + lam * np.eye(len(beta))
            H[:-1, -1] = H[-1, :-1] = Z.T @ s
            H[-1, -1] = s.sum() + 1e-12
            step = np.linalg.solve(H, g)
            t = 1.0
            while t > 1e-6:
                nb, nbias = beta - t * step[:-1], b - t * step[-1]
                new = obj(nb, nbias)
                if new <= cur:
                    break
                t /= 2
            done = cur - new < 1e-10 * max(1.0, abs(cur))
            beta, b, cur = nb, nbias, new
            if done:
                break
        self.w = self.V @ beta
        self.b = b

    def score(self, X):
        return (X - self.m) @ self.w + self.b


def balanced_weights(y):
    n1 = y.sum(); n0 = len(y) - n1
    return np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))


def balanced_logloss(s, y):
    l = np.logaddexp(0, s) - y * s
    return 0.5 * (l[y == 1].mean() + l[y == 0].mean())


def auc(s, y):
    """P(score of a positive > score of a negative), ties counted one half."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def stats(s, y):
    pred = (s > 0).astype(int)
    rec1 = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    rec0 = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    return {"n": int(len(y)), "n_pos": int(y.sum()), "acc": float((pred == y).mean()),
            "bal_acc": float(np.nanmean([rec1, rec0])), "recall_pos": rec1, "recall_neg": rec0, "auc": auc(s, y)}


def boot(fn, rooms, n=BOOT, seed=SEED):
    """Point estimate and 95% interval of fn(index array), resampling rooms."""
    by = collections.defaultdict(list)
    for i, r in enumerate(rooms):
        by[r].append(i)
    groups = [np.array(v) for v in by.values()]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    return [float(fn(np.arange(len(rooms)))), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def choose_a(X, y, rooms, w):
    ur = sorted(set(rooms))
    rng = np.random.default_rng(SEED)
    fold_of = {r: i % FOLDS for i, r in enumerate(np.array(ur)[rng.permutation(len(ur))])}
    f = np.array([fold_of[r] for r in rooms])
    loss = {}
    for a in A_GRID:
        s = np.zeros(len(y))
        for k in range(FOLDS):
            tr, te = f != k, f == k
            s[te] = Logistic(X[tr], y[tr], a, balanced_weights(y[tr])).score(X[te])
        loss[a] = balanced_logloss(s, y)
    return min(loss, key=loss.get), loss


def fit(X, y, rooms, a=None):
    w = balanced_weights(y)
    cv = None
    if a is None:
        a, cv = choose_a(X, y, rooms, w)
    lg = Logistic(X, y, a, w)
    m = X.mean(0)
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    u_dom = (mu1 - mu0) / np.linalg.norm(mu1 - mu0)
    thr = 0.5 * ((mu1 - m) @ u_dom + (mu0 - m) @ u_dom)
    return {"a": a, "cv_loss": cv, "logistic": lg, "dom": (m, u_dom, thr)}


def scores(F, X):
    m, u, thr = F["dom"]
    return {"logistic": F["logistic"].score(X), "dom": (X - m) @ u - thr}


def unit(F, method):
    return F["logistic"].w / np.linalg.norm(F["logistic"].w) if method == "logistic" else F["dom"][1]


def run(args):
    base = f"{ROOT}/results/explainability/revsi"
    split = json.load(open(f"{base}/split.json"))
    room_of_scene = {s: next(k for k, v in split["rooms"].items() if s in v["scenes"]) for s in split["scenes"]}
    recs = [json.loads(l) for l in open(f"{base}/states/{args.run}/records.jsonl")]
    N = len(recs)
    part = np.array([split["scenes"][r["scene"]] for r in recs])
    room = np.array([room_of_scene[r["scene"]] for r in recs])
    kind = np.array([r["kind"] for r in recs]); cond = np.array([r["condition"] for r in recs])
    lab = {ax: np.array([int(r[k] == pos) for r in recs]) for ax, (k, pos) in AXES.items()}
    flip = {"LR": lambda q: q.split("-")[1], "FB": lambda q: q.split("-")[0]}
    pick_lab = {}
    for ax, (k, pos) in AXES.items():
        pick_lab[ax] = np.array([int(flip[ax](r["letter_to_direction"][r["pick"]]) == pos) if r.get("pick") and r.get("letter_to_direction") else -1
                                 for r in recs])
    fbr = np.array([r["front_back"] for r in recs])
    D = kind == "direction"
    train = D & (part == "discovery")
    conf = part == "confirmation"
    out_dir = f"{base}/readouts/{args.run}"
    os.makedirs(out_dir, exist_ok=True)
    arrays = {}
    load = lambda f: arrays.setdefault(f, np.load(f"{base}/states/{args.run}/{f}.npy", mmap_mode="r"))
    S = sites(None)
    names = list(S) if args.sweep else list(S)[:2]
    metrics, sweep, saved, per_prompt = {}, {}, {}, {}
    for name in names:
        f, i = S[name]
        X = np.asarray(load(f)[i], dtype=np.float64)
        primary = name in ("L7_target", "L15_attn_t") and not args.sweep
        res_site = {}
        fits = {}
        for ax in AXES:
            y = lab[ax]
            F = fit(X[train], y[train], room[train])
            fits[ax] = F
            sc = scores(F, X)
            for meth in ("logistic", "dom"):
                s = sc[meth]
                sel = {"pooled": D & conf, "original": D & conf & (cond == "original"), "mirrored": D & conf & (cond == "mirrored")}
                r = {k: stats(s[v], y[v]) for k, v in sel.items()}
                r["discovery_fit"] = stats(s[train], y[train])
                if ax == "LR":
                    for fb in ("front", "back"):
                        v = D & conf & (fbr == fb)
                        r[f"{fb}_recipients"] = stats(s[v], y[v])
                    o = {recs[j]["id"]: j for j in np.where(D & conf & (cond == "original"))[0]}
                    mm = {recs[j]["id"]: j for j in np.where(D & conf & (cond == "mirrored"))[0]}
                    ok = [int((s[o[q]] > 0) == y[o[q]] and (s[mm[q]] > 0) == y[mm[q]]) for q in o]
                    r["mirror_pair_both_correct"] = float(np.mean(ok))
                if primary:
                    idx = np.where(D & conf)[0]
                    rr = room[idx]
                    yy, ss = y[idx], s[idx]
                    ba = lambda k: stats(ss[k], yy[k])["bal_acc"]
                    r["ci"] = {"bal_acc": boot(ba, rr), "acc": boot(lambda k: float(((ss[k] > 0) == yy[k]).mean()), rr),
                               "recall_pos": boot(lambda k: stats(ss[k], yy[k])["recall_pos"], rr),
                               "recall_neg": boot(lambda k: stats(ss[k], yy[k])["recall_neg"], rr),
                               "auc": boot(lambda k: auc(ss[k], yy[k]), rr)}
                    # pick agreement and wrong-pick subset
                    v = D & conf & (pick_lab[ax] >= 0)
                    agree_pick = float(((s[v] > 0).astype(int) == pick_lab[ax][v]).mean())
                    wrong = v & (pick_lab[ax] != y)
                    r["pick"] = {"agree_with_pick": agree_pick, "model_axis_correct": float((pick_lab[ax][v] == y[v]).mean()),
                                 "n_model_axis_wrong": int(wrong.sum()),
                                 "readout_follows_label_when_model_wrong": float(((s[wrong] > 0).astype(int) == y[wrong]).mean()) if wrong.any() else None}
                    # away prompts
                    v = (kind == "away") & conf
                    if v.any():
                        r["away"] = {"n": int(v.sum()), "agree_away_label": float(((s[v] > 0).astype(int) == y[v]).mean()),
                                     "agree_toward_label": float(((s[v] > 0).astype(int) == 1 - y[v]).mean()),
                                     "agree_pick": float(((s[v] > 0).astype(int) == pick_lab[ax][v]).mean())}
                    # neutral prompts
                    for nk in ("size", "count"):
                        for c in ("original", "mirrored"):
                            v = (kind == nk) & conf & (cond == c)
                            if v.any():
                                r.setdefault("neutral", {})[f"{nk}/{c}"] = stats(s[v], y[v])
                    if meth == "logistic":
                        null = []
                        rng = np.random.default_rng(SEED)
                        tr_idx = np.where(train)[0]
                        orig_tr = [j for j in tr_idx if cond[j] == "original"]
                        mir_of = {recs[j]["id"]: j for j in tr_idx if cond[j] == "mirrored"}
                        for _ in range(args.perms):
                            yp = y.copy()
                            perm = rng.permutation(len(orig_tr))
                            for j, k in zip(orig_tr, np.array(orig_tr)[perm]):
                                yp[j] = y[k]
                                yp[mir_of[recs[j]["id"]]] = 1 - y[k] if ax == "LR" else y[k]
                            sp = Logistic(X[train], yp[train], F["a"], balanced_weights(yp[train])).score(X)
                            null.append(stats(sp[D & conf], y[D & conf])["bal_acc"])
                        r["perm_null_bal_acc"] = {"n": len(null), "mean": float(np.mean(null)) if null else None,
                                                  "p95": float(np.percentile(null, 95)) if null else None,
                                                  "p_value": float((1 + sum(n >= r["pooled"]["bal_acc"] for n in null)) / (1 + len(null))) if null else None}
                    per_prompt.setdefault(name, {})[f"{ax}/{meth}"] = s
                res_site[f"{ax}/{meth}"] = r
            res_site[f"{ax}/a"] = F["a"]; res_site[f"{ax}/cv_loss"] = {str(k): v for k, v in (F["cv_loss"] or {}).items()}
        for meth in ("logistic", "dom"):
            uL, uF = unit(fits["LR"], meth), unit(fits["FB"], meth)
            res_site[f"cos_LR_FB/{meth}"] = float(uL @ uF)
        if primary:
            metrics[name] = res_site
            for ax in AXES:
                F = fits[ax]
                for meth in ("logistic", "dom"):
                    u = unit(F, meth)
                    p = (X[train] - F["dom"][0]) @ u
                    y = lab[ax][train]
                    saved[f"{name}/{ax}/{meth}/u"] = u.astype(np.float32)
                    saved[f"{name}/{ax}/{meth}/m"] = F["dom"][0].astype(np.float32)
                    saved[f"{name}/{ax}/{meth}/scale"] = np.array([p.mean(), p.std(), p[y == 1].mean(), p[y == 1].std(), p[y == 0].mean(), p[y == 0].std()], np.float32)
                saved[f"{name}/{ax}/logistic/w"] = F["logistic"].w.astype(np.float32)
                saved[f"{name}/{ax}/logistic/b"] = np.array([F["logistic"].b], np.float32)
                saved[f"{name}/{ax}/dom/threshold"] = np.array([F["dom"][2]], np.float32)
        sweep[name] = {k: ({kk: v[kk] for kk in ("pooled", "original", "mirrored", "discovery_fit")} if isinstance(v, dict) and "pooled" in v else v)
                       for k, v in res_site.items() if not k.endswith("cv_loss")}
        print(f"{args.run} {name:12s} " + "  ".join(f"{ax}/{meth} bal {res_site[f'{ax}/{meth}']['pooled']['bal_acc']:.3f}"
                                                   for ax in AXES for meth in ("logistic", "dom")), flush=True)
    meta = {"rule": "see src/mvp/mechanistic_interpretability/shared/readouts.py", "run": args.run, "split_sha_of": "results/explainability/revsi/split.json",
            "n_train": int(train.sum()), "n_conf_direction": int((D & conf).sum()),
            "train_counts": {ax: {"pos": int(lab[ax][train].sum()), "neg": int((1 - lab[ax][train]).sum())} for ax in AXES},
            "conf_counts": {ax: {"pos": int(lab[ax][D & conf].sum()), "neg": int((1 - lab[ax][D & conf]).sum())} for ax in AXES}}
    if not args.sweep:
        np.savez(f"{out_dir}/directions.npz", **saved)
        json.dump({**meta, "sites": metrics}, open(f"{out_dir}/metrics.json", "w"), indent=1)
        with open(f"{out_dir}/scores.jsonl", "w") as fh:
            for j, r in enumerate(recs):
                fh.write(json.dumps({"row": j, "id": r["id"], "kind": r["kind"], "condition": r["condition"], "partition": part[j],
                                     "room": room[j], **{f"{site}/{k}": float(v[j]) for site, d in per_prompt.items() for k, v in d.items()}}) + "\n")
    else:
        json.dump({**meta, "sites": sweep}, open(f"{out_dir}/sweep.json", "w"), indent=1)
    print("written:", out_dir, flush=True)


RUNS = ["2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1", "2B_v9_fmix_lora_s0", "2B_v9_fmix_lora_s1"]


def report(args):
    """Tables over the four runs: primary sites (with intervals) and the layer sweep (logistic, pooled confirmation)."""
    base = f"{ROOT}/results/explainability/revsi/readouts"
    f3 = lambda v: f"{v:.2f}" if v is not None and np.isfinite(v) else "-"
    ci = lambda c: f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    L = []
    for site in ("L7_target", "L15_attn_t"):
        for ax in AXES:
            L.append(f"\n{site}  {ax}  (confirmation, original + mirrored)")
            L.append(f"{'run':20s} {'bal.acc logistic':>22s} {'recall +':>20s} {'recall -':>20s} {'AUC':>6s} {'perm p':>6s} {'dom bal':>7s} "
                     f"{'agree pick':>10s} {'label|wrong':>11s} {'away: toward lab':>16s} {'size bal':>8s}")
            for run in RUNS:
                M = json.load(open(f"{base}/{run}/metrics.json"))["sites"][site]
                r, d = M[f"{ax}/logistic"], M[f"{ax}/dom"]
                L.append(f"{run:20s} {ci(r['ci']['bal_acc']):>22s} {ci(r['ci']['recall_pos']):>20s} {ci(r['ci']['recall_neg']):>20s} "
                         f"{f3(r['pooled']['auc']):>6s} {f3(r['perm_null_bal_acc']['p_value']):>6s} {f3(d['pooled']['bal_acc']):>7s} "
                         f"{f3(r['pick']['agree_with_pick']):>10s} {f3(r['pick']['readout_follows_label_when_model_wrong']):>6s} (n {r['pick']['n_model_axis_wrong']:2d}) "
                         f"{f3(r['away']['agree_toward_label']):>16s} {f3(r['neutral']['size/original']['bal_acc']):>8s}")
            if ax == "LR":
                L.append(f"{'':20s} by recipient: " + "  ".join(
                    f"{run.split('_')[-2]}_{run.split('_')[-1]} front {f3(json.load(open(f'{base}/{run}/metrics.json'))['sites'][site]['LR/logistic']['front_recipients']['acc'])} "
                    f"back {f3(json.load(open(f'{base}/{run}/metrics.json'))['sites'][site]['LR/logistic']['back_recipients']['acc'])}" for run in RUNS))
    for kind in ("target", "t"):
        for ax in AXES:
            L.append(f"\nsweep res@l at {kind}, {ax}: logistic balanced accuracy on confirmation (pooled)")
            L.append("layer " + " ".join(f"{r.replace('2B_v10_xa3_', '').replace('2B_v9_fmix_', ''):>9s}" for r in RUNS))
            W = {r: json.load(open(f"{base}/{r}/sweep.json"))["sites"] for r in RUNS}
            for l in range(24):
                L.append(f"{l:5d} " + " ".join(f"{W[r][f'res{l}_{kind}'][f'{ax}/logistic']['pooled']['bal_acc']:9.2f}" for r in RUNS))
            for l in SOFT:
                L.append(f"attn{l:<2d}" + " ".join(f"{W[r][f'attn{l}_{kind}'][f'{ax}/logistic']['pooled']['bal_acc']:9.2f}" for r in RUNS))
    txt = "\n".join(L)
    open(f"{base}/report.txt", "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--sweep", action="store_true", help="every site, point estimates only (no intervals, no permutations)")
    ap.add_argument("--perms", type=int, default=PERMS)
    args = ap.parse_args()
    if args.report:
        return report(args)
    if args.sweep:
        args.perms = 0
    run(args)


if __name__ == "__main__":
    main()
