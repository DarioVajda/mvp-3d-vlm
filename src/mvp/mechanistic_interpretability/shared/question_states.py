"""Readouts of left/right and front/back at the end of the question, before the answer options (ReVSI-32, the states of
states.py --stage question). A follow-up to the two sites of readouts.py (L7_target, L15_attn_t): it was
added after their confirmation results had been seen, so it is not part of the originally specified test. The site and
the penalty are chosen on discovery rooms only and frozen in a file before a confirmation score is computed.

Terms (as in readouts.py): LR axis y = 1 right / 0 left; FB axis y = 1 front / 0 back; labels are geometric. A
readout is the logistic regression of readouts.Logistic (classes weighted equally, penalty a * mean |x - m|^2) or
the difference of class means ("dom"). Positive score: right / front. LR is the primary axis, FB exploratory.

Candidate sites: res@l, l = 0..23, at
  qend    the last token of the question ("?")                                     the family the site is chosen from
  preopt  the line break after "Options:", the last token before the first option  comparison family
At both, the question is complete and no option letter has been shown.

--select (discovery rooms only; confirmation rows are never loaded). For every family, layer, axis and penalty a in
A_GRID: 5-fold cross-validation over discovery rooms (a room's original and mirrored prompts in one fold; folds as in
readouts.choose_a), giving out-of-fold scores and from them the balanced log-loss, balanced accuracy, AUC and, for
LR, the mirror-pair order (share of questions whose right-video prompt scores above its left-video prompt). Frozen
choice, per run, among the layers 0..22 (res@23 at a position before the last is read by nothing downstream: the final
layer's output at qend only feeds the prediction of the token after "?", so a direction there could not be tested by an
intervention; its cross-validation numbers are still in the table):
  site      the qend layer and penalty with the smallest cross-validated balanced log-loss on the LR axis
  FB        fitted at the same site, with the penalty of smallest cross-validated loss there (its own best layer is
            recorded but not used)
  preopt    the same rule within the preopt family (comparison)
The out-of-fold balanced accuracy at the chosen site has a 95% interval from 2,000 bootstrap resamples of discovery
rooms; it is optimistic (the best of 24 layers) and is used only to decide whether the site is worth an intervention.
Output results/explainability/revsi/readouts/<run>/question_selection.json; the stage refuses to overwrite it.

--confirm (needs the frozen selection). The readouts are refitted on all of discovery at the frozen site and scored on
confirmation rooms: pooled, original and mirrored video, by source dataset, against the geometric label and against the
model's own answer on that axis (the side or the front/back half of the quadrant it picked), on the prompts the model
answers wrongly, on the prompts that this model and the other model of the same seed both answer correctly, on the away
questions, on the neutral size questions (which define no viewpoint: the label is the one of the paired toward question
on the same video, so this is only the recoverability of that paired label), and the mirror-pair order. Intervals: 2,000 bootstrap resamples of confirmation rooms. Permutation null: 100
label permutations of discovery (readouts's rule). Descriptive layer curves on confirmation (every layer of both
families, penalty of smallest discovery loss at that layer) are written for the question of where an axis becomes
readable; they play no part in the choice.
A text-only baseline (FB, and LR on the original video): the same logistic regression on one-hot codes of the names of
the anchor, facing and target objects, fitted on discovery; what the wording alone predicts.
Output question_metrics.json, question_directions.npz (u, m, w, b, threshold and the scale of each direction on
discovery: mean and standard deviation of (x - m).u overall and per class, and of the within-question difference
between the right-video and the left-video prompt), question_scores.jsonl.

  python -m mvp.mechanistic_interpretability.shared.question_states --run 2B_v10_xa3_qknu_s0 --select
  python -m mvp.mechanistic_interpretability.shared.question_states --run 2B_v10_xa3_qknu_s0 --confirm
  python -m mvp.mechanistic_interpretability.shared.question_states --report
"""
import argparse, collections, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.shared.readouts import (A_GRID, AXES, BOOT, FOLDS, PERMS, RUNS, SEED, Logistic, auc, balanced_logloss,
                                       balanced_weights, boot, stats)

FAMILIES = {"qend": "res_qend", "preopt": "res_preopt"}
N_LAYERS = 24
CANDIDATES = range(N_LAYERS - 1)                                             # layers a site can be chosen from
PARTNER = {"2B_v10_xa3_qknu_s0": "2B_v9_fmix_lora_s0", "2B_v10_xa3_qknu_s1": "2B_v9_fmix_lora_s1",
           "2B_v9_fmix_lora_s0": "2B_v10_xa3_qknu_s0", "2B_v9_fmix_lora_s1": "2B_v10_xa3_qknu_s1"}
BASE = f"{ROOT}/results/explainability/revsi"


def load(run):
    split = json.load(open(f"{BASE}/split.json"))
    room_of = {s: k for k, v in split["rooms"].items() for s in v["scenes"]}
    recs = [json.loads(l) for l in open(f"{BASE}/states/{run}/records.jsonl")]
    qrec = [json.loads(l) for l in open(f"{BASE}/states/{run}/records_question.jsonl")]
    assert [r["row"] for r in recs] == list(range(len(recs))) and sorted(r["row"] for r in qrec) == list(range(len(recs)))
    by = {r["row"]: r for r in qrec}
    assert all(by[r["row"]]["id"] == r["id"] and by[r["row"]]["condition"] == r["condition"] and by[r["row"]]["prompt_sha256"] == r["prompt_sha256"] for r in recs)
    half = {"LR": lambda q: q.split("-")[1], "FB": lambda q: q.split("-")[0]}
    D = {"recs": recs,
         "part": np.array([split["scenes"][r["scene"]] for r in recs]),
         "room": np.array([room_of[r["scene"]] for r in recs]),
         "kind": np.array([r["kind"] for r in recs]), "cond": np.array([r["condition"] for r in recs]),
         "qid": np.array([r["id"] for r in recs]), "dataset": np.array([r["dataset"] for r in recs]),
         "lab": {ax: np.array([int(r[k] == pos) for r in recs]) for ax, (k, pos) in AXES.items()},
         # the model's own answer on each axis, from the pick of the question-stage pass (-1: no options)
         "pick": {ax: np.array([int(half[ax](r["letter_to_direction"][by[r["row"]]["pick"]]) == pos) if r.get("letter_to_direction") else -1
                                for r in recs]) for ax, (k, pos) in AXES.items()},
         "correct": np.array([bool(r.get("letter_to_direction")) and by[r["row"]]["pick"] == r["gt"] for r in recs])}
    D["direction"] = D["kind"] == "direction"
    D["train"] = D["direction"] & (D["part"] == "discovery")
    D["conf"] = D["part"] == "confirmation"
    return D


def states(run, fam):
    return np.load(f"{BASE}/states/{run}/{FAMILIES[fam]}.npy", mmap_mode="r")


def fold_index(rooms):
    ur = sorted(set(rooms))
    rng = np.random.default_rng(SEED)
    fold_of = {r: i % FOLDS for i, r in enumerate(np.array(ur)[rng.permutation(len(ur))])}
    return np.array([fold_of[r] for r in rooms])


def reduce(X):
    """Coordinates of the rows of X in an orthonormal basis of their span. Fits and scores that involve only these rows
    (means, inner products) are unchanged, and the fits are much cheaper."""
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U * S


def oof(Z, y, f, a):
    s = np.zeros(len(y))
    for k in range(FOLDS):
        tr, te = f != k, f == k
        s[te] = Logistic(Z[tr], y[tr], a, balanced_weights(y[tr])).score(Z[te])
    return s


def pair_ordered(s, qid, lr, room=None):
    """Per question with both prompts present: 1 if its right-video prompt scores above its left-video prompt.
    Returns (indicators, rooms of the questions)."""
    right = {q: v for q, v, y in zip(qid, s, lr) if y == 1}
    left = {q: v for q, v, y in zip(qid, s, lr) if y == 0}
    both = sorted(set(right) & set(left))
    rm = dict(zip(qid, room)) if room is not None else {}
    return np.array([float(right[q] > left[q]) for q in both]), np.array([rm.get(q) for q in both])


def pair_order(s, qid, lr):
    """Share of questions whose right-video prompt scores above its left-video prompt."""
    ok, _ = pair_ordered(s, qid, lr)
    return float(ok.mean()) if len(ok) else float("nan")


def select(args):
    path = f"{BASE}/readouts/{args.run}/question_selection.json"
    assert not os.path.exists(path), f"{path} exists: the selection is frozen"
    D = load(args.run)
    tr = np.where(D["train"])[0]
    rooms, qid = D["room"][tr], D["qid"][tr]
    f = fold_index(rooms)
    table = {}
    kept = {}
    for fam in FAMILIES:
        A = states(args.run, fam)
        for l in range(N_LAYERS):
            Z = reduce(np.asarray(A[l][tr], dtype=np.float64))               # discovery rows only
            for ax in AXES:
                y = D["lab"][ax][tr]
                for a in A_GRID:
                    s = oof(Z, y, f, a)
                    st = stats(s, y)
                    e = {"loss": float(balanced_logloss(s, y)), "bal_acc": st["bal_acc"], "auc": st["auc"],
                         "recall_pos": st["recall_pos"], "recall_neg": st["recall_neg"]}
                    if ax == "LR":
                        e["pair_order"] = pair_order(s, qid, y)
                    table[f"{fam}/{l}/{ax}/{a}"] = e
                    kept[(fam, l, ax, a)] = s
            best = {ax: min(A_GRID, key=lambda a: table[f"{fam}/{l}/{ax}/{a}"]["loss"]) for ax in AXES}
            print(f"{args.run} {fam:6s} res@{l:<2d} " + "  ".join(
                f"{ax} a {best[ax]:g} loss {table[f'{fam}/{l}/{ax}/{best[ax]}']['loss']:.3f} bal {table[f'{fam}/{l}/{ax}/{best[ax]}']['bal_acc']:.3f}"
                for ax in AXES), flush=True)
    chosen = {}
    for fam in FAMILIES:
        cell = lambda l, ax, a: table[f"{fam}/{l}/{ax}/{a}"]
        l_lr, a_lr = min(((l, a) for l in CANDIDATES for a in A_GRID), key=lambda p: cell(p[0], "LR", p[1])["loss"])
        a_fb = min(A_GRID, key=lambda a: cell(l_lr, "FB", a)["loss"])
        l_fb, a_fb_own = min(((l, a) for l in CANDIDATES for a in A_GRID), key=lambda p: cell(p[0], "FB", p[1])["loss"])
        ci = {}
        for ax, a in (("LR", a_lr), ("FB", a_fb)):
            s, y = kept[(fam, l_lr, ax, a)], D["lab"][ax][tr]
            ci[ax] = boot(lambda k: stats(s[k], y[k])["bal_acc"], rooms)
        chosen[fam] = {"layer": l_lr, "a": {"LR": a_lr, "FB": a_fb}, "cv": {"LR": cell(l_lr, "LR", a_lr), "FB": cell(l_lr, "FB", a_fb)},
                       "cv_bal_acc_ci": ci, "fb_own_best": {"layer": l_fb, "a": a_fb_own, "cv": cell(l_fb, "FB", a_fb_own)}}
    out = {"rule": "see src/mvp/mechanistic_interpretability/shared/question_states.py", "run": args.run, "chance_loss": float(np.log(2)), "candidate_layers": [CANDIDATES[0], CANDIDATES[-1]],
           "n_discovery_prompts": int(len(tr)), "n_discovery_rooms": int(len(set(rooms))),
           "counts": {ax: {"pos": int(D["lab"][ax][tr].sum()), "neg": int((1 - D["lab"][ax][tr]).sum())} for ax in AXES},
           "site": {"family": "qend", **chosen["qend"]}, "comparison": {"family": "preopt", **chosen["preopt"]}, "cv": table}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in out[k].items()} for k in ("site", "comparison")}, indent=1))
    print("frozen:", path, flush=True)


def fit_site(X, D, ax, a):
    tr = D["train"]
    y = D["lab"][ax]
    lg = Logistic(X[tr], y[tr], a, balanced_weights(y[tr]))
    m = X[tr].mean(0)
    mu1, mu0 = X[tr & (y == 1)].mean(0), X[tr & (y == 0)].mean(0)
    u = (mu1 - mu0) / np.linalg.norm(mu1 - mu0)
    thr = 0.5 * ((mu1 - m) @ u + (mu0 - m) @ u)
    return {"logistic": lg, "m": m, "u_dom": u, "thr": thr,
            "scores": {"logistic": lg.score(X), "dom": (X - m) @ u - thr},
            "unit": {"logistic": lg.w / np.linalg.norm(lg.w), "dom": u}}


def text_baseline(D):
    """Logistic regression on one-hot codes of the anchor, facing and target names (original-video prompts)."""
    recs = D["recs"]
    o = D["direction"] & (D["cond"] == "original")
    tr = np.where(o & (D["part"] == "discovery"))[0]
    te = np.where(o & D["conf"])[0]
    vocab = {}
    for j in tr:
        for role, n in enumerate(recs[j]["names"]):
            vocab.setdefault((role, n), len(vocab))
    def code(idx):
        X = np.zeros((len(idx), len(vocab)))
        for i, j in enumerate(idx):
            for role, n in enumerate(recs[j]["names"]):
                if (role, n) in vocab:
                    X[i, vocab[(role, n)]] = 1
        return X
    Xtr, Xte, f = code(tr), code(te), fold_index(D["room"][tr])
    out = {"features": len(vocab), "n_train": int(len(tr)), "n_test": int(len(te))}
    for ax in AXES:
        y = D["lab"][ax]
        loss = {a: balanced_logloss(oof(Xtr, y[tr], f, a), y[tr]) for a in A_GRID}
        a = min(loss, key=loss.get)
        s = Logistic(Xtr, y[tr], a, balanced_weights(y[tr])).score(Xte)
        out[ax] = {"a": a, "cv_loss": float(loss[a]), **stats(s, y[te]),
                   "ci_bal_acc": boot(lambda k: stats(s[k], y[te][k])["bal_acc"], D["room"][te])}
    return out


def confirm(args):
    out_dir = f"{BASE}/readouts/{args.run}"
    sel = json.load(open(f"{out_dir}/question_selection.json"))
    D = load(args.run)
    P = load(PARTNER[args.run])
    assert (P["qid"] == D["qid"]).all() and (P["cond"] == D["cond"]).all()
    recs, y_all, dirn, conf, cond, room = D["recs"], D["lab"], D["direction"], D["conf"], D["cond"], D["room"]
    DC = dirn & conf
    metrics, saved, per_prompt = {}, {}, {}
    for role in ("site", "comparison"):
        S = sel[role]
        fam, l = S["family"], S["layer"]
        X = np.asarray(states(args.run, fam)[l], dtype=np.float64)
        name = f"{fam}_res{l}"
        res = {"family": fam, "layer": l, "a": S["a"], "discovery_cv": S["cv"], "discovery_cv_bal_acc_ci": S["cv_bal_acc_ci"]}
        fits = {}
        for ax in AXES:
            y = y_all[ax]
            F = fits[ax] = fit_site(X, D, ax, S["a"][ax])
            for meth in ("logistic", "dom"):
                s = F["scores"][meth]
                r = {k: stats(s[v], y[v]) for k, v in (("pooled", DC), ("original", DC & (cond == "original")), ("mirrored", DC & (cond == "mirrored")))}
                r["discovery_fit"] = stats(s[D["train"]], y[D["train"]])
                idx = np.where(DC)[0]
                yy, ss, rr = y[idx], s[idx], room[idx]
                r["ci"] = {k: boot(lambda i, k=k: stats(ss[i], yy[i])[k], rr) for k in ("bal_acc", "recall_pos", "recall_neg", "auc")}
                r["by_dataset"] = {ds: stats(s[DC & (D["dataset"] == ds)], y[DC & (D["dataset"] == ds)]) for ds in sorted(set(D["dataset"][DC]))}
                # the model's own answer on this axis
                pk = D["pick"][ax]
                pp = pk[idx]
                wrong = DC & (pk != y)
                r["vs_pick"] = {**stats(ss, pp), "ci_bal_acc": boot(lambda i: stats(ss[i], pp[i])["bal_acc"], rr),
                                "agree": float(((ss > 0).astype(int) == pp).mean()), "model_axis_acc": float((pp == yy).mean()),
                                "n_model_axis_wrong": int(wrong.sum()),
                                "follows_label_when_model_wrong": float(((s[wrong] > 0).astype(int) == y[wrong]).mean()) if wrong.any() else None}
                both = DC & D["correct"] & P["correct"]
                r["both_models_correct"] = stats(s[both], y[both])
                r["this_model_wrong"] = stats(s[DC & ~D["correct"]], y[DC & ~D["correct"]]) if (DC & ~D["correct"]).any() else None
                v = (D["kind"] == "away") & conf
                r["away"] = {"n": int(v.sum()), "agree_away_label": float(((s[v] > 0).astype(int) == y[v]).mean()),
                             "agree_toward_label": float(((s[v] > 0).astype(int) == 1 - y[v]).mean()),
                             "agree_pick": float(((s[v] > 0).astype(int) == pk[v]).mean()),
                             "bal_acc_away_label": stats(s[v], y[v])["bal_acc"]}
                # neutral size questions: no viewpoint is defined in them; the label is the one of the paired toward
                # question on the same video, so this is the recoverability of that paired label, nothing more
                v = (D["kind"] == "size") & conf
                r["size_paired_label"] = stats(s[v], y[v])
                if ax == "LR":
                    ok, ok_room = pair_ordered(ss, D["qid"][idx], yy, rr)
                    r["pair_order"] = boot(lambda i: ok[i].mean(), ok_room)
                    for fb in ("front", "back"):
                        v = DC & (y_all["FB"] == (fb == "front"))
                        r[f"{fb}_recipients"] = stats(s[v], y[v])
                if meth == "logistic":
                    rng = np.random.default_rng(SEED)
                    tr_idx = np.where(D["train"])[0]
                    orig = [j for j in tr_idx if cond[j] == "original"]
                    mir = {recs[j]["id"]: j for j in tr_idx if cond[j] == "mirrored"}
                    null = []
                    for _ in range(args.perms):
                        yp = y.copy()
                        for j, k in zip(orig, np.array(orig)[rng.permutation(len(orig))]):
                            yp[j] = y[k]
                            yp[mir[recs[j]["id"]]] = 1 - y[k] if ax == "LR" else y[k]
                        sp = Logistic(X[D["train"]], yp[D["train"]], S["a"][ax], balanced_weights(yp[D["train"]])).score(X[DC])
                        null.append(stats(sp, y[DC])["bal_acc"])
                    r["perm_null_bal_acc"] = {"n": len(null), "mean": float(np.mean(null)), "p95": float(np.percentile(null, 95)),
                                              "p_value": float((1 + sum(n >= r["pooled"]["bal_acc"] for n in null)) / (1 + len(null)))} if null else None
                res[f"{ax}/{meth}"] = r
                per_prompt[f"{name}/{ax}/{meth}"] = s
                # the direction and its natural scale on discovery
                u = F["unit"][meth]
                tr = D["train"]
                p = (X[tr] - F["m"]) @ u
                yt = y[tr]
                right = {q: v for q, v, c in zip(D["qid"][tr], p, y_all["LR"][tr]) if c == 1}
                left = {q: v for q, v, c in zip(D["qid"][tr], p, y_all["LR"][tr]) if c == 0}
                dp = np.array([right[q] - left[q] for q in sorted(right)])
                saved[f"{role}/{ax}/{meth}/u"] = u.astype(np.float32)
                saved[f"{role}/{ax}/{meth}/scale"] = np.array([p.mean(), p.std(), p[yt == 1].mean(), p[yt == 1].std(), p[yt == 0].mean(), p[yt == 0].std(),
                                                                dp.mean(), dp.std()], np.float32)
            saved[f"{role}/{ax}/m"] = F["m"].astype(np.float32)
            saved[f"{role}/{ax}/logistic/w"] = F["logistic"].w.astype(np.float32)
            saved[f"{role}/{ax}/logistic/b"] = np.array([F["logistic"].b], np.float32)
            saved[f"{role}/{ax}/dom/threshold"] = np.array([F["thr"]], np.float32)
        for meth in ("logistic", "dom"):
            res[f"cos_LR_FB/{meth}"] = float(fits["LR"]["unit"][meth] @ fits["FB"]["unit"][meth])
        res["cos_logistic_dom"] = {ax: float(fits[ax]["unit"]["logistic"] @ fits[ax]["unit"]["dom"]) for ax in AXES}
        res["state_norm_discovery"] = float(np.linalg.norm(X[D["train"]], axis=1).mean())
        metrics[role] = res
        print(f"{args.run} {role} {name}: " + "  ".join(f"{ax} bal {res[f'{ax}/logistic']['ci']['bal_acc'][0]:.3f} "
              f"[{res[f'{ax}/logistic']['ci']['bal_acc'][1]:.3f}, {res[f'{ax}/logistic']['ci']['bal_acc'][2]:.3f}]" for ax in AXES), flush=True)
    # descriptive curves: every layer of both families, penalty of smallest discovery loss at that layer
    curves = {}
    for fam in FAMILIES:
        A = states(args.run, fam)
        for l in range(N_LAYERS):
            X = np.asarray(A[l], dtype=np.float64)
            for ax in AXES:
                a = min(A_GRID, key=lambda a: sel["cv"][f"{fam}/{l}/{ax}/{a}"]["loss"])
                s = fit_site(X, D, ax, a)["scores"]["logistic"]
                e = {"a": a, "discovery_cv": sel["cv"][f"{fam}/{l}/{ax}/{a}"], "confirmation": stats(s[DC], y_all[ax][DC]),
                     "confirmation_vs_pick": stats(s[DC], D["pick"][ax][DC])}
                if ax == "LR":
                    e["confirmation_pair_order"] = pair_order(s[DC], D["qid"][DC], y_all["LR"][DC])
                curves[f"{fam}/{l}/{ax}"] = e
    meta = {"rule": "see src/mvp/mechanistic_interpretability/shared/question_states.py", "run": args.run, "partner": PARTNER[args.run],
            "n_train": int(D["train"].sum()), "n_conf_direction": int(DC.sum()),
            "conf_counts": {ax: {"pos": int(y_all[ax][DC].sum()), "neg": int((1 - y_all[ax][DC]).sum())} for ax in AXES},
            "model_accuracy": {"discovery": float(D["correct"][D["train"]].mean()), "confirmation": float(D["correct"][DC].mean())},
            "text_baseline": text_baseline(D)}
    np.savez(f"{out_dir}/question_directions.npz", **saved)
    json.dump({**meta, "roles": metrics, "curves": curves}, open(f"{out_dir}/question_metrics.json", "w"), indent=1)
    with open(f"{out_dir}/question_scores.jsonl", "w") as fh:
        for j, r in enumerate(recs):
            fh.write(json.dumps({"row": j, "id": r["id"], "kind": r["kind"], "condition": r["condition"], "partition": D["part"][j],
                                 "room": room[j], "dataset": r["dataset"], "LR": int(y_all["LR"][j]), "FB": int(y_all["FB"][j]),
                                 "pick_LR": int(D["pick"]["LR"][j]), "pick_FB": int(D["pick"]["FB"][j]), "correct": bool(D["correct"][j]),
                                 **{k: float(v[j]) for k, v in per_prompt.items()}}) + "\n")
    print("written:", out_dir, flush=True)


def report(args):
    short = lambda r: r.replace("2B_v10_xa3_", "").replace("2B_v9_fmix_", "")
    f2 = lambda v: f"{v:.2f}" if v is not None and np.isfinite(v) else "-"
    ci = lambda c: f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    M = {r: json.load(open(f"{BASE}/readouts/{r}/question_metrics.json")) for r in RUNS}
    S = {r: json.load(open(f"{BASE}/readouts/{r}/question_selection.json")) for r in RUNS}
    L = ["Frozen selection (discovery rooms, 5-fold by room; chance loss 0.693)"]
    for role in ("site", "comparison"):
        for r in RUNS:
            s = S[r][role]
            L.append(f"  {role:10s} {short(r):8s} {s['family']} res@{s['layer']:<2d}  LR a {s['a']['LR']:g} loss {s['cv']['LR']['loss']:.3f} bal {ci(s['cv_bal_acc_ci']['LR'])} "
                     f"pair order {f2(s['cv']['LR']['pair_order'])} | FB a {s['a']['FB']:g} loss {s['cv']['FB']['loss']:.3f} bal {ci(s['cv_bal_acc_ci']['FB'])} "
                     f"| FB own best res@{s['fb_own_best']['layer']} loss {s['fb_own_best']['cv']['loss']:.3f} bal {f2(s['fb_own_best']['cv']['bal_acc'])}")
    for role in ("site", "comparison"):
        for ax in AXES:
            L.append(f"\nConfirmation, {role}, {ax}, logistic (original + mirrored)")
            L.append(f"  {'run':8s} {'site':14s} {'bal.acc vs label':>20s} {'recall +':>18s} {'recall -':>18s} {'AUC':>5s} {'perm p':>6s} {'null95':>6s} {'dom':>5s} "
                     f"{'bal.acc vs pick':>20s} {'agree':>5s} {'lab|wrong':>12s} {'both ok':>10s} {'away->toward':>12s} {'size pair':>9s}" + ("  pair order" if ax == "LR" else ""))
            for r in RUNS:
                R = M[r]["roles"][role]
                x, d = R[f"{ax}/logistic"], R[f"{ax}/dom"]
                L.append(f"  {short(r):8s} {R['family'] + ' res@' + str(R['layer']):14s} {ci(x['ci']['bal_acc']):>20s} {ci(x['ci']['recall_pos']):>18s} {ci(x['ci']['recall_neg']):>18s} "
                         f"{f2(x['pooled']['auc']):>5s} {f2(x['perm_null_bal_acc']['p_value']):>6s} {f2(x['perm_null_bal_acc']['p95']):>6s} {f2(d['pooled']['bal_acc']):>5s} "
                         f"{ci(x['vs_pick']['ci_bal_acc']):>20s} {f2(x['vs_pick']['agree']):>5s} {f2(x['vs_pick']['follows_label_when_model_wrong']):>5s} (n {x['vs_pick']['n_model_axis_wrong']:2d}) "
                         f"{f2(x['both_models_correct']['bal_acc']):>5s} n{x['both_models_correct']['n']:<3d} {f2(x['away']['agree_toward_label']):>12s} {f2(x['size_paired_label']['bal_acc']):>9s}"
                         + (f"  {ci(x['pair_order'])}" if ax == "LR" else ""))
            L.append("  by dataset (balanced accuracy vs label, n prompts): " + " | ".join(
                short(r) + " " + " ".join(f"{ds[:6]} {f2(v['bal_acc'])}/{v['n']}" for ds, v in M[r]["roles"][role][f"{ax}/logistic"]["by_dataset"].items()) for r in RUNS))
    L.append("\nText-only baseline (object names; fitted on discovery, confirmation original video): " + " | ".join(
        f"{short(r)} FB {ci(M[r]['text_baseline']['FB']['ci_bal_acc'])} LR {ci(M[r]['text_baseline']['LR']['ci_bal_acc'])}" for r in RUNS[:1]))
    L.append("Model accuracy (four-option toward, original + mirrored): " + " | ".join(
        f"{short(r)} discovery {f2(M[r]['model_accuracy']['discovery'])} confirmation {f2(M[r]['model_accuracy']['confirmation'])}" for r in RUNS))
    for fam in FAMILIES:
        for ax in AXES:
            L.append(f"\nLayer curve, {fam}, {ax}: balanced accuracy, discovery cross-validation / confirmation (descriptive)"
                     + (" / confirmation pair order" if ax == "LR" else ""))
            L.append("  layer " + " ".join(f"{short(r):>16s}" for r in RUNS))
            for l in range(N_LAYERS):
                cell = lambda r: M[r]["curves"][f"{fam}/{l}/{ax}"]
                L.append(f"  {l:5d} " + " ".join(f"{cell(r)['discovery_cv']['bal_acc']:.2f}/{cell(r)['confirmation']['bal_acc']:.2f}"
                                               + (f"/{cell(r)['confirmation_pair_order']:.2f}" if ax == "LR" else "     ") + "  " for r in RUNS))
    # paired difference between the two models of a seed, same confirmation rooms
    L.append("\nSpaceTime-VLM minus LoRA-only at each model's own frozen site: balanced accuracy vs label, room bootstrap (paired)")
    for seed in sorted({int(r[-1]) for r in RUNS}):
        a, b = f"2B_v10_xa3_qknu_s{seed}", f"2B_v9_fmix_lora_s{seed}"
        rows = {r: [json.loads(l) for l in open(f"{BASE}/readouts/{r}/question_scores.jsonl")] for r in (a, b)}
        keep = [j for j, x in enumerate(rows[a]) if x["kind"] == "direction" and x["partition"] == "confirmation"]
        rooms = np.array([rows[a][j]["room"] for j in keep])
        for ax in AXES:
            key = lambda r: next(k for k in rows[r][0] if k.startswith("qend_") and k.endswith(f"/{ax}/logistic"))
            sa, sb = (np.array([rows[r][j][key(r)] for j in keep]) for r in (a, b))
            y = np.array([rows[a][j][ax] for j in keep])
            d = boot(lambda i: stats(sa[i], y[i])["bal_acc"] - stats(sb[i], y[i])["bal_acc"], rooms)
            L.append(f"  seed {seed} {ax}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    txt = "\n".join(L)
    open(f"{BASE}/readouts/question_report.txt", "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--perms", type=int, default=PERMS)
    args = ap.parse_args()
    if args.select:
        select(args)
    if args.confirm:
        confirm(args)
    if args.report:
        report(args)


if __name__ == "__main__":
    main()
