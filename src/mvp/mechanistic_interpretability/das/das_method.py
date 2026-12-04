"""Learned subspaces (DAS) at two sites upstream of the final site, on the ReVSI-32 mirror pairs. A follow-up to the
interchange map of interchange: there the whole residual state carried the side of the answer at the question
tokens after layers 7-9 (SpaceTime-VLM only) and at the four option lines after layers 11-13 (both models), and at the
final site every edit moved the answer to the source's letter rather than to its direction when the two differed.
Here we ask whether a low-dimensional subspace at either upstream site carries the side, and whether an edit there moves
the direction or the letter when the recipient's options are re-ordered or the source is another question.

Terms (those of interchange.py, plus)
  site            question: res@l at the question tokens (anchor..qend). SpaceTime-VLM runs only: there the whole state
                  moves the side in SpaceTime-VLM (about 90% of discovery pairs) and not in LoRA only (at most 4%).
                  options: res@l at the 20 tokens of the four option lines (letter, ".", front/back word, left/right
                  word, line break); the map row seg/options left out the last line break, which belongs to instr.
  site layer      per run and site, the layer whose whole-state interchange (map rows joint/question and seg/options of
                  interchange) moves the answer to the source's on the largest share of discovery mirror pairs
                  (ties: the earlier layer), read from results/explainability/revsi/interchange/report.json (site_layer)
  start           the first token of the site; every pass starts there, on the cache of the unedited tokens before it.
                  The tokens before the option lines are the same in every option order, so one cache serves all orders.
  source states   res@l at the site tokens in the source's unedited pass with its printed option order (order 0)
  alignment       which source token replaces which recipient token. Question site: the same position ("same"; mirror
                  sources only, whose prompt is the recipient's up to the option lines in every order). Options site:
                  slot (the same position, so the same letter) or text (the line with the same direction text, its five
                  tokens in order); the two coincide for a mirror source and a recipient in the printed order ("same").
Edit at every site token p: h'_p = h_p + Q Q' (h_s,p - h_p), Q an orthonormal basis [d, k]; the whole state: h'_p = h_s,p.
Conditions (names in conditions.json; the prefix o<j>/ marks the recipient's prompt in option order j, as in
interchange; the suffix /slot or /text the alignment where the two differ)
  base                          unedited, from the start
  whole/<source>                the whole state
  das/k<k>/<source>             the left/right subspace, final fit
  dascv/k<k>/<source>           the fold fit that held out the recipient's room (discovery recipients, order 0)
  rand<r>/k<k>/<source>, pca/k<k>/<source>   controls of the same k: random subspaces, and the top principal directions of
                                the discovery states at the site (pooled over its tokens); mirror and the first natural source
  source: mirror, or natural<k> (options site, original-video recipients in order 0; steering.sources)
DAS, left/right only (front/back stays exploratory and is not fitted upstream). As in interchange: the target is the
side of the source's stored pick with the front/back of the recipient's; DAS_FOLDS fold fits and a final fit; Adam with
the same schedule; cross-entropy of the four letter logits. Examples: every discovery recipient with its mirror source and,
at the options site, the original-video recipients with their natural sources in text alignment. k* = the smallest k whose
out-of-fold target accuracy (options site: the mean of the mirror and the natural examples) is within TOL of the best; it
is written to das.json before any confirmation recipient is run.
Checks (checks.npy, summarised in meta.json): the unedited pass against the stored logits and against the pass of
interchange.record; at the question site whole/mirror against joint/question/L<l> of interchange (the same
edit from another starting token); for the first --check pairs, edited passes on the cache against full-sequence passes
with the same edit; the differentiable pass (reference DeltaNet operations) against the evaluation pass (kernels).

Output results/explainability/revsi/upstream/<site>/<run>/: logits.npy float32 [recipients, conditions, 4] (letter logit of each quadrant,
NaN where a condition does not apply), mass.npy, checks.npy, done.npy, conditions.json, recipients.json, das.json,
das_bases.npz, meta.json.

  python -m mvp.mechanistic_interpretability.das.das_method --run 2B_v10_xa3_qknu_s0 --site question [--limit 6 --epochs 2 --strict]
  python -m mvp.mechanistic_interpretability.das.das_method --selftest
"""
import argparse, collections, json, math, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import (DAS_FOLDS, KS, LR, N_LAYERS, N_RAND, PAIR, STEP_PAIRS, TOL, Session, fit_name, quad_index,
                                           recipients_json, record, setup, stack, tensors, tiny, torch_ops)
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import letters
from mvp.mechanistic_interpretability.shared.readouts import SEED
from mvp.mechanistic_interpretability.shared.steering import K_NAT, ORDERS, QUADS, orders

SITES = ("question", "options")
MAP_ROW = {"question": "joint/question", "options": "seg/options"}
OPT0, OPT_LEN, N_OPT = 5, 5, 4                                             # tail position of "A"; tokens per option line
FITS = DAS_FOLDS + 1
KMAX = max(KS)
WHOLE = -1                                                                 # basis index of the whole-state edit
CHECKS = ("base_vs_stored_max_abs", "base_same_pick", "base_vs_record_max_abs", "whole_vs_interchange_max_abs", "edited_full_vs_cached_max_abs")


def site_layer(run, site, report=None):
    """The site layer of a run (see the module docstring) and the discovery shares by layer it was chosen from."""
    E = json.load(open(report or f"{ROOT}/results/explainability/revsi/interchange/report.json"))["estimates"][run]["disc"]
    v = np.array([E[f"{MAP_ROW[site]}/L{l}/to_src"][0] for l in range(N_LAYERS)])
    return int(np.argmax(v)), [round(float(x), 4) for x in v]             # argmax: the first of equal maxima


def conditions(site):
    """The condition list. scope: all recipients, those on the original video (natural sources) and/or those of
    discovery rooms (out-of-fold subspaces)."""
    C = []

    def add(name, kind, order=0, scope="all", **k):
        C.append({"name": (f"o{order}/" if order else "") + name, "kind": kind, "order": order, "scope": scope, **k})

    srcs = [("mirror", "mirror", 0, "all")] + ([(f"natural{k}", "natural", k, "original") for k in range(K_NAT)] if site == "options" else [])
    aligns = lambda o, s: ["same"] if site == "question" or (s == "mirror" and o == 0) else ["slot", "text"]
    tag = lambda sn, al: sn + ("" if al == "same" else f"/{al}")
    for o in range(ORDERS):
        add("base", "base", o)
        for sn, s, k, sc in srcs:
            if o and s == "natural":
                continue                                                   # natural sources: the printed order only
            for al in aligns(o, s):
                add(f"whole/{tag(sn, al)}", "whole", o, sc, source=s, k=k, align=al)
                for kk in KS:
                    add(f"das/k{kk}/{tag(sn, al)}", "das", o, sc, source=s, k=k, align=al, basis=f"das/k{kk}/final")
    train_al = lambda s: "same" if s == "mirror" else "text"
    for kk in KS:
        for sn, s, k, sc in srcs[:2]:
            for b in [f"rand{r}" for r in range(N_RAND)] + ["pca"]:
                add(f"{b}/k{kk}/{tag(sn, train_al(s))}", "das", 0, sc, source=s, k=k, align=train_al(s), basis=f"{b}/k{kk}")
        for sn, s, k, sc in srcs:
            add(f"dascv/k{kk}/{tag(sn, train_al(s))}", "das", 0, "discovery" if sc == "all" else "discovery original", source=s, k=k,
                align=train_al(s), basis=f"das/k{kk}/fold")                # + the fold of the recipient's room
    assert len({c["name"] for c in C}) == len(C)
    return C


def site_range(seg, site):
    """[lo, hi) of the site in absolute token positions, from the segments of interchange.segments."""
    if site == "question":
        return seg["seg"]["anchor"][0], seg["qend"] + 1
    lo = seg["qend"] + OPT0
    return lo, lo + OPT_LEN * N_OPT


def line_quads(options):
    """The quadrant index printed on each option line (A..D) of a prompt with these options."""
    L = letters(options)
    return [QUADS.index(L[a]) for a in "ABCD"]


def aligned(H, q_src, q_rec, align):
    """Source states H [n, d] in the token order of the recipient's site. q_src, q_rec: quadrant of each option line of
    the source's and the recipient's prompt (options site). text: each recipient line gets the source line of its text."""
    if align in ("same", "slot"):
        return H
    perm = [q_src.index(q) for q in q_rec]
    return H.reshape(N_OPT, OPT_LEN, -1)[perm].reshape(H.shape)


def site_fn(Qpad, bi, Hs, whole):
    """The edit of every row: h + Q Q' (h_s - h) with the row's basis Qpad[bi] ([d, KMAX], zero columns beyond k; index 0
    is the zero basis: no edit), or h_s where whole. Hs: [B, n, d]."""
    import torch

    def f(x):
        Qb = Qpad[bi]
        y = x + torch.einsum("bnk,bdk->bnd", torch.einsum("bnd,bdk->bnk", Hs - x, Qb), Qb)
        return torch.where(whole[:, None, None], Hs, y)
    return f


def site_run(mech, cache, ids, rows, layer, lo, hi, Qpad, env=None):
    """Logits [B, vocabulary] of a pass over ids on the cache; rows {"b", optional "site": (basis index or WHOLE,
    source states [hi - lo, d])} with the site at ids[lo:hi]."""
    import torch
    site = None
    if any("site" in r for r in rows):
        zero = torch.zeros(hi - lo, Qpad.shape[1], device=Qpad.device)
        bi = torch.tensor([max(r["site"][0], 0) if "site" in r else 0 for r in rows], device=Qpad.device)
        whole = torch.tensor([r["site"][0] == WHOLE if "site" in r else False for r in rows], device=Qpad.device)
        Hs = torch.stack([r["site"][1] if "site" in r else zero for r in rows])
        site = {layer: (lo, hi, site_fn(Qpad, bi, Hs, whole))}
    return mech.run(cache, ids, rows, site=site, env=env)[0]


def site_pass(mech, st, es, Q, grad=True):
    """Letter logits [examples, configurations, 4] (quadrant order) of the recipients es on their stored cache st, the site
    states edited in every subspace of Q (a list over k of [FITS, d, k]): configuration = (index of k) * FITS + fit."""
    import torch
    E, NC = len(es), sum(q.shape[0] for q in Q)
    Hs = torch.stack([e["h"] for e in es])[:, None]                        # [E, 1, n, d]

    def f(x):
        x, out, c0 = x.view(E, NC, *x.shape[1:]), [], 0
        for q in Q:
            xs = x[:, c0:c0 + q.shape[0]]
            out.append(xs + torch.einsum("ecnk,cdk->ecnd", torch.einsum("ecnd,cdk->ecnk", Hs - xs, q), q))
            c0 += q.shape[0]
        return torch.cat(out, 1).flatten(0, 1)
    z = mech.run(st["cache"], st["ids"], [{"b": e["b"]} for e in es for _ in range(NC)], site={st["layer"]: (*st["pos"], f)},
                 grad=grad, env=st["env"])[0]
    return z[:, st["col"]].view(E, NC, 4)


def site_train(mech, store, ex, d, epochs, seed, log=print):
    """Fit the left/right subspaces (every k, every fit). store[p]: the cache before the start of pair p with the ids from
    the start, the site layer and positions, letter columns and env; ex: examples {"p", "b", "h" aligned source states
    [n, d], "y" target quadrant, "w" weight per fit [FITS]}. Returns the bases (a list over k of [FITS, d, k]) and the log."""
    import torch
    dev = mech.W.device
    g = torch.Generator().manual_seed(seed)
    Wg = [torch.nn.Parameter(torch.linalg.qr(torch.randn(FITS, d, k, generator=g)).Q.to(dev)) for k in KS]
    opt = torch.optim.Adam(Wg, lr=LR[0])
    by = collections.defaultdict(list)
    for e in ex:
        by[e["p"]].append(e)
    ps = sorted(by)
    fit_of = torch.arange(len(KS) * FITS, device=dev) % FITS
    steps, step, rng, hist = epochs * math.ceil(len(ps) / STEP_PAIRS), 0, np.random.default_rng([seed, 1]), []
    for ep in range(epochs):
        t0, tot = time.time(), torch.zeros(3, len(fit_of), device=dev)
        order = [ps[i] for i in rng.permutation(len(ps))]
        for s0 in range(0, len(order), STEP_PAIRS):
            for gr in opt.param_groups:
                gr["lr"] = LR[0] + (LR[1] - LR[0]) * step / max(steps - 1, 1)
            Q = [torch.linalg.qr(W).Q for W in Wg]
            Ql = [q.detach().requires_grad_() for q in Q]                  # the passes accumulate d loss / d Q here
            for p in order[s0:s0 + STEP_PAIRS]:
                for a in range(0, len(by[p]), 2):
                    es = by[p][a:a + 2]
                    z = site_pass(mech, store[p], es, Ql)
                    y = torch.stack([e["y"] for e in es])[:, None].expand(-1, len(fit_of))
                    w = torch.stack([e["w"] for e in es])[:, fit_of]
                    loss = torch.nn.functional.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").view_as(w) * w
                    (loss.sum() / (5 * STEP_PAIRS)).backward()
                    with torch.no_grad():
                        tot += torch.stack([loss.sum(0), ((z.argmax(-1) == y) * w).sum(0), w.sum(0)])
            torch.autograd.backward(Q, [q.grad for q in Ql])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        n = tot[2].clamp(min=1)
        L, A = (tot[0] / n).view(len(KS), FITS).cpu().numpy(), (tot[1] / n).view(len(KS), FITS).cpu().numpy()
        hist.append({"epoch": ep, "seconds": time.time() - t0, "loss_final": L[:, -1].tolist(), "acc_final": A[:, -1].tolist(),
                     "loss_folds": L[:, :-1].mean(-1).tolist(), "acc_folds": A[:, :-1].mean(-1).tolist()})
        log(f"  das epoch {ep}: {time.time() - t0:.0f}s, final fit loss by k " + " ".join(f"{x:.3f}" for x in L[:, -1])
            + ", acc by k " + " ".join(f"{x:.2f}" for x in A[:, -1]))
    with torch.no_grad():
        return [torch.linalg.qr(W).Q for W in Wg], hist


def site_bases(Qs, Xtr, seed):
    """All subspaces used by the conditions: names and the padded array [1 + n, d, KMAX] (index 0: no subspace).
    Qs: numpy bases from site_train; Xtr: discovery states at the site tokens [n, d] (for the PCA control)."""
    d = Qs[0].shape[1]
    names, mats = ["none"], [np.zeros((d, 0))]
    for ki, k in enumerate(KS):
        for f in range(FITS):
            names.append(f"das/k{k}/{fit_name(f)}")
            mats.append(Qs[ki][f])
    rng = np.random.default_rng([seed, 2])
    for r in range(N_RAND):
        for k in KS:
            names.append(f"rand{r}/k{k}")
            mats.append(np.linalg.qr(rng.standard_normal((d, k)))[0])
    Vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)[2]
    for k in KS:
        names.append(f"pca/k{k}")
        mats.append(Vt[:k].T)
    Qpad = np.zeros((len(names), d, KMAX), np.float32)
    for i, M in enumerate(mats):
        assert M.shape[1] <= KMAX and np.abs(M.T @ M - np.eye(M.shape[1])).max(initial=0) < 1e-3, names[i]
        Qpad[i, :, :M.shape[1]] = M
    return names, Qpad


def site_select(ex, Z):
    """Out-of-fold target accuracy by source type and k from the logits Z [examples, ks, 4], and k*."""
    acc = {}
    for kind in ("mirror", "natural"):
        idx = [n for n, e in enumerate(ex) if e["kind"] == kind]
        y = np.array([int(ex[n]["y"]) for n in idx])
        acc[kind] = (Z[idx].argmax(-1) == y[:, None]).mean(0) if idx else np.full(len(KS), np.nan)
    score = np.nanmean([acc["mirror"], acc["natural"]], 0)
    k_star = int(KS[int(np.argmax(score >= score.max() - TOL))])
    table = lambda v: {str(k): float(x) for k, x in zip(KS, v)}
    return {"k_star": k_star, "score": table(score), "acc": {k: table(v) for k, v in acc.items()},
            "n": {k: sum(e["kind"] == k for e in ex) for k in acc}}


def run(args):
    import torch
    t0 = time.time()
    layer, shares = site_layer(args.run, args.site, args.report and f"{ROOT}/{args.report}")
    U = setup(args.run, args.prep, args.limit)
    D, rows, qrec, src, pairs, disc, recips, fold_of, pickq = (getattr(U, k) for k in
                                                               ("D", "rows", "qrec", "src", "pairs", "disc", "recips", "fold_of", "pickq"))
    C = conditions(args.site)
    names = [c["name"] for c in C]
    ci = {n: k for k, n in enumerate(names)}
    out = f"{ROOT}/{args.out}/{args.site}/{'smoke/' if args.limit else ''}{args.run}"
    os.makedirs(out, exist_ok=True)
    R, NC = len(recips), len(C)
    rn_of = {i: n for n, i in enumerate(recips)}
    head = {"names": names, "recipients": recips, "layer": layer}
    if os.path.exists(f"{out}/done.npy") and os.path.exists(f"{out}/conditions.json") and \
            {k: json.load(open(f"{out}/conditions.json")).get(k) for k in head} == head:
        A = {k: np.load(f"{out}/{k}.npy") for k in ("logits", "mass", "checks", "done")}
    else:
        A = {"logits": np.full((R, NC, 4), np.nan, np.float32), "mass": np.full((R, NC), np.nan, np.float32),
             "checks": np.full((R, len(CHECKS)), np.nan, np.float32), "done": np.zeros(len(pairs), bool)}
    json.dump({**head, "site": args.site, "layer_shares_discovery": shares, "quadrants": QUADS, "conditions": C}, open(f"{out}/conditions.json", "w"))
    recipients_json(U, f"{out}/recipients.json")

    def save():
        for k, x in A.items():
            np.save(f"{out}/{k}.tmp.npy", x)
            os.replace(f"{out}/{k}.tmp.npy", f"{out}/{k}.npy")

    M = Session(args.run, args.step, rows, qrec)
    m, dev, mech = M.m, M.dev, M.mech
    inter = None                                                           # joint/question/L<layer> of interchange
    ip = f"{ROOT}/results/explainability/revsi/interchange/{args.run}"
    if args.site == "question" and os.path.exists(f"{ip}/logits.npy"):
        ic = json.load(open(f"{ip}/conditions.json"))
        inter = (np.load(f"{ip}/logits.npy", mmap_mode="r"), {r: n for n, r in enumerate(ic["recipients"])}, ic["names"].index(f"joint/question/L{layer}"))
    print(f"{args.run}: arm {m.arm}, {torch.cuda.get_device_name(0)}; site {args.site} at layer {layer} (discovery shares {shares}); "
          f"{len(pairs)} pairs ({sum(map(disc, pairs))} discovery), {NC} conditions, {int(A['done'].sum())} pairs done, loaded in {time.time() - t0:.0f}s", flush=True)

    def prepare(V, pair):
        """The inputs of a pair, its site range, the cache before the start and the unedited pass of interchange.record."""
        I = M.pair_inputs(V, pair)
        ids, v, env = I["ids"], I["v"], V["env"]
        lo, hi = site_range(I["seg"], args.site)
        assert v < lo < hi <= I["T"] - 1 and all(torch.equal(x[:lo], ids[0][:lo]) for x in ids)
        if args.site == "options":
            for a in range(N_OPT):
                line = [M.tok.decode([int(t)]) for t in ids[0][lo + OPT_LEN * a:lo + OPT_LEN * (a + 1)]]
                assert line[0] == "ABCD"[a] and line[1] == "." and line[4] == "\n" and line[2] + line[3] == " " + QUADS[line_quads(rows[pair[0]]["options"])[a]], line
        S, _, _, _, z = record(mech, V["Pv"], ids[0][v:], I["q0"], env)
        Ps = mech.run(V["Pv"], ids[0][v:lo], PAIR, env=env)[1]
        return I, lo, hi, Ps, S[:, layer, lo - v:hi - v].clone(), z

    # ---- the source states of every recipient, and the training caches of the discovery pairs ----
    t1, St, rec_z, store, sp = time.time(), {}, {}, {}, {}
    for V, pn, pair in M.videos(list(enumerate(pairs))):
        I, lo, hi, Ps, H, z = prepare(V, pair)
        for b, i in enumerate(pair):
            St[i], rec_z[i] = H[b], z[b, I["col"][0]].cpu().numpy()
        sp[pn] = (lo - I["v"], hi - lo)
        if disc(pair):
            store[pn] = {"cache": Ps, "ids": I["ids"][0][lo:], "layer": layer, "pos": (0, hi - lo), "col": torch.tensor(I["col"][0], device=dev), "env": V["env"]}
        if pn % 40 == 0:
            print(f"  recorded {pn + 1}/{len(pairs)} pairs, mem {torch.cuda.memory_allocated() / 2 ** 30:.0f} GB", flush=True)
    del V, Ps
    qline = lambda i: line_quads(rows[i]["options"])                      # order 0
    print(f"  states of {len(St)} recipients recorded in {time.time() - t1:.0f}s", flush=True)

    # ---- the subspaces: fitted on discovery pairs, k* frozen before any other recipient is run ----
    dhead = {"pairs": [list(map(int, pairs[p])) for p in sorted(store)], "layer": layer, "site": args.site, "epochs": args.epochs, "ks": list(KS),
             "folds": DAS_FOLDS, "lr": list(LR), "step_pairs": STEP_PAIRS, "tol": TOL, "seed": SEED}
    if os.path.exists(f"{out}/das.json") and os.path.exists(f"{out}/das_bases.npz") and json.load(open(f"{out}/das.json"))["head"] == dhead:
        das = json.load(open(f"{out}/das.json"))
        print(f"subspaces loaded from {out}/das.json, k* {das['k_star']}", flush=True)
    else:
        t1, ex = time.time(), []
        for p in sorted(store):
            for b, i in enumerate(pairs[p]):
                for kind in ("mirror", "natural") if args.site == "options" else ("mirror",):
                    for k, j in enumerate(src[i][kind]):
                        if j not in St:
                            assert args.limit, f"no states of the source {j}"
                            continue
                        fi, fj = pickq(i), pickq(j)
                        held = {fold_of[str(D["room"][i])], fold_of[str(D["room"][j])]}
                        h = St[j] if kind == "mirror" else aligned(St[j], qline(j), qline(i), "text")
                        ex.append({"p": p, "b": b, "i": i, "j": j, "kind": kind, "k": k, "fold": fold_of[str(D["room"][i])], "h": h,
                                   "y": torch.tensor(quad_index(fi < 2, fj % 2), device=dev),
                                   "w": torch.tensor([float(f not in held) for f in range(DAS_FOLDS)] + [1.0], device=dev)})
        assert all(D["part"][e["j"]] == "discovery" for e in ex)
        st0 = store[min(store)]
        z0 = mech.run(st0["cache"], st0["ids"], PAIR, env=st0["env"])[0]
        delta = torch.zeros(St[pairs[min(store)][0]].shape, device=dev, requires_grad=True)
        z1 = mech.run(st0["cache"], st0["ids"], PAIR, site={layer: (*st0["pos"], lambda x: x + delta)}, grad=True, env=st0["env"])[0]
        z1[:, st0["col"]].logsumexp(-1).sum().backward()
        grad_check = {"grad_vs_nograd_max_abs": float((z1.detach() - z0)[:, st0["col"]].abs().max()), "grad_norm": float(delta.grad.norm())}
        assert math.isfinite(grad_check["grad_norm"]) and grad_check["grad_norm"] > 0, grad_check
        print(f"  {len(ex)} training examples ({dict(collections.Counter(e['kind'] for e in ex))}) on {len(store)} pairs; {json.dumps(grad_check)}", flush=True)
        Qs, hist = site_train(mech, store, ex, St[pairs[0][0]].shape[1], args.epochs, SEED, log=lambda s: print(s, flush=True))
        Xtr = torch.cat([St[i] for p in sorted(store) for i in pairs[p]]).cpu().numpy()
        bnames, Qpad_np = site_bases([q.float().cpu().numpy() for q in Qs], Xtr, SEED)
        Qpad, bi = torch.from_numpy(Qpad_np).to(dev), {n: k for k, n in enumerate(bnames)}
        Z = np.full((len(ex), len(KS), 4), np.nan, np.float32)
        by = collections.defaultdict(list)
        for n, e in enumerate(ex):
            by[e["p"]].append(n)
        for p, ns in by.items():
            st = store[p]
            rws = [{"b": ex[n]["b"], "site": (bi[f"das/k{k}/fold{ex[n]['fold']}"], ex[n]["h"])} for n in ns for k in KS]
            z = site_run(mech, st["cache"], st["ids"], rws, layer, *st["pos"], Qpad, st["env"])[:, st["col"]]
            Z[ns] = z.view(len(ns), len(KS), 4).cpu().numpy()
        das = {"head": dhead, "rule": "see src/mvp/mechanistic_interpretability/das/das_method.py", **site_select(ex, Z), "grad_check": grad_check, "train": hist,
               "examples": [{k: e[k] for k in ("p", "b", "i", "j", "kind", "k", "fold")} | {"y": int(e["y"]), "w": e["w"].tolist()} for e in ex],
               "seconds": time.time() - t1, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
        np.savez(f"{out}/das_bases.tmp.npz", names=np.array(bnames), Q=Qpad_np, cv_logits=Z)
        os.replace(f"{out}/das_bases.tmp.npz", f"{out}/das_bases.npz")
        json.dump(das, open(f"{out}/das.json", "w"))
        del ex, Qpad, Qs
        print(f"subspaces fitted in {das['seconds']:.0f}s, peak {das['peak_gb']:.0f} GB; out-of-fold score {json.dumps(das['score'])}; "
              f"k* {das['k_star']}", flush=True)
    del store
    torch.cuda.empty_cache()
    zb = np.load(f"{out}/das_bases.npz")
    Qpad, bi = torch.from_numpy(zb["Q"]).to(dev), {str(n): k for k, n in enumerate(zb["names"])}

    # ---- all conditions, pair by pair ----
    t1, n_new = time.time(), 0
    for V, pn, pair in M.videos([(pn, p) for pn, p in enumerate(pairs) if not A["done"][pn]]):
        I, lo, hi, Ps, _, _ = prepare(V, pair)
        ids, env = I["ids"], V["env"]
        qrec_o = [line_quads(o) for o in I["opts"]]
        jobs = collections.defaultdict(list)                               # order -> [(recipient index, condition index, row)]
        for b, i in enumerate(pair):
            for k, c in enumerate(C):
                if ("original" in c["scope"] and b) or ("discovery" in c["scope"] and not disc(pair)):
                    continue
                row = {"b": b}
                if c["kind"] != "base":
                    js = src[i][c["source"]]
                    if c["k"] >= len(js) or js[c["k"]] not in St:
                        continue
                    j = js[c["k"]]
                    h = aligned(St[j], qline(j), qrec_o[c["order"]], c["align"])
                    if c["kind"] == "whole":
                        row["site"] = (WHOLE, h)
                    else:
                        row["site"] = (bi[c["basis"] + (str(fold_of[str(D["room"][i])]) if c["basis"].endswith("fold") else "")], h)
                jobs[c["order"]].append((rn_of[i], k, row))
        for o, js in sorted(jobs.items()):
            chunk = ids[o][lo:]
            for a in range(0, len(js), args.batch):
                part = js[a:a + args.batch]
                z = site_run(mech, Ps, chunk, [x[2] for x in part], layer, 0, hi - lo, Qpad, env)
                rn, kk = [x[0] for x in part], [x[1] for x in part]
                A["logits"][rn, kk] = z[:, I["col"][o]].cpu().numpy()
                A["mass"][rn, kk] = torch.softmax(z, -1)[:, I["col"][o]].sum(-1).cpu().numpy()
        Lg, ck = A["logits"], A["checks"]
        for b, i in enumerate(pair):
            rn = rn_of[i]
            l2a = {d_: a for a, d_ in letters(I["opts"][0]).items()}
            stored = np.array([qrec[i]["logits"][l2a[qd]] for qd in QUADS], np.float32)
            base = Lg[rn, ci["base"]]
            ck[rn, 0], ck[rn, 1], ck[rn, 2] = np.abs(base - stored).max(), float(base.argmax() == stored.argmax()), np.abs(base - rec_z[i]).max()
            if inter is not None and i in inter[1]:
                ck[rn, 3] = np.abs(Lg[rn, ci["whole/mirror"]] - inter[0][inter[1][i], inter[2]]).max()
        if pn < args.check:
            ks = json.load(open(f"{out}/das.json"))["k_star"]
            for b, i in enumerate(pair):
                rn, col0, j = rn_of[i], I["col"][0], src[i]["mirror"][0]
                diffs = []
                for nm, idx in (("whole/mirror", WHOLE), (f"das/k{ks}/mirror", bi[f"das/k{ks}/final"])):
                    f = site_fn(Qpad, torch.tensor([max(idx, 0)], device=dev), St[j][None], torch.tensor([idx == WHOLE], device=dev))
                    zf = M.whole(V, b, I["texts"][0], site={layer: (lo, hi, f)})[0][col0].cpu().numpy()
                    diffs.append(float(np.abs(zf - Lg[rn, ci[nm]]).max()))
                ck[rn, 4] = max(diffs)
                print(f"  row {i} {rows[i]['condition']}: base vs stored {ck[rn, 0]:.3f}, vs record {ck[rn, 2]:.3f}, whole vs interchange {ck[rn, 3]:.3f}, "
                      f"edited full vs cached " + " ".join(f"{x:.3f}" for x in diffs), flush=True)
        A["done"][pn] = True
        n_new += 1
        del Ps
        if n_new % 10 == 0 or A["done"].all():
            save()
            dt = (time.time() - t1) / n_new
            print(f"  [{int(A['done'].sum())}/{len(pairs)}] {dt:.1f}s per pair, {(len(pairs) - A['done'].sum()) * dt / 60:.0f} min left, "
                  f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GB", flush=True)
    save()
    ck = A["checks"]
    fin = lambda x: x[np.isfinite(x)]
    summary = {nm: ({"median": float(np.median(fin(ck[:, k]))), "max": float(fin(ck[:, k]).max())} if len(fin(ck[:, k])) else None) for k, nm in enumerate(CHECKS)}
    summary["base_same_pick"] = float(np.nanmean(ck[:, 1]))
    das = json.load(open(f"{out}/das.json"))
    summary["grad_vs_nograd_max_abs"] = das["grad_check"]["grad_vs_nograd_max_abs"]
    meta = {"rule": "see src/mvp/mechanistic_interpretability/das/das_method.py", "run": args.run, "site": args.site, "layer": layer, "layer_shares_discovery": shares,
            "site_tokens": sorted({n for _, n in sp.values()}), "step": args.step, "rev": args.rev, "batch": args.batch, "pairs": len(pairs), "recipients": R,
            "conditions": NC, "seconds": time.time() - t0, "checks": summary, "k_star": das["k_star"], "folds": fold_of,
            "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)
    print(f"done {time.time() - t0:.0f}s -> {out}", flush=True)
    if args.strict:
        med = lambda nm: (summary[nm] or {"median": 0.0})["median"]
        mx = lambda nm: (summary[nm] or {"max": 0.0})["max"]
        bad = {"base": med("base_vs_stored_max_abs") > 0.5, "record": med("base_vs_record_max_abs") > 0.3,
               "interchange": med("whole_vs_interchange_max_abs") > 0.3, "edited": mx("edited_full_vs_cached_max_abs") > 1.0,
               "grad": summary["grad_vs_nograd_max_abs"] > 0.3}
        if any(bad.values()):
            print(f"checks failed: {[k for k, x in bad.items() if x]}", flush=True)
            sys.exit(1)


def selftest():
    """The mechanics on the small random model of interchange (CPU, float32): site edits on a cache against full
    passes with the same edit, the training format against the evaluation format, and gradients over several tokens."""
    import torch
    with torch_ops():
        _selftest()


def _selftest():
    import torch
    d, L, vocab, nv, n = 64, 8, 97, 20, 14
    model, W, mech = tiny(d, L, 3, vocab)
    pre, suf = [torch.randint(0, vocab, (nv,)) for _ in range(2)], torch.randint(0, vocab, (n,))
    lo, hi, layer = 5, 9, 2                                                # the site: suf[lo:hi] after layer 2
    with torch.no_grad():
        Pv = stack(*[model(input_ids=p[None], use_cache=True).past_key_values for p in pre])
    Ps = mech.run(Pv, suf[:lo], PAIR)[1]
    snap = tensors(Ps)
    rec = mech.run(Pv, suf, PAIR, rec=(layer,))[2][layer]                  # res@layer of both rows at every token of suf

    def whole(b, site=None):
        with mech.hooks.on(site=site), torch.no_grad():
            hs = model(input_ids=torch.cat([pre[b], suf])[None], use_cache=False).last_hidden_state
        return hs[0, -1] @ W

    close = lambda a, b, what, tol=2e-4: (float((a - b).abs().max()) <= tol * max(1.0, float(b.abs().max()))) or sys.exit(f"selftest failed: {what}: {float((a - b).abs().max())}")
    differ = lambda a, b, what: float((a - b).abs().max()) > 1e-2 or sys.exit(f"selftest uninformative: {what}")
    g = torch.Generator().manual_seed(1)
    Q = [torch.linalg.qr(torch.randn(FITS, d, k, generator=g)).Q for k in KS]
    names, Qpad = site_bases([q.numpy() for q in Q], torch.randn(80, d, generator=g).numpy(), 0)
    Qpad, bi = torch.from_numpy(Qpad), {nm: k for k, nm in enumerate(names)}
    run = lambda rows: site_run(mech, Ps, suf[lo:], rows, layer, 0, hi - lo, Qpad)
    z0 = run(PAIR)
    for b in (0, 1):
        close(z0[b], whole(b), "pass from the start of the site")
        h = rec[1 - b, lo:hi]                                              # the other row's states at the site
        for nm, idx in (("whole", WHOLE), ("das/k4/fold2", bi["das/k4/fold2"]), ("pca/k2", bi["pca/k2"])):
            z = run([{"b": b, "site": (idx, h)}, {"b": b}])
            f = site_fn(Qpad, torch.tensor([max(idx, 0)]), h[None], torch.tensor([idx == WHOLE]))
            close(z[0], whole(b, {layer: (nv + lo, nv + hi, f)}), f"site edit {nm} against a full pass")
            close(z[1], z0[b], "a row without an edit")
            differ(z[0], z0[b], f"site edit {nm}")
        zr = mech.run(Ps, suf[lo:], [{"b": b, "rep": (layer, torch.arange(hi - lo), h)}])[0]
        close(run([{"b": b, "site": (WHOLE, h)}])[0], zr[0], "whole-state edit against the replacement of interchange")
    # alignment by text: each recipient line gets the source line with its text
    H = torch.arange(N_OPT * OPT_LEN, dtype=torch.float32)[:, None].expand(-1, 3)
    A = aligned(H, [0, 1, 2, 3], [2, 0, 3, 1], "text")
    assert A[:, 0].tolist() == [10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 15, 16, 17, 18, 19, 5, 6, 7, 8, 9] and torch.equal(aligned(H, [0, 1, 2, 3], [2, 0, 3, 1], "slot"), H)
    # training format against evaluation format, gradients through a pass over several tokens
    st = {"cache": Ps, "ids": suf[lo:], "layer": layer, "pos": (0, hi - lo), "col": torch.tensor([5, 17, 40, 77]), "env": None}
    es = [{"b": 0, "h": torch.randn(hi - lo, d, generator=g)}, {"b": 1, "h": torch.randn(hi - lo, d, generator=g)}]
    Ql = [q.clone().requires_grad_() for q in Q]
    z = site_pass(mech, st, es, Ql)
    ref = run([{"b": e["b"], "site": (bi[f"das/k{k}/{fit_name(f)}"], e["h"])} for e in es for k in KS for f in range(FITS)])
    close(z.detach().flatten(0, 1), ref[:, st["col"]], "training format against evaluation format")
    y = torch.randint(0, 4, (len(es) * len(KS) * FITS,), generator=g)
    loss = lambda z: torch.nn.functional.cross_entropy(z.flatten(0, 1), y)
    loss(z).backward()
    fds = []
    with torch.no_grad():
        for q, ql in zip(Q, Ql):                                           # central differences along the gradient
            u, an, e = ql.grad / ql.grad.norm(), float(ql.grad.norm()), 1e-3
            fd = float(loss(site_pass(mech, st, es, [x + e * u if x is q else x for x in Q], grad=False))
                       - loss(site_pass(mech, st, es, [x - e * u if x is q else x for x in Q], grad=False))) / (2 * e)
            fds.append(f"{fd:.4f}/{an:.4f}")
            an > 1e-2 and abs(fd - an) <= 0.02 * an or sys.exit(f"selftest failed: gradient k={q.shape[-1]}: {fd} against {an}")
    assert all(torch.equal(a, b) for a, b in zip(tensors(Ps), snap)), "selftest failed: the cache was modified"
    # a short training run: the bases stay orthonormal and the loss of the final fit falls
    ex = [{"p": 0, "b": b, "h": torch.randn(hi - lo, d, generator=g), "kind": "mirror", "y": torch.randint(0, 4, (), generator=g),
           "w": torch.tensor([1.0, float(b), 1.0, 1.0])} for b in (0, 1, 0, 1, 0)]
    Qs, hist = site_train(mech, [st], ex, d, 8, 0, log=lambda s: None)
    assert all(float((q.transpose(1, 2) @ q - torch.eye(q.shape[-1])).abs().max()) < 1e-4 for q in Qs)
    l0, l1 = np.mean(hist[0]["loss_final"]), np.mean(hist[-1]["loss_final"])
    assert l1 < l0, (l0, l1)
    sel = site_select([{"kind": "mirror", "y": torch.tensor(1)}, {"kind": "natural", "y": torch.tensor(0)}], np.random.default_rng(0).standard_normal((2, len(KS), 4)))
    assert sel["k_star"] in KS
    counts = {s: len(conditions(s)) for s in SITES}
    print(f"selftest passed: conditions {counts}, finite-difference/analytic gradient by k {' '.join(fds)}, training loss {l0:.3f} -> {l1:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--site", choices=SITES)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--out", default="results/explainability/revsi/upstream")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke run on this many pairs, half of them discovery (output under <site>/smoke)")
    ap.add_argument("--check", type=int, default=3, help="pairs whose edited passes are also run as full-sequence passes")
    ap.add_argument("--strict", action="store_true", help="exit with an error if the checks are off")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rev", default="")
    ap.add_argument("--report", default=None, help="the interchange report.json to read the site layer from (default results/explainability/revsi/interchange/report.json)")
    args = ap.parse_args()
    selftest() if args.selftest else run(args)


if __name__ == "__main__":
    main()
