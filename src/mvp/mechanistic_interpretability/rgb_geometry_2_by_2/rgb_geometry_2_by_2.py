"""The 2x2 (RGB x geometry) mirror test on the ReVSI-32 mirror pairs (GPU, one process per checkpoint). Which stream
moves the side of the answer and the frozen left/right subspace Q: the Qwen vision features of the frames (RGB) or the
VGGT geometry? A follow-up to the calibration stage of heading_swaps (the same 318 mirror pairs, the same passes for
two of the conditions); nothing is fitted here.

Terms
  mirror pair   the original question of a ReVSI-32 toward question (four options) on its video and on the video with
                every frame flipped left-right (interchange.setup: all pairs, discovery and confirmation rooms)
  rgb           O: the original frames, M: the mirrored frames (Qwen vision encoder, and the visual tokens' positions)
  geometry      o: VGGT on the original frames, m: VGGT on the mirrored frames, each placed on the cells of the frames
                the decoder sees. When the orientation of the geometry differs from that of the RGB, VGGT runs on the
                other orientation and its outputs (patch tokens, points, confidence) are flipped left-right back onto
                the cells (patch_both.set_mirrored_geometry), so every visual token reads the geometry of its own image
                region, computed from the mirrored (m) or the original (o) video. off: no geometry, no fusion update.
  conditions    the six rows of every pass, all with the original question and its printed option order:
                  Oo  original RGB + original geometry      (the original member of the mirror pair)
                  Mm  mirrored RGB + mirrored geometry      (the mirrored member)
                  Om  original RGB + mirrored geometry      (geometry mirrored alone)
                  Mo  mirrored RGB + original geometry      (RGB mirrored alone)
                  Ooff, Moff  RGB original / mirrored, fusion off
  question site the residual stream after layer LQ (the layer of the run's frozen question subspace; 9 for SpaceTime-
                VLM; 9 when the run has none) at the question tokens (first question token .. "?")
  Q             the frozen bases of das_method at that site: das (k* columns), rand0..2 and pca of the same rank

Recorded per pair and condition: the four letter logits at the last prompt token (order of QUADS), the residual
states at the question site (float16) and their coordinates in every frozen basis.

Measures (--report; per run, per partition, 95% intervals from 10,000 bootstrap draws over rooms, seed 0)
  lr          log P(right options) - log P(left options) at the last token (the four letters renormalised)
  side flip   share of pairs whose picked side differs from that of Oo
  effects     contrasts of the 2x2, as differences of states (or of lr) between conditions:
                full      Mm - Oo                 (the mirror pair; the reference)
                geometry  Om - Oo                 (geometry mirrored alone)
                rgb       Mo - Oo                 (RGB mirrored alone)
                inter     Mm - Mo - Om + Oo       (interaction)
                rgb_off   Moff - Ooff             (RGB mirrored, fusion off)
                off       Ooff - Oo               (fusion switched off)
  share       the part of an effect e along the full mirror effect f, pooled over the pairs and the question tokens:
                share = sum <P e, P f> / sum |P f|^2,  P the projection on a basis (das, rand, pca, or the whole state)
              1 = the effect moves the state (or lr) as far as the full mirror, along its direction; 0 = not at all.
  norm        sum |P e|^2 / sum |P f|^2 (size of the effect in the subspace, whatever its direction)
Checks (checks.npy; the job stops with --strict if one is off by more than TOL logits): the cached Oo and Mm rows
against the base logits of the run's calibration (heading_v1/calib, the same passes); a repeated pass; full-sequence
passes (geometry recomputed) against the cached rows for every condition on the first --check pairs.

Output results/explainability/revsi/rgbgeo_v1/<run>/ (smoke runs under smoke/): logits.npy float32 [pairs, 6, 4], states.npy float16
[pairs, 6, NQ, d] (NaN beyond the question), coords.npy float32 [pairs, 6, NQ, bases, K], spans.json (name spans per
pair, relative to the first question token), conditions.json, checks.npy, done.npy, meta.json; report.json and
report.txt of --report in results/explainability/revsi/rgbgeo_v1/.

  python -m mvp.mechanistic_interpretability.rgb_geometry_2_by_2.rgb_geometry_2_by_2 --run 2B_v10_xa3_qknu_s0 [--limit 4 --strict]
  python -m mvp.mechanistic_interpretability.rgb_geometry_2_by_2.rgb_geometry_2_by_2 --report --runs 2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1
"""
import argparse, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps import TOL, frozen, run_jobs
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import Session, setup, stack
from mvp.mechanistic_interpretability.shared.states import FRAMES, offsets
from mvp.mechanistic_interpretability.shared.steering import QUADS

OUT = "results/explainability/revsi/rgbgeo_v1"
CONDS = [("O", "o"), ("M", "m"), ("O", "m"), ("M", "o"), ("O", "off"), ("M", "off")]
NAMES = [r + g for r, g in CONDS]                                      # Oo Mm Om Mo Ooff Moff
CHK = ("calib_Oo", "calib_Mm", "repeat", *(f"full_{n}" for n in NAMES))
RIGHT = np.array(["right" in q for q in QUADS])
EFFECTS = {"full": {"Mm": 1, "Oo": -1}, "geometry": {"Om": 1, "Oo": -1}, "rgb": {"Mo": 1, "Oo": -1},
           "inter": {"Mm": 1, "Mo": -1, "Om": -1, "Oo": 1}, "rgb_off": {"Moff": 1, "Ooff": -1}, "off": {"Ooff": 1, "Oo": -1}}


def set_condition(m, batch, geo):
    """The geometry of one condition for the batch of its RGB (see the module docstring); returns nothing."""
    from mvp.mechanistic_interpretability.activation_patching.patch_tokens import set_mirrored_geometry
    m._geo = None
    if m.vggt is None or geo == "off":
        return
    same = geo == "o" if batch["_rgb"] == "O" else geo == "m"
    m.set_geometry(batch) if same else set_mirrored_geometry(m, batch)


def open_video(S, r):
    """The visual block of the six conditions of the video of row r: one six-row cache before the first text token."""
    import torch
    from PIL import Image
    from mvp.fusion.inputs import uniform_frames
    m, tok = S.m, S.tok
    frames, _ = uniform_frames(r["video"], FRAMES)
    assert len(frames) == FRAMES, (r["video"], len(frames))
    vis = {"O": m.inputs.visual(frames), "M": m.inputs.visual([f.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for f in frames])}
    V, caches = {"video": r["video"], "vis": vis, "ids": None}, []
    for rgb, geo in CONDS:
        batch = {k: x.cuda() for k, x in {**vis[rgb], **m.inputs.text([r["prompt"]], vis[rgb]["image_grid_thw"], padding_side="left")}.items()}
        ids = batch["input_ids"][0]
        start, off = offsets(tok, ids.tolist(), r["prompt"], m.inputs.image_token_id)
        v = start + int(np.where(off == 0)[0][0])
        inp = m.llm_inputs(batch)
        pre = {**inp, **{k: inp[k][:, :v] for k in ("input_ids", "attention_mask", "mm_token_type_ids")}}
        set_condition(m, {**batch, "_rgb": rgb}, geo)
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                caches.append(m.qwen.model(**pre, use_cache=True).past_key_values)
        finally:
            m._geo = None
        rope = m.qwen.model.rope_deltas.clone()
        if V["ids"] is None:
            V.update(ids=ids[:v].clone(), v=v, env=rope, grid=vis[rgb]["image_grid_thw"])
        assert torch.equal(ids[:v], V["ids"]) and torch.equal(rope, V["env"]) and torch.equal(vis[rgb]["image_grid_thw"], V["grid"])
    P = caches[0]
    for c in caches[1:]:
        P = stack(P, c)
    V["Pv"] = P
    return V


def whole(S, V, k, text, col):
    """Full-sequence pass of condition k (geometry recomputed): the four letter logits."""
    import torch
    m = S.m
    rgb, geo = CONDS[k]
    batch = {kk: x.cuda() for kk, x in {**V["vis"][rgb], **m.inputs.text([text], V["grid"], padding_side="left")}.items()}
    inp = m.llm_inputs(batch)
    set_condition(m, {**batch, "_rgb": rgb}, geo)
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
    finally:
        m._geo = None
    return (hs[0, -1].float() @ S.W)[col].cpu().numpy()


def run(args):
    import torch
    from mvp.mechanistic_interpretability.datasets.heading_pairs.construct_heading_pairs import name_spans
    t0 = time.time()
    fq = frozen(args.run, "question")
    LQ = fq["layer"] if fq else 9
    U = setup(args.run, args.prep, args.limit)
    S = Session(args.run, args.step, U.rows, U.qrec)
    out = f"{ROOT}/{OUT}/{'smoke/' if args.limit else ''}{args.run}"
    os.makedirs(out, exist_ok=True)
    P, d = len(U.pairs), S.W.shape[0]
    NQ = 64                                                            # an upper bound of the question length (tokens)
    nb, K = (len(fq["families"]), fq["Q"].shape[2]) if fq else (0, 0)
    head = {"pairs": [list(map(int, p)) for p in U.pairs], "conditions": NAMES, "layer": LQ,
            "frozen": fq and {k: fq[k] for k in ("k", "layer", "families", "names", "sha256")}}
    if os.path.exists(f"{out}/conditions.json") and json.load(open(f"{out}/conditions.json"))["head"] == head:
        A = {k: np.load(f"{out}/{k}.npy") for k in ("logits", "checks", "done")}
        A["states"] = np.load(f"{out}/states.npy", mmap_mode="r+")
        A["coords"] = np.load(f"{out}/coords.npy") if fq else None
        spans = json.load(open(f"{out}/spans.json"))
    else:
        A = {"logits": np.full((P, 6, 4), np.nan, np.float32), "checks": np.full((P, len(CHK)), np.nan, np.float32),
             "done": np.zeros(P, bool), "coords": np.full((P, 6, NQ, nb, K), np.nan, np.float32) if fq else None}
        A["states"] = np.lib.format.open_memmap(f"{out}/states.npy", "w+", np.float16, (P, 6, NQ, d))
        A["states"][:] = np.nan
        spans = {}
        json.dump({"head": head, "quadrants": QUADS, "checks": CHK, "effects": EFFECTS}, open(f"{out}/conditions.json", "w"))

    def save():
        for k in ("logits", "checks", "done") + (("coords",) if fq else ()):
            np.save(f"{out}/{k}.tmp.npy", A[k])
            os.replace(f"{out}/{k}.tmp.npy", f"{out}/{k}.npy")
        A["states"].flush()
        json.dump(spans, open(f"{out}/spans.json", "w"))

    cal = None
    cd = f"{ROOT}/results/explainability/revsi/heading_v1/calib/{args.run}"
    if os.path.exists(f"{cd}/logits.npy"):
        cj = json.load(open(f"{cd}/conditions.json"))
        cal = (np.load(f"{cd}/logits.npy", mmap_mode="r"), {r: i for i, r in enumerate(cj["recipients"])}, cj["names"].index("base"))
    Q = torch.from_numpy(fq["Q"]).to(S.dev) if fq else None             # [bases, d, K]
    rows6 = [{"b": i} for i in range(6)]
    todo = [(pn, p) for pn, p in enumerate(U.pairs) if not A["done"][pn]]
    print(f"{args.run}: arm {S.m.arm}, {torch.cuda.get_device_name(0)}; {P} mirror pairs ({len(todo)} to run), question site after "
          f"layer {LQ}, frozen subspace {fq and fq['k']}, calibration {'found' if cal else 'missing'}", flush=True)
    V = None
    for n, (pn, pair) in enumerate(todo):
        r0 = U.rows[pair[0]]
        if V is None or V["video"] != r0["video"]:
            V = None
            V = open_video(S, r0)
        I = S.pair_inputs(V, pair)
        ids, v, qend = I["ids"][0], I["v"], I["qend"]
        qs = I["seg"]["seg"]["anchor"][0]
        nq = qend + 1 - qs
        assert 0 < nq <= NQ, nq
        sp, clean = name_spans(S.tok, ids.tolist(), r0["prompt"], r0["question"], S.m.inputs.image_token_id)
        assert clean, r0["question"]
        spans[str(pn)] = {k: [x - qs for x in rr] for k, rr in sp.items()}
        Pq = S.mech.run(V["Pv"], ids[v:qs], rows6, env=V["env"])[1]
        suf = ids[qs:]
        jobs = [{"b": b, "ids": suf} for b in range(6)]
        z, got = run_jobs(S.mech, Pq, jobs, {}, V["env"], rec=(LQ,))
        z2, _ = run_jobs(S.mech, Pq, jobs[:1], {}, V["env"])
        col = I["col"][0]
        A["logits"][pn] = z[:, col].cpu().numpy()
        H = got[LQ][:, :nq].float()                                     # [6, nq, d]
        A["states"][pn, :, :nq] = H.cpu().numpy().astype(np.float16)
        if fq:
            A["coords"][pn, :, :nq] = torch.einsum("cnd,bdk->cnbk", H, Q).cpu().numpy()
        A["checks"][pn, 2] = float(np.abs(z2[0, col].cpu().numpy() - A["logits"][pn, 0]).max())
        if cal:
            Lc, at, cb = cal
            for j, (row, k) in enumerate(((pair[0], 0), (pair[1], 1))):
                if row in at:
                    A["checks"][pn, j] = float(np.abs(Lc[at[row], cb] - A["logits"][pn, k]).max())
        if n < args.check:
            for k in range(6):
                A["checks"][pn, 3 + k] = float(np.abs(whole(S, V, k, I["texts"][0], col) - A["logits"][pn, k]).max())
        A["done"][pn] = True
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            save()
            print(f"  pair {n + 1}/{len(todo)} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB "
                  f"max check {np.nanmax(A['checks'][:pn + 1]):.3f}", flush=True)
    save()
    chk = {nm: (None if np.isnan(A["checks"][:, k]).all() else float(np.nanmax(A["checks"][:, k]))) for k, nm in enumerate(CHK)}
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/rgb_geometry_2_by_2/rgb_geometry_2_by_2.py", "run": args.run, "step": args.step, "rev": args.rev, "layer": LQ,
               "pairs": P, "seconds": time.time() - t0, "checks_max": chk, "tolerance": TOL, "gpu": torch.cuda.get_device_name(0)},
              open(f"{out}/meta.json", "w"), indent=1)
    ok = all(v is None or v <= TOL for v in chk.values()) and bool(A["done"].all())
    print(f"{args.run} done {time.time() - t0:.0f}s checks {json.dumps(chk)}", flush=True)
    return ok


# ---- report (CPU) ----

def lr_of(L):
    """log P(right) - log P(left) of the four letter logits [..., 4]."""
    p = np.exp(L - L.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.log(p[..., RIGHT].sum(-1)) - np.log(p[..., ~RIGHT].sum(-1))


def boot(rooms, num, den, n=10000, seed=0):
    """Ratio of sums over pairs, with a percentile interval from resampling rooms."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = num.sum() / den.sum()
    u = np.unique(rooms)
    idx = {r: np.where(rooms == r)[0] for r in u}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        pick = np.concatenate([idx[r] for r in rng.choice(u, len(u))])
        bs.append(num[pick].sum() / den[pick].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [float(est), float(lo), float(hi)]


def report(args):
    from mvp.mechanistic_interpretability.shared.question_states import load
    R, T = {}, []
    w = lambda s="": T.append(s)
    for run in args.runs:
        d = f"{ROOT}/{OUT}/{run}"
        C = json.load(open(f"{d}/conditions.json"))
        A = {k: np.load(f"{d}/{k}.npy") for k in ("logits", "done")}
        assert A["done"].all(), f"{run}: unfinished"
        S = np.load(f"{d}/states.npy", mmap_mode="r")
        X = np.load(f"{d}/coords.npy") if C["head"]["frozen"] else None
        D = load(run)
        pairs = C["head"]["pairs"]
        part = np.array([str(D["part"][p[0]]) for p in pairs])
        room = np.array([str(D["room"][p[0]]) for p in pairs])
        ci = {n: i for i, n in enumerate(C["head"]["conditions"])}
        lr = lr_of(A["logits"].astype(np.float64))                    # [pairs, 6]
        side = lr > 0
        fam = (C["head"]["frozen"] or {}).get("families", [])
        R[run] = {"layer": C["head"]["layer"], "k": (C["head"]["frozen"] or {}).get("k"), "subsets": {}}
        for sub, mask in (("all", np.ones(len(pairs), bool)), ("discovery", part == "discovery"), ("confirmation", part == "confirmation")):
            rm, E = room[mask], {}
            for c in C["head"]["conditions"]:
                E[f"flip/{c}"] = boot(rm, side[mask, ci[c]] != side[mask, ci["Oo"]], np.ones(mask.sum()))
                E[f"lr/{c}"] = boot(rm, lr[mask, ci[c]], np.ones(mask.sum()))
            eff = lambda M, name: sum(s * M[:, ci[c]] for c, s in EFFECTS[name].items())
            f_lr = eff(lr[mask], "full")
            for name in EFFECTS:
                e_lr = eff(lr[mask], name)
                E[f"lr_share/{name}"] = boot(rm, e_lr * f_lr, f_lr * f_lr)
            # states: whole state, and each frozen basis
            Sm = np.asarray(S[np.where(mask)[0]], np.float32)           # [n, 6, NQ, d]
            valid = ~np.isnan(Sm[:, 0, :, 0])                           # [n, NQ]
            Sm = np.nan_to_num(Sm)
            spaces = {"whole": Sm}
            if X is not None:
                Xm = np.nan_to_num(X[mask])                              # [n, 6, NQ, bases, K]
                for b, f in enumerate(fam):
                    spaces[f] = Xm[:, :, :, b]
            for sp, Z in spaces.items():
                f_ = eff(Z, "full")
                den = ((f_ * f_).sum(-1) * valid).sum(1)
                for name in EFFECTS:
                    e_ = eff(Z, name)
                    E[f"share/{sp}/{name}"] = boot(rm, ((e_ * f_).sum(-1) * valid).sum(1), den)
                    E[f"norm/{sp}/{name}"] = boot(rm, ((e_ * e_).sum(-1) * valid).sum(1), den)
            R[run]["subsets"][sub] = {"n": int(mask.sum()), "rooms": int(len(np.unique(rm))), "estimates": E}
        w(f"== {run}: question site after layer {R[run]['layer']}, frozen k* {R[run]['k']}")
        for sub, V in R[run]["subsets"].items():
            E = V["estimates"]
            f3 = lambda e: f"{e[0]:+.2f} [{e[1]:+.2f},{e[2]:+.2f}]"
            w(f"  {sub}: {V['n']} pairs, {V['rooms']} rooms")
            w("    side flip vs Oo: " + "  ".join(f"{c} {E[f'flip/{c}'][0]:.2f}" for c in C["head"]["conditions"]))
            w("    mean lr:         " + "  ".join(f"{c} {E[f'lr/{c}'][0]:+.2f}" for c in C["head"]["conditions"]))
            w(f"    {'effect':9s} {'lr share':>22s} " + " ".join(f"{'share ' + sp:>24s}" for sp in ["whole"] + fam[:1] + fam[1:2] + fam[-1:]))
            for name in EFFECTS:
                cols = [f3(E[f"lr_share/{name}"])] + [f3(E[f"share/{sp}/{name}"]) for sp in ["whole"] + fam[:1] + fam[1:2] + fam[-1:]]
                w(f"    {name:9s} " + " ".join(f"{c:>22s}" for c in cols))
            if fam:
                w("    norm (das):      " + "  ".join(f"{name} {E[f'norm/das/{name}'][0]:.2f}" for name in EFFECTS))
            w("    norm (whole):    " + "  ".join(f"{name} {E[f'norm/whole/{name}'][0]:.2f}" for name in EFFECTS))
        w()
    os.makedirs(f"{ROOT}/{OUT}", exist_ok=True)
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/rgb_geometry_2_by_2/rgb_geometry_2_by_2.py", "runs": args.runs, "results": R}, open(f"{ROOT}/{OUT}/report.json", "w"), indent=1)
    open(f"{ROOT}/{OUT}/report.txt", "w").write("\n".join(T) + "\n")
    print("\n".join(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--limit", type=int, default=0, help="smoke run on this many pairs, half of them discovery (output under smoke/)")
    ap.add_argument("--check", type=int, default=3, help="pairs whose six conditions are also run as full-sequence passes")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--rev", default="")
    args = ap.parse_args()
    if args.report:
        return report(args)
    ok = run(args)
    if args.strict and not ok:
        sys.exit("checks off or incomplete")


if __name__ == "__main__":
    main()
