"""Where SpaceTimeVLM's fusion cross-attention looks, and whether the off-cell part matters (GPU, one process per
checkpoint). Separates two accounts of the aligned cross-attention (AlignedXAttn after decoder layers 0, 1, 2):
  H1 (soft additive)    each visual token reads mostly its own cell (or its 2D neighbours), so the arm acts like the
                        additive arm: masking all other keys leaves the answers and the question subspace Q as they are;
  H2 (cross-view)       it pools geometry from other frames, e.g. the same 3D point seen again, and that changes them.
Nothing is fitted here; the frozen question subspace Q of das_method is only read.

Terms
  mirror pair   as in rgb_geometry_2_by_2: the original question of a ReVSI-32 toward question on its video (O) and on the
                video with every frame flipped left-right (M), each with the geometry of its own frames
  cell          one merged visual token (t, r, c) = frame, row, column; its geometry token is the key with the same index
                (the keys are aligned one-to-one with the queries)
  dist          the clipped 3D distance between two cells in cell units (mvp.fusion.points: 1 unit = the median gap
                between horizontally adjacent cells on a surface; VGGT has no metric scale), d_max for low-confidence keys
  modes         the attention of all three fusion layers, at inference only, on both members of the pair:
                  full         as trained (the reference)
                  same_frame   keys in other frames masked: no cross-view pooling, 2D mixing within the frame kept
                  diag         only the own cell: out_i = W_O W_V norm(g_i), the update of a per-cell linear map
                  cross_frame  keys of the own frame masked (the own cell included): only other frames
  key classes   a partition of the keys j of a query i: diag (j = i); same_3x3 (same frame, max(|dr|, |dc|) <= 1, j != i);
                same_far (same frame, the rest); cross_d1 (other frame, dist <= 1); cross_d2 (other frame, 1 < dist <= 2);
                cross_far (other frame, dist > 2, low-confidence keys included)

Recorded per pair and mode (both members): the four letter logits at the last prompt token (QUADS order) and the
coordinates of the question tokens after layer LQ along the frozen Q (das basis only). Per video, on the original
member in the full mode, per fusion layer and head (all visual tokens as queries, in chunks; never the full matrix):
  mass[c]       mean over queries of the attention on key class c
  entropy       mean over queries of -sum_j a_ij log a_ij (nats); n_eff = mean of exp(entropy) (1 = one key)
  std_content   mean over queries of the std over keys of q_i k_j / sqrt(d) (content and RoPE)
  std_bias      the same for the distance bias -nu_h dist_ij
  top10         share of the head's total attention (summed over queries) that lands on its 10 most-attended keys
                (of ~9,600), the number of those keys that are low-confidence, and of distinct frames among them
  write[c]      the update written by key class c, all heads: sum_i <o_c,i, o_i> / sum_i |o_i|^2, with o_c,i = W_O of the
                heads' sum_{j in c} a_ij v_j and o_i = sum_c o_c,i (sums to 1 over the classes; what attention weight
                actually writes, as opposed to where it goes)
Checks (checks.npy; the job stops with --strict if one is off by more than TOL logits): the full-mode logits of both
members against the stored Oo and Mm rows of rgb_geometry_2_by_2 (the same passes, the trained attention); a repeated pass;
the masked forward in the full mode against the model's own forward (whole-sequence pass, the first --check pairs).

Measures (--report; per run; 95% intervals from 10,000 bootstrap draws over rooms, seed 0; all 318 pairs, 102 rooms)
  accuracy      quadrant / side / front-back accuracy against the ground truth, both members pooled
  margin        logit of the correct quadrant minus the largest other one, both members pooled
  mirror flip   share of pairs whose picked side differs between the two members (95% in the full mode)
  q reflection  per question token, corr of the centred Q coordinate between the members (k = 1; for k > 1 the cosine
                over the k columns; -0.89 in the full mode of seed 1, see rgb_geometry_2_by_2)
Output results/explainability/revsi/xattn_mask_v1/<run>/ (smoke runs under smoke/): logits.npy [pairs, 8, 4], coords.npy
[pairs, 8, NQ, K], attn.npz (per video, layer, head), conditions.json, checks.npy, done.npy, meta.json; report.json and
report.txt of --report in results/explainability/revsi/xattn_mask_v1/.

  python -m mvp.mechanistic_interpretability.attention_tests.fusion_attention_masks --run 2B_v10_xa3_qknu_s0 [--limit 4 --strict]
  python -m mvp.mechanistic_interpretability.attention_tests.fusion_attention_masks --report --runs 2B_v10_xa3_qknu_s0 2B_v10_xa3_qknu_s1
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps import TOL, frozen, run_jobs
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import Session, setup, stack
from mvp.mechanistic_interpretability.shared.states import FRAMES, offsets
from mvp.mechanistic_interpretability.shared.steering import QUADS

OUT = "results/explainability/revsi/xattn_mask_v1"
RGBGEO = "results/explainability/revsi/rgbgeo_v1"
MODES = ("full", "same_frame", "diag", "cross_frame")
CONDS = [(rgb, mode) for mode in MODES for rgb in ("O", "M")]
NAMES = [f"{rgb}_{mode}" for rgb, mode in CONDS]
CLASSES = ("diag", "same_3x3", "same_far", "cross_d1", "cross_d2", "cross_far")
CHK = ("rgbgeo_O", "rgbgeo_M", "repeat", "own_forward")
RIGHT = np.array(["right" in q for q in QUADS])
FRONT = np.array(["front" in q for q in QUADS])
CHUNK = 512
STATE = {"mode": "full", "stats": None}   # read by the patched AlignedXAttn.forward


def masked_forward(self, y, g, pos, pts=None, kv=None):
    """AlignedXAttn.forward (inference) with the attention restricted by STATE["mode"]; collects the per-head statistics
    into STATE["stats"][layer] when that is set. y [B, N, D], keys aligned with the queries."""
    import torch
    import torch.nn.functional as F
    B, N, D = y.shape
    q, k, v = self.project(y, g, pos, pts, kv)
    mode, st = STATE["mode"], STATE["stats"]
    assert self.pe == "3d" and self.local_bias and k.shape[2] == N, "aligned keys with the 3D distance bias"
    if mode == "diag":
        out = v.to(q.dtype)
    else:
        t = pos[:, 0]
        outs = []
        for i in range(0, N, CHUNK):
            rows = slice(i, min(i + CHUNK, N))
            mask = self.bias(pos, q.dtype, pts, rows)                                    # [1, H, n, N]
            same = t[rows, None] == t[None, :]                                           # [n, N]
            if mode == "same_frame":
                mask = mask.masked_fill(~same, float("-inf"))
            elif mode == "cross_frame":
                mask = mask.masked_fill(same, float("-inf"))
            else:
                assert mode == "full", mode
            if st is not None:
                collect(self, st[self._key], q[0, :, rows], k[0], v[0], pos, pts, rows, same)
            outs.append(F.scaled_dot_product_attention(q[:, :, rows], k, v, attn_mask=mask))
        out = torch.cat(outs, 2)
    return self.o(out.transpose(1, 2).reshape(B, N, D))


def collect(blk, st, q, k, v, pos, pts, rows, same):
    """Adds one query chunk of one fusion layer (full mode) to the statistics st (see the module docstring)."""
    import torch
    with torch.autocast("cuda", enabled=False):                        # the statistics in float32
        _collect(blk, st, q, k, v, pos, pts, rows, same)


def _collect(blk, st, q, k, v, pos, pts, rows, same):
    import torch
    H, n, d = q.shape
    N = k.shape[1]
    content = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d)                  # [H, n, N]
    bias = blk.bias(pos, torch.float, pts, rows)[0]
    a = (content + bias).softmax(-1)
    idx = torch.arange(rows.start, rows.stop, device=q.device)
    diag = idx[:, None] == torch.arange(N, device=q.device)[None, :]
    p = pos.long()
    near = ((p[rows, None, 1] - p[None, :, 1]).abs() <= 1) & ((p[rows, None, 2] - p[None, :, 2]).abs() <= 1)
    dist = pts.dist[rows]
    cls = [diag, same & near & ~diag, same & ~near, ~same & (dist <= 1), ~same & (dist > 1) & (dist <= 2), ~same & (dist > 2)]
    Wo = blk.o.weight.float()
    o_c = []
    for c, m in enumerate(cls):
        am = a * m
        st["mass"][:, c] += am.sum((1, 2)).double().cpu().numpy()
        o_c.append(((am @ v.float()).transpose(0, 1).reshape(n, H * d)) @ Wo.T)          # [n, D]
    o = torch.stack(o_c).sum(0)
    for c in range(len(cls)):
        st["write"][c] += float((o_c[c] * o).sum())
    st["write_den"] += float((o * o).sum())
    ent = -(a * a.clamp_min(1e-30).log()).sum(-1)                                       # [H, n]
    st["entropy"] += ent.sum(1).double().cpu().numpy()
    st["n_eff"] += ent.exp().sum(1).double().cpu().numpy()
    st["std_content"] += content.std(-1).sum(1).double().cpu().numpy()
    st["std_bias"] += bias.std(-1).sum(1).double().cpu().numpy()
    st["col"] += a.sum(1).double()                                                       # [H, N] on the GPU
    st["n"] += n


def new_stats(H, N, dev):
    import torch
    z = lambda *s: np.zeros(s)
    return {"mass": z(H, len(CLASSES)), "write": z(len(CLASSES)), "write_den": 0.0, "entropy": z(H), "n_eff": z(H),
            "std_content": z(H), "std_bias": z(H), "col": torch.zeros(H, N, dtype=torch.float64, device=dev), "n": 0}


def finish_stats(st, pts, pos):
    """Per-video summary of one layer: means over queries, and the top-10 key shares."""
    n = st["n"]
    col = st["col"]
    top = col.topk(10, dim=1).indices                                                    # [H, 10]
    low = pts.low[top].sum(1).cpu().numpy() if pts.low is not None else np.zeros(len(top))
    frames = np.array([len(set(pos[t, 0].tolist())) for t in top])
    return {"mass": st["mass"] / n, "entropy": st["entropy"] / n, "n_eff": st["n_eff"] / n,
            "std_content": st["std_content"] / n, "std_bias": st["std_bias"] / n,
            "top10": (col.gather(1, top).sum(1) / col.sum(1)).cpu().numpy(), "top10_low": low, "top10_frames": frames,
            "write": st["write"] / st["write_den"], "queries": n}


def open_video(S, r, stats_out):
    """The visual block of the eight conditions of the video of row r (one eight-row cache before the first text
    token). VGGT runs once per orientation; the attention statistics of the original member's full-mode pass go to
    stats_out[layer]."""
    import torch
    from PIL import Image
    from mvp.fusion.inputs import uniform_frames
    m, tok = S.m, S.tok
    frames, _ = uniform_frames(r["video"], FRAMES)
    assert len(frames) == FRAMES, (r["video"], len(frames))
    vis = {"O": m.inputs.visual(frames), "M": m.inputs.visual([f.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for f in frames])}
    V, caches, geo = {"video": r["video"], "vis": vis, "ids": None}, [], {}
    for rgb, mode in CONDS:
        batch = {k: x.cuda() for k, x in {**vis[rgb], **m.inputs.text([r["prompt"]], vis[rgb]["image_grid_thw"], padding_side="left")}.items()}
        ids = batch["input_ids"][0]
        start, off = offsets(tok, ids.tolist(), r["prompt"], m.inputs.image_token_id)
        v = start + int(np.where(off == 0)[0][0])
        inp = m.llm_inputs(batch)
        pre = {**inp, **{k: inp[k][:, :v] for k in ("input_ids", "attention_mask", "mm_token_type_ids")}}
        if rgb not in geo:                                      # VGGT on this orientation's own frames, once
            m.set_geometry(batch)
            geo[rgb] = (m._geo, m._pts, m._pos)
        m._geo, m._pts, m._pos = geo[rgb]
        STATE["mode"] = mode
        if rgb == "O" and mode == "full":
            N = int((ids[:v] == m.inputs.image_token_id).sum())
            STATE["stats"] = {key: new_stats(m.aligned[key].heads, N, ids.device) for key in m.aligned}
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                caches.append(m.qwen.model(**pre, use_cache=True).past_key_values)
        finally:
            m._geo = None
            if STATE["stats"] is not None:
                for key, st in STATE["stats"].items():
                    stats_out[key] = finish_stats(st, geo[rgb][1], geo[rgb][2])
            STATE["mode"], STATE["stats"] = "full", None
        rope = m.qwen.model.rope_deltas.clone()
        if V["ids"] is None:
            V.update(ids=ids[:v].clone(), v=v, env=rope, grid=vis[rgb]["image_grid_thw"])
        assert torch.equal(ids[:v], V["ids"]) and torch.equal(rope, V["env"]) and torch.equal(vis[rgb]["image_grid_thw"], V["grid"])
    V["geo"] = geo
    P = caches[0]
    for c in caches[1:]:
        P = stack(P, c)
    V["Pv"] = P
    return V


def whole(S, V, rgb, text, col, patched):
    """Full-sequence pass of the full mode of one member, with the patched forward or the module's own: letter logits."""
    import torch
    from mvp.fusion.modules import AlignedXAttn
    m = S.m
    batch = {kk: x.cuda() for kk, x in {**V["vis"][rgb], **m.inputs.text([text], V["grid"], padding_side="left")}.items()}
    inp = m.llm_inputs(batch)
    m._geo, m._pts, m._pos = V["geo"][rgb]
    fwd = AlignedXAttn.forward
    if not patched:
        AlignedXAttn.forward = ORIGINAL_FORWARD
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
    finally:
        AlignedXAttn.forward = fwd
        m._geo = None
    return (hs[0, -1].float() @ S.W)[col].cpu().numpy()


ORIGINAL_FORWARD = None


def truth(rec):
    return QUADS.index(rec["letter_to_direction"][rec["gt"]])


def run(args):
    import torch
    global ORIGINAL_FORWARD
    from mvp.fusion.modules import AlignedXAttn
    ORIGINAL_FORWARD = AlignedXAttn.forward
    AlignedXAttn.forward = masked_forward
    t0 = time.time()
    fq = frozen(args.run, "question")
    assert fq, f"{args.run}: no frozen question subspace"
    LQ, K = fq["layer"], fq["k"]
    U = setup(args.run, args.prep, args.limit)
    S = Session(args.run, args.step, U.rows, U.qrec)
    assert S.m.arm == "xattn_aligned" and S.m.config["pe"] == "3d", (S.m.arm, S.m.config.get("pe"))
    for key, blk in S.m.aligned.items():
        blk._key = key                                                  # the layer of a block, for the statistics
    out = f"{ROOT}/{OUT}/{'smoke/' if args.limit else ''}{args.run}"
    os.makedirs(out, exist_ok=True)
    P, NQ = len(U.pairs), 64
    head = {"pairs": [list(map(int, p)) for p in U.pairs], "conditions": NAMES, "layer": LQ, "k": K, "sha256": fq["sha256"]}
    ref = None                                                          # the stored passes of rgb_geometry_2_by_2
    rd = f"{ROOT}/{RGBGEO}/{'smoke/' if args.limit else ''}{args.run}"
    if os.path.exists(f"{rd}/conditions.json") and json.load(open(f"{rd}/conditions.json"))["head"]["pairs"] == head["pairs"]:
        ref = np.load(f"{rd}/logits.npy")
    A = {"logits": np.full((P, len(CONDS), 4), np.nan, np.float32), "coords": np.full((P, len(CONDS), NQ, K), np.nan, np.float32),
         "checks": np.full((P, len(CHK)), np.nan, np.float32), "done": np.zeros(P, bool)}
    attn = {}                                                           # video -> layer -> summary
    json.dump({"head": head, "quadrants": QUADS, "checks": CHK, "classes": CLASSES}, open(f"{out}/conditions.json", "w"))
    Q = torch.from_numpy(fq["Q"][0][:, :K]).to(S.dev)                   # das basis [d, K]
    rows8 = [{"b": i} for i in range(len(CONDS))]
    print(f"{args.run}: {torch.cuda.get_device_name(0)}; {P} mirror pairs, modes {MODES}, Q after layer {LQ} (k {K}), "
          f"rgbgeo reference {'found' if ref is not None else 'missing'}", flush=True)
    V = None
    for pn, pair in enumerate(U.pairs):
        r0 = U.rows[pair[0]]
        if V is None or V["video"] != r0["video"]:
            V = None
            attn[r0["video"]] = {}
            V = open_video(S, r0, attn[r0["video"]])
        I = S.pair_inputs(V, pair)
        ids, v, qend = I["ids"][0], I["v"], I["qend"]
        qs = I["seg"]["seg"]["anchor"][0]
        nq = qend + 1 - qs
        assert 0 < nq <= NQ, nq
        Pq = S.mech.run(V["Pv"], ids[v:qs], rows8, env=V["env"])[1]
        jobs = [{"b": b, "ids": ids[qs:]} for b in range(len(CONDS))]
        z, got = run_jobs(S.mech, Pq, jobs, {}, V["env"], rec=(LQ,))
        z2, _ = run_jobs(S.mech, Pq, jobs[:1], {}, V["env"])
        col = I["col"][0]
        A["logits"][pn] = z[:, col].cpu().numpy()
        A["coords"][pn, :, :nq] = torch.einsum("cnd,dk->cnk", got[LQ][:, :nq].float(), Q).cpu().numpy()
        A["checks"][pn, 2] = float(np.abs(z2[0, col].cpu().numpy() - A["logits"][pn, 0]).max())
        if ref is not None:
            A["checks"][pn, 0] = float(np.abs(ref[pn, 0] - A["logits"][pn, 0]).max())   # O full vs rgbgeo Oo
            A["checks"][pn, 1] = float(np.abs(ref[pn, 1] - A["logits"][pn, 1]).max())   # M full vs rgbgeo Mm
        if pn < args.check:
            A["checks"][pn, 3] = float(np.abs(whole(S, V, "O", I["texts"][0], col, True) - whole(S, V, "O", I["texts"][0], col, False)).max())
        A["done"][pn] = True
        if (pn + 1) % 20 == 0 or pn + 1 == P:
            for k in ("logits", "coords", "checks", "done"):
                np.save(f"{out}/{k}.tmp.npy", A[k])
                os.replace(f"{out}/{k}.tmp.npy", f"{out}/{k}.npy")
            print(f"  pair {pn + 1}/{P} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB "
                  f"max check {np.nanmax(A['checks'][:pn + 1]):.3f}", flush=True)
    vids = sorted(attn)
    keys = sorted(attn[vids[0]])
    np.savez(f"{out}/attn.npz", videos=np.array(vids), layers=np.array(keys), nu=np.stack([S.m.aligned[k].nu.detach().float().cpu().numpy() for k in keys]),
             **{f"{f}": np.stack([np.stack([attn[vd][k][f] for k in keys]) for vd in vids])
                for f in ("mass", "entropy", "n_eff", "std_content", "std_bias", "top10", "top10_low", "top10_frames", "write")})
    chk = {nm: (None if np.isnan(A["checks"][:, i]).all() else float(np.nanmax(A["checks"][:, i]))) for i, nm in enumerate(CHK)}
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/attention_tests/fusion_attention_masks.py", "run": args.run, "step": args.step, "rev": args.rev, "layer": LQ,
               "pairs": P, "videos": len(vids), "seconds": time.time() - t0, "checks_max": chk, "tolerance": TOL,
               "gpu": torch.cuda.get_device_name(0)}, open(f"{out}/meta.json", "w"), indent=1)
    ok = all(v is None or v <= TOL for v in chk.values()) and bool(A["done"].all())
    print(f"{args.run} done {time.time() - t0:.0f}s checks {json.dumps(chk)}", flush=True)
    return ok


# ---- report (CPU) ----

def boot(rooms, num, den, n=10000, seed=0):
    """Ratio of sums over pairs, with a percentile interval from resampling rooms."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = num.sum() / den.sum()
    u = np.unique(rooms)
    idx = {r: np.where(rooms == r)[0] for r in u}
    rng = np.random.default_rng(seed)
    bs = [num[p].sum() / den[p].sum() for p in (np.concatenate([idx[r] for r in rng.choice(u, len(u))]) for _ in range(n))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [float(est), float(lo), float(hi)]


def reflection(X, a, b):
    """Corr (k = 1) or cosine (k > 1) of the centred Q coordinates of conditions a and b over all question tokens."""
    m = ~np.isnan(X[:, a, :, 0])
    xa, xb = X[:, a][m], X[:, b][m]
    mu = X[:, 0][~np.isnan(X[:, 0, :, 0])].mean(0)
    xa, xb = xa - mu, xb - mu
    return float((xa * xb).sum() / np.sqrt((xa ** 2).sum() * (xb ** 2).sum()))


def report(args):
    from mvp.mechanistic_interpretability.shared.question_states import load
    R, T = {}, []
    w = lambda s="": T.append(s)
    f = lambda e: f"{e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}]"
    for run in args.runs:
        d = f"{ROOT}/{OUT}/{'smoke/' if args.smoke else ''}{run}"
        C = json.load(open(f"{d}/conditions.json"))
        L, X, done = np.load(f"{d}/logits.npy"), np.load(f"{d}/coords.npy"), np.load(f"{d}/done.npy")
        assert done.all(), f"{run}: unfinished"
        meta = json.load(open(f"{d}/meta.json"))
        D = load(run)
        pairs = np.array(C["head"]["pairs"])
        rooms = np.array([str(D["room"][p[0]]) for p in pairs])
        gt = np.array([[truth(D["recs"][p[0]]), truth(D["recs"][p[1]])] for p in pairs])     # [P, 2] (O, M)
        R[run] = {"checks": meta["checks_max"], "modes": {}}
        w(f"== {run}: {len(pairs)} mirror pairs, {len(set(rooms))} rooms, {meta['videos']} videos; Q after layer {C['head']['layer']}, k {C['head']['k']}")
        w(f"   checks (max abs logit difference, tolerance {meta['tolerance']}): {json.dumps({k: (round(v, 3) if v is not None else None) for k, v in meta['checks_max'].items()})}")
        w("   mode          quadrant acc         side acc             front/back acc       margin (logits)        mirror flip          q reflection")
        for mi, mode in enumerate(MODES):
            io, im = NAMES.index(f"O_{mode}"), NAMES.index(f"M_{mode}")
            pick = L[:, [io, im]].argmax(-1)                                                  # [P, 2]
            one = np.ones(len(pairs)) * 2
            q_ok = (pick == gt).sum(1)
            s_ok = (RIGHT[pick] == RIGHT[gt]).sum(1)
            f_ok = (FRONT[pick] == FRONT[gt]).sum(1)
            Lm = L[:, [io, im]]
            corr = np.take_along_axis(Lm, gt[..., None], -1)[..., 0]
            other = np.where(np.arange(4)[None, None] == gt[..., None], -np.inf, Lm).max(-1)
            flip = (RIGHT[pick[:, 0]] != RIGHT[pick[:, 1]]).astype(float)
            e = {"quadrant": boot(rooms, q_ok, one), "side": boot(rooms, s_ok, one), "front_back": boot(rooms, f_ok, one),
                 "margin": boot(rooms, (corr - other).sum(1), one), "mirror_flip": boot(rooms, flip, np.ones(len(pairs))),
                 "q_reflection": reflection(X, io, im)}
            R[run]["modes"][mode] = e
            w(f"   {mode:12s}  {f(e['quadrant'])}   {f(e['side'])}   {f(e['front_back'])}   {e['margin'][0]:+.2f} [{e['margin'][1]:+.2f}, {e['margin'][2]:+.2f}]   {f(e['mirror_flip'])}   {e['q_reflection']:+.2f}")
        Z = np.load(f"{d}/attn.npz")
        nu = Z["nu"]                                                                          # [layers, H]
        R[run]["attention"] = {}
        w(f"   attention, original member, full mode, mean over {len(Z['videos'])} videos (per layer; heads pooled, then by nu)")
        for li, key in enumerate(Z["layers"]):
            mass = Z["mass"][:, li].mean(0)                                                   # [H, classes]
            write = Z["write"][:, li].mean(0)
            groups = {"all heads": np.ones(len(nu[li]), bool), "nu < 0.5": nu[li] < 0.5, "0.5 <= nu < 2": (nu[li] >= 0.5) & (nu[li] < 2), "nu >= 2": nu[li] >= 2}
            g = {}
            w(f"   fusion after layer {key}")
            w("     heads            n   " + "  ".join(f"{c:>9s}" for c in CLASSES) + "   n_eff  std content  std bias  top-10 share")
            for gname, gm in groups.items():
                row = {"heads": int(gm.sum()), "mass": dict(zip(CLASSES, mass[gm].mean(0).round(4).tolist())),
                       "n_eff": float(Z["n_eff"][:, li][:, gm].mean()), "std_content": float(Z["std_content"][:, li][:, gm].mean()),
                       "std_bias": float(Z["std_bias"][:, li][:, gm].mean()), "top10": float(Z["top10"][:, li][:, gm].mean())}
                g[gname] = row
                w(f"     {gname:14s} {row['heads']:3d}   " + "  ".join(f"{row['mass'][c]:9.3f}" for c in CLASSES)
                  + f"   {row['n_eff']:5.1f}  {row['std_content']:11.2f}  {row['std_bias']:8.2f}  {row['top10']:12.3f}")
            g["write"] = dict(zip(CLASSES, write.round(4).tolist()))
            g["top10_low_keys"] = float(Z["top10_low"][:, li].mean())
            g["top10_frames"] = float(Z["top10_frames"][:, li].mean())
            w("     written update by key class: " + "  ".join(f"{c} {g['write'][c]:+.3f}" for c in CLASSES))
            w(f"     top-10 keys per head: {g['top10_low_keys']:.1f} low-confidence, from {g['top10_frames']:.1f} distinct frames (means)")
            R[run]["attention"][str(key)] = g
        w()
    os.makedirs(f"{ROOT}/{OUT}", exist_ok=True)
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/attention_tests/fusion_attention_masks.py", "runs": args.runs, "results": R}, open(f"{ROOT}/{OUT}/{'smoke_' if args.smoke else ''}report.json", "w"), indent=1)
    open(f"{ROOT}/{OUT}/{'smoke_' if args.smoke else ''}report.txt", "w").write("\n".join(T) + "\n")
    print("\n".join(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", type=int, default=3)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--rev", default="")
    args = ap.parse_args()
    if args.report:
        return report(args)
    ok = run(args)
    if args.strict and not ok:
        sys.exit("checks off or incomplete")


if __name__ == "__main__":
    main()
