"""Interchange map over positions and layers on the ReVSI-32 mirror pairs, and a learned subspace (DAS) at the final
site. A follow-up to the two-site test (question_states, steering): there the whole state at the final site moved the
side between the two videos of a pair and no fitted direction did; here we ask where the side reaches the answer, and
whether a low-dimensional subspace of the final site moves it.

Terms
  pair         a four-option toward question (kind "direction") on the original and on the mirrored video. The two
               prompts have the same tokens; the videos differ (left and right exchanged, front and back kept).
               Member 0 is the original video, member 1 the mirrored one; each is a recipient with the other as source.
  quadrant     front-left, front-right, back-left, back-right; every logit array is stored in this order (QUADS)
  v, qend, t   the first token of the prompt text (all tokens before it, system prompt and video, are the visual block),
               the "?" ending the question, the last prompt position; the tail is qend..t (TAIL tokens)
  res@l        the residual state after decoder layer l (the output of the layer), l = 0..23
  final site   the output of the attention module of layer MIX at t (the second site of the two-site test)
  segments     of the text, by the first character of each token: lead ("These are frames of a video."), anchor ("If I
               am standing by the X"), facing (" and facing [in the opposite direction of] the Y"), target (", is the
               Z"), qtail (" to my front-left, ... or back-right"), qend ("?"), opthead ("Options:" and its newlines),
               options (the four option lines), instr (the answer instruction and the template tail without t), t

Interchange conditions (recipient b, source s = the other member of the pair; the source states are those of its
unedited pass). Names as in conditions.json:
  seg/<segment>/L<l>   res@l of the recipient at the tokens of the segment is replaced by that of the source
  joint/<set>/L<l>     the same at a set of tokens: text (v..t), text_not_t (v..t-1), question (anchor..qend),
                       tail (qend..t), tail_not_t (qend..t-1)
  pos/<p>/L<l>         the same at the single token qend + p, p = 0..TAIL-1
  visual/L<l>          res@l at the whole visual block is replaced: the text reads the recipient's visual block in layers
                       <= l and the source's in layers > l (l = -1: everything from the source, i.e. the source's pass)
  vread/L<l>           only layer l reads the source's visual block (its attention keys and values, or the recurrent
                       and convolution state of a Gated DeltaNet layer, at v); all other layers read the recipient's
  final/<source>/full  the state at the final site is replaced by the saved one of the source (states, printed
                       option order): source mirror, or natural<k>, one of K_NAT prompts of the diagonally opposite
                       quadrant in other rooms (steering.sources; recipients on original videos only)
Subspace conditions at the final site, h' = h + Q Q' (h_s - h) with Q an orthonormal basis [d, k] and h_s the saved state
of the source:
  das/<axis>/k<k>/<source>     Q learned by distributed alignment search on discovery rooms (final fit). The target
                               answer is, for axis LR, the side of the source's answer with the front/back of the
                               recipient's; for FB, the front/back of the source's with the side of the recipient's;
                               for Q, the source's quadrant ("answers" are the model's own stored picks)
  dascv/<axis>/k<k>/<source>   the same with the fit that held out the fold of the recipient's room (discovery only)
  rand<r>/k<k>, pca/k<k>, union/k<k>   controls: a random subspace, the top principal components of the discovery
                               states at the site, and the span of the LR and FB subspaces (2k dimensions)
Option orders: order 0 is the printed one; in order j the option texts are shifted cyclically by j letters
(steering.orders). Names with the prefix o<j>/ are run on the recipient's prompt in order j, with the source state of
order 0.

DAS. One subspace per (k, axis, fit): fits 0..DAS_FOLDS-1 leave out a fold of discovery rooms (examples whose recipient
or source is in the fold get weight 0), the last fit uses all discovery rooms. Training examples per discovery pair: the
original recipient with the mirror source and with its natural sources, the mirrored recipient with the mirror source.
Loss: cross-entropy of the four letter logits against the target. The dimension k* per axis is chosen from the fold fits
before any confirmation recipient is run: the smallest k whose out-of-fold target accuracy (mean of the mirror and the
natural examples) is within TOL of the best. For a natural source the source's room can be in the training folds.

Forward passes. Per video and condition one pass over the visual block with the model as evaluated (geometry on),
keeping the cache; it is shared by the questions of the video. Every condition is a pass over later tokens on copies of
cached states, edits applied by forward hooks; no fusion happens there (it acts on visual tokens only, text queries
are off in these checkpoints). Checks per recipient (checks.npy, summarised in meta.json): the unedited passes against
the stored one of states and against each other, identities between conditions that are equal by construction,
recorded states against the saved ones, the final-site replacement against steering, and for the first --check
pairs edited full-sequence passes against the cached ones. --selftest runs the mechanics on a small random model.

Output results/explainability/revsi/interchange/<run>/: logits.npy float32 [recipients, conditions, 4] (letter logit of each quadrant,
NaN where a condition does not apply), mass.npy, checks.npy, conditions.json, recipients.json, segments.jsonl, das.json
(training log, out-of-fold accuracies, k*), das_bases.npz, meta.json.

  python -m mvp.mechanistic_interpretability.mirror_layer_map.interchange --run 2B_v10_xa3_qknu_s0 [--limit 6 --epochs 2 --strict]
  python -m mvp.mechanistic_interpretability.mirror_layer_map.interchange --selftest
"""
import argparse, collections, contextlib, copy, json, math, os, sys, time, types
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import MCA_POST, TEXT, letters, prompt
from mvp.mechanistic_interpretability.shared.question_states import BASE, load
from mvp.mechanistic_interpretability.shared.readouts import RUNS, SEED
from mvp.mechanistic_interpretability.shared.states import FRAMES, SOFT, offsets, plan
from mvp.mechanistic_interpretability.shared.steering import K_NAT, ORDERS, QUADS, orders, sources

N_LAYERS, MIX, TAIL = 24, 15, 46
SEGS_V, SEGS_Q = ("lead", "anchor", "facing", "target", "qtail"), ("opthead", "options", "instr")
JOINT_V, JOINT_Q = ("text", "text_not_t", "question"), ("tail", "tail_not_t")
KS, DAS_AXES = (1, 2, 4, 8, 16, 32), ("LR", "FB", "Q")
DAS_FOLDS, N_RAND, LR, STEP_PAIRS, TOL = 3, 3, (1e-3, 1e-4), 2, 0.02
FITS = DAS_FOLDS + 1                                                       # the fold fits, then the final fit
KMAX = 2 * max(KS)
CHECKED = ("seg/target/L11", "pos/0/L15", "joint/tail_not_t/L7", "final/mirror/full", "visual/L7")
N_CHECKS = 13
fit_name = lambda f: "final" if f == DAS_FOLDS else f"fold{f}"
quad_index = lambda front, right: (0 if front else 2) + (1 if right else 0)


def conditions(n_layers=N_LAYERS):
    """The condition list. start: the token the pass starts at (v, q = qend, t). scope: all recipients, those on the
    original video (natural sources) and/or those of discovery rooms (out-of-fold subspaces)."""
    C = []

    def add(name, start, kind, order=0, scope="all", **k):
        C.append({"name": (f"o{order}/" if order else "") + name, "start": start, "kind": kind, "order": order, "scope": scope, **k})

    add("base", "v", "base")
    for s in SEGS_V + JOINT_V:
        for l in range(n_layers):
            add(f"{'seg' if s in SEGS_V else 'joint'}/{s}/L{l}", "v", "rep", set=s, layer=l)
    for l in range(-1, n_layers - 1):
        add(f"visual/L{l}", "v", "swap", layers=list(range(l + 1, n_layers)))
    for l in range(n_layers):
        add(f"vread/L{l}", "v", "swap", layers=[l])
    add("q/base", "q", "base")
    for s in SEGS_Q + JOINT_Q:
        for l in range(n_layers):
            add(f"{'seg' if s in SEGS_Q else 'joint'}/{s}/L{l}", "q", "rep", set=s, layer=l)
    for p in range(TAIL):
        for l in range(n_layers):
            add(f"pos/{p}/L{l}", "q", "rep", set=f"pos{p}", layer=l)
    srcs = [("mirror", "mirror", 0, "all")] + [(f"natural{k}", "natural", k, "original") for k in range(K_NAT)]
    for o in range(ORDERS):
        add("t/base", "t", "base", o)
        for sn, s, k, sc in srcs:
            add(f"final/{sn}/full", "t", "final", o, sc, source=s, k=k)
        for ax in DAS_AXES:
            for kk in KS:
                for sn, s, k, sc in (srcs if o == 0 else srcs[:2]):
                    add(f"das/{ax}/k{kk}/{sn}", "t", "das", o, sc, source=s, k=k, basis=f"das/{ax}/k{kk}/final")
    for kk in KS:
        for sn, s, k, sc in srcs[:2]:
            for b in [f"rand{r}" for r in range(N_RAND)] + ["pca", "union"]:
                add(f"{b}/k{kk}/{sn}", "t", "das", 0, sc, source=s, k=k, basis=f"{b}/k{kk}")
    for ax in DAS_AXES:
        for kk in KS:
            for sn, s, k, sc in srcs:
                add(f"dascv/{ax}/k{kk}/{sn}", "t", "das", 0, "discovery" if sc == "all" else "discovery original", source=s, k=k,
                    basis=f"das/{ax}/k{kk}/fold")                          # + the fold of the recipient's room
    assert len({c["name"] for c in C}) == len(C)
    return C


def segments(tok, ids, row, image_token_id):
    """Token ranges [lo, hi) of the segments of the prompt text (see the module docstring), plus v, qend, the number
    of tokens T and the number of tokens that straddle a segment boundary (they belong to the segment they start in)."""
    text, q = row["prompt"], row["question"]
    start, off = offsets(tok, ids, text, image_token_id)
    a = text.index(q)
    b = a + len(q)
    mt = TEXT.search(q)
    assert mt and text.count(q) == 1 and q.endswith("?"), q
    cuts = [("lead", 0), ("anchor", a), ("facing", a + mt.end(1)), ("target", a + mt.end(2)), ("qtail", a + mt.end(3)), ("qend", b - 1),
            ("opthead", b), ("options", b + len("\nOptions:\n")), ("instr", text.index("\n" + MCA_POST, b))]
    assert [c for _, c in cuts] == sorted({c for _, c in cuts}), cuts
    T, n = len(ids), len(off) - 1
    first = [k for k in range(n) if off[k] == 0]
    assert len(first) == 1 and start + n == T, (first, start, n, T)
    v = start + first[0]
    name_of = lambda ch: [nm for nm, c in cuts if c <= ch][-1]
    seg, straddle = collections.OrderedDict(), 0
    for k in range(first[0], n - 1):
        nm = name_of(off[k])
        lo, hi = seg.get(nm, (start + k, start + k))
        assert hi == start + k, (nm, lo, hi, k)                           # contiguous
        seg[nm] = (lo, start + k + 1)
        straddle += name_of(off[k + 1] - 1) != nm and off[k + 1] <= len(text)
    seg["t"] = (T - 1, T)
    assert list(seg) == [nm for nm, _ in cuts] + ["t"] and seg["qend"][1] - seg["qend"][0] == 1 and seg["lead"][0] == v, seg
    return {"seg": {k: [int(x) for x in r] for k, r in seg.items()}, "v": int(v), "qend": int(seg["qend"][0]), "T": T, "straddle": int(straddle)}


def _copy(cache, f):
    """A cache with the layer objects copied and every tensor x of layer l replaced by f(l, attribute, key, x)."""
    import torch
    c = copy.copy(cache)
    c.layers = []
    for l, L in enumerate(cache.layers):
        assert type(L).__name__ in ("DynamicLayer", "LinearAttentionLayer"), type(L)
        N = copy.copy(L)
        for k, x in vars(L).items():
            if torch.is_tensor(x):
                setattr(N, k, f(l, k, None, x))
            elif isinstance(x, dict):
                setattr(N, k, {i: f(l, k, i, y) if torch.is_tensor(y) else y for i, y in x.items()})
        c.layers.append(N)
    return c


def take(cache, sel):
    """The rows sel [layers, B] of the states of every layer, as a new cache; the given one is left untouched (the
    linear-attention layers update their states in place)."""
    return _copy(cache, lambda l, k, i, x: x.index_select(0, sel[l]))


def stack(a, b):
    """The caches of two single-row passes over the same number of tokens as one two-row cache."""
    import torch
    get = lambda l, k, i: getattr(b.layers[l], k) if i is None else getattr(b.layers[l], k)[i]
    return _copy(a, lambda l, k, i, x: torch.cat([x, get(l, k, i)]))


def tensors(cache):
    """Clones of all tensors of a cache (the self-test compares them before and after)."""
    out = []
    _copy(cache, lambda l, k, i, x: out.append(x.clone()) or x)
    return out


@contextlib.contextmanager
def torch_ops():
    """Run the Gated DeltaNet layers with the reference PyTorch operations of transformers instead of the compiled
    kernels (causal-conv1d, flash-linear-attention) that it prefers when they are installed: the kernels need a GPU,
    and the differentiable passes should not depend on which of them implement a backward pass."""
    import inspect
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    old = {n: getattr(M, n) for n in ("causal_conv1d_update", "causal_conv1d_fn", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")}
    try:
        for n, f in old.items():
            setattr(M, n, inspect.unwrap(f))
            assert getattr(M, n).__module__ == M.__name__, n
        yield
    finally:
        for n, f in old.items():
            setattr(M, n, f)


class Hooks:
    """Forward hooks on every decoder layer (key l: its output, res@l) and on the attention module of layer `mix`
    (key "mix"), inactive unless set with on():
      rec  keys whose output is kept before any edit -> got[key], float32 [B, tokens, d]
      rep  {key: (rows, positions, states [n, d])}: the output at those places is replaced
      fn   maps the output of "mix" at the last token, float32 [B, d], to its replacement (differentiable)
      site {key: (lo, hi, f)}: f maps the output at the tokens lo..hi-1, float32 [B, hi - lo, d], to its replacement
           (differentiable; applied after rep)."""

    def __init__(self, layers, mix):
        self.rec, self.rep, self.fn, self.site, self.got = (), {}, None, {}, {}
        mods = {**{l: layers[l] for l in range(len(layers))}, "mix": layers[mix].self_attn}
        self.handles = [mod.register_forward_hook(self._hook(k)) for k, mod in mods.items()]

    @contextlib.contextmanager
    def on(self, rep=None, rec=(), fn=None, site=None):
        self.rep, self.rec, self.fn, self.site, self.got = rep or {}, tuple(rec), fn, site or {}, {}
        try:
            yield self.got
        finally:
            self.rep, self.rec, self.fn, self.site = {}, (), None, {}

    def _hook(self, key):
        def hook(module, args, out):
            import torch
            edit, st = key == "mix" and self.fn is not None, self.site.get(key)
            if key not in self.rec and key not in self.rep and not edit and st is None:
                return None
            h = out[0] if isinstance(out, tuple) else out
            if key in self.rec:
                self.got[key] = h.detach().float().clone()
            if key in self.rep:
                b, p, P = self.rep[key]
                h[b, p] = P.to(h.dtype)
            if not edit and st is None:
                return None
            if st is not None:
                lo, hi, f = st
                h = torch.cat([h[:, :lo], f(h[:, lo:hi].float()).to(h.dtype), h[:, hi:]], 1)
            if edit:
                h = torch.cat([h[:, :-1], self.fn(h[:, -1].float()).to(h.dtype)[:, None]], 1)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return hook


class Mech:
    """Cached passes on a pair cache (row 0: the original video, row 1: the mirrored one). fwd(ids [B, n], cache, env)
    returns the final hidden states [B, n, d] and advances the cache; W [d, vocabulary] is the unembedding."""

    def __init__(self, fwd, layers, mix, W):
        self.fwd, self.L, self.W, self.hooks = fwd, len(layers), W, Hooks(layers, mix)

    def run(self, cache, ids, rows, rec=(), fn=None, grad=False, env=None, site=None):
        """One pass over the tokens ids [n] (or one sequence per row, [B, n]) for every row {"b": pair row, "swap": layers whose cached states are those
        of the other pair row, "rep": (key, positions in ids, states)}. Returns the float32 logits at the last token
        [B, vocabulary], the advanced copy of the cache and the recorded outputs.
        grad: the pass is differentiable with respect to what fn closes over, and runs with torch_ops(). The recurrent
        state of a linear-attention layer enters the graph and the model then writes the new state into the same
        tensor, which would invalidate the graph; the write is skipped, so the returned cache must not be used.
        site: as in Hooks (positions relative to ids)."""
        import torch
        dev = ids.device
        sel = np.tile(np.array([r["b"] for r in rows]), (self.L, 1))
        for i, r in enumerate(rows):
            for l in r.get("swap", ()):
                sel[l, i] = 1 - r["b"]
        c = take(cache, torch.from_numpy(sel).to(dev))
        rep = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if "rep" in r:
                key, pos, P = r["rep"]
                rep[key].append((torch.full_like(pos, i), pos, P))
        rep = {k: tuple(torch.cat(x) for x in zip(*v)) for k, v in rep.items()}
        if grad:
            c.update_recurrent_state = lambda *a, **k: None
        with self.hooks.on(rep, rec, fn, site) as got, torch.set_grad_enabled(grad), (torch_ops() if grad else contextlib.nullcontext()):
            hs = self.fwd(ids if ids.dim() == 2 else ids.unsqueeze(0).expand(len(rows), -1), c, env)
        return hs[:, -1].float() @ self.W, c, got


PAIR = [{"b": 0}, {"b": 1}]


def record(mech, Pv, suf, q0, env=None):
    """The unedited pass of both pair rows over the tokens from v on (suf), in three chunks: v..qend-1, qend..t-1, t.
    Returns res@l at every token, float32 [2, layers, tokens, d], the output of mix at t [2, d], the caches before qend
    and before t, and the logits at t."""
    import torch
    rec = tuple(range(mech.L)) + ("mix",)
    _, Pq, g1 = mech.run(Pv, suf[:q0], PAIR, rec, env=env)
    _, Pt, g2 = mech.run(Pq, suf[q0:-1], PAIR, rec, env=env)
    z, _, g3 = mech.run(Pt, suf[-1:], PAIR, rec, env=env)
    S = torch.stack([torch.cat([g[l] for g in (g1, g2, g3)], 1) for l in range(mech.L)], 1)
    return S, g3["mix"][:, -1], Pq, Pt, z


def das_fn(Qpad, bi, Hs):
    """The edit h' = h + Q Q' (h_s - h) of every row with its own basis Qpad[bi] ([d, KMAX], zero columns beyond k)."""
    import torch

    def fn(x):
        Qb = Qpad[bi]
        return x + torch.einsum("bk,bdk->bd", torch.einsum("bd,bdk->bk", Hs - x, Qb), Qb)
    return fn


def edited(mech, cache, ids, rows, Qpad=None, env=None):
    """Logits of a pass whose rows may also carry "das": (index of a basis in Qpad, source state [d])."""
    import torch
    fn = None
    if any("das" in r for r in rows):
        bi = torch.tensor([r["das"][0] if "das" in r else 0 for r in rows], device=ids.device)
        Hs = torch.stack([r["das"][1] if "das" in r else torch.zeros_like(Qpad[0, :, 0]) for r in rows])
        fn = das_fn(Qpad, bi, Hs)
    return mech.run(cache, ids, rows, fn=fn, env=env)[0]


def das_pass(mech, st, es, Q, grad=True):
    """Letter logits [examples, configurations, 4] (quadrant order) of the recipients es on their stored cache st, the
    final-site state edited in every subspace of Q (a list over k of [configurations of that k, d, k]): one row per
    example and configuration, configuration = (index of k) * len(axes) * FITS + (index of the axis) * FITS + fit."""
    import torch
    E, NC = len(es), sum(q.shape[0] for q in Q)
    Hs = torch.stack([e["h"] for e in es])[:, None]

    def fn(x):
        x, out, c0 = x.view(E, NC, -1), [], 0
        for q in Q:
            xs = x[:, c0:c0 + q.shape[0]]
            out.append(xs + torch.einsum("eck,cdk->ecd", torch.einsum("ecd,cdk->eck", Hs - xs, q), q))
            c0 += q.shape[0]
        return torch.cat(out, 1).flatten(0, 1)
    z = mech.run(st["cache"], st["last"], [{"b": e["b"]} for e in es for _ in range(NC)], fn=fn, grad=grad, env=st["env"])[0]
    return z[:, st["col"]].view(E, NC, 4)


def das_train(mech, store, ex, d, epochs, seed, log=print):
    """Fit the subspaces. store[p]: the cache before t of pair p with its last token, letter columns and env;
    ex: examples {"p", "b", "h" source state, "y" target quadrant per axis [axes], "w" weight per fit [FITS]}.
    Returns the orthonormal bases (a list over k of [axes * FITS, d, k]) and the log of every epoch."""
    import torch
    dev = mech.W.device
    g = torch.Generator().manual_seed(seed)
    G = len(DAS_AXES) * FITS
    Wg = [torch.nn.Parameter(torch.linalg.qr(torch.randn(G, d, k, generator=g)).Q.to(dev)) for k in KS]
    opt = torch.optim.Adam(Wg, lr=LR[0])
    by = collections.defaultdict(list)
    for e in ex:
        by[e["p"]].append(e)
    ps = sorted(by)
    cfg = torch.arange(len(KS) * G, device=dev)
    ax_of, fit_of = cfg // FITS % len(DAS_AXES), cfg % FITS
    steps, step, rng, hist = epochs * math.ceil(len(ps) / STEP_PAIRS), 0, np.random.default_rng([seed, 1]), []
    shape = (len(KS), len(DAS_AXES), FITS)
    for ep in range(epochs):
        t0, tot = time.time(), torch.zeros(3, len(cfg), device=dev)
        order = [ps[i] for i in rng.permutation(len(ps))]
        for s0 in range(0, len(order), STEP_PAIRS):
            for gr in opt.param_groups:
                gr["lr"] = LR[0] + (LR[1] - LR[0]) * step / max(steps - 1, 1)
            Q = [torch.linalg.qr(W).Q for W in Wg]
            Ql = [q.detach().requires_grad_() for q in Q]                  # the passes accumulate d loss / d Q here
            for p in order[s0:s0 + STEP_PAIRS]:
                for a in range(0, len(by[p]), 2):
                    es = by[p][a:a + 2]
                    z = das_pass(mech, store[p], es, Ql)
                    y = torch.stack([e["y"] for e in es])[:, ax_of]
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
        L, A = (tot[0] / n).view(shape).cpu().numpy(), (tot[1] / n).view(shape).cpu().numpy()
        hist.append({"epoch": ep, "seconds": time.time() - t0, "loss_final": L[:, :, -1].tolist(), "acc_final": A[:, :, -1].tolist(),
                     "loss_folds": L[:, :, :-1].mean(-1).tolist(), "acc_folds": A[:, :, :-1].mean(-1).tolist()})
        log(f"  das epoch {ep}: {time.time() - t0:.0f}s, final fit loss by k " + " ".join(f"{x:.3f}" for x in L[:, :, -1].mean(1))
            + ", acc by k " + " ".join(f"{x:.2f}" for x in A[:, :, -1].mean(1)))
    with torch.no_grad():
        return [torch.linalg.qr(W).Q for W in Wg], hist


def das_bases(Qs, Xtr, seed):
    """All subspaces used by the conditions: names and the padded array [1 + n, d, KMAX] (index 0: no subspace).
    Qs: numpy bases from das_train; Xtr: the discovery states at the final site (for the PCA control)."""
    d = Qs[0].shape[1]
    names, mats = ["none"], [np.zeros((d, 0))]
    at = lambda ki, ax, f: Qs[ki][DAS_AXES.index(ax) * FITS + f]
    for ki, k in enumerate(KS):
        for ax in DAS_AXES:
            for f in range(FITS):
                names.append(f"das/{ax}/k{k}/{fit_name(f)}")
                mats.append(at(ki, ax, f))
    rng = np.random.default_rng([seed, 2])
    for r in range(N_RAND):
        for k in KS:
            names.append(f"rand{r}/k{k}")
            mats.append(np.linalg.qr(rng.standard_normal((d, k)))[0])
    Vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)[2]
    for k in KS:
        names.append(f"pca/k{k}")
        mats.append(Vt[:k].T)
    for ki, k in enumerate(KS):
        names.append(f"union/k{k}")
        mats.append(np.linalg.qr(np.concatenate([at(ki, "LR", DAS_FOLDS), at(ki, "FB", DAS_FOLDS)], 1))[0])
    Qpad = np.zeros((len(names), d, KMAX), np.float32)
    for i, M in enumerate(mats):
        assert M.shape[1] <= KMAX and np.abs(M.T @ M - np.eye(M.shape[1])).max(initial=0) < 1e-3, names[i]
        Qpad[i, :, :M.shape[1]] = M
    return names, Qpad


def das_select(ex, Z):
    """Out-of-fold target accuracy by source type, axis and k from the logits Z [examples, axes, ks, 4], and k* per axis."""
    acc = {}
    for kind in ("mirror", "natural"):
        idx = [n for n, e in enumerate(ex) if e["kind"] == kind]
        y = np.array([ex[n]["y"].tolist() for n in idx])                   # [n, axes]
        acc[kind] = (Z[idx].argmax(-1) == y[:, :, None]).mean(0) if idx else np.full((len(DAS_AXES), len(KS)), np.nan)
    score = np.nanmean([acc["mirror"], acc["natural"]], 0)
    k_star = {ax: int(KS[int(np.argmax(score[a] >= score[a].max() - TOL))]) for a, ax in enumerate(DAS_AXES)}
    table = lambda M: {ax: {str(k): float(M[a, i]) for i, k in enumerate(KS)} for a, ax in enumerate(DAS_AXES)}
    return {"k_star": k_star, "score": table(score), "acc": {k: table(v) for k, v in acc.items()},
            "n": {k: sum(e["kind"] == k for e in ex) for k in acc}}


def setup(run_name, prep, limit=0):
    """The mirror pairs of a run (sorted by video, the first `limit` of them half discovery and half confirmation when
    limit > 0), the records of all runs, the natural sources and the discovery folds. A run outside RUNS (e.g. the
    additive arm) is loaded too, but the selection (natural sources, "correct" in recipients.json) stays that of RUNS,
    so its recipients, sources and subsets are those of the original four runs."""
    Ds = {r: load(r) for r in dict.fromkeys([*RUNS, run_name])}
    D = Ds[run_name]
    rows = plan(prep)
    assert len(rows) == len(D["recs"]) and all(a["id"] == b["id"] and a["condition"] == b["condition"] for a, b in zip(rows, D["recs"]))
    qrec = {r["row"]: r for r in map(json.loads, open(f"{BASE}/states/{run_name}/records_question.jsonl"))}
    src = sources(Ds)
    order_key = lambda p: (rows[p[0]]["video"], p[0])
    pairs = sorted(((i, src[i]["mirror"][0]) for i in src if D["cond"][i] == "original"), key=order_key)
    for o, mi in pairs:
        assert D["cond"][mi] == "mirrored" and D["qid"][mi] == D["qid"][o] and D["part"][mi] == D["part"][o] and src[mi]["mirror"] == [o]
        assert rows[mi]["prompt"] == rows[o]["prompt"] and rows[mi]["options"] == rows[o]["options"] and rows[mi]["video"] == rows[o]["video"]
    disc = lambda p: D["part"][p[0]] == "discovery"
    if limit:
        h = limit // 2
        pairs = sorted([p for p in pairs if disc(p)][:h] + [p for p in pairs if not disc(p)][:limit - h], key=order_key)
    recips = [int(i) for p in pairs for i in p]
    droom = sorted({str(D["room"][i]) for i in np.where(D["train"])[0]})
    fold_of = {r: k % DAS_FOLDS for k, r in enumerate(np.array(droom)[np.random.default_rng(SEED).permutation(len(droom))])}
    pickq = lambda i: quad_index(D["pick"]["FB"][i], D["pick"]["LR"][i])
    assert all(D["pick"][ax][i] in (0, 1) for ax in ("LR", "FB") for i in src)
    return types.SimpleNamespace(Ds=Ds, D=D, rows=rows, qrec=qrec, src=src, pairs=pairs, disc=disc, recips=recips, fold_of=fold_of, pickq=pickq)


def recipients_json(U, path):
    """recipients.json: one entry per recipient (the order of the logits) with its labels, picks and sources."""
    D, Ds = U.D, U.Ds
    json.dump([{"row": i, "pair": n // 2, "member": n % 2, "id": int(D["qid"][i]), "condition": str(D["cond"][i]), "partition": str(D["part"][i]),
                "room": str(D["room"][i]), "fold": U.fold_of.get(str(D["room"][i])), "dataset": str(D["dataset"][i]),
                "quadrant": f"{D['recs'][i]['front_back']}-{D['recs'][i]['side']}", "pick": {r: int(quad_index(Ds[r]["pick"]["FB"][i], Ds[r]["pick"]["LR"][i])) for r in RUNS},
                "correct": {r: bool(Ds[r]["correct"][i]) for r in RUNS}, **U.src[i]} for n, i in enumerate(U.recips)], open(path, "w"))


class Session:
    """The checkpoint of a run on the GPU with the cached passes of interchange: open_video, pair_inputs, videos
    (generator over pairs, opening each video once) and whole (a full-sequence pass with the geometry, for the checks)."""

    def __init__(self, run_name, step, rows, qrec):
        import torch
        from mvp.fusion.model import FusionVL
        m = FusionVL.load(f"{ROOT}/results/train/{run_name}/branches/step{step}/final.pt", grad_ckpt=False).cuda().eval().requires_grad_(False)
        assert not getattr(m, "text_queries", False), "text queries would add a fusion term at the text tokens of the cached passes"
        tok = m.processor.tokenizer
        letter_id = {a: tok(a, add_special_tokens=False).input_ids for a in "ABCD"}
        assert all(len(x) == 1 for x in letter_id.values()), letter_id
        layers = m.qwen.model.language_model.layers
        assert len(layers) == N_LAYERS and layers[MIX].block_type == "full_attention"
        W = m.qwen.lm_head.weight.float().T.contiguous()
        dev = W.device
        self.m, self.tok, self.letter_id, self.layers, self.W, self.dev, self.rows, self.qrec = m, tok, letter_id, layers, W, dev, rows, qrec
        self.mech = Mech(self.fwd, layers, MIX, W)

    def fwd(self, ids, c, env):
        import torch
        self.m.qwen.model.rope_deltas = env                                # the position offset of the video the cache belongs to
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.m.qwen.model(input_ids=ids, past_key_values=c, use_cache=True).last_hidden_state

    def open_video(self, r, fusion=True):
        """The visual block of both conditions of the video of row r: inputs and the two-row cache before v.
        fusion=False: the geometry is not set, so the pass runs without the fusion updates (as the condition "off" of
        forward_conditions)."""
        import torch
        from PIL import Image
        from mvp.fusion.inputs import uniform_frames
        m, tok = self.m, self.tok
        frames, _ = uniform_frames(r["video"], FRAMES)
        assert len(frames) == FRAMES, (r["video"], len(frames))
        V = {"video": r["video"], "vis": [], "ids": None}
        caches = []
        for cond in ("original", "mirrored"):
            vis_in = m.inputs.visual(frames if cond == "original" else [f.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for f in frames])
            batch = {k: x.cuda() for k, x in {**vis_in, **m.inputs.text([r["prompt"]], vis_in["image_grid_thw"], padding_side="left")}.items()}
            ids = batch["input_ids"][0]
            start, off = offsets(tok, ids.tolist(), r["prompt"], m.inputs.image_token_id)
            v = start + int(np.where(off == 0)[0][0])
            inp = m.llm_inputs(batch)
            pre = {**inp, **{k: inp[k][:, :v] for k in ("input_ids", "attention_mask", "mm_token_type_ids")}}
            m._geo = None
            if m.vggt is not None and fusion:
                m.set_geometry(batch)
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    caches.append(m.qwen.model(**pre, use_cache=True).past_key_values)
            finally:
                m._geo = None
            rope = m.qwen.model.rope_deltas.clone()
            if V["ids"] is None:
                V.update(ids=ids[:v].clone(), v=v, env=rope, grid=vis_in["image_grid_thw"])
            assert torch.equal(ids[:v], V["ids"]) and torch.equal(rope, V["env"]) and torch.equal(vis_in["image_grid_thw"], V["grid"])
            V["vis"].append(vis_in)
        V["Pv"] = stack(*caches)
        return V

    def pair_inputs(self, V, pair):
        """Token ids of the pair's prompt in every option order, the positions, the letter columns and the segments."""
        import torch
        m, tok, rows, qrec, letter_id = self.m, self.tok, self.rows, self.qrec, self.letter_id
        r, q = rows[pair[0]], qrec[pair[0]]
        opts = orders(r["options"])
        texts = [prompt(r["question"], o) for o in opts]
        assert texts[0] == r["prompt"] and all(set(letters(o).values()) == set(QUADS) for o in opts)
        ids = [m.inputs.text([t], V["grid"], padding_side="left")["input_ids"][0].cuda() for t in texts]
        v, qend, T = V["v"], q["qend"], len(ids[0])
        assert torch.equal(ids[0][:v], V["ids"]), "the visual block differs between the questions of a video"
        assert all(qrec[i]["n_tokens"] == T and qrec[i]["qend"] == qend and qrec[i]["preopt"] - qend == 4 for i in pair) and T - qend == TAIL, (pair, T, q)
        assert tok.decode([int(ids[0][qend])]) == "?" and all(len(x) == T and torch.equal(x[:qend + 5], ids[0][:qend + 5]) for x in ids)
        col = [[letter_id[{d_: a for a, d_ in letters(o).items()}[qd]][0] for qd in QUADS] for o in opts]
        seg = segments(tok, ids[0].tolist(), r, m.inputs.image_token_id)
        assert seg["v"] == v and seg["qend"] == qend and seg["T"] == T and seg["seg"]["opthead"] == [qend + 1, qend + 5], (seg, v, qend)
        return {"ids": ids, "texts": texts, "opts": opts, "v": v, "qend": qend, "T": T, "q0": qend - v, "col": col, "seg": seg}

    def videos(self, ps):
        """(video state, pair index, pair) for the pairs ps, opening each video once."""
        V = None
        for pn, pair in ps:
            if V is None or V["video"] != self.rows[pair[0]]["video"]:
                V = None                                                   # free the previous one first
                V = self.open_video(self.rows[pair[0]])
            yield V, pn, pair

    def whole(self, V, b, text, rep=None, rec=(), site=None, fusion=True):
        """One full-sequence pass of pair member b with the geometry on (the checks): logits at t and recorded outputs.
        The geometry is recomputed: set_geometry keeps more than the tokens (the points and positions of the video)."""
        import torch
        m = self.m
        batch = {k: x.cuda() for k, x in {**V["vis"][b], **m.inputs.text([text], V["grid"], padding_side="left")}.items()}
        inp = m.llm_inputs(batch)
        m._geo = None
        if m.vggt is not None and fusion:
            m.set_geometry(batch)
        try:
            with self.mech.hooks.on(rep, rec, site=site) as got, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
        finally:
            m._geo = None
        return hs[0, -1].float() @ self.W, got


def run(args):
    import torch
    t0 = time.time()
    U = setup(args.run, args.prep, args.limit)
    D, rows, qrec, src, pairs, disc, recips, fold_of, pickq = (getattr(U, k) for k in
                                                               ("D", "rows", "qrec", "src", "pairs", "disc", "recips", "fold_of", "pickq"))
    C = conditions()
    names = [c["name"] for c in C]
    ci = {n: k for k, n in enumerate(names)}
    out = f"{ROOT}/{args.out}/{'smoke/' if args.limit else ''}{args.run}"
    os.makedirs(out, exist_ok=True)
    R, NC = len(recips), len(C)
    head = {"names": names, "recipients": recips}
    if os.path.exists(f"{out}/done.npy") and os.path.exists(f"{out}/conditions.json") and \
            {k: json.load(open(f"{out}/conditions.json"))[k] for k in head} == head:
        A = {k: np.load(f"{out}/{k}.npy") for k in ("logits", "mass", "checks", "done")}
    else:
        A = {"logits": np.full((R, NC, 4), np.nan, np.float32), "mass": np.full((R, NC), np.nan, np.float32),
             "checks": np.full((R, N_CHECKS), np.nan, np.float32), "done": np.zeros(len(pairs), bool)}
        if os.path.exists(f"{out}/segments.jsonl"):
            os.remove(f"{out}/segments.jsonl")
    json.dump({**head, "quadrants": QUADS, "conditions": C}, open(f"{out}/conditions.json", "w"))
    recipients_json(U, f"{out}/recipients.json")

    def save():
        for k, x in A.items():
            np.save(f"{out}/{k}.tmp.npy", x)
            os.replace(f"{out}/{k}.tmp.npy", f"{out}/{k}.npy")

    M = Session(args.run, args.step, rows, qrec)
    m, tok, dev, mech = M.m, M.tok, M.dev, M.mech
    pair_inputs, videos, whole = M.pair_inputs, M.videos, M.whole
    states = lambda name: np.load(f"{BASE}/states/{args.run}/{name}.npy", mmap_mode="r")
    X = torch.from_numpy(states("mix_last")[SOFT.index(MIX)].astype(np.float32)).to(dev)   # saved final-site states, [rows, d]
    res_qend, res_last = states("res_qend"), states("res_last")
    steer = None
    if os.path.exists(f"{ROOT}/results/explainability/revsi/steer/{args.run}/logits.npy"):
        sc = json.load(open(f"{ROOT}/results/explainability/revsi/steer/{args.run}/conditions.json"))
        steer = (np.load(f"{ROOT}/results/explainability/revsi/steer/{args.run}/logits.npy", mmap_mode="r"), {r: n for n, r in enumerate(sc["recipients"])},
                 sc["names"].index("final/mirror/full"))

    print(f"{args.run}: arm {m.arm}, {torch.cuda.get_device_name(0)}; {len(pairs)} pairs ({sum(map(disc, pairs))} discovery), {NC} conditions, "
          f"{int(A['done'].sum())} pairs done, loaded in {time.time() - t0:.0f}s", flush=True)

    # ---- the subspaces at the final site: fitted on discovery pairs, k* frozen before any other recipient is run ----
    dpairs = [p for p in pairs if disc(p)]
    dhead = {"pairs": [list(map(int, p)) for p in dpairs], "epochs": args.epochs, "ks": list(KS), "axes": list(DAS_AXES), "folds": DAS_FOLDS,
             "lr": list(LR), "step_pairs": STEP_PAIRS, "tol": TOL, "seed": SEED}
    if os.path.exists(f"{out}/das.json") and os.path.exists(f"{out}/das_bases.npz") and json.load(open(f"{out}/das.json"))["head"] == dhead:
        das = json.load(open(f"{out}/das.json"))
        print(f"subspaces loaded from {out}/das.json, k* {das['k_star']}", flush=True)
    else:
        t1, store, ex = time.time(), [], []
        for V, p, pair in videos(list(enumerate(dpairs))):
            I = pair_inputs(V, pair)
            ids = I["ids"][0]
            Pq = mech.run(V["Pv"], ids[I["v"]:I["qend"]], PAIR, env=V["env"])[1]
            Pt = mech.run(Pq, ids[I["qend"]:-1], PAIR, env=V["env"])[1]
            store.append({"cache": Pt, "last": ids[-1:], "col": torch.tensor(I["col"][0], device=dev), "env": V["env"]})
            for b, i in enumerate(pair):
                for kind in ("mirror", "natural"):
                    for k, j in enumerate(src[i][kind]):
                        fi, fj = pickq(i), pickq(j)
                        y = [quad_index(fi < 2, fj % 2), quad_index(fj < 2, fi % 2), fj]            # LR, FB, Q
                        held = {fold_of[str(D["room"][i])], fold_of[str(D["room"][j])]}
                        ex.append({"p": p, "b": b, "i": i, "j": j, "kind": kind, "k": k, "fold": fold_of[str(D["room"][i])], "h": X[j],
                                   "y": torch.tensor(y, device=dev), "w": torch.tensor([float(f not in held) for f in range(DAS_FOLDS)] + [1.0], device=dev)})
            if p % 20 == 0:
                print(f"  stored the cache of {p + 1}/{len(dpairs)} discovery pairs, mem {torch.cuda.memory_allocated() / 2 ** 30:.0f} GB", flush=True)
        del V, Pq, Pt
        assert all(D["part"][e["j"]] == "discovery" for e in ex)
        z0 = mech.run(store[0]["cache"], store[0]["last"], PAIR, env=store[0]["env"])[0]
        delta = torch.zeros(X.shape[1], device=dev, requires_grad=True)
        z1 = mech.run(store[0]["cache"], store[0]["last"], PAIR, fn=lambda x: x + delta, grad=True, env=store[0]["env"])[0]
        z1[:, store[0]["col"]].logsumexp(-1).sum().backward()
        grad_check = {"grad_vs_nograd_max_abs": float((z1.detach() - z0)[:, store[0]["col"]].abs().max()), "grad_norm": float(delta.grad.norm())}
        assert math.isfinite(grad_check["grad_norm"]) and grad_check["grad_norm"] > 0, grad_check
        print(f"  {len(ex)} training examples on {len(store)} pairs, stored in {time.time() - t1:.0f}s; {json.dumps(grad_check)}", flush=True)
        Qs, hist = das_train(mech, store, ex, X.shape[1], args.epochs, SEED, log=lambda s: print(s, flush=True))
        bnames, Qpad_np = das_bases([q.float().cpu().numpy() for q in Qs], X[torch.from_numpy(D["train"]).to(dev)].cpu().numpy(), SEED)
        Qpad, bi = torch.from_numpy(Qpad_np).to(dev), {n: k for k, n in enumerate(bnames)}
        Z = np.full((len(ex), len(DAS_AXES), len(KS), 4), np.nan, np.float32)
        by = collections.defaultdict(list)
        for n, e in enumerate(ex):
            by[e["p"]].append(n)
        for p, ns in by.items():
            rws = [{"b": ex[n]["b"], "das": (bi[f"das/{ax}/k{k}/fold{ex[n]['fold']}"], ex[n]["h"])} for n in ns for ax in DAS_AXES for k in KS]
            z = edited(mech, store[p]["cache"], store[p]["last"], rws, Qpad, store[p]["env"])[:, store[p]["col"]]
            Z[ns] = z.view(len(ns), len(DAS_AXES), len(KS), 4).cpu().numpy()
        das = {"head": dhead, "rule": "see src/mvp/mechanistic_interpretability/mirror_layer_map/interchange.py", **das_select(ex, Z), "grad_check": grad_check, "train": hist,
               "examples": [{k: e[k] for k in ("p", "b", "i", "j", "kind", "k", "fold")} | {"y": e["y"].tolist(), "w": e["w"].tolist()} for e in ex],
               "seconds": time.time() - t1, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
        np.savez(f"{out}/das_bases.tmp.npz", names=np.array(bnames), Q=Qpad_np, cv_logits=Z)
        os.replace(f"{out}/das_bases.tmp.npz", f"{out}/das_bases.npz")
        json.dump(das, open(f"{out}/das.json", "w"))
        del store, ex, Qpad, Qs
        torch.cuda.empty_cache()
        print(f"subspaces fitted in {das['seconds']:.0f}s, peak {das['peak_gb']:.0f} GB; out-of-fold score " + json.dumps(das["score"])
              + f"; k* {das['k_star']}", flush=True)
    zb = np.load(f"{out}/das_bases.npz")
    Qpad, bi = torch.from_numpy(zb["Q"]).to(dev), {str(n): k for k, n in enumerate(zb["names"])}

    # ---- all conditions, pair by pair ----
    rel = lambda a, b_: float((a - b_).norm() / b_.norm())
    seg_log = open(f"{out}/segments.jsonl", "a")
    t1, n_new = time.time(), 0
    for V, pn, pair in videos([(pn, p) for pn, p in enumerate(pairs) if not A["done"][pn]]):
        I = pair_inputs(V, pair)
        ids, v, qend, T, q0, env = I["ids"], I["v"], I["qend"], I["T"], I["q0"], V["env"]
        n = T - v
        S, mixt, Pq, Pt, _ = record(mech, V["Pv"], ids[0][v:], q0, env)
        ar = lambda lo, hi: torch.arange(lo, hi, device=dev)
        sg = I["seg"]["seg"]
        P = {**{s: ar(sg[s][0] - v, sg[s][1] - v) for s in SEGS_V}, "text": ar(0, n), "text_not_t": ar(0, n - 1), "question": ar(sg["anchor"][0] - v, q0 + 1),
             **{s: ar(sg[s][0] - qend, sg[s][1] - qend) for s in SEGS_Q}, "tail": ar(0, TAIL), "tail_not_t": ar(0, TAIL - 1),
             **{f"pos{p}": ar(p, p + 1) for p in range(TAIL)}}
        zero = ar(0, 1)
        jobs = collections.defaultdict(list)                               # (start, order) -> [(recipient index, condition index, row)]
        for b, i in enumerate(pair):
            for k, c in enumerate(C):
                if ("original" in c["scope"] and b) or ("discovery" in c["scope"] and not disc(pair)):
                    continue
                row = {"b": b}
                if c["kind"] == "rep":
                    p = P[c["set"]]
                    row["rep"] = (c["layer"], p, S[1 - b, c["layer"]][p + (q0 if c["start"] == "q" else 0)])
                elif c["kind"] == "swap":
                    row["swap"] = c["layers"]
                elif c["kind"] in ("final", "das"):
                    js = src[i][c["source"]]
                    if c["k"] >= len(js):
                        continue
                    if c["kind"] == "final":
                        row["rep"] = ("mix", zero, X[js[c["k"]]][None])
                    else:
                        row["das"] = (bi[c["basis"] + (str(fold_of[str(D["room"][i])]) if c["basis"].endswith("fold") else "")], X[js[c["k"]]])
                jobs[c["start"], c["order"]].append((2 * pn + b, k, row))
        for (start, o), js in sorted(jobs.items()):
            if start == "t" and o:
                cache = mech.run(Pq, ids[o][qend:-1], PAIR, env=env)[1]
            else:
                cache = {"v": V["Pv"], "q": Pq, "t": Pt}[start]
            chunk_ids = ids[o][{"v": v, "q": qend, "t": T - 1}[start]:]
            for a in range(0, len(js), args.batch):
                part = js[a:a + args.batch]
                z = edited(mech, cache, chunk_ids, [x[2] for x in part], Qpad, env)
                rn, kk = [x[0] for x in part], [x[1] for x in part]
                A["logits"][rn, kk] = z[:, I["col"][o]].cpu().numpy()
                A["mass"][rn, kk] = torch.softmax(z, -1)[:, I["col"][o]].sum(-1).cpu().numpy()
            del cache
        Lg, ck = A["logits"], A["checks"]
        for b, i in enumerate(pair):
            rn, ot = 2 * pn + b, 2 * pn + 1 - b
            l2a = {d_: a for a, d_ in letters(I["opts"][0]).items()}
            stored = np.array([qrec[i]["logits"][l2a[qd]] for qd in QUADS], np.float32)
            base = Lg[rn, ci["base"]]
            d_ = lambda x, y: float(np.abs(x - y).max())
            ck[rn, 0], ck[rn, 1] = d_(base, stored), float(base.argmax() == stored.argmax())
            ck[rn, 2], ck[rn, 3] = d_(Lg[rn, ci["q/base"]], base), d_(Lg[rn, ci["t/base"]], base)
            ck[rn, 4] = d_(Lg[rn, ci["visual/L-1"]], Lg[ot, ci["base"]])
            ck[rn, 5] = max(d_(Lg[rn, ci[f"joint/text/L{l}"]], Lg[ot, ci[f"visual/L{l}"]]) for l in range(N_LAYERS - 1))
            ck[rn, 6] = d_(Lg[rn, ci[f"pos/{TAIL - 1}/L{N_LAYERS - 1}"]], Lg[ot, ci["t/base"]])
            ck[rn, 7] = rel(mixt[b], X[i])
            ck[rn, 8] = float(np.mean([rel(S[b, l, q0], torch.from_numpy(res_qend[l, i].astype(np.float32)).to(dev)) for l in range(N_LAYERS)]))
            ck[rn, 9] = float(np.mean([rel(S[b, l, -1], torch.from_numpy(res_last[l, i].astype(np.float32)).to(dev)) for l in range(N_LAYERS)]))
            if steer is not None and i in steer[1]:
                ck[rn, 10] = d_(Lg[rn, ci["final/mirror/full"]], steer[0][steer[1][i], steer[2]])
        if pn < args.check:
            for b, i in enumerate(pair):
                rn, s, col0, text = 2 * pn + b, 1 - b, I["col"][0], I["texts"][0]
                z0, _ = whole(V, b, text)
                ck[rn, 12] = float(np.abs(z0[col0].cpu().numpy() - np.array([qrec[i]["logits"][{d_: a for a, d_ in letters(I["opts"][0]).items()}[qd]] for qd in QUADS])).max())
                got = whole(V, s, text, rec=(7,))[1]
                reps = {"seg/target/L11": {11: (0 * P["target"], v + P["target"], S[s, 11][P["target"]])},
                        "pos/0/L15": {15: (zero, zero + qend, S[s, 15][zero + q0])},
                        "joint/tail_not_t/L7": {7: (0 * P["tail_not_t"], qend + P["tail_not_t"], S[s, 7][q0 + P["tail_not_t"]])},
                        "final/mirror/full": {"mix": (zero, zero + T - 1, X[src[i]["mirror"][0]][None])},
                        "visual/L7": {7: (0 * ar(0, v), ar(0, v), got[7][0, :v])}}
                assert set(reps) == set(CHECKED)
                diffs = {nm: float(np.abs(whole(V, b, text, rep)[0][col0].cpu().numpy() - Lg[rn, ci[nm]]).max()) for nm, rep in reps.items()}
                ck[rn, 11] = max(diffs.values())
                print(f"  row {i} {rows[i]['condition']}: base vs stored {ck[rn, 0]:.3f}, q/t base vs base {ck[rn, 2]:.3f} {ck[rn, 3]:.3f}, identities "
                      f"{ck[rn, 4]:.3f} {ck[rn, 5]:.3f} {ck[rn, 6]:.3f}, states rel {ck[rn, 7]:.4f} {ck[rn, 8]:.4f} {ck[rn, 9]:.4f}, vs steer {ck[rn, 10]:.3f}, "
                      f"full base vs stored {ck[rn, 12]:.4f}, edited full vs cached " + " ".join(f"{x:.3f}" for x in diffs.values()), flush=True)
        seg_log.write(json.dumps({"pair": pn, "rows": list(map(int, pair)), **I["seg"], "tail": [tok.decode([int(x)]) for x in ids[0][qend:]]}) + "\n")
        seg_log.flush()
        A["done"][pn] = True
        n_new += 1
        del S, Pq, Pt
        if n_new % 10 == 0 or A["done"].all():
            save()
            dt = (time.time() - t1) / n_new
            print(f"  [{int(A['done'].sum())}/{len(pairs)}] {dt:.1f}s per pair, {(len(pairs) - A['done'].sum()) * dt / 60:.0f} min left, "
                  f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GB", flush=True)
    save()
    ck = A["checks"]
    col_names = ("base_vs_stored_max_abs", "base_same_pick", "q_base_vs_base", "t_base_vs_base", "visual_all_vs_source_base", "joint_text_vs_visual_of_source",
                 "last_position_last_layer_vs_source_base", "final_site_rel_diff", "res_qend_rel_diff", "res_t_rel_diff", "final_full_vs_steer",
                 "edited_full_vs_cached", "full_base_vs_stored")
    fin = lambda x: x[np.isfinite(x)]
    summary = {nm: ({"median": float(np.median(fin(ck[:, k]))), "max": float(fin(ck[:, k]).max())} if len(fin(ck[:, k])) else None) for k, nm in enumerate(col_names)}
    summary["base_same_pick"] = float(np.nanmean(ck[:, 1]))
    summary["grad_vs_nograd_max_abs"] = das["grad_check"]["grad_vs_nograd_max_abs"]
    segs = [json.loads(l) for l in open(f"{out}/segments.jsonl")]
    meta = {"rule": "see src/mvp/mechanistic_interpretability/mirror_layer_map/interchange.py", "run": args.run, "step": args.step, "rev": args.rev, "batch": args.batch, "pairs": len(pairs),
            "recipients": R, "conditions": NC, "seconds": time.time() - t0, "checks": summary, "k_star": das["k_star"],
            "straddling_tokens": int(sum(s["straddle"] for s in segs)), "folds": fold_of, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)
    print(f"done {time.time() - t0:.0f}s -> {out}", flush=True)
    if args.strict:
        med = lambda nm: (summary[nm] or {"median": 0.0})["median"]
        mx = lambda nm: (summary[nm] or {"max": 0.0})["max"]
        bad = {"base": med("base_vs_stored_max_abs") > 0.5, "consistency": max(med(nm) for nm in col_names[2:7]) > 0.3,
               "states": max(med(nm) for nm in col_names[7:10]) > 0.1, "steer": med("final_full_vs_steer") > 0.3,
               "edited": mx("edited_full_vs_cached") > 1.0, "full": mx("full_base_vs_stored") > 0.05, "grad": summary["grad_vs_nograd_max_abs"] > 0.3}
        if any(bad.values()):
            print(f"checks failed: {[k for k, x in bad.items() if x]}", flush=True)
            sys.exit(1)


def selftest():
    """The mechanics on a small random Qwen3.5 text model (CPU, float32): cached and edited passes against full ones."""
    with torch_ops():
        _selftest()


def tiny(d=64, L=8, mix=3, vocab=97):
    """A small random Qwen3.5 text model (float32, full attention at layers 3 and 7), its unembedding W and a Mech."""
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=vocab, hidden_size=d, intermediate_size=128, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=4,
                            max_position_embeddings=512, rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default",
                                                                          "rope_theta": 10000.0, "partial_rotary_factor": 0.5})
    model = Qwen3_5TextModel(cfg).eval().requires_grad_(False)
    assert [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"] == [3, 7]
    with torch.no_grad():
        for nm, p in model.named_parameters():                             # the default init leaves the layers close to the identity
            if p.dim() >= 2:
                p.normal_(0, 0.5 / math.sqrt(p[0].numel()))                 # larger scales amplify float32 rounding
    W = torch.randn(d, vocab) / 4
    return model, W, Mech(lambda ids, c, env: model(input_ids=ids, past_key_values=c, use_cache=True).last_hidden_state, model.layers, mix, W)


def _selftest():
    import torch
    d, L, mix, vocab, nv, n, q0 = 64, 8, 3, 97, 20, 14, 6
    model, W, mech = tiny(d, L, mix, vocab)
    pre, suf = [torch.randint(0, vocab, (nv,)) for _ in range(2)], torch.randint(0, vocab, (n,))
    with torch.no_grad():
        Pv = stack(*[model(input_ids=p[None], use_cache=True).past_key_values for p in pre])
    snap = tensors(Pv)
    S, mixt, Pq, Pt, zt = record(mech, Pv, suf, q0)
    snaps = {"Pq": (Pq, tensors(Pq)), "Pt": (Pt, tensors(Pt))}

    def whole(b, rep=None, rec=(), fn=None):
        with mech.hooks.on(rep, rec, fn) as got, torch.no_grad():
            hs = model(input_ids=torch.cat([pre[b], suf])[None], use_cache=False).last_hidden_state
        return hs[0, -1] @ W, got

    close = lambda a, b, what, tol=2e-4: (float((a - b).abs().max()) <= tol * max(1.0, float(b.abs().max()))) or sys.exit(f"selftest failed: {what}: {float((a - b).abs().max())}")
    differ = lambda a, b, what: float((a - b).abs().max()) > 1e-2 or sys.exit(f"selftest uninformative: {what}")
    ar = torch.arange
    full = [whole(b, rec=tuple(range(L)) + ("mix",)) for b in (0, 1)]
    for b in (0, 1):
        close(zt[b], full[b][0], "chunked pass, logits")
        close(mixt[b], full[b][1]["mix"][0, -1], "chunked pass, mix")
        for l in range(L):
            close(S[b, l], full[b][1][l][0, nv:], f"chunked pass, res@{l}")
    differ(zt[0], zt[1], "the two prefixes give the same logits")
    run = lambda cache, ids, rows, **k: edited(mech, cache, ids, rows, **k)
    close(run(Pv, suf, PAIR), zt, "one-chunk pass")
    close(run(Pq, suf[q0:], PAIR), zt, "pass from qend")
    close(run(Pv, suf, [{"b": 0, "swap": range(L)}, {"b": 1, "swap": range(L)}]), zt[[1, 0]], "visual/L-1 is the source's pass")
    last = ar(n - q0 - 1, n - q0)
    close(run(Pq, suf[q0:], [{"b": b, "rep": (L - 1, last, S[1 - b, L - 1][[n - 1]])} for b in (0, 1)]), zt[[1, 0]], "last position, last layer")
    for l in range(L - 1):
        jt = run(Pv, suf, [{"b": 0, "rep": (l, ar(n), S[1, l])}])
        vs = run(Pv, suf, [{"b": 1, "swap": range(l + 1, L)}])
        close(jt, vs, f"joint/text/L{l} against visual/L{l} of the source")
        differ(jt[0], zt[0], f"joint/text/L{l} equals the recipient's pass")
        differ(jt[0], zt[1], f"joint/text/L{l} equals the source's pass")
    for b in (0, 1):
        s = 1 - b
        p = ar(2, 5)
        z = run(Pv, suf, [{"b": b, "rep": (2, p, S[s, 2][p])}])[0]
        close(z, whole(b, {2: (0 * p, nv + p, S[s, 2][p])})[0], "segment edit from v")
        differ(z, zt[b], "segment edit from v")
        p = ar(1, 3)
        z = run(Pq, suf[q0:], [{"b": b, "rep": (5, p, S[s, 5][q0 + p])}])[0]
        close(z, whole(b, {5: (0 * p, nv + q0 + p, S[s, 5][q0 + p])})[0], "segment edit from qend")
        differ(z, zt[b], "segment edit from qend")
        got = whole(s, rec=(4,))[1]
        z = run(Pv, suf, [{"b": b, "swap": range(5, L)}])[0]
        close(z, whole(b, {4: (0 * ar(nv), ar(nv), got[4][0, :nv])})[0], "visual edit")
        differ(z, zt[b], "visual edit")
        z = run(Pv, suf, [{"b": b, "swap": [1]}, {"b": b, "swap": [3]}])
        differ(z[0], zt[b], "vread of a linear-attention layer")
        differ(z[1], zt[b], "vread of a full-attention layer")
        h = torch.randn(d)
        z = run(Pt, suf[-1:], [{"b": b, "rep": ("mix", ar(1), h[None])}])[0]
        close(z, whole(b, {"mix": (ar(1), ar(nv + n - 1, nv + n), h[None])})[0], "final-site replacement")
        differ(z, zt[b], "final-site replacement")
    # subspace edits: evaluation format against a full pass, training format against the evaluation format, gradients
    g = torch.Generator().manual_seed(1)
    G = len(DAS_AXES) * FITS
    Q = [torch.linalg.qr(torch.randn(G, d, k, generator=g)).Q for k in KS]
    names, Qpad = das_bases([q.numpy() for q in Q], torch.randn(80, d, generator=g).numpy(), 0)
    Qpad, bi = torch.from_numpy(Qpad), {nm: k for k, nm in enumerate(names)}
    col = torch.tensor([5, 17, 40, 77])
    st = {"cache": Pt, "last": suf[-1:], "col": col, "env": None}
    es = [{"b": 0, "h": torch.randn(d, generator=g)}, {"b": 1, "h": torch.randn(d, generator=g)}]
    for e in es:
        nm = "das/FB/k8/fold1"
        z = run(Pt, suf[-1:], [{"b": e["b"], "das": (bi[nm], e["h"])}, {"b": e["b"]}], Qpad=Qpad)
        Qm = Qpad[bi[nm]]
        close(z[0], whole(e["b"], fn=lambda x: x + (e["h"] - x) @ Qm @ Qm.T)[0], "subspace edit")
        close(z[1], zt[e["b"]], "a row without a subspace")
        differ(z[0], zt[e["b"]], "subspace edit")
    Ql = [q.clone().requires_grad_() for q in Q]
    fds = []
    z = das_pass(mech, st, es, Ql)
    ref = run(Pt, suf[-1:], [{"b": e["b"], "das": (bi[f"das/{ax}/k{k}/{fit_name(f)}"], e["h"])} for e in es for k in KS for ax in DAS_AXES for f in range(FITS)], Qpad=Qpad)
    close(z.detach().flatten(0, 1), ref[:, col], "training format against evaluation format")
    y = torch.randint(0, 4, (len(es) * len(KS) * G,), generator=g)
    loss = lambda z: torch.nn.functional.cross_entropy(z.flatten(0, 1), y)
    loss(z).backward()
    with torch.no_grad():
        for q, ql in zip(Q, Ql):                                           # central differences along the gradient
            u, an, e = ql.grad / ql.grad.norm(), float(ql.grad.norm()), 1e-3   # the small model is strongly curved: larger steps are off
            fd = float(loss(das_pass(mech, st, es, [x + e * u if x is q else x for x in Q], grad=False))
                       - loss(das_pass(mech, st, es, [x - e * u if x is q else x for x in Q], grad=False))) / (2 * e)
            fds.append(f"{fd:.4f}/{an:.4f}")
            an > 1e-2 and abs(fd - an) <= 0.02 * an or sys.exit(f"selftest failed: gradient k={q.shape[-1]}: {fd} against {an}")
    for nm, (c, old) in {"Pv": (Pv, snap), **snaps}.items():
        assert all(torch.equal(a, b) for a, b in zip(tensors(c), old)), f"selftest failed: the cache {nm} was modified"
    # a short training run: the bases stay orthonormal and the loss of the final fit falls
    ex = [{"p": 0, "b": b, "h": torch.randn(d, generator=g), "kind": "mirror", "y": torch.randint(0, 4, (3,), generator=g),
           "w": torch.tensor([1.0, float(b), 1.0, 1.0])} for b in (0, 1, 0, 1, 0)]
    Qs, hist = das_train(mech, [st], ex, d, 8, 0, log=lambda s: None)
    assert all(float((q.transpose(1, 2) @ q - torch.eye(q.shape[-1])).abs().max()) < 1e-4 for q in Qs)
    l0, l1 = np.mean(hist[0]["loss_final"]), np.mean(hist[-1]["loss_final"])
    assert l1 < l0, (l0, l1)
    sel = das_select([{"kind": "mirror", "y": torch.tensor([1, 2, 3])}, {"kind": "natural", "y": torch.tensor([0, 0, 0])}],
                     np.random.default_rng(0).standard_normal((2, len(DAS_AXES), len(KS), 4)))
    assert set(sel["k_star"]) == set(DAS_AXES)
    C = conditions()
    print(f"selftest passed: {len(C)} conditions ({dict(collections.Counter(c['start'] for c in C))}), finite-difference/analytic gradient by k "
          f"{' '.join(fds)}, training loss {l0:.3f} -> {l1:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--out", default="results/explainability/revsi/interchange")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke run on this many pairs, half of them discovery (output under interchange/smoke)")
    ap.add_argument("--check", type=int, default=3, help="pairs whose edited conditions are also run as full-sequence passes")
    ap.add_argument("--strict", action="store_true", help="exit with an error if the checks are off")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rev", default="")
    args = ap.parse_args()
    selftest() if args.selftest else run(args)


if __name__ == "__main__":
    main()
