"""Interventions on the ReVSI-32 relative-direction prompts at the frozen end-of-question site (a follow-up to the
two-site readout test; the site is the one frozen by question_states --select from discovery rooms only).

Terms
  recipient    a four-option toward prompt (kind "direction"), original or mirrored video; 636 per run
  quadrant     front-left, front-right, back-left, back-right; every logit array is stored in this order (QUADS)
  qend, preopt, t   the "?" ending the question, the newline after "Options:", the last prompt position
  site         res@L at qend, L and the family frozen in question_selection.json ("site"; primary)
  comparison   res@L' at preopt ("comparison" of the same file)
  final        mix@15 at t, the second site of the original two-site test (directions.npz, L15_attn_t)
  scan<l>      res@l at qend for l in SCAN_LAYERS: discovery recipients only, descriptive
  u_LR, u_FB   unit directions at a site, fitted on discovery direction prompts only: "dom", the difference of the class
               means (right - left, front - back), and "logistic", the readout direction of question_states --confirm
  m            mean state of the discovery direction prompts at the site; p_ax(h) = (h - m) . u_ax
  g_ax         class gap on discovery: mean p_ax of the positive class minus mean p_ax of the negative class

Edits of the state h at one position of one layer output (float32, written back in the model's dtype)
  steer     h' = h + alpha g_ax u_ax, alpha in ALPHAS (positive: towards right / front)
  ctrl      h' = h + alpha g_ax v, v a unit control direction (same shift norm as the dom steer of that axis):
            "perm": dom direction of permuted labels (question_states's rule: labels permuted across the original
            prompts of discovery, the mirrored prompt keeping the rule of its pair), "cov": v = Xc' z / sqrt(n),
            z standard normal, i.e. a random direction with the covariance of the discovery states; N_CTRL each
  transfer  the projections on the named axes are set to those of a source prompt s (from its saved state):
            h' = h + U' G^-1 (p(s) - p(h)), U the rows u_ax, G = U U'; "full": h' = saved state of s
            source "mirror": the same question on the mirrored video (side exchanged, front/back kept);
            source "natural": K_NAT prompts of the diagonally opposite quadrant, original videos, other rooms of the
            same partition, prompts that all four runs answer correctly first (seeded by question id; same for all runs)
  remove    the projections are set to 0 (the discovery mean, "mean") or to the midpoint of the class means ("mid")
Option orders: order 0 is the printed one; in order k the option texts are shifted cyclically by k letters, so that every
quadrant sits at every letter once. A subset of the conditions is repeated in orders 1..3.

Forward passes. Per recipient one pass over the tokens before qend with the model as evaluated (geometry of the video
on), keeping the cache; every condition is then a pass over the tokens from qend to t on a copy of that cache, the edit
applied by a forward hook. No fusion happens in the second pass (it acts on visual tokens only; text queries are off in
these checkpoints). Checks stored per recipient: the unedited cached pass against the stored full pass of
states (letter logits, pick) and the state at the three main sites against the saved one; for the first --check
recipients three edited conditions are also run as full-sequence passes.

Output results/explainability/revsi/steer/<run>/: logits.npy float32 [recipients, conditions, 4] (letter logit of each quadrant, NaN
where a condition does not apply), mass.npy [recipients, conditions] (probability of the four letters under the full
vocabulary), checks.npy, conditions.json, recipients.json, meta.json.

  python -m mvp.mechanistic_interpretability.shared.steering --run 2B_v10_xa3_qknu_s0 [--limit 6 --strict]
"""
import argparse, collections, copy, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import ROT180, letters, prompt
from mvp.mechanistic_interpretability.shared.question_states import BASE, load
from mvp.mechanistic_interpretability.shared.readouts import AXES, RUNS, SEED
from mvp.mechanistic_interpretability.shared.states import FRAMES, SOFT, plan

QUADS = ("front-left", "front-right", "back-left", "back-right")
ALPHAS = (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0)
SCAN_LAYERS, SCAN_ALPHAS = (3, 7, 11, 15, 19, 22), (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)
K_NAT, N_CTRL, ORDERS = 3, 5, 4
METHODS = ("dom", "logistic")
SETS = {"LR": ("LR",), "FB": ("FB",), "both": ("LR", "FB")}
CHECKED = ("site/steer/LR/dom/+2", "comparison/mirror/dom/LR", "final/steer/LR/dom/+2")
unit = lambda v: v / np.linalg.norm(v)


def site_specs(run):
    """{site: hook key, position in the pass from qend, state file and index, saved directions}."""
    sel = json.load(open(f"{BASE}/readouts/{run}/question_selection.json"))
    assert sel["site"]["family"] == "qend" and sel["comparison"]["family"] == "preopt", sel
    L, Lc = sel["site"]["layer"], sel["comparison"]["layer"]
    S = {"site": {"key": f"res{L}", "pos": 0, "file": "res_qend", "index": L, "npz": "question_directions", "prefix": "site"},
         "comparison": {"key": f"res{Lc}", "pos": 4, "file": "res_preopt", "index": Lc, "npz": "question_directions", "prefix": "comparison"},
         "final": {"key": "mix15", "pos": -1, "file": "mix_last", "index": SOFT.index(15), "npz": "directions", "prefix": "L15_attn_t"}}
    for l in SCAN_LAYERS:
        if l != L:
            S[f"scan{l}"] = {"key": f"res{l}", "pos": 0, "file": "res_qend", "index": l, "npz": None}
    return S


def fit(run, D, spec):
    """States X [rows, d] at a site and its directions: u, the projection p of every row, g and the class midpoint."""
    X = np.load(f"{BASE}/states/{run}/{spec['file']}.npy", mmap_mode="r")[spec["index"]].astype(np.float32)
    tr = D["train"]
    m = X[tr].mean(0)
    F = {"X": X, "m": m, "u": {}, "p": {}, "g": {}, "mid": {}, "cos_saved_dom": {}}
    z = np.load(f"{BASE}/readouts/{run}/{spec['npz']}.npz") if spec["npz"] else None
    for ax in AXES:
        y = D["lab"][ax]
        us = {"dom": unit(X[tr & (y == 1)].mean(0) - X[tr & (y == 0)].mean(0))}
        if z is not None:
            F["cos_saved_dom"][ax] = float(unit(z[f"{spec['prefix']}/{ax}/dom/u"].astype(np.float64)) @ us["dom"])
            assert F["cos_saved_dom"][ax] > 0.999, (spec, ax, F["cos_saved_dom"][ax])
            us["logistic"] = unit(z[f"{spec['prefix']}/{ax}/logistic/u"].astype(np.float32))
        for meth, u in us.items():
            p = (X - m) @ u
            m1, m0 = float(p[tr & (y == 1)].mean()), float(p[tr & (y == 0)].mean())
            assert m1 > m0, (spec, ax, meth)
            F["u"][ax, meth], F["p"][ax, meth], F["g"][ax, meth], F["mid"][ax, meth] = u.astype(np.float32), p, m1 - m0, 0.5 * (m1 + m0)
    return F


def controls(D, F):
    """Control directions at the primary site: {("perm", ax): [N_CTRL unit vectors], ("cov", ax): the same N_CTRL for both axes}."""
    rng = np.random.default_rng(SEED)
    tr = np.where(D["train"])[0]
    orig = np.array([j for j in tr if D["cond"][j] == "original"])
    mir = {int(D["qid"][j]): j for j in tr if D["cond"][j] == "mirrored"}
    X, out = F["X"], {}
    for ax in AXES:
        y, out["perm", ax] = D["lab"][ax], []
        for _ in range(N_CTRL):
            yp = y.copy()
            for j, k in zip(orig, orig[rng.permutation(len(orig))]):
                yp[j] = y[k]
                yp[mir[int(D["qid"][j])]] = 1 - y[k] if ax == "LR" else y[k]
            out["perm", ax].append(unit(X[tr][yp[tr] == 1].mean(0) - X[tr][yp[tr] == 0].mean(0)).astype(np.float32))
    Xc = X[tr] - F["m"]
    cov = [unit(Xc.T @ rng.standard_normal(len(tr)) / np.sqrt(len(tr))).astype(np.float32) for _ in range(N_CTRL)]
    for ax in AXES:
        out["cov", ax] = cov
    return out


def sources(Ds):
    """{recipient row: {"mirror": [row], "natural": [rows]}}; the same for every run."""
    D = Ds[RUNS[0]]
    assert all((Ds[r]["qid"] == D["qid"]).all() and (Ds[r]["cond"] == D["cond"]).all() for r in RUNS)
    joint = np.all([Ds[r]["correct"] for r in RUNS], 0)
    quad = np.array([f"{r['front_back']}-{r['side']}" for r in D["recs"]])
    by = {(int(q), c): j for j, (q, c, k) in enumerate(zip(D["qid"], D["cond"], D["kind"])) if k == "direction"}
    orig = D["direction"] & (D["cond"] == "original")
    out = {}
    for (q, c), i in by.items():
        out[i] = {"mirror": [by[q, "mirrored" if c == "original" else "original"]], "natural": []}
        if c != "original":
            continue
        cand = np.where(orig & (quad == ROT180[quad[i]]) & (D["part"] == D["part"][i]) & (D["room"] != D["room"][i]))[0]
        rng = np.random.default_rng([SEED, q])
        pick = list(rng.permutation(cand[joint[cand]])[:K_NAT])
        pick += list(rng.permutation(cand[~joint[cand]])[:K_NAT - len(pick)])
        out[i]["natural"] = [int(j) for j in pick]
        out[i]["natural_all_correct"] = [bool(joint[j]) for j in pick]
    return out


def conditions(specs):
    """The condition list (the same for every run except the scan layers). scope: all recipients, those on original
    videos (natural sources) or those of discovery rooms (layer scan)."""
    C = []

    def add(order, name, **k):
        C.append({"name": (f"o{order}/" if order else "") + name, "order": order, "scope": k.pop("scope", "all"), **k})

    def block(order, site, meths, alphas, natural, removal):
        for meth in meths:
            for ax in AXES:
                for a in alphas:
                    add(order, f"{site}/steer/{ax}/{meth}/{a:+g}", kind="steer", site=site, ax=ax, meth=meth, alpha=a)
            for src, ks in (("mirror", [0]), ("natural", natural)):
                for k in ks:
                    tag = "mirror" if src == "mirror" else f"natural{k}"
                    for s, axes in SETS.items():
                        add(order, f"{site}/{tag}/{meth}/{s}", kind="transfer", site=site, source=src, k=k, axes=axes, meth=meth,
                            scope="original" if src == "natural" else "all")
            for target in removal:
                for s, axes in SETS.items():
                    add(order, f"{site}/remove_{target}/{meth}/{s}", kind="remove", site=site, axes=axes, meth=meth, target=target)
        for src, ks in (("mirror", [0]), ("natural", natural)):
            for k in ks:
                tag = "mirror" if src == "mirror" else f"natural{k}"
                add(order, f"{site}/{tag}/full", kind="replace", site=site, source=src, k=k, scope="original" if src == "natural" else "all")

    add(0, "base", kind="base")
    block(0, "site", METHODS, ALPHAS, range(K_NAT), ("mean", "mid"))
    for fam in ("perm", "cov"):
        for ax in AXES:
            for i in range(N_CTRL):
                for a in ALPHAS:
                    add(0, f"site/{fam}{i}/{ax}/{a:+g}", kind="ctrl", site="site", family=fam, i=i, ax=ax, alpha=a)
    block(0, "comparison", ("dom",), ALPHAS, [], ("mean",))
    block(0, "final", ("dom",), ALPHAS, [], ("mean",))
    for s in specs:
        if s.startswith("scan"):
            for ax in AXES:
                for a in SCAN_ALPHAS:
                    add(0, f"{s}/steer/{ax}/dom/{a:+g}", kind="steer", site=s, ax=ax, meth="dom", alpha=a, scope="discovery")
    for o in range(1, ORDERS):
        add(o, "base", kind="base")
        block(o, "site", ("dom",), ALPHAS, [0], ())
    assert len({c["name"] for c in C}) == len(C)
    return C


def orders(options):
    """The ORDERS option lists: in order k the letter j carries the text of the printed option j + k (mod 4)."""
    assert [o.split(".", 1)[0] for o in options] == list("ABCD"), options
    text = [o.split(".", 1)[1] for o in options]
    return [[f"{a}.{text[(j + k) % len(text)]}" for j, a in enumerate("ABCD")] for k in range(ORDERS)]


class Edits:
    """Forward hooks that edit single positions of module outputs: ops {hook key: [(row, position, mode, payload)]}; and
    read them before the edit for the checks: want {hook key: [positions]} of row 0 -> got[key, position]."""

    def __init__(self, modules):
        self.ops, self.want, self.got = {}, {}, {}
        self.handles = [mod.register_forward_hook(self._hook(k)) for k, mod in modules.items()]

    def _hook(self, key):
        def hook(module, args, out):
            ops, want = self.ops.get(key, ()), self.want.get(key, ())
            if not ops and not want:
                return None
            h = out[0] if isinstance(out, tuple) else out
            for pos in want:
                self.got[key, pos] = h[0, pos].float().clone()
            for b, pos, mode, P in ops:
                x = h[b, pos].float()
                if mode == "add":
                    x = x + P
                elif mode == "set":
                    U, Ginv, m, target = P
                    x = x + ((target - U @ (x - m)) @ Ginv) @ U
                else:
                    x = P
                h[b, pos] = x.to(h.dtype)
            return None
        return hook


class Site:
    """A site's tensors on the GPU."""

    def __init__(self, spec, F, dev):
        import torch
        self.torch, self.key, self.pos, self.F, self.dev = torch, spec["key"], spec["pos"], F, dev
        self.m = torch.from_numpy(F["m"]).to(dev)
        self.u = {k: torch.from_numpy(v).to(dev) for k, v in F["u"].items()}
        self._U = {}

    def U(self, axes, meth):
        if (axes, meth) not in self._U:
            U = self.torch.stack([self.u[a, meth] for a in axes])
            self._U[axes, meth] = (U, self.torch.linalg.inv(U @ U.T))
        return self._U[axes, meth]

    def state(self, row):
        return self.torch.from_numpy(self.F["X"][row]).to(self.dev)


def run(args):
    import torch
    from PIL import Image
    from mvp.fusion.inputs import uniform_frames
    from mvp.fusion.model import FusionVL
    t0 = time.time()
    Ds = {r: load(r) for r in RUNS}
    D = Ds[args.run]
    rows = plan(args.prep)
    assert len(rows) == len(D["recs"]) and all(a["id"] == b["id"] and a["condition"] == b["condition"] for a, b in zip(rows, D["recs"]))
    qrec = {r["row"]: r for r in map(json.loads, open(f"{BASE}/states/{args.run}/records_question.jsonl"))}
    specs = site_specs(args.run)
    Fs = {s: fit(args.run, D, spec) for s, spec in specs.items()}
    ctrl = controls(D, Fs["site"])
    src = sources(Ds)
    C = conditions(specs)
    names = [c["name"] for c in C]
    recips = sorted(src)                                                   # rows of the direction prompts, grouped by video and condition
    if args.limit:
        h = args.limit // 2
        recips = sorted([i for i in recips if D["cond"][i] == "mirrored"][:h] + [i for i in recips if D["cond"][i] == "original"][:args.limit - h])
    out = f"{ROOT}/{args.out}/{'smoke/' if args.limit else ''}{args.run}"
    os.makedirs(out, exist_ok=True)
    R, NC = len(recips), len(C)
    head = {"names": names, "recipients": [int(i) for i in recips]}
    if os.path.exists(f"{out}/done.npy") and os.path.exists(f"{out}/conditions.json") and \
            {k: json.load(open(f"{out}/conditions.json"))[k] for k in head} == head:
        A = {k: np.load(f"{out}/{k}.npy") for k in ("logits", "mass", "checks", "done")}
    else:
        A = {"logits": np.full((R, NC, 4), np.nan, np.float32), "mass": np.full((R, NC), np.nan, np.float32),
             "checks": np.full((R, 7), np.nan, np.float32), "done": np.zeros(R, bool)}
    json.dump({**head, "quadrants": QUADS, "conditions": C}, open(f"{out}/conditions.json", "w"))
    json.dump([{"row": int(i), "id": int(D["qid"][i]), "condition": str(D["cond"][i]), "partition": str(D["part"][i]), "room": str(D["room"][i]),
                "dataset": str(D["dataset"][i]), "quadrant": f"{D['recs'][i]['front_back']}-{D['recs'][i]['side']}",
                "correct": {r: bool(Ds[r]["correct"][i]) for r in RUNS}, **src[i]} for i in recips], open(f"{out}/recipients.json", "w"))

    def save():
        for k, v in A.items():
            np.save(f"{out}/{k}.tmp.npy", v)
            os.replace(f"{out}/{k}.tmp.npy", f"{out}/{k}.npy")

    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False).cuda().eval().requires_grad_(False)
    assert not getattr(m, "text_queries", False), "text queries would add a fusion term at the text tokens of the second pass"
    tok = m.processor.tokenizer
    letter_id = {a: tok(a, add_special_tokens=False).input_ids for a in "ABCD"}
    assert all(len(v) == 1 for v in letter_id.values()), letter_id
    layers = m.qwen.model.language_model.layers
    assert layers[15].block_type == "full_attention"
    modules = {k: layers[15].self_attn if k == "mix15" else layers[int(k[3:])] for k in sorted({s["key"] for s in specs.values()})}
    edits = Edits(modules)
    W = m.qwen.lm_head.weight.float().T.contiguous()
    dev = W.device
    G = {s: Site(specs[s], Fs[s], dev) for s in specs}
    ctrl_t = {k: [torch.from_numpy(v).to(dev) for v in vs] for k, vs in ctrl.items()}
    want = collections.defaultdict(list)
    for s in ("site", "comparison", "final"):
        want[G[s].key].append(G[s].pos)
    print(f"{args.run}: arm {m.arm}, {torch.cuda.get_device_name(0)}, sites " + ", ".join(f"{s} {v['key']}@{v['pos']}" for s, v in specs.items())
          + f"; {R} recipients, {NC} conditions, {int(A['done'].sum())} done, loaded in {time.time() - t0:.0f}s", flush=True)

    def make_op(c, i):
        """(hook key, position, mode, payload) of condition c for recipient row i; (): no edit; None: does not apply."""
        if (c["scope"] == "original" and D["cond"][i] != "original") or (c["scope"] == "discovery" and D["part"][i] != "discovery"):
            return None
        if c["kind"] == "base":
            return ()
        s = G[c["site"]]
        F = s.F
        if c["kind"] == "steer":
            return (s.key, s.pos, "add", c["alpha"] * F["g"][c["ax"], c["meth"]] * s.u[c["ax"], c["meth"]])
        if c["kind"] == "ctrl":
            return (s.key, s.pos, "add", c["alpha"] * F["g"][c["ax"], "dom"] * ctrl_t[c["family"], c["ax"]][c["i"]])
        if c["kind"] == "remove":
            target = torch.tensor([0.0 if c["target"] == "mean" else F["mid"][a, c["meth"]] for a in c["axes"]], device=dev)
            return (s.key, s.pos, "set", (*s.U(tuple(c["axes"]), c["meth"]), s.m, target))
        js = src[i][c["source"]]
        if c["k"] >= len(js):
            return None
        if c["kind"] == "replace":
            return (s.key, s.pos, "replace", s.state(js[c["k"]]))
        target = torch.tensor([float(F["p"][a, c["meth"]][js[c["k"]]]) for a in c["axes"]], device=dev)
        return (s.key, s.pos, "set", (*s.U(tuple(c["axes"]), c["meth"]), s.m, target))

    def cached(cache, suf, ops, want=None):
        """Full-vocabulary float32 logits at t of len(ops) edited passes over the tokens from qend on, on copies of the cache."""
        B = len(ops)
        c = copy.deepcopy(cache)                                           # the linear-attention states are updated in place
        c.reorder_cache(torch.zeros(B, dtype=torch.long, device=dev))
        edits.ops = collections.defaultdict(list)
        for b, op in enumerate(ops):
            if op:
                edits.ops[op[0]].append((b, *op[1:]))
        edits.want, edits.got = want or {}, {}
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(input_ids=suf.expand(B, -1), past_key_values=c, use_cache=True).last_hidden_state
        finally:
            edits.ops, edits.want = {}, {}
        return hs[:, -1].float() @ W

    def whole(inp, geo, ops):
        """The same for one full-sequence pass with the geometry on (the checks)."""
        edits.ops, m._geo = ops, geo
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
        finally:
            edits.ops, m._geo = {}, None
        return hs[0, -1].float() @ W

    key, vis_in, t1, n_new = None, None, time.time(), 0
    for n, i in enumerate(recips):
        if A["done"][n]:
            continue
        r, q = rows[i], qrec[i]
        if (r["video"], r["condition"]) != key:
            key = (r["video"], r["condition"])
            frames, _ = uniform_frames(r["video"], FRAMES)
            assert len(frames) == FRAMES, (r["video"], len(frames))
            if r["condition"] == "mirrored":
                frames = [f.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for f in frames]
            vis_in = m.inputs.visual(frames)
        opts = orders(r["options"])
        texts = [prompt(r["question"], o) for o in opts]
        assert texts[0] == r["prompt"] and all(set(letters(o).values()) == set(QUADS) for o in opts)
        grid = vis_in["image_grid_thw"]
        batch = {k: v.cuda() for k, v in {**vis_in, **m.inputs.text([texts[0]], grid, padding_side="left")}.items()}
        ids = [batch["input_ids"][0]] + [m.inputs.text([t], grid, padding_side="left")["input_ids"][0].cuda() for t in texts[1:]]
        qend = q["qend"]
        assert len(ids[0]) == q["n_tokens"] and q["preopt"] - qend == 4 and tok.decode([int(ids[0][qend])]) == "?", (i, q)
        assert all(torch.equal(x[:qend + 5], ids[0][:qend + 5]) for x in ids)
        col = [[letter_id[{v: a for a, v in letters(o).items()}[qd]][0] for qd in QUADS] for o in opts]
        inp = m.llm_inputs(batch)
        pre = {**inp, **{k: inp[k][:, :qend] for k in ("input_ids", "attention_mask", "mm_token_type_ids")}}
        m._geo = None
        if m.vggt is not None:
            m.set_geometry(batch)
        geo = m._geo
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                cache = m.qwen.model(**pre, use_cache=True).past_key_values
        finally:
            m._geo = None
        todo = collections.defaultdict(list)
        for ci, c in enumerate(C):
            op = make_op(c, i)
            if op is not None:
                todo[c["order"]].append((ci, op))
        assert todo[0][0][0] == 0 and names[0] == "base"
        got = None
        for o in sorted(todo):
            suf = ids[o][qend:].unsqueeze(0)
            for a in range(0, len(todo[o]), args.batch):
                chunk = todo[o][a:a + args.batch]
                full = cached(cache, suf, [op for _, op in chunk], want if got is None else None)
                got = edits.got if got is None else got
                idx = [ci for ci, _ in chunk]
                A["logits"][n, idx] = full[:, col[o]].cpu().numpy()
                A["mass"][n, idx] = torch.softmax(full, -1)[:, col[o]].sum(-1).cpu().numpy()
        del cache
        l2a = {v: a for a, v in letters(opts[0]).items()}
        stored = np.array([q["logits"][l2a[qd]] for qd in QUADS], np.float32)
        base = A["logits"][n, 0]
        A["checks"][n, 0] = np.abs(base - stored).max()
        A["checks"][n, 1] = float(base.argmax() == stored.argmax())
        for k, s in enumerate(("site", "comparison", "final")):
            x = G[s].state(i)
            A["checks"][n, 2 + k] = ((got[G[s].key, G[s].pos] - x).norm() / x.norm()).item()
        if n < args.check:
            worst = 0.0
            for name in CHECKED:
                ci = names.index(name)
                k_, pos, mode, P = make_op(C[ci], i)
                z = whole(inp, geo, {k_: [(0, qend + pos if pos >= 0 else -1, mode, P)]})[col[0]].cpu().numpy()
                worst = max(worst, float(np.abs(z - A["logits"][n, ci]).max()))
            A["checks"][n, 5] = worst
            A["checks"][n, 6] = float(np.abs(whole(inp, geo, {})[col[0]].cpu().numpy() - stored).max())
            print(f"  row {i} {r['condition']}: cached base vs stored {A['checks'][n, 0]:.3f} (same pick {int(A['checks'][n, 1])}), states rel "
                  + " ".join(f"{v:.4f}" for v in A["checks"][n, 2:5]) + f", edited full vs cached {worst:.3f}, full base vs stored {A['checks'][n, 6]:.3f}", flush=True)
        A["done"][n] = True
        n_new += 1
        if n_new % 20 == 0 or n == R - 1:
            save()
            dt = (time.time() - t1) / n_new
            print(f"  [{int(A['done'].sum())}/{R}] {dt:.2f}s per recipient, {(R - A['done'].sum()) * dt / 60:.0f} min left, "
                  f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GB", flush=True)
    save()
    ck = A["checks"]
    summary = {"cached_base_vs_stored_max_abs": {"median": float(np.nanmedian(ck[:, 0])), "max": float(np.nanmax(ck[:, 0]))},
               "cached_base_same_pick": float(np.nanmean(ck[:, 1])),
               "state_rel_diff_median": {s: float(np.nanmedian(ck[:, 2 + k])) for k, s in enumerate(("site", "comparison", "final"))},
               "state_rel_diff_max": {s: float(np.nanmax(ck[:, 2 + k])) for k, s in enumerate(("site", "comparison", "final"))},
               "edited_full_vs_cached_max_abs": float(np.nanmax(ck[:, 5])) if np.isfinite(ck[:, 5]).any() else None,
               "full_base_vs_stored_max_abs": float(np.nanmax(ck[:, 6])) if np.isfinite(ck[:, 6]).any() else None}
    cos = lambda a, b: float(a @ b)
    S = Fs["site"]
    meta = {"rule": "see src/mvp/mechanistic_interpretability/shared/steering.py", "run": args.run, "step": args.step, "rev": args.rev, "batch": args.batch,
            "recipients": R, "conditions": NC, "sites": specs, "seconds": time.time() - t0, "checks": summary,
            "gap": {s: {f"{ax}/{meth}": F["g"][ax, meth] for ax, meth in F["g"]} for s, F in Fs.items()},
            "cos_saved_dom": {s: F["cos_saved_dom"] for s, F in Fs.items()},
            "cos": {"site LR.FB dom": cos(S["u"]["LR", "dom"], S["u"]["FB", "dom"]), "site LR.FB logistic": cos(S["u"]["LR", "logistic"], S["u"]["FB", "logistic"]),
                    **{f"site dom.logistic {ax}": cos(S["u"][ax, "dom"], S["u"][ax, "logistic"]) for ax in AXES},
                    **{f"{fam} vs dom {ax}": [cos(v, S["u"][ax, "dom"]) for v in ctrl[fam, ax]] for fam in ("perm", "cov") for ax in AXES}},
            "natural_sources": {"per_recipient": dict(collections.Counter(len(v["natural"]) for v in src.values() if "natural_all_correct" in v)),
                                "all_correct_share": float(np.mean([x for v in src.values() for x in v.get("natural_all_correct", [])]))}}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)
    print(f"done {time.time() - t0:.0f}s -> {out}", flush=True)
    if args.strict:
        bad = summary["cached_base_vs_stored_max_abs"]["median"] > 0.5 or max(summary["state_rel_diff_median"].values()) > 0.1 \
            or (summary["edited_full_vs_cached_max_abs"] or 0) > 1.0 or (summary["full_base_vs_stored_max_abs"] or 0) > 0.05
        if bad:
            print("checks failed", flush=True)
            sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--out", default="results/explainability/revsi/steer")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="smoke run on this many recipients (output under steer/smoke)")
    ap.add_argument("--check", type=int, default=3, help="recipients whose edited conditions are also run as full-sequence passes")
    ap.add_argument("--strict", action="store_true", help="exit with an error if the checks are off")
    ap.add_argument("--rev", default="")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
