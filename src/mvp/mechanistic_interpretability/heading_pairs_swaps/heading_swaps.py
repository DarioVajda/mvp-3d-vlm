"""Observer-heading edits on ReVSI-32 relative direction (GPU, one process per checkpoint). A follow-up to the mirror
study (interchange, das_method): the subspaces, their ranks and their layers are the ones frozen there on the
discovery rooms; nothing is fitted or selected here. Reads the item list of construct_heading_pairs (select/items.json).

Terms
  heading pair  two questions about one video with the same anchor and target and two facing objects (members 0 and 1);
                both show the same option list. Recipient: the member whose pass is edited; source: the other member,
                on the same video and with the same fusion setting.
  video         original, or reflected (every frame flipped left-right)
  fusion        on (the checkpoint as trained), or off (SpaceTime-VLM only: the geometry is not set, so no fusion update
                is applied; the LoRA weights stay)
  locations     sets of question tokens (first token of the question .. "?"), from the name spans:
                  shared   everything before the facing name ("If I am standing by the <anchor> and facing the"): the
                           same tokens after the same video in both members of a heading pair, so the same states
                  anchor   the anchor name (inside shared)
                  facing   the facing name
                  between  the tokens between the facing and the target name (", is the")
                  target   the target name
                  post     the tokens after the target name (" to my front-left, ... or back-right?")
                  rest     the question without the three names
                  joint    all question tokens (the question site of das_method)
  option lines  the 20 tokens of the four option lines (the options site of das_method)
  edit          at the residual state after one decoder layer, at a location of the recipient's pass, with the source's
                states h_s at the same positions:  h_r + Q Q^T (h_s - h_r)
                  whole     Q Q^T = identity: the state is replaced
                  das       Q = the frozen left/right subspace of the site (das/k*/final of das_method)
                  rand0..2  random subspaces of the same rank;  pca: the top k* principal components (discovery)
                  identity  the source is the recipient itself (the logits must not change)
                The question edits act after layer 9 (the frozen subspace exists for SpaceTime-VLM only; LoRA only gets
                the whole-state edits as a description). The option-line edits act after the site layer of each model
                (13 SpaceTime-VLM, 12 LoRA only); the source lines are at the same positions (both members show one list).
  label shift   s in 1..3: line j shows the letter j + s (mod 4), the direction texts stay on their lines. The source
                states of an option-line edit always come from the printed letters (shift 0).

Stages
  calib    the mirror pairs of das_method (same question, original against mirrored video), all of them, with the
           question edit at every location: which part of the frozen edit carries the transfer in the original contrast.
           Checked against the stored logits of das_method / interchange.
  heading  per pair, fusion and video: the unedited pass of both members (the 184 inputs of the reflection manifest are
           pair x member x video), under the three label shifts too, and every edit in both directions.

Output <out>/calib/<run>/ and <out>/heading/<run>/ (smoke runs under <out>/smoke/):
  conditions.json  names of the conditions (axis C), their site, family, location and shift; frozen bases and hashes
  logits.npy       float32, logits of the four option letters at the last prompt token in the order of QUADS, by the
                   direction text each letter is shown with.  calib [recipient, C, 4];  heading [pair, fusion, video,
                   recipient member, C, 4]  (NaN: not run, e.g. fusion off for LoRA only)
  mass.npy         probability of the four letters in the whole vocabulary, same leading axes
  states_q.npy     heading only, float16 [pair, fusion, video, member, question token (padded with NaN), d]: unedited
                   residual state after layer 9;  states_o.npy [..., 20, d] after the option-site layer
  checks.npy       per recipient (calib) or pair x fusion (heading), names in conditions.json; meta.json; done.npy

  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --run 2B_v10_xa3_qknu_s0 --stage calib heading [--limit 4 --strict]
  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --selftest
"""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import N_LAYERS, N_RAND, PAIR, Session, recipients_json, setup, stack, tiny, torch_ops
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import prompt
from mvp.mechanistic_interpretability.shared.steering import QUADS

OUT = "results/explainability/revsi/heading_v1"
UP = "results/explainability/revsi/upstream"
LQ = 9                                                  # the layer of the question edit (the question site of das_method;
                                                        # main() sets the run's own site layer when its subspace is frozen)
OPT0, OPT_N = 5, 20                                     # the option lines: 20 tokens from qend + 5
WHOLE = -1
FUSIONS, VIDEOS = ("on", "off"), ("original", "reflected")
LOCS_C = ("joint", "shared", "anchor", "facing", "between", "target", "post", "rest")
LOCS_H = ("target", "facing", "post", "shared", "between", "joint")
SHIFTS = (0, 1, 2, 3)
CHK_C = ("repeat_logits", "identity", "base_vs_stored", "das_joint_vs_stored", "whole_joint_vs_stored", "full_base", "full_edit")
CHK_H = ("repeat_states_q", "shared_states_q", "repeat_logits", "identity_q", "identity_o", "shared_whole", "shared_das",
         "full_base", "full_q", "full_o")
TOL = 0.35                                              # logits; repeated bf16 passes of das_method differ by up to 0.2
sha_file = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
option_list = lambda texts, shift=0: [f"{'ABCD'[(j + shift) % 4]}. {t}" for j, t in enumerate(texts)]


def locations(spans, nq):
    """{location: positions relative to the first question token} from the name spans (relative, [lo, hi))."""
    a, f, t = spans["anchor"], spans["facing"], spans["target"]
    assert 0 < a[0] < a[1] < f[0] < f[1] < t[0] < t[1] < nq, (spans, nq)
    r = lambda lo, hi: list(range(lo, hi))
    L = {"anchor": r(*a), "facing": r(*f), "between": r(f[1], t[0]), "target": r(*t), "post": r(t[1], nq), "shared": r(0, f[0]), "joint": r(0, nq)}
    L["rest"] = r(0, a[0]) + r(a[1], f[0]) + L["between"] + L["post"]
    return L


def frozen(run, site, up=UP):
    """The frozen subspaces of a site of das_method: the learned one at k*, the random ones and the principal
    components of the same rank. None when the site was not fitted for the run."""
    d = f"{ROOT}/{up}/{site}/{run}"
    if not os.path.exists(f"{d}/das.json"):
        return None
    k, layer = int(json.load(open(f"{d}/das.json"))["k_star"]), int(json.load(open(f"{d}/meta.json"))["layer"])
    z = np.load(f"{d}/das_bases.npz")
    names = [str(x) for x in z["names"]]
    fam = {"das": f"das/k{k}/final", **{f"rand{r}": f"rand{r}/k{k}" for r in range(N_RAND)}, "pca": f"pca/k{k}"}
    Q = np.stack([z["Q"][names.index(n)] for n in fam.values()]).astype(np.float32)
    assert float(np.abs(Q[:, :, k:]).max(initial=0)) == 0, "the bases are padded with zero columns beyond k"
    G = np.einsum("bdk,bdl->bkl", Q[:, :, :k], Q[:, :, :k])
    assert float(np.abs(G - np.eye(k)).max()) < 1e-3, "the bases are orthonormal"
    return {"k": k, "layer": layer, "families": list(fam), "names": list(fam.values()), "Q": Q, "sha256": sha_file(f"{d}/das_bases.npz")}


def edit_fn(Q, qi, whole, M, Hs):
    """x [B, n, d] -> the edited states: Q [bases, d, K] (zero-padded), qi [B] basis of each row, whole [B] (replace),
    M [B, n] the edited positions, Hs [B, n, d] the source states. Rows without an edit keep x exactly."""
    import torch

    def f(x):
        Qb = Q[qi]
        y = x + torch.einsum("bnk,bdk->bnd", torch.einsum("bnd,bdk->bnk", Hs - x, Qb), Qb)
        return torch.where(M[..., None], torch.where(whole[:, None, None], Hs, y), x)
    return f


def sites_of(jobs, Qs, n, d, dev):
    """The site argument of Hooks for a batch of jobs. An edit of a job: {layer: (basis index or WHOLE, positions
    relative to the pass, source states [len(positions), d])}."""
    import torch
    site = {}
    for layer in sorted({l for j in jobs for l in j.get("edits", {})}):
        E = [j.get("edits", {}).get(layer) for j in jobs]
        lo, hi = min(min(e[1]) for e in E if e), max(max(e[1]) for e in E if e) + 1
        assert 0 <= lo and hi <= n
        M, Hs = torch.zeros(len(jobs), hi - lo, dtype=torch.bool, device=dev), torch.zeros(len(jobs), hi - lo, d, device=dev)
        qi, wh = torch.zeros(len(jobs), dtype=torch.long, device=dev), torch.zeros(len(jobs), dtype=torch.bool, device=dev)
        for r, e in enumerate(E):
            if e:
                p = torch.as_tensor(e[1], device=dev) - lo
                M[r, p], Hs[r, p], qi[r], wh[r] = True, e[2].to(dev, torch.float32), max(e[0], 0), e[0] == WHOLE
        site[layer] = (lo, hi, edit_fn(Qs[layer], qi, wh, M, Hs))
    return site


def run_jobs(mech, cache, jobs, Qs, env=None, batch=96, rec=()):
    """Passes over job["ids"] [n] on the cache row job["b"], with the job's edits. Returns the logits at the last token
    [jobs, vocabulary] and the recorded outputs {key: [jobs, n, d]} (before any edit)."""
    import torch
    Z, G = [], {k: [] for k in rec}
    for i in range(0, len(jobs), batch):
        J = jobs[i:i + batch]
        ids = torch.stack([j["ids"] for j in J])
        z, _, got = mech.run(cache, ids, [{"b": j["b"]} for j in J], rec=rec, env=env, site=sites_of(J, Qs, ids.shape[1], mech.W.shape[0], ids.device))
        Z.append(z)
        for k in rec:
            G[k].append(got[k])
    return torch.cat(Z), {k: torch.cat(v) for k, v in G.items()}


def bases(S, fz, d):
    """{layer: Q [bases, d, K] on the device} for run_jobs; a zero basis where a site has no frozen subspaces."""
    import torch
    return {l: torch.from_numpy(f["Q"]).to(S.dev) if f else torch.zeros(1, d, 1, device=S.dev) for l, f in fz.items()}


def four(z, W_cols):
    """Logits of the four letters in the order of QUADS [n, 4] and the probability of the four letters [n]."""
    import torch
    zz = torch.stack([z[i, c] for i, c in enumerate(W_cols)])
    return zz.cpu().numpy(), torch.stack([z[i].softmax(-1)[c].sum() for i, c in enumerate(W_cols)]).cpu().numpy()


def resume(out, head, shapes):
    """Arrays of a run: loaded when the stored conditions equal head, otherwise new (NaN, done False)."""
    p = f"{out}/conditions.json"
    if os.path.exists(f"{out}/done.npy") and os.path.exists(p) and {k: json.load(open(p)).get(k) for k in head} == head:
        return {k: np.load(f"{out}/{k}.npy") for k in shapes}
    return {k: np.zeros(s, bool) if k == "done" else np.full(s, np.nan, np.float16 if k.startswith("states") else np.float32) for k, s in shapes.items()}


def save(out, A):
    for k, x in A.items():
        np.save(f"{out}/{k}.tmp.npy", x)
        os.replace(f"{out}/{k}.tmp.npy", f"{out}/{k}.npy")


def summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return None if not len(x) else {"median": float(np.median(x)), "max": float(x.max()), "n": int(len(x))}


def calib(args, S):
    """The question edit by location on the mirror pairs (source: the same question on the other video)."""
    import torch
    from mvp.mechanistic_interpretability.datasets.heading_pairs.construct_heading_pairs import name_spans
    t0 = time.time()
    U = setup(args.run, args.prep, args.limit)
    S.rows, S.qrec = U.rows, U.qrec
    fq = frozen(args.run, "question")
    fams = ["whole"] + (fq["families"] if fq else [])
    C = [{"name": "base"}, {"name": "repeat"}, {"name": "q/identity/joint", "family": "identity", "location": "joint"}] + \
        [{"name": f"q/{f}/{loc}", "family": f, "location": loc} for f in fams for loc in LOCS_C]
    names = [c["name"] for c in C]
    ci = {n: k for k, n in enumerate(names)}
    out = f"{ROOT}/{args.out}/{'smoke/' if args.limit else ''}calib/{args.run}"
    os.makedirs(out, exist_ok=True)
    R = len(U.recips)
    head = {"names": names, "recipients": U.recips}
    A = resume(out, head, {"logits": (R, len(C), 4), "mass": (R, len(C)), "checks": (R, len(CHK_C)), "done": (len(U.pairs),)})
    json.dump({**head, "quadrants": QUADS, "conditions": C, "layer": LQ, "checks": CHK_C, "locations": LOCS_C,
               "frozen": fq and {k: fq[k] for k in ("k", "layer", "families", "names", "sha256")}}, open(f"{out}/conditions.json", "w"))
    recipients_json(U, f"{out}/recipients.json")
    assert fq is None or fq["layer"] == LQ
    d = S.W.shape[0]
    Qs = bases(S, {LQ: fq}, d)
    spans_out = {}
    todo = [(pn, p) for pn, p in enumerate(U.pairs) if not A["done"][pn]]
    print(f"calib {args.run}: {len(U.pairs)} mirror pairs ({len(todo)} to run), {len(C)} conditions, question edit after layer {LQ}, "
          f"k* {fq and fq['k']}", flush=True)
    for n, (V, pn, pair) in enumerate(S.videos(todo)):
        I = S.pair_inputs(V, pair)
        ids, v, qend = I["ids"][0], I["v"], I["qend"]
        qs = I["seg"]["seg"]["anchor"][0]
        nq = qend + 1 - qs
        r0 = U.rows[pair[0]]
        sp, clean = name_spans(S.tok, ids.tolist(), r0["prompt"], r0["question"], S.m.inputs.image_token_id)
        assert clean, r0["question"]
        L = locations({k: [x - qs for x in r] for k, r in sp.items()}, nq)
        spans_out[pair[0]] = {k: [x - qs for x in r] for k, r in sp.items()}
        Pq = S.mech.run(V["Pv"], ids[v:qs], PAIR, env=V["env"])[1]
        suf = ids[qs:]
        z, got = run_jobs(S.mech, Pq, [{"b": 0, "ids": suf}, {"b": 1, "ids": suf}], Qs, V["env"], rec=(LQ,))
        H = got[LQ][:, :nq]
        jobs, where = [], []
        for b in (0, 1):
            for c in C[1:]:
                e = {}
                if "family" in c:
                    f, pos = c["family"], L[c["location"]]
                    e = {LQ: (WHOLE if f in ("whole", "identity") else fq["families"].index(f), pos, H[b if f == "identity" else 1 - b][pos])}
                jobs.append({"b": b, "ids": suf, "edits": e})
                where.append((2 * pn + b, ci[c["name"]]))
        ze, _ = run_jobs(S.mech, Pq, jobs, Qs, V["env"], args.batch)
        cols = [I["col"][0]] * len(jobs)
        A["logits"][[2 * pn, 2 * pn + 1], 0], A["mass"][[2 * pn, 2 * pn + 1], 0] = four(z, cols[:2])
        zz, ms = four(ze, cols)
        for (r, c), a, b_ in zip(where, zz, ms):
            A["logits"][r, c], A["mass"][r, c] = a, b_
        for b in (0, 1):
            r = 2 * pn + b
            dz = lambda nm: float(np.abs(A["logits"][r, ci[nm]] - A["logits"][r, 0]).max())
            A["checks"][r, 0], A["checks"][r, 1] = dz("repeat"), dz("q/identity/joint")
        if n < args.check:                                                 # full-sequence passes against the cached ones
            col = torch.tensor(I["col"][0], device=S.dev)
            fam = "das" if fq else "whole"
            for b in (0, 1):
                r, pos = 2 * pn + b, L["target"]
                A["checks"][r, 5] = float(np.abs(S.whole(V, b, I["texts"][0])[0][col].cpu().numpy() - A["logits"][r, 0]).max())
                job = {"edits": {LQ: (WHOLE if fam == "whole" else 0, [qs + p for p in pos], H[1 - b][pos])}}
                zf = S.whole(V, b, I["texts"][0], site=sites_of([job], Qs, len(ids), d, S.dev))[0]
                A["checks"][r, 6] = float(np.abs(zf[col].cpu().numpy() - A["logits"][r, ci[f"q/{fam}/target"]]).max())
        A["done"][pn] = True
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            save(out, A)
            print(f"  pair {n + 1}/{len(todo)} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    # the stored passes of the earlier studies: the same recipients, the same edit over all question tokens
    ref = []
    if fq:
        ref = [(f"{UP}/question/{args.run}", "base", "base", 2), (f"{UP}/question/{args.run}", f"das/k{fq['k']}/mirror", "q/das/joint", 3),
               (f"{UP}/question/{args.run}", "whole/mirror", "q/whole/joint", 4)]
    else:
        ref = [(f"results/explainability/revsi/interchange/{args.run}", "base", "base", 2), (f"results/explainability/revsi/interchange/{args.run}", f"joint/question/L{LQ}", "q/whole/joint", 4)]
    for d_, theirs, mine, k in ref:
        cj = json.load(open(f"{ROOT}/{d_}/conditions.json"))
        if theirs not in cj["names"]:
            continue
        Zr, at = np.load(f"{ROOT}/{d_}/logits.npy"), {r: i for i, r in enumerate(cj["recipients"])}
        for i, r in enumerate(U.recips):
            if r in at and A["done"][i // 2]:
                A["checks"][i, k] = np.abs(Zr[at[r], cj["names"].index(theirs)] - A["logits"][i, ci[mine]]).max()
    save(out, A)
    json.dump(spans_out, open(f"{out}/spans.json", "w"))
    chk = {nm: summary(A["checks"][:, k]) for k, nm in enumerate(CHK_C)}
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/heading_pairs_swaps/heading_swaps.py", "stage": "calib", "run": args.run, "step": args.step, "rev": args.rev, "layer": LQ,
               "pairs": len(U.pairs), "batch": args.batch, "seconds": time.time() - t0, "checks": chk, "tolerance": TOL,
               "gpu": torch.cuda.get_device_name(0)}, open(f"{out}/meta.json", "w"), indent=1)
    print(f"calib {args.run} done {time.time() - t0:.0f}s checks {json.dumps(chk)}", flush=True)
    return all(v is None or v["max"] <= TOL for v in chk.values()) and bool(A["done"].all())


def heading(args, S):
    """The unedited passes and the edits between the two members of every heading pair."""
    import torch
    t0 = time.time()
    I = json.load(open(f"{ROOT}/{args.out}/select/items.json"))
    pairs = I["pairs"]
    if args.limit:                                                         # smoke: the first pairs of two scenes
        sc = sorted({p["scene"] for p in pairs})[:2]
        pairs = [p for s in sc for p in [q for q in pairs if q["scene"] == s][:max(1, args.limit // 2)]]
    fq, fo = frozen(args.run, "question"), frozen(args.run, "options")
    assert fo is not None and (fq is None or fq["layer"] == LQ)
    LO = fo["layer"]
    fusions = FUSIONS if S.m.vggt is not None else FUSIONS[:1]
    qf, of = ["whole"] + (fq["families"] if fq else []), ["whole"] + fo["families"]
    C = [{"name": "base" if not s else f"s{s}/base", "shift": s} for s in SHIFTS] + [{"name": "repeat", "shift": 0}] + \
        [{"name": "q/identity/target", "shift": 0, "site": "question", "family": "identity", "location": "target"},
         {"name": "o/identity", "shift": 0, "site": "options", "family": "identity"}] + \
        [{"name": f"q/{f}/{loc}", "shift": 0, "site": "question", "family": f, "location": loc} for f in qf for loc in LOCS_H] + \
        [{"name": ("" if not s else f"s{s}/") + f"o/{f}", "shift": s, "site": "options", "family": f} for s in SHIFTS for f in of]
    names = [c["name"] for c in C]
    ci = {n: k for k, n in enumerate(names)}
    out = f"{ROOT}/{args.out}/{'smoke/' if args.limit else ''}heading/{args.run}"
    os.makedirs(out, exist_ok=True)
    P, NQ, d = len(pairs), max(p["n_question"] for p in I["pairs"]), S.W.shape[0]
    head = {"names": names, "pairs": [p["pair_id"] for p in pairs], "fusions": list(fusions)}
    lead = (P, len(FUSIONS), 2, 2)
    A = resume(out, head, {"logits": lead + (len(C), 4), "mass": lead + (len(C),), "states_q": lead + (NQ, d), "states_o": lead + (OPT_N, d),
                           "checks": (P, len(FUSIONS), len(CHK_H)), "done": (P, len(FUSIONS))})
    json.dump({**head, "quadrants": QUADS, "conditions": C, "axes": {"logits": ["pair", "fusion", "video", "recipient member", "condition", "quadrant"],
               "states_q": ["pair", "fusion", "video", "member", "question token", "d"], "states_o": ["pair", "fusion", "video", "member", "option-line token", "d"]},
               "fusion": FUSIONS, "video": VIDEOS, "layers": {"question": LQ, "options": LO}, "checks": CHK_H, "locations": LOCS_H,
               "frozen": {s: f and {k: f[k] for k in ("k", "layer", "families", "names", "sha256")} for s, f in (("question", fq), ("options", fo))},
               "items_sha256": sha_file(f"{ROOT}/{args.out}/select/items.json")}, open(f"{out}/conditions.json", "w"))
    Qs = bases(S, {LQ: fq, LO: fo}, d)
    LET = [S.letter_id[a][0] for a in "ABCD"]
    render = lambda V, text: S.m.inputs.text([text], V["grid"], padding_side="left")["input_ids"][0].cuda()
    print(f"heading {args.run}: {P} pairs, fusion {fusions}, {len(C)} conditions, question edit after layer {LQ} (k* {fq and fq['k']}), "
          f"option lines after layer {LO} (k* {fo['k']})", flush=True)
    n_full = 0
    for sc in sorted({p["scene"] for p in pairs}):
        mine = [(pn, p) for pn, p in enumerate(pairs) if p["scene"] == sc]
        for fi, fus in enumerate(fusions):
            if all(A["done"][pn, fi] for pn, _ in mine):
                continue
            V = S.open_video({"video": mine[0][1]["video"], "prompt": prompt(mine[0][1]["members"][0]["question"], mine[0][1]["options"])}, fusion=fus == "on")
            for pn, p in mine:
                v, qs, qend, T = p["v"], p["q0"], p["qend"], p["T"]
                nq, o0 = qend + 1 - qs, qend + OPT0 - qs
                opos = list(range(o0, o0 + OPT_N))
                texts = [[prompt(mb["question"], option_list(p["option_texts"], s)) for s in SHIFTS] for mb in p["members"]]
                ids = [[render(V, t) for t in tm] for tm in texts]
                for m in (0, 1):                                           # the inputs of the selection check, token by token
                    assert texts[m][0] == prompt(p["members"][m]["question"], p["options"]) and V["v"] == v and len(ids[m][0]) == T
                    assert hashlib.sha256(json.dumps(ids[m][0].tolist()).encode()).hexdigest() == p["ids_sha256"][m], (p["pair_id"], m)
                    assert all(len(x) == T and torch.equal(x[:qend + 1], ids[m][0][:qend + 1]) for x in ids[m])
                assert torch.equal(ids[0][0][:v], V["ids"]) and torch.equal(ids[0][0][v:qs], ids[1][0][v:qs])
                L = locations(p["spans"], nq)
                cols = [[LET[(p["option_texts"].index(q) + s) % 4] for q in QUADS] for s in SHIFTS]   # letter of each quadrant under shift s
                Pq = S.mech.run(V["Pv"], ids[0][0][v:qs], PAIR, env=V["env"])[1]
                rec = [{"b": b, "ids": ids[m][0][qs:]} for b in (0, 1) for m in (0, 1)]
                z, got = run_jobs(S.mech, Pq, rec, Qs, V["env"], rec=(LQ, LO))
                Hq, Ho = got[LQ][:, :nq], got[LO][:, o0:o0 + OPT_N]
                at = lambda b, m: 2 * b + m                                 # the row of (video b, member m)
                again = run_jobs(S.mech, Pq, rec, Qs, V["env"], batch=1, rec=(LQ,))[1][LQ][:, :nq]   # the same passes, one row at a time
                scale = float(Hq.pow(2).mean().sqrt())
                A["checks"][pn, fi, 0] = float((Hq - again).abs().max()) / scale
                A["checks"][pn, fi, 1] = max(float((Hq[at(b, 0), L["shared"]] - Hq[at(b, 1), L["shared"]]).abs().max()) for b in (0, 1)) / scale
                zz, ms = four(z, [cols[0]] * 4)
                for b in (0, 1):
                    for m in (0, 1):
                        A["logits"][pn, fi, b, m, 0], A["mass"][pn, fi, b, m, 0] = zz[at(b, m)], ms[at(b, m)]
                        A["states_q"][pn, fi, b, m, :nq], A["states_o"][pn, fi, b, m] = Hq[at(b, m)].cpu().numpy(), Ho[at(b, m)].cpu().numpy()
                jobs, where, jc = [], [], []
                for b in (0, 1):
                    for r in (0, 1):
                        for c in C[1:]:
                            e, f = {}, c.get("family")
                            src = at(b, r if f == "identity" else 1 - r)
                            if c.get("site") == "question":
                                pos = L[c["location"]]
                                e = {LQ: (WHOLE if f in ("whole", "identity") else fq["families"].index(f), pos, Hq[src][pos])}
                            elif c.get("site") == "options":
                                e = {LO: (WHOLE if f in ("whole", "identity") else fo["families"].index(f), opos, Ho[src])}
                            jobs.append({"b": b, "ids": ids[r][c["shift"]][qs:], "edits": e})
                            where.append((b, r, ci[c["name"]]))
                            jc.append(cols[c["shift"]])
                ze, _ = run_jobs(S.mech, Pq, jobs, Qs, V["env"], args.batch)
                zz, ms = four(ze, jc)
                for (b, r, c), a, b_ in zip(where, zz, ms):
                    A["logits"][pn, fi, b, r, c], A["mass"][pn, fi, b, r, c] = a, b_
                Z = A["logits"][pn, fi]
                dz = lambda nm: float(np.abs(Z[:, :, ci[nm]] - Z[:, :, 0]).max())
                A["checks"][pn, fi, 2:6] = dz("repeat"), dz("q/identity/target"), dz("o/identity"), dz("q/whole/shared")
                if fq:
                    A["checks"][pn, fi, 6] = dz("q/das/shared")
                if n_full < args.check * len(fusions) and pn == mine[0][0]:  # full-sequence passes against the cached ones
                    n_full += 1
                    b, r = 0, 0
                    col = torch.tensor(cols[0], device=S.dev)
                    full = lambda site=None: S.whole(V, b, texts[r][0], site=site, fusion=fus == "on")[0][col].cpu().numpy()
                    fam, fmo = ("das" if fq else "whole"), "das"
                    jq = {"edits": {LQ: (WHOLE if fam == "whole" else 0, [qs + x for x in L["target"]], Hq[at(b, 1 - r)][L["target"]])}}
                    jo = {"edits": {LO: (fo["families"].index(fmo), [qs + x for x in opos], Ho[at(b, 1 - r)])}}
                    A["checks"][pn, fi, 7] = float(np.abs(full() - Z[b, r, 0]).max())
                    A["checks"][pn, fi, 8] = float(np.abs(full(sites_of([jq], Qs, T, d, S.dev)) - Z[b, r, ci[f"q/{fam}/target"]]).max())
                    A["checks"][pn, fi, 9] = float(np.abs(full(sites_of([jo], Qs, T, d, S.dev)) - Z[b, r, ci[f"o/{fmo}"]]).max())
                A["done"][pn, fi] = True
            V = None
            save(out, A)
            print(f"  scene {sc} fusion {fus}: {len(mine)} pairs {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    chk = {nm: summary(A["checks"][:, :, k]) for k, nm in enumerate(CHK_H)}
    json.dump({"rule": "see src/mvp/mechanistic_interpretability/heading_pairs_swaps/heading_swaps.py", "stage": "heading", "run": args.run, "step": args.step, "rev": args.rev,
               "pairs": P, "fusions": list(fusions), "batch": args.batch, "seconds": time.time() - t0, "checks": chk, "tolerance": TOL,
               "tolerance_states": "repeat_states_q (one batch against single rows) and shared_states_q (member 0 against member 1 at the shared tokens, one batch): largest absolute difference of the unedited states after the question layer, over their root mean square", "gpu": torch.cuda.get_device_name(0)},
              open(f"{out}/meta.json", "w"), indent=1)
    print(f"heading {args.run} done {time.time() - t0:.0f}s checks {json.dumps(chk)}", flush=True)
    ok = all(v is None or v["max"] <= TOL for k, v in chk.items() if not k.endswith("states_q"))
    return ok and bool(A["done"][:, :len(fusions)].all())


def selftest():
    """run_jobs on the small random model of interchange (CPU, float32): passes with one sequence per row and
    edits at masked positions of two layers, against full-sequence passes with the same edit."""
    import torch
    with torch_ops():
        d, L, vocab, nv, n = 64, 8, 97, 20, 14
        model, W, mech = tiny(d, L, 3, vocab)
        g = torch.Generator().manual_seed(2)
        pre = [torch.randint(0, vocab, (nv,), generator=g) for _ in range(2)]
        suf = [torch.randint(0, vocab, (n,), generator=g)]
        suf.append(suf[0].clone())
        suf[1][5:7] = (suf[0][5:7] + 1) % vocab                            # the two members differ at two tokens ("facing")
        with torch.no_grad():
            Pv = stack(*[model(input_ids=p[None], use_cache=True).past_key_values for p in pre])
        la, lb = 2, 5
        Q = torch.linalg.qr(torch.randn(3, d, 4, generator=g)).Q
        Qs = {la: Q, lb: torch.zeros(1, d, 1)}
        close = lambda a, b, what, tol=2e-4: (float((a - b).abs().max()) <= tol * max(1.0, float(b.abs().max()))) or sys.exit(f"selftest failed: {what}: {float((a - b).abs().max())}")
        differ = lambda a, b, what: float((a - b).abs().max()) > 1e-2 or sys.exit(f"selftest uninformative: {what}")

        def whole(b, m, site=None):
            with mech.hooks.on(site=site), torch.no_grad():
                return model(input_ids=torch.cat([pre[b], suf[m]])[None], use_cache=False).last_hidden_state[0, -1] @ W

        base = [{"b": b, "ids": suf[m]} for b in (0, 1) for m in (0, 1)]
        z0, got = run_jobs(mech, Pv, base, Qs, rec=(la, lb))
        for i, j in enumerate(base):
            close(z0[i], whole(j["b"], i % 2), "unedited pass with one sequence per row")
        differ(z0[0], z0[1], "the two members give the same logits")
        H = got
        close(H[la][0, :5], H[la][1, :5], "states before the differing tokens are shared")
        for b in (0, 1):
            for r in (0, 1):
                me, src = 2 * b + r, 2 * b + 1 - r
                shared, tgt, later = [0, 1, 2, 3, 4], [8, 9], [10, 11, 12]
                jobs = [{"b": b, "ids": suf[r], "edits": {la: (1, tgt, H[la][src][tgt])}},
                        {"b": b, "ids": suf[r], "edits": {la: (WHOLE, tgt, H[la][src][tgt])}},
                        {"b": b, "ids": suf[r], "edits": {lb: (WHOLE, later, H[lb][src][later])}},
                        {"b": b, "ids": suf[r], "edits": {la: (2, [3] + tgt, H[la][src][[3] + tgt]), lb: (WHOLE, later, H[lb][src][later])}},
                        {"b": b, "ids": suf[r], "edits": {la: (1, shared, H[la][src][shared])}},
                        {"b": b, "ids": suf[r], "edits": {la: (WHOLE, tgt, H[la][me][tgt])}},
                        {"b": b, "ids": suf[r]}]
                z = run_jobs(mech, Pv, jobs, Qs, batch=4)[0]
                for i, j in enumerate(jobs[:4]):
                    one = {"edits": {l: (q, [nv + x for x in pos], h) for l, (q, pos, h) in j["edits"].items()}}
                    close(z[i], whole(b, r, sites_of([one], Qs, nv + n, d, z.device)), f"edit {i} against a full pass")
                    differ(z[i], z0[me], f"edit {i}")
                close(z[4], z0[me], "edit of the shared prefix")
                close(z[5], z0[me], "identity edit")
                close(z[6], z0[me], "row without an edit in an edited batch")
        Lc = locations({"anchor": [6, 7], "facing": [10, 11], "target": [14, 16]}, 31)
        assert sorted(Lc["anchor"] + Lc["facing"] + Lc["target"] + Lc["rest"]) == Lc["joint"] and Lc["shared"] == list(range(10))
        assert sorted(Lc["shared"] + Lc["facing"] + Lc["between"] + Lc["target"] + Lc["post"]) == Lc["joint"]
    print("selftest passed: per-row sequences, masked subspace and whole-state edits at two layers, shared-prefix and identity edits")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--stage", nargs="+", default=["calib", "heading"], choices=["calib", "heading"])
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="smoke run on this many pairs (output under <out>/smoke)")
    ap.add_argument("--check", type=int, default=3, help="pairs (heading: scenes) whose passes are also run as full-sequence passes")
    ap.add_argument("--strict", action="store_true", help="exit with an error if the checks are off")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rev", default="")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    global LQ
    fq = frozen(args.run, "question")
    if fq:                       # the question edit acts at the run's own question-site layer (9 for SpaceTime-VLM)
        LQ = fq["layer"]
    S = Session(args.run, args.step, None, None)
    assert len(S.layers) == N_LAYERS
    ok = [{"calib": calib, "heading": heading}[st](args, S) for st in args.stage]
    if args.strict and not all(ok):
        sys.exit(f"checks off or incomplete: {dict(zip(args.stage, ok))}")


if __name__ == "__main__":
    main()
