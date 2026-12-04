"""J-lens readout at the sites the on/off patching study (patch_tokens.py, on2off) found sufficient. No training.

patch_tokens.py showed where the effect of the geometry on the answer sits (share of the margin gap recovered by copying
the geometry-on states into the fusion-off run): the visual tokens V at layers 3-5, the post-video text T from layer 11,
the answer position t from layer 15. This script reads those hidden states through the J-lens (jspace.py, the estimator
of transformer-circuits.pub/2026/workspace), for the same 211 questions and the same two runs:

  h_on   geometry on (VGGT update added after layers 0-2)
  h_off  fusion off (m._geo None)
  d      h_on - h_off, what the geometry changed in that state

At every layer in LAYERS and for each of three vectors (h_on, h_off, d):
  per T position   option margins under the J-lens and the logit lens (below)
  groups           the same margins and the top tokens of the group mean: V, question, options, tail, T, t
  jspace           sparse nonnegative decomposition (k = 25) of d, mean over T and at t, over the rows of W_U J_l

Option margins (the answer read from a state), for the correct option against the others:
  letter   z(gt letter) - logsumexp z(other letters); a letter's score is the max over "A" and " A"
  word     the same over the options' words: an option's score is the mean over its words ("front-left": front, left)
           of the max over the single-token forms (w, " w", W, " W")

  python -m mvp.mechanistic_interpretability.activation_patching.jspace_at_patch_sites --run 2B_v10_xa3_qknu_s0
"""
import argparse, json, os, time

import numpy as np
import torch

from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.explain.jspace import jspace as JS
from mvp.explain.objwords.objwords import targets
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import position_sets, sample
from mvp.fusion.inputs import uniform_frames

LAYERS = [3, 7, 11, 15, 19]
GROUPS = ["V", "question", "options", "tail", "T", "last"]
r3 = lambda x: round(float(x), 3)


def option_tokens(tok, doc):
    """{option letter: (letter token ids, [token ids per word])}; a word without a single-token form is left out."""
    single = lambda forms: sorted({ids[0] for ids in (tok(f, add_special_tokens=False).input_ids for f in forms) if len(ids) == 1})
    out = {}
    for o in doc["options"]:
        letter, text = o.strip()[0], o.strip()[2:].strip()
        words = [single([w, " " + w, w.capitalize(), " " + w.capitalize()]) for w in text.lower().split("-")]
        out[letter] = (single([letter, " " + letter]), [w for w in words if w])
    return out


def margins(lg, opts, gt):
    """lg [N, vocab] -> (letter margin [N], word margin [N] or None)."""
    let = torch.stack([lg[:, ids].max(1).values for ids, _ in opts.values()], 1)
    words = None
    if all(ws for _, ws in opts.values()):
        words = torch.stack([torch.stack([lg[:, w].max(1).values for w in ws], 1).mean(1) for _, ws in opts.values()], 1)
    k = list(opts).index(gt)
    other = [i for i in range(len(opts)) if i != k]
    mg = lambda s: s[:, k] - torch.logsumexp(s[:, other], 1)
    return mg(let), (mg(words) if words is not None else None)


@torch.no_grad()
def run(m, inp, batch, geo_on):
    layers = m.qwen.model.language_model.layers
    m._geo = None
    if geo_on:
        m.set_geometry(batch)
    with JS.Rec(layers, LAYERS) as rec, JS.AC():
        hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
    m._geo = None
    return {l: rec.act[l][0].float() for l in LAYERS}, hs[0, -1].float() @ m.qwen.lm_head.weight.float().T


@torch.no_grad()
def readout(R, lens, doc, m, vis_in, fout):
    tok = R.tok
    text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
    batch = {k: v.cuda() for k, v in {**vis_in, **text}.items()}
    ids = batch["input_ids"][0].tolist()
    S = position_sets(tok, ids, doc, m.inputs.image_token_id)
    inp = m.llm_inputs(batch)
    on, lg_on = run(m, inp, batch, True)
    off, lg_off = run(m, inp, batch, False)
    gt_tok, alt_tok = targets(tok, doc)
    model_margin = lambda lg: (lg[gt_tok] - torch.logsumexp(lg[alt_tok], 0)).item()   # as in patch_tokens.py
    gt = str(doc["ground_truth"]).strip()[0]
    opts = option_tokens(tok, doc)
    T = S["T"]
    rec = {"id": int(doc["id"]), "type": doc["question_type"], "gt": gt, "video": doc["video_path"],
           "m_on": model_margin(lg_on), "m_off": model_margin(lg_off),
           "T_tokens": [tok.decode([ids[p]]) for p in T],
           "T_sets": {s: [T.index(p) for p in S[s]] for s in ("question", "options", "tail")},
           "word_margin": all(ws for _, ws in opts.values()), "layers": {}}
    for l in LAYERS:
        Jl = lens["text"][l].cuda()
        Vt = R.W @ Jl
        Vn = Vt / Vt.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        d = on[l] - off[l]
        L = {"norm_ratio": {g: r3((d[S[g]].norm(dim=-1) / off[l][S[g]].norm(dim=-1).clamp_min(1e-9)).mean())
                            for g in GROUPS}}
        for name, h in (("on", on[l]), ("off", off[l]), ("delta", d)):
            per, grp = {}, {}
            for lens_name, J in (("jlens", Jl), ("logit", None)):
                lt, lw = margins(R.logits(h[T], J), opts, gt)
                per[lens_name] = {"letter": [r3(x) for x in lt.tolist()], "word": None if lw is None else [r3(x) for x in lw.tolist()]}
                means = torch.stack([h[S[g]].mean(0) for g in GROUPS])
                lg = R.logits(means, J)
                gt_, gw = margins(lg, opts, gt)
                grp[lens_name] = {g: {"letter": r3(gt_[i]), "word": None if gw is None else r3(gw[i])} for i, g in enumerate(GROUPS)}
                if lens_name == "jlens":
                    grp["top"] = {g: R.top(lg[i]) for i, g in enumerate(GROUPS)}
            L[name] = {"per_T": per, "groups": grp}
        if "visual" in lens:  # visual tokens through the lens fitted on visual sources
            Jv = lens["visual"][l].cuda()
            L["visual_lens_top"] = {k: R.top(R.logits(h[S["V"]].mean(0)[None], Jv)[0]) for k, h in (("on", on[l]), ("delta", d))}
        L["jspace"] = {}
        for g, x in (("T", d[T].mean(0)), ("last", d[T[-1]])):
            sel, co, r2 = JS.decompose(x, Vt, Vn)
            order = np.argsort(co)[::-1]
            L["jspace"][g] = {"r2": round(r2, 4), "top": [[R.name(sel[o]), round(co[o], 3)] for o in order[:25]]}
        rec["layers"][str(l)] = L
        del Vt, Vn
    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fout.flush()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--per-type", type=int, default=70, help="as patch_tokens.py: per difficulty, seed 0, plus id 3584")
    ap.add_argument("--prompts", type=int, default=40, help="wikitext prompts for the text lens; the next 20 check its quality (the cache holds 60)")
    ap.add_argument("--videos", type=int, default=6, help="videos for the visual lens (as jspace.py)")
    ap.add_argument("--out", default="results/explainability/jspace_v10")
    args = ap.parse_args()
    JS.SOURCES = LAYERS                      # the lens is fitted at the layers read out here
    from mvp.fusion.model import FusionVL
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False).cuda().eval().requires_grad_(False)
    assert max(m.pairs) < min(LAYERS), "read out after the last injection point"
    R = JS.Reader(m)

    prompts = JS.wiki_prompts(args.prompts + 20)
    df = load_vsibench("full")
    docs = sample(df, args.per_type, [3584])
    used = {d["video_path"] for d in docs}
    fit_docs = df[~df["video_path"].isin(used)].drop_duplicates("video_path").sample(args.videos, random_state=0).to_dict("records")
    lens = {"text": JS.fit_text(m, R.tok, prompts[:args.prompts], 32, f"{out}/lens_text.pt"),
            "visual": JS.fit_visual(m, fit_docs, 16, f"{out}/lens_visual.pt")}
    m._geo = None
    print(f"lenses fitted {time.time() - t0:.0f}s", flush=True)
    JS.sanity(R, lens, f"{out}/sanity.json")
    q = {n: JS.lens_quality(R, J, prompts[args.prompts:], 20) for n, J in lens.items()}
    json.dump(q, open(f"{out}/lens_quality.json", "w"), indent=1)
    print("quality", {n: {l: v[l] for l in LAYERS} for n, v in q.items()}, flush=True)

    path = f"{out}/readouts.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    video, vis_in = None, None
    with open(path, "a") as fout:
        for i, doc in enumerate(docs):
            if int(doc["id"]) in done:
                continue
            if doc["video_path"] != video:
                video = doc["video_path"]
                vis_in = m.inputs.visual(uniform_frames(video, 32)[0])
            r = readout(R, lens, doc, m, vis_in, fout)
            L = r["layers"]["11"]["delta"]["groups"]["jlens"]["T"]
            print(f"[{i + 1}/{len(docs)}] id {r['id']} m_on {r['m_on']:+.2f} m_off {r['m_off']:+.2f} "
                  f"delta@11 T letter {L['letter']:+.2f} word {L['word']} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
