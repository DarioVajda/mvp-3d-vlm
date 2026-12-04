"""Does the geometry reach the post-video text through changed attention weights or through changed content? Causal
split of the softmax-attention sublayer, for the 211 questions of the on/off patching study (patch_tokens.py). No training.

attention_on_off.py found that the share of attention from the text T to the video V hardly changes when the geometry is on.
Here the sublayer itself is split. At a softmax-attention layer l, for the query rows i in T, the input of o_proj is

    x_i = (sum_j a_ij v_j) * sigmoid(g_i)        a: attention weights (q, k), v: values, g: output gate (from q_proj)

The fusion-off run is repeated with x_i replaced, at one layer and for the rows of T only, by a mix of its own a, v, g
and those of the geometry-on run (stored from one on run); everything after recomputes, as in patch_tokens.py:

    full       a_on,  v_on,                 g_on    the whole sublayer output of the on run at T (upper bound)
    weights    a_on,  v_off,                g_off   only where T looks changes
    gate       a_off, v_off,                g_on    only the output gate changes
    content    a_off, v_on,                 g_off   only what is read changes
    content_V  a_off, v_on at V keys only,  g_off   ... read from the visual tokens
    content_T  a_off, v_on at T keys only,  g_off   ... read from the text itself

The rows outside T, and all other layers, stay those of the off run. For the first questions an "identity" variant
(a_off, v_off, g_off) checks that the replacement itself does not change the off margin.
Margins as in patch_tokens.py. Output <out>/<run>/decomp.jsonl, one record per question.

  python -m mvp.mechanistic_interpretability.attention_tests.weights_vs_content --run 2B_v10_xa3_qknu_s0
"""
import argparse, json, os, time

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.explain.objwords.objwords import targets
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import position_sets, sample
from mvp.fusion.inputs import uniform_frames

LAYERS = [7, 11, 15]
VARIANTS = ["full", "weights", "gate", "content", "content_V", "content_T"]
ST = {}   # mode "record" (on run: fills ST["on"][layer]) or "patch" (off run: layer ST["L"], variant ST["var"]); q: T rows


def rows(query, key, qi, scaling):
    """Softmax rows of the query positions qi: [heads, |qi|, keys], float32, causal (as attention_on_off.py)."""
    q = query[0, :, qi].float()
    k = key[0].float().repeat_interleave(query.shape[1] // key.shape[1], dim=0)
    s = (q @ k.transpose(-1, -2)) * (scaling if scaling is not None else q.shape[-1] ** -0.5)
    s = s.masked_fill(torch.arange(k.shape[1], device=s.device)[None, None, :] > qi[None, :, None], float("-inf"))
    return s.softmax(-1)


def sdpa_store(module, query, key, value, attention_mask, scaling=None, **kwargs):
    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    L = module.layer_idx
    if ST.get("mode") == "record" and L in LAYERS:
        ST["on"][L].update(a=rows(query, key, ST["q"], scaling), v=value[0].float())
    elif ST.get("mode") == "patch" and L == ST["L"]:
        ST["live"].update(a=rows(query, key, ST["q"], scaling), v=value[0].float())
    return out


AttentionInterface.register("sdpa_store", sdpa_store)


def gate_hook(L):
    def hook(mod, args, out):                                  # q_proj output: [1, S, heads * 2 * head_dim]
        if ST.get("mode") == "record" or (ST.get("mode") == "patch" and L == ST["L"]):
            x = out[0, ST["q"]].float()
            g = x.view(len(ST["q"]), -1, 2 * ST["hd"])[..., ST["hd"]:].reshape(len(ST["q"]), -1)
            (ST["on"][L] if ST["mode"] == "record" else ST["live"])["g"] = g
    return hook


def o_hook(L):
    def hook(mod, args):
        if not (ST.get("mode") == "patch" and L == ST["L"]):
            return None
        on, live, var = ST["on"][L], ST["live"], ST["var"]
        a = on["a"] if var in ("full", "weights") else live["a"]
        g = on["g"] if var in ("full", "gate") else live["g"]
        if var in ("full", "content"):
            v = on["v"]
        elif var in ("content_V", "content_T"):
            v = live["v"].clone()
            k = ST["V" if var == "content_V" else "T_keys"]
            v[:, k] = on["v"][:, k]
        else:
            v = live["v"]
        v = v.repeat_interleave(a.shape[0] // v.shape[0], dim=0)          # [heads, keys, d]
        o = (a @ v).transpose(0, 1).reshape(a.shape[1], -1)               # [|T|, heads * d]
        x = args[0].clone()
        x[0, ST["q"]] = (o * torch.sigmoid(g)).to(x.dtype)
        return (x,) + args[1:]
    return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--per-type", type=int, default=70, help="as patch_tokens.py: per difficulty, seed 0, plus id 3584")
    ap.add_argument("--identity-checks", type=int, default=3, help="questions on which the identity variant is run")
    ap.add_argument("--out", default="results/explainability/attn_decomp_v10")
    args = ap.parse_args()
    from mvp.fusion.model import FusionVL
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False).cuda().eval().requires_grad_(False)
    lm = m.qwen.model.language_model
    lm.config._attn_implementation = "sdpa_store"
    assert all(lm.config.layer_types[L] == "full_attention" for L in LAYERS) and max(m.pairs) < min(LAYERS)
    for L in LAYERS:
        att = lm.layers[L].self_attn
        ST["hd"] = att.head_dim
        att.q_proj.register_forward_hook(gate_hook(L))
        att.o_proj.register_forward_pre_hook(o_hook(L))
    tok = m.processor.tokenizer
    W = m.qwen.lm_head.weight.float()
    docs = sample(load_vsibench("full"), args.per_type, [3584])
    path = f"{out}/decomp.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    video, vis_in, n_id = None, None, 0
    with open(path, "a") as fout:
        for i, doc in enumerate(docs):
            if int(doc["id"]) in done:
                continue
            if doc["video_path"] != video:
                video = doc["video_path"]
                vis_in = m.inputs.visual(uniform_frames(video, 32)[0])
            text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
            batch = {k: v.cuda() for k, v in {**vis_in, **text}.items()}
            assert bool(batch["attention_mask"].all()), "expects one unpadded question"
            S = position_sets(tok, batch["input_ids"][0].tolist(), doc, m.inputs.image_token_id)
            gt, alts = targets(tok, doc)
            inp = m.llm_inputs(batch)
            ST.clear()
            ST.update(hd=lm.layers[LAYERS[0]].self_attn.head_dim, q=torch.tensor(S["T"], device="cuda"),
                      V=torch.tensor(S["V"], device="cuda"), T_keys=torch.tensor(S["T"], device="cuda"),
                      on={L: {} for L in LAYERS}, live={})

            def margin(geo):
                with torch.no_grad():
                    m._geo = None
                    if geo:
                        m.set_geometry(batch)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
                    m._geo = None
                lg = hs[0, -1].float() @ W.T
                return (lg[gt] - torch.logsumexp(lg[alts], 0)).item()

            ST["mode"] = "record"
            m_on = margin(True)
            assert all(set(ST["on"][L]) == {"a", "v", "g"} for L in LAYERS)
            ST["mode"] = None
            m_off = margin(False)
            rec = {"id": int(doc["id"]), "type": doc["question_type"], "video": video, "m_on": m_on, "m_off": m_off, "patch": {}}
            variants = VARIANTS + (["identity"] if n_id < args.identity_checks else [])
            for L in LAYERS:
                for var in variants:
                    ST.update(mode="patch", L=L, var=var, live={})
                    rec["patch"][f"{var}@{L}"] = margin(False)
                    ST["mode"] = None
            if "identity" in variants:
                n_id += 1
                err = max(abs(rec["patch"][f"identity@{L}"] - m_off) for L in LAYERS)
                rec["identity_err"] = err
                assert err < 0.15, f"identity replacement moved the off margin by {err:.3f}"
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            gap = m_on - m_off
            rr = {L: {v: round((rec["patch"][f"{v}@{L}"] - m_off) / gap, 2) for v in ("full", "weights", "content")} for L in LAYERS} if abs(gap) > 1e-6 else {}
            print(f"[{i + 1}/{len(docs)}] id {doc['id']} m_on {m_on:+.2f} m_off {m_off:+.2f} recovered {rr} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
