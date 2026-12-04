"""Sanity check for weights_vs_content.py: do the values / weights stored from the on run differ from the off run's, per layer?
For the first N questions: relative change of the values at V keys and at T keys, of the attention rows of T, and the size
of the two terms of the attention output of T: content a_off (v_on - v_off) and weights (a_on - a_off) v_off, relative
to the off output a_off v_off.    python -m mvp.mechanistic_interpretability.attention_tests.weights_vs_content_check 2B_v10_xa3_qknu_s0 20
"""
import json, sys
import torch
import mvp.mechanistic_interpretability.attention_tests.weights_vs_content as AD
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.explain.objwords.objwords import targets
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import position_sets, sample
from mvp.fusion.inputs import uniform_frames
from mvp.fusion.model import FusionVL

RUN, N = sys.argv[1], int(sys.argv[2])
m = FusionVL.load(f"{ROOT}/results/train/{RUN}/branches/step5750/final.pt", grad_ckpt=False).cuda().eval().requires_grad_(False)
lm = m.qwen.model.language_model
lm.config._attn_implementation = "sdpa_store"
for L in AD.LAYERS:
    lm.layers[L].self_attn.q_proj.register_forward_hook(AD.gate_hook(L))
tok = m.processor.tokenizer
docs = sample(load_vsibench("full"), 70, [3584])[:N]
rows = []
for doc in docs:
    vis_in = m.inputs.visual(uniform_frames(doc["video_path"], 32)[0])
    text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
    batch = {k: v.cuda() for k, v in {**vis_in, **text}.items()}
    S = position_sets(tok, batch["input_ids"][0].tolist(), doc, m.inputs.image_token_id)
    inp = m.llm_inputs(batch)
    got = {}
    for run in ("on", "off"):
        AD.ST.clear()
        AD.ST.update(hd=lm.layers[AD.LAYERS[0]].self_attn.head_dim, q=torch.tensor(S["T"], device="cuda"),
                     on={L: {} for L in AD.LAYERS}, mode="record")
        with torch.no_grad():
            m._geo = None
            if run == "on":
                m.set_geometry(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m.qwen.model(**inp, use_cache=False)
            m._geo = None
        got[run] = AD.ST["on"]
        AD.ST.clear()
    rec = {"id": int(doc["id"])}
    rel = lambda a, b: round(float((a - b).norm() / b.norm()), 4)
    for L in AD.LAYERS:
        on, off = got["on"][L], got["off"][L]
        rep = lambda v: v.repeat_interleave(on["a"].shape[0] // v.shape[0], dim=0)
        o_off = off["a"] @ rep(off["v"])
        rec[L] = {"v_V": rel(on["v"][:, S["V"]], off["v"][:, S["V"]]), "v_T": rel(on["v"][:, S["T"]], off["v"][:, S["T"]]),
                  "a_T_L1": round(float((on["a"] - off["a"]).abs().sum(-1).mean()), 4), "g": rel(on["g"], off["g"]),
                  "content_term": rel(off["a"] @ rep(on["v"]), o_off), "weights_term": rel(on["a"] @ rep(off["v"]), o_off)}
    rows.append(rec)
    print(json.dumps(rec), flush=True)
for L in AD.LAYERS:
    print(L, {k: round(sum(r[L][k] for r in rows) / len(rows), 4) for k in rows[0][L]}, flush=True)
