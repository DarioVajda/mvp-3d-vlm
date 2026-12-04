"""Attention of the post-video text to the frames, geometry on against fusion off, for the 211 questions of the on/off
patching study (patch_tokens.py). No training; the forward pass itself runs SDPA unchanged.

patch_tokens.py found that the effect of the geometry moves from the visual tokens (layers 3-5) to the post-video text
(sufficient from layer 11) and then to the answer position t (layers 15-19). The move from V to T can only happen
through layers that mix positions; of these, layers 3, 7, 11, 15, 19, 23 use softmax attention (8 query heads, 2 key /
value heads; the other layers are Gated DeltaNet and have no attention weights). This script records, at those layers
and in both runs, where the query positions of the post-video text look:

    a_l,h[i, :] = softmax(q_i,h K_h^T * head_dim^-1/2 + causal mask)     for every query i in T

Per question, for the query groups question / options / tail / last (t) / T (all post-video text), per head and mean over
heads: the attention share on system, V, M (frame markers) and T, and the mass on each of the 32 frames. Saved to
<out>/<run>/:
  attn.jsonl            one record per question (margins of both runs as in patch_tokens.py, the shares above)
  cells/<id>.npz        mean over heads and over the queries of T, and at t: attention on every visual cell, float16,
                        both runs (on_T, off_T, on_last, off_last), plus frame_of_cell

  python -m mvp.mechanistic_interpretability.attention_tests.attention_on_off --run 2B_v10_xa3_qknu_s0
"""
import argparse, json, os, time

import numpy as np
import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.explain.objwords.objwords import targets
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import position_sets, sample
from mvp.fusion.inputs import uniform_frames

QGROUPS = ["question", "options", "tail", "last", "T"]
KGROUPS = ["system", "V", "M", "T"]
CAPTURE = {}  # "q": query positions (tensor); filled: layer index -> [heads, |q|, keys] float32 on GPU


def sdpa_rows(module, query, key, value, attention_mask, scaling=None, **kwargs):
    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if "q" in CAPTURE and query.shape[2] > 1:
        qi = CAPTURE["q"]
        q = query[0, :, qi].float()                                              # [Hq, |q|, d]
        k = key[0].float().repeat_interleave(query.shape[1] // key.shape[1], dim=0)  # head h uses kv head h // n_rep (HF repeat_kv)
        s = (q @ k.transpose(-1, -2)) * (scaling if scaling is not None else q.shape[-1] ** -0.5)
        s = s.masked_fill(torch.arange(k.shape[1], device=s.device)[None, None, :] > qi[None, :, None], float("-inf"))  # causal
        CAPTURE[module.layer_idx] = s.softmax(-1)
    return out


AttentionInterface.register("sdpa_rows", sdpa_rows)
r4 = lambda x: round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--per-type", type=int, default=70, help="as patch_tokens.py: per difficulty, seed 0, plus id 3584")
    ap.add_argument("--out", default="results/explainability/attn_onoff_v10")
    args = ap.parse_args()
    from mvp.fusion.model import FusionVL
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(f"{out}/cells", exist_ok=True)
    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False).cuda().eval().requires_grad_(False)
    m.qwen.model.language_model.config._attn_implementation = "sdpa_rows"     # text layers only; vision encoder unchanged
    tok = m.processor.tokenizer
    W = m.qwen.lm_head.weight.float()
    docs = sample(load_vsibench("full"), args.per_type, [3584])
    path = f"{out}/attn.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    video, vis_in = None, None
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
            ids = batch["input_ids"][0].tolist()
            S = position_sets(tok, ids, doc, m.inputs.image_token_id)
            T = S["T"]
            gt, alts = targets(tok, doc)
            inp = m.llm_inputs(batch)
            grids = vis_in["image_grid_thw"].tolist()
            fr = np.concatenate([np.full((h // m.inputs.merge) * (w // m.inputs.merge), f) for f, (_, h, w) in enumerate(grids)])
            assert len(fr) == len(S["V"])
            frt = torch.as_tensor(fr, device="cuda")
            qrel = {g: torch.tensor([T.index(p) for p in S[g]], device="cuda") for g in QGROUPS if g != "T"}
            qrel["T"] = torch.arange(len(T), device="cuda")
            kidx = {g: torch.tensor(S[g], device="cuda") for g in KGROUPS}
            rec = {"id": int(doc["id"]), "type": doc["question_type"], "video": video, "runs": {}}
            cells = {"frame_of_cell": fr.astype(np.int16)}
            for run in ("on", "off"):
                CAPTURE.clear()
                CAPTURE["q"] = torch.tensor(T, device="cuda")
                with torch.no_grad():
                    m._geo = None
                    if run == "on":
                        m.set_geometry(batch)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
                    m._geo = None
                    lg = hs[0, -1].float() @ W.T
                CAPTURE.pop("q")
                assert sorted(CAPTURE) == [3, 7, 11, 15, 19, 23], sorted(CAPTURE)
                R = {"margin": (lg[gt] - torch.logsumexp(lg[alts], 0)).item(), "layers": {}}
                for L in sorted(CAPTURE):
                    A = CAPTURE[L]                                          # [heads, |T|, keys]
                    assert torch.allclose(A.sum(-1), torch.ones_like(A[..., 0]), atol=1e-3)
                    lay = {}
                    for g in QGROUPS:
                        a = A[:, qrel[g]].mean(1)                           # [heads, keys], mean over the group's queries
                        a = torch.cat([a, a.mean(0, keepdim=True)])         # + mean over heads (last row)
                        share = {k: [r4(x) for x in a[:, kidx[k]].sum(1).tolist()] for k in KGROUPS}
                        fm = torch.zeros(a.shape[0], len(grids), device="cuda").index_add_(1, frt, a[:, kidx["V"]])
                        lay[g] = {"share": share, "frame_mass": [[r4(x) for x in row] for row in fm.tolist()]}
                    rec_cells = A.mean(0)                                   # [|T|, keys] mean over heads
                    cells[f"{run}_T_{L}"] = rec_cells.mean(0)[kidx["V"]].cpu().numpy().astype(np.float16)
                    cells[f"{run}_last_{L}"] = rec_cells[-1][kidx["V"]].cpu().numpy().astype(np.float16)
                    R["layers"][str(L)] = lay
                rec["runs"][run] = R
                CAPTURE.clear()
            np.savez_compressed(f"{out}/cells/{doc['id']}.npz", **cells)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            vs = {L: (rec["runs"]["on"]["layers"][L]["T"]["share"]["V"][-1], rec["runs"]["off"]["layers"][L]["T"]["share"]["V"][-1])
                  for L in rec["runs"]["on"]["layers"]}
            print(f"[{i + 1}/{len(docs)}] id {doc['id']} m_on {rec['runs']['on']['margin']:+.2f} m_off {rec['runs']['off']['margin']:+.2f} "
                  f"T->V share on/off {vs} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
