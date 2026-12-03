"""VSI-Bench with the visual tokens removed from the decoder after a given layer: does it save time without losing
accuracy? Images protocol, 32 frames, greedy answers of at most 16 tokens, as mvp.eval.vsibench --fusion-ckpt. No
training.

Why: in the mechanistic analysis of SpaceTimeVLM (2B), the effect of the geometry has left the visual tokens by layer
11 (patching the visual tokens after layer 11 recovers none of it), and replacing the visual tokens after layer 9 with
those of the mirrored video moves only ~4 % of left/right answers (LoRA-only: ~95 %). If the later layers do not need
the visual tokens, the sequence of those layers shrinks from ~9.8k to ~0.2k tokens.

--drop-after L: after decoder layer L (0-23), the positions of the visual tokens (input_ids == image token) leave the
sequence. Layers L+1 to 23 neither compute nor attend to them; their KV cache and recurrent states hold the other
positions only, which keep their M-RoPE positions. Decoding steps run on the kept positions. L = -1 removes nothing and
runs the same code (checked against FusionVL.generate in --mode check).

Masks: a full-attention layer gets no mask when no key is padding (SDPA then uses its causal kernel), else a boolean
mask: causal, padding keys excluded, and each padding query attends to itself (no fully masked row). A Gated DeltaNet
layer gets the 2D padding mask of its positions in the prefill when there is padding, else none. The same rule for
every setting, so timings compare like with like.

Modes
  eval   VSI-Bench (all 5,130 questions, or --per-type / --ids); answers and scores as mvp.eval.vsibench, plus
         drop_after; resumes from --out; writes <out>_summary.json
  speed  timing on the first --videos videos (sorted by path), frames decoded before timing, after one untimed video:
         per stage (Qwen vision encoder, VGGT and geometry, prefill, decoding), for one question at a time and for all
         questions of a video in batches of --batch-size; peak GPU memory. Settings alternate video by video so that
         drift of the GPU clock affects all of them alike. Writes --out (JSON).
  frames decode the 32 frames of every video once into data/cache/vsibench_frames32 (CPU, --workers processes);
         the other modes read the frames from there when present (the same uint8 arrays uniform_frames returns), so
         the 12 settings do not each decode the 288 videos again
  check  --drop-after -1 against FusionVL.generate and a plain forward, on the first --videos videos: answers and the
         first answer token's logits

  python -m mvp.eval.drop_visual --mode eval --fusion-ckpt results/train/2B_ext500_xa3_nu_s0/branches/step16451/final.pt \
      --drop-after 11 --out results/drop_visual/2B_ext500_xa3_nu_s0/vsi_drop11.jsonl
  python -m mvp.eval.drop_visual --mode speed --fusion-ckpt ... --drop-list -1 7 9 11 15 --videos 24 --out .../speed.json
"""
import argparse
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import torch


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


class Runner:
    """Greedy generation of a FusionVL model with the visual tokens removed after layer drop (-1: none)."""

    def __init__(self, model):
        from transformers import DynamicCache
        from mvp.fusion.model import stop_tokens
        self.Cache = DynamicCache
        self.m, self.q = model, model.qwen.model
        self.lm = self.q.language_model
        self.types = self.lm.config.layer_types
        self.img = model.inputs.image_token_id
        stop = stop_tokens(model.processor.tokenizer)
        self.eos = torch.tensor(stop["eos_token_id"], device="cuda")
        self.pad = stop["pad_token_id"]
        self.min_drop = max((int(k) for k in getattr(model, "pairs", {}) or {}), default=-1)  # last fused layer

    def masks(self, valid, q):
        """valid [B, K] bool: the keys of a layer (cache plus this forward); the queries are the last q of them.
        (mask of a full-attention layer, mask of a Gated DeltaNet layer)."""
        if bool(valid.all()):
            return None, None
        B, K = valid.shape
        i = torch.arange(q, device=valid.device)[:, None] + (K - q)  # key index of each query
        j = torch.arange(K, device=valid.device)[None]
        full = ((j <= i)[None] & valid[:, None, :]) | (j == i)[None]
        lin = valid[:, -q:].long() if q > 1 else None
        return full[:, None], lin

    def run_layers(self, h, pe, cache, valid_full, valid_kept, drop, keep_idx=None):
        """All decoder layers on h; after layer drop, only the positions keep_idx [B, T'] (prefill) go on."""
        q = h.shape[1]
        m_full = self.masks(valid_full, q)
        m_kept = m_full
        for i, layer in enumerate(self.lm.layers):
            if i == drop + 1:
                if keep_idx is not None:  # prefill: remove the visual positions
                    g = lambda x: x.gather(1, keep_idx[..., None].expand(-1, -1, x.shape[-1]))
                    h, pe = g(h), tuple(g(x) for x in pe)
                    q = h.shape[1]
                m_kept = self.masks(valid_kept, q)
            full, lin = m_full if i <= drop or drop < 0 else m_kept
            h = layer(h, position_embeddings=pe, attention_mask=full if self.types[i] == "full_attention" else lin,
                      past_key_values=cache, use_cache=True)
        return self.m.qwen.lm_head(self.lm.norm(h[:, -1]))

    @torch.no_grad()
    def generate(self, batch, drop=-1, max_new_tokens=16, times=None):
        """Answers (strings) to one batch about one video, as FusionVL.generate. times: dict to add stage seconds to."""
        assert drop == -1 or drop >= self.min_drop, f"drop after {drop}: the geometry is added up to layer {self.min_drop}"
        m = self.m
        t = sync_time()
        m._geo = m._rows = m._kv = None
        assert not getattr(m, "text_queries", False), "text queries read the geometry at decoding steps: not supported"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inp = m.llm_inputs(batch)  # Qwen vision encoder
            t1 = sync_time()
            if m.vggt is not None:
                m.set_geometry(batch)  # VGGT and the geometry tokens
            t2 = sync_time()
            ids, am = inp["input_ids"], inp["attention_mask"].bool()
            vis = ids == self.img
            m._visual_mask, m._valid = vis, am  # what FusionVL._capture_ids sets for the fusion hooks
            emb = self.q.get_input_embeddings()(ids)
            feats = torch.cat(inp["mm_encoder_outputs"]["image"].pooler_output).to(emb.device, emb.dtype)
            emb = emb.masked_scatter(vis[..., None].expand_as(emb), feats)
            pos, deltas = self.q.get_rope_index(ids, inp["mm_token_type_ids"], image_grid_thw=inp["image_grid_thw"],
                                                attention_mask=inp["attention_mask"])
            if pos.shape[0] == 4:
                pos = pos[1:]
            pe = self.lm.rotary_emb(emb, pos)
            assert pe[0].shape[:2] == ids.shape, pe[0].shape
            B = len(ids)
            keep_idx, valid_kept = None, am
            if drop >= 0:
                n_keep = (~vis).sum(1)
                assert bool((n_keep == n_keep[0]).all()), "rows differ in their number of visual tokens"
                keep_idx = (~vis).nonzero()[:, 1].view(B, -1)
                valid_kept = am.gather(1, keep_idx)
            cache = self.Cache(config=self.lm.config)
            logits = self.run_layers(emb, pe, cache, am, valid_kept, drop, keep_idx)
            t3 = sync_time()
            first_logits = logits.float()
            tok = logits.argmax(-1)
            out, done = [tok], torch.isin(tok, self.eos)
            m._visual_mask = torch.zeros(B, 1, dtype=torch.bool, device=ids.device)
            m._valid = torch.ones(B, 1, dtype=torch.bool, device=ids.device)
            n_prev = am.sum(1, keepdim=True)  # non-padding tokens before the first answer token
            ones = torch.ones(B, 0, dtype=torch.bool, device=ids.device)
            for s in range(max_new_tokens - 1):
                if bool(done.all()):
                    break
                ones = torch.cat([ones, torch.ones(B, 1, dtype=torch.bool, device=ids.device)], 1)
                x = self.q.get_input_embeddings()(tok[:, None])
                p = (n_prev + s + deltas.to(ids.device)).view(1, B, 1).expand(3, B, 1)
                logits = self.run_layers(x, self.lm.rotary_emb(x, p), cache, torch.cat([am, ones], 1),
                                         torch.cat([valid_kept, ones], 1), drop)
                tok = torch.where(done, torch.full_like(tok, self.pad), logits.argmax(-1))
                out.append(tok)
                done |= torch.isin(tok, self.eos)
            t4 = sync_time()
        m._geo = m._visual_mask = m._valid = None
        if times is not None:
            for k, v in (("vision", t1 - t), ("geometry", t2 - t1), ("prefill", t3 - t2), ("decode", t4 - t3)):
                times[k] = times.get(k, 0.0) + v
        texts = m.processor.batch_decode(torch.stack(out, 1), skip_special_tokens=True)
        return [s.strip() for s in texts], first_logits


def load_questions(args):
    from mvp.benchmarks.vsibench import load_vsibench
    df = load_vsibench("full")
    if args.per_type:
        df = df.groupby("question_type", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.per_type), random_state=0))
    if args.ids:
        df = df[df["id"].isin([int(l) for l in open(args.ids) if l.strip()])]
    return df


FRAME_CACHE = "data/cache/vsibench_frames32"


def cache_file(path):
    """Cache of a video's 32 frames: <FRAME_CACHE>/<dataset dir>/<video stem>.npz."""
    path = str(path)
    return os.path.join(FRAME_CACHE, os.path.basename(os.path.dirname(path)), os.path.basename(path).rsplit(".", 1)[0] + ".npz")


def decode_to_cache(path):
    """Decode the 32 frames of a video with uniform_frames and store them (uint8, as decoded) and their indices."""
    import numpy as np
    from mvp.fusion.inputs import uniform_frames
    f = cache_file(path)
    if os.path.exists(f):
        return f
    frames, idx = uniform_frames(path, 32)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f + f".tmp{os.getpid()}.npz"
    np.savez(tmp, frames=np.stack([np.asarray(x) for x in frames]), idx=np.asarray(idx))
    os.replace(tmp, f)
    return f


def load_frames(path):
    """The 32 frames of uniform_frames(path, 32), from the cache when it holds the video (the same uint8 arrays)."""
    f = cache_file(path)
    if not os.path.exists(f):
        from mvp.fusion.inputs import uniform_frames
        return uniform_frames(path, 32)
    import numpy as np
    from PIL import Image
    with np.load(f) as z:
        return [Image.fromarray(x) for x in z["frames"]], z["idx"].tolist()


def video_inputs(model, path, docs):
    """(visual inputs of the video, prompts of its questions)."""
    from mvp.benchmarks.vsibench import build_prompt_parts
    frames, idx = load_frames(path)
    return model.inputs.visual(frames), [build_prompt_parts(d, "sit")[1] for d in docs], idx, frames


def run_frames(args):
    """Decode every VSI-Bench video once into the frame cache, --workers processes in parallel (CPU only)."""
    from multiprocessing import Pool
    from mvp.benchmarks.vsibench import load_vsibench
    paths = sorted(load_vsibench("full")["video_path"].unique())
    todo = [p for p in paths if not os.path.exists(cache_file(p))]
    print(f"{len(paths)} videos, {len(todo)} to decode with {args.workers} processes", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(decode_to_cache, todo)):
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"[{i + 1}/{len(todo)} videos, {time.time() - t0:.0f}s]", flush=True)


def make_batch(model, vis, prompts):
    b = {**vis, **model.inputs.text(prompts, vis["image_grid_thw"], padding_side="left")}
    return {k: v.cuda() for k, v in b.items()}


def run_eval(args, model, runner):
    import pandas as pd
    from mvp.benchmarks.vsibench import score, summarize, task_of
    df = load_questions(args)
    if args.num_shards > 1:
        videos = sorted(df["video_path"].unique())
        df = df[df["video_path"].isin(videos[args.shard::args.num_shards])]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(l)["id"] for l in f}
    todo = df[~df["id"].isin(done)]
    print(f"drop after {args.drop_after}: {len(df)} questions, {len(done)} done, {len(todo)} to go", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, n = time.time(), 0
    groups = [(path, group.to_dict("records")) for path, group in todo.groupby("video_path", sort=False)]
    pool = ThreadPoolExecutor(1)  # the next video's frames are loaded and preprocessed while the GPU works
    nxt = pool.submit(video_inputs, model, *groups[0]) if groups else None
    with open(args.out, "a") as fout:
        for vi, (path, docs) in enumerate(groups):
            vis, prompts, idx, frames = nxt.result()
            if vi + 1 < len(groups):
                nxt = pool.submit(video_inputs, model, *groups[vi + 1])
            n_vis = int((vis["image_grid_thw"].prod(-1) // 4).sum())
            bs = max(1, min(args.batch_size, args.token_budget // (n_vis + 200)))
            for i in range(0, len(docs), bs):
                preds, _ = runner.generate(make_batch(model, vis, prompts[i:i + bs]), args.drop_after)
                for d, p in zip(docs[i:i + bs], preds):
                    rec = {"id": int(d["id"]), "dataset": d["dataset"], "scene_name": d["scene_name"],
                           "question_type": d["question_type"], "task": task_of(d["question_type"]),
                           "ground_truth": d["ground_truth"], "prediction": p, "score": score(d, p),
                           "drop_after": args.drop_after, "n_frames": len(frames), "frame_indices": list(idx)}
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n += len(preds)
            if vi % 20 == 0:
                print(f"[{vi + 1} videos, {n} qs, {time.time() - t0:.0f}s]", flush=True)
    if args.num_shards > 1:
        return
    res = pd.read_json(args.out, lines=True)
    res = res[res["id"].isin(df["id"])]
    summary = summarize(res)
    print(json.dumps({k: round(v, 1) for k, v in summary.items()}, indent=1))
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump({"fusion_ckpt": args.fusion_ckpt, "arm": model.arm, "drop_after": args.drop_after, "nframes": 32,
                   "max_new_tokens": 16, "n": len(res), **summary}, f, indent=1)


def video_set(args, model):
    df = load_questions(args)
    paths = sorted(df["video_path"].unique())[:args.videos]
    return [(p, *video_inputs(model, p, df[df["video_path"] == p].to_dict("records"))[:2]) for p in paths]


def run_speed(args, model, runner):
    vids = video_set(args, model)  # frames decoded and preprocessed here, before any timing
    gpu = torch.cuda.get_device_name()
    print(f"{len(vids)} videos, {sum(len(p) for _, _, p in vids)} questions, {gpu}", flush=True)
    for _, vis, prompts in vids[:1]:  # warm-up: kernels, allocator
        for d in args.drop_list:
            runner.generate(make_batch(model, vis, prompts[:1]), d)
            runner.generate(make_batch(model, vis, prompts[:args.batch_size]), d)
    res = {d: {"single": {}, "batched": {}, "n_single": 0, "n_batches": 0, "n_batched_q": 0, "peak_gb": 0.0}
           for d in args.drop_list}
    rng = random.Random(0)
    for vi, (path, vis, prompts) in enumerate(vids):
        order = list(args.drop_list)
        rng.shuffle(order)
        for d in order:
            r = res[d]
            torch.cuda.reset_peak_memory_stats()
            for p in prompts:  # one question at a time: every stage once per question
                runner.generate(make_batch(model, vis, [p]), d, times=r["single"])
                r["n_single"] += 1
            for i in range(0, len(prompts), args.batch_size):  # the evaluation setting
                runner.generate(make_batch(model, vis, prompts[i:i + args.batch_size]), d, times=r["batched"])
                r["n_batches"] += 1
                r["n_batched_q"] += len(prompts[i:i + args.batch_size])
            r["peak_gb"] = max(r["peak_gb"], torch.cuda.max_memory_allocated() / 2 ** 30)
        print(f"[{vi + 1}/{len(vids)}] {path.split('/')[-1]}", flush=True)
    out = {"fusion_ckpt": args.fusion_ckpt, "gpu": gpu, "videos": [p for p, _, _ in vids], "batch_size": args.batch_size,
           "per_question_seconds": {}, "per_question_seconds_batched": {}, "peak_gb": {}}
    for d, r in res.items():
        out["per_question_seconds"][str(d)] = {k: v / r["n_single"] for k, v in r["single"].items()}
        out["per_question_seconds_batched"][str(d)] = {k: v / r["n_batched_q"] for k, v in r["batched"].items()}
        out["peak_gb"][str(d)] = r["peak_gb"]
    out["n_questions"] = res[args.drop_list[0]]["n_single"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for d in args.drop_list:
        s, b = out["per_question_seconds"][str(d)], out["per_question_seconds_batched"][str(d)]
        print(f"drop after {d:>2}: one question {sum(s.values()):.3f} s (prefill {s['prefill']:.3f}), batched "
              f"{sum(b.values()):.3f} s/question (prefill {b['prefill']:.3f}), peak {out['peak_gb'][str(d)]:.1f} GB", flush=True)


def run_check(args, model, runner):
    """drop -1 against FusionVL.generate (answers) and a plain forward (first-token logits)."""
    vids = video_set(args, model)
    same, n, worst = 0, 0, 0.0
    for path, vis, prompts in vids:
        for i in range(0, len(prompts), args.batch_size):
            batch = make_batch(model, vis, prompts[i:i + args.batch_size])
            mine, logits = runner.generate(batch, -1)
            ref = model.generate(batch, 16)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model._geo = model._rows = None
                if model.vggt is not None:
                    model.set_geometry(batch)
                hs = model.qwen.model(**model.llm_inputs(batch), use_cache=False).last_hidden_state
                ref_logits = model.qwen.lm_head(hs[:, -1]).float()
                model._geo = None
            worst = max(worst, float((logits - ref_logits).abs().max() / ref_logits.abs().max()))
            same += sum(a == b for a, b in zip(mine, ref))
            n += len(mine)
            for a, b in zip(mine, ref):
                if a != b:
                    print(f"  differs: {a!r} vs {b!r}", flush=True)
    print(f"check: same answer {same}/{n}; largest first-token logit difference {worst:.2e} of the largest logit", flush=True)
    assert same >= n - max(1, n // 50) and worst < 0.02, "the drop -1 path does not reproduce FusionVL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["frames", "eval", "speed", "check"], required=True)
    ap.add_argument("--fusion-ckpt", default=None)
    ap.add_argument("--workers", type=int, default=16, help="frames: decoding processes")
    ap.add_argument("--drop-after", type=int, default=-1, help="eval: remove the visual tokens after this layer")
    ap.add_argument("--drop-list", type=int, nargs="+", default=[-1, 7, 9, 11, 15], help="speed: the settings timed")
    ap.add_argument("--videos", type=int, default=24, help="speed / check: the first this many videos")
    ap.add_argument("--per-type", type=int, default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=120000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.mode == "frames":
        return run_frames(args)
    assert args.fusion_ckpt and args.out, "--fusion-ckpt and --out are needed"
    from mvp.fusion.model import FusionVL
    model = FusionVL.load(args.fusion_ckpt).cuda().eval()
    model.geometry_cache = args.mode != "speed"  # VGGT once per video; speed times every stage of every call
    runner = Runner(model)
    {"eval": run_eval, "speed": run_speed, "check": run_check}[args.mode](args, model, runner)


if __name__ == "__main__":
    main()
