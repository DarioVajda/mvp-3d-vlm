"""Evaluation of a trained arm or a base model (through mvp.fusion) on SPAR-Bench-Tiny, MindCube-Tiny, VSTI-Bench,
Video-MME, ReVSI-32, CV-Bench, ViewSpatial-Bench, SITE-Bench, MVBench or DK-VLM's RC chains (data, prompts and scoring:
mvp.benchmarks.<bench>).

  python -m mvp.eval.bench --bench vstibench --fusion-ckpt results/train/2B_mix500k_xattn/branches/step54691/final.pt \
      --out results/train/2B_mix500k_xattn/branches/step54691/eval/vstibench.jsonl
  python -m mvp.eval.bench --bench spar --model Qwen/Qwen3.5-2B --out ...  # base model, same inputs as the arms
  ... --limit 5  # first 5 questions per task (smoke test)
  ... --max-new-tokens 2048  # room to reason first (base models)

Questions are grouped by their visual input (the module's group_key(doc); default: the video path, else the question)
and each group's frames are loaded once: the module's frames(doc) if it has one, else NFRAMES uniform frames of
doc["video"] or the module's images(doc). Resumes from an existing --out file; writes <out>_summary.json.
"""
import argparse
import collections
import importlib
import json
import os
import time

import pandas as pd

BENCHES = ["spar", "mindcube", "vstibench", "videomme", "revsi", "cvbench", "viewspatial", "sitebench", "mvbench", "rcchain"]
DROP = {"image_bytes", "image_paths", "prompt"}  # not written to --out


def generate(model, vis, batch, max_new_tokens):
    """Greedy answers to a batch of questions about the same frames, and the padded input length; a batch that runs
    out of GPU memory is answered in two halves."""
    import torch
    try:
        batch_in = {**vis, **model.inputs.text([d["prompt"] for d in batch], vis["image_grid_thw"], padding_side="left")}
        return model.generate({k: v.cuda() for k, v in batch_in.items()}, max_new_tokens), int(batch_in["input_ids"].shape[1])
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()
    print(f"OOM at batch size {len(batch)}; splitting", flush=True)
    (a, na), (b, nb) = (generate(model, vis, half, max_new_tokens) for half in (batch[:len(batch) // 2], batch[len(batch) // 2:]))
    return a + b, max(na, nb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=BENCHES)
    ap.add_argument("--model", help="base model id; required unless --fusion-ckpt is given")
    ap.add_argument("--fusion-ckpt", help="trained arm from mvp.train.run")
    ap.add_argument("--limit", type=int, default=None, help="only the first this many questions per task")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=120000, help="max total input tokens per batch")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default: the benchmark's official limit (a base "
                    "model that reasons before answering needs more)")
    ap.add_argument("--shard", type=int, default=0, help="process only visual-input groups with index %% num_shards "
                    "== shard (groups in order of first appearance in the benchmark)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert args.model or args.fusion_ckpt, "--model or --fusion-ckpt"
    bench = importlib.import_module(f"mvp.benchmarks.{args.bench}")
    args.max_new_tokens = args.max_new_tokens or bench.MAX_NEW_TOKENS

    docs = bench.load()
    if args.limit:
        seen = collections.Counter()  # not through pandas, which turns None fields (MVBench's start/end) into NaN
        docs = [d for d in docs if (seen.update([d["task"]]) or seen[d["task"]] <= args.limit)]
    key = getattr(bench, "group_key", lambda d: d.get("video", d["id"]))
    if args.num_shards > 1:
        order = list(dict.fromkeys(key(d) for d in docs))
        mine = set(order[args.shard::args.num_shards])
        docs = [d for d in docs if key(d) in mine]
    ids = {d["id"] for d in docs}
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(l)["id"] for l in f}
    todo = [d for d in docs if d["id"] not in done]
    print(f"{args.bench}: {len(docs)} questions, {len(done & ids)} done, {len(todo)} to go", flush=True)

    from mvp.fusion.model import FusionVL
    from mvp.fusion.inputs import uniform_frames
    model = (FusionVL.load(args.fusion_ckpt) if args.fusion_ckpt else FusionVL(args.model, "base")).cuda().eval()
    model.geometry_cache = True  # VGGT once per frame set, not once per batch of its questions
    args.model = model.config["model_id"]
    groups = {}  # in order of first appearance
    for d in todo:
        groups.setdefault(key(d), []).append(d)
    groups = list(groups.values())

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, n = time.time(), 0
    with open(args.out, "a") as fout:
        for gi, group in enumerate(groups):
            if hasattr(bench, "frames"):
                frames = bench.frames(group[0])
            elif "video" in group[0]:
                frames, _ = uniform_frames(group[0]["video"], bench.NFRAMES)
            else:
                frames = bench.images(group[0])
            vis = model.inputs.visual(frames)
            n_vis = int((vis["image_grid_thw"].prod(-1) // 4).sum())
            bs = max(1, min(args.batch_size, args.token_budget // (n_vis + 300)))
            for i in range(0, len(group), bs):
                batch = group[i:i + bs]
                preds, n_tok = generate(model, vis, batch, args.max_new_tokens)
                for d, p in zip(batch, preds):
                    rec = {k: v for k, v in d.items() if k not in DROP}
                    rec.update(prediction=p, score=bench.score(d, p), n_frames=len(frames), n_input_tokens=n_tok)
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n += len(batch)
            if gi % 50 == 0:
                print(f"[{gi + 1}/{len(groups)} groups, {n} qs, {time.time() - t0:.0f}s] tokens={n_tok} "
                      f"pred={preds[0]!r} gt={batch[0]['answer']!r}", flush=True)

    res = pd.read_json(args.out, lines=True, dtype={"id": str} if not isinstance(docs[0]["id"], int) else None)
    res = res[res["id"].isin(ids)]
    summary = bench.summarize(res)
    print(json.dumps({k: round(v, 1) for k, v in summary.items()}, indent=1))
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump({"bench": args.bench, "model": args.model, "fusion_ckpt": args.fusion_ckpt, "arm": model.arm,
                   "limit": args.limit, "max_new_tokens": args.max_new_tokens, "n": len(res), **summary}, f, indent=1)


if __name__ == "__main__":
    main()
