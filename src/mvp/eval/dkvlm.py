"""DK-VLM-8B (arXiv 2610.22356, the released HITshan/DK-VLM-Model checkpoint) on our RC chain set (mvp.benchmarks.rcchain).

The model is loaded and run with DK-VLM's own inference code (third_party/DK-VLM/inference, `load_dkvlm`), in its
pinned environment (.venv-dkvlm, slurm/dkvlm_env.sh): VGGT-Omega 512 geometry, 32 uniformly sampled frames for videos,
the image tuple as given for SPAR, greedy decoding. The questions, media and scoring are exactly those of our models.
The prompt is the RC question as it appears in the RC data (what our models see, and the form DK-VLM trained on);
--prompt dkvlm instead wraps it in DK-VLM's VSI-Bench template (`build_prompt`: a "frames of a video" preamble and
"answer with a single word or phrase"), as a check that the result does not hinge on the wording.

  .venv-dkvlm/bin/python -m mvp.eval.dkvlm --out results/baselines/dkvlm/rcchain.jsonl [--limit 2]
Resumes: questions already in --out are skipped.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from mvp.benchmarks import rcchain
from mvp.paths import ROOT

DK = ROOT / "third_party" / "DK-VLM"
HUB = Path(os.environ.get("HF_HUB_CACHE", "/shared/workspace/povejmo/huggingface_cache/hub"))


def snapshot(repo):
    d = HUB / f"models--{repo.replace('/', '--')}" / "snapshots"
    (s,) = list(d.iterdir())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first this many questions per task")
    ap.add_argument("--prompt", choices=["raw", "dkvlm"], default="raw")
    ap.add_argument("--max-new-tokens", type=int, default=128)  # DK-VLM's default
    args = ap.parse_args()
    sys.path.insert(0, str(DK / "inference"))
    from dkvlm import load_dkvlm
    from dkvlm.frames import load_image_frames
    from dkvlm.loader import build_prompt

    docs = rcchain.load()
    if args.limit:
        seen = Counter()
        docs = [d for d in docs if (seen.update([d["task"]]) or seen[d["task"]] <= args.limit)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [d for d in docs if d["id"] not in done]
    print(f"rcchain with DK-VLM-8B: {len(docs)} questions, {len(done)} done, {len(todo)} to go", flush=True)

    model = load_dkvlm(snapshot("HITshan/DK-VLM-Model") / "DKVLM_Qwen3_8B",
                       base_model_path=snapshot("Qwen/Qwen3-VL-8B-Instruct"),
                       geometry_ckpt=str(snapshot("facebook/VGGT-Omega") / "vggt_omega_1b_512.pt"), nframes=rcchain.NFRAMES)
    t0 = time.time()
    with open(out, "a") as f:
        for i, d in enumerate(todo):
            sampled = (load_image_frames(d["image_paths"]) if "image_paths" in d else model.resolve_frames(d["video"]))
            prompt = d["prompt"] if args.prompt == "raw" else build_prompt(d["prompt"])
            inputs = model.build_inputs_with_geometry(sampled, prompt, sample_id=d["id"])
            pred = model.generate(inputs, max_new_tokens=args.max_new_tokens)
            rec = {k: d[k] for k in ("id", "task", "steps", "media", "question", "answer", "split")}
            rec.update(prediction=pred, score=rcchain.score(d, pred), n_frames=len(sampled), prompt_style=args.prompt)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"[{i + 1}/{len(todo)}, {time.time() - t0:.0f}s] pred={pred!r} gt={d['answer']!r}", flush=True)

    import pandas as pd
    ids = {d["id"] for d in docs}
    res = pd.read_json(out, lines=True, dtype={"id": str})
    res = res[res["id"].isin(ids)]
    summary = rcchain.summarize(res)
    print(json.dumps({k: round(v, 1) for k, v in summary.items()}, indent=1))
    with open(str(out).replace(".jsonl", "_summary.json"), "w") as f:
        json.dump({"bench": "rcchain", "model": "DK-VLM-8B (HITshan/DK-VLM-Model DKVLM_Qwen3_8B)",
                   "prompt": args.prompt, "limit": args.limit, "max_new_tokens": args.max_new_tokens, "n": len(res),
                   **summary}, f, indent=1)


if __name__ == "__main__":
    main()
