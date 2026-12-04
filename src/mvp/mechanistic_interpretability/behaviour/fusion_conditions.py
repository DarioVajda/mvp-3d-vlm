"""Answers of one model to VSI-Bench relative-direction questions under several geometry conditions (forward passes
only)."""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, "src")
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample, set_mirrored_geometry

CONDITIONS = ["clean", "off", "mirror", "donor1", "donor2", "donor3"]
FRAMES = 32


def read_answer(m, tok, doc, hs):
    """What one forward pass says at the last prompt position; hs: the last hidden states [1, T, D]."""
    from mvp.explain.objwords.objwords import targets
    gt, alts = targets(tok, doc)
    # logits in float32: bf16 logits near 20-24 are spaced 0.125 apart, coarser than many of the effects measured
    lg = hs[0, -1].float() @ m.qwen.lm_head.weight.float().T
    letters = [o.strip()[0] for o in doc["options"]]
    z = {a: lg[tok(a, add_special_tokens=False).input_ids[0]].item() for a in letters}
    assert len(z) == len(letters) and str(doc["ground_truth"]).strip()[0] in z
    top = int(lg.argmax())
    return {"margin": (lg[gt] - torch.logsumexp(lg[alts], 0)).item(), "p_gt": lg.softmax(0)[gt].item(),
            "pick": max(z, key=z.get), "logits": z, "top": [tok.decode([top]), lg[top].item()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["clean"])
    ap.add_argument("--set", choices=["sample", "partners", "aligned"], default="sample")
    ap.add_argument("--per-type", type=int, default=70, help="sample: questions per difficulty (easy / medium / hard), seed 0")
    ap.add_argument("--add", type=int, nargs="*", default=[3584], help="sample: ids always included")
    ap.add_argument("--prep", default="experiments/results/explainability/forward_conditions", help="folder of donors.json and pairs.json (construct_vsi_pairs_standing_facing_objects.py)")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th video starting at k")
    ap.add_argument("--limit", type=int, help="stop after this many questions (smoke test)")
    ap.add_argument("--out", default="experiments/results/explainability/forward_conditions")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    assert len(set(args.conditions)) == len(args.conditions)
    donor_conditions = [c for c in args.conditions if c.startswith("donor")]
    from mvp.fusion.model import FusionVL

    df = load_vsibench("full")
    if args.set == "sample":
        docs = sample(df, args.per_type, args.add)
    elif args.set == "partners":
        docs = sample(df, 0, [], json.load(open(f"{ROOT}/{args.prep}/pairs.json"))["partners_outside_sample"])
    else:
        entry = {e["id"]: e for e in json.load(open(f"{ROOT}/{args.prep}/pairs_aligned.json"))["rerun"]}
        docs = sample(df, 0, [], sorted(entry))
        assert len(docs) == len(entry)
        for d in docs:
            e = entry[int(d["id"])]
            assert list(d["options"]) == e["options_printed"] and str(d["ground_truth"]).strip()[0] == e["gt_printed"], d["id"]
            d["options"], d["ground_truth"], d["pair"] = e["options"], e["ground_truth"], e["pair"]
            assert hashlib.sha256(build_prompt(d).encode("utf-8")).hexdigest() == e["prompt_sha256"], d["id"]
    videos = sorted({d["video_path"] for d in docs})
    docs = [d for d in docs if videos.index(d["video_path"]) % n == k]
    rel = lambda v: os.path.relpath(v, ROOT)
    donors = json.load(open(f"{ROOT}/{args.prep}/donors.json"))["donors"] if donor_conditions else {}
    missing = sorted({rel(d["video_path"]) for d in docs} - set(donors)) if donor_conditions else []
    assert not missing, f"no donors for {missing[:3]}"
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/{args.set}_shard{k}of{n}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    print(f"{args.run}: set {args.set}, {len(docs)} questions on {len({d['video_path'] for d in docs})} videos in shard {k}/{n}, "
          f"{len(done)} done, conditions {args.conditions}", flush=True)

    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/experiments/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    tok = m.processor.tokenizer
    if m.vggt is None:
        assert args.conditions == ["clean"], f"arm {m.arm} has no geometry: the only condition is clean"
    print(f"arm {m.arm}, geometry {'after layers ' + str(sorted(m.pairs)) if m.vggt is not None else 'none'}, "
          f"{torch.cuda.get_device_name(0)}, loaded in {time.time() - t0:.0f}s", flush=True)

    def condition(batch, cond, donor_images):
        """Set the geometry of the next forward pass."""
        m._geo = None
        if m.vggt is None or cond == "off":
            return
        if cond == "clean":
            m.set_geometry(batch)
        elif cond == "mirror":
            set_mirrored_geometry(m, batch)
        else:
            m.set_geometry({**batch, "vggt_images": donor_images[cond]})

    video, vis_in, frame_idx, donor_images, written = None, None, None, {}, 0
    for qi, doc in enumerate(docs):
        if int(doc["id"]) in done:
            continue
        if args.limit and written >= args.limit:
            break
        t1 = time.time()
        if doc["video_path"] != video:
            video = doc["video_path"]
            frames, frame_idx = uniform_frames(video, FRAMES)
            vis_in = m.inputs.visual(frames)
            donor_images = {}
            for c in donor_conditions:
                d = m.inputs.visual(uniform_frames(f"{ROOT}/{donors[rel(video)][int(c[5:]) - 1]}", FRAMES)[0])
                assert torch.equal(d["image_grid_thw"], vis_in["image_grid_thw"]), (video, c, "token grid differs")
                assert d["vggt_images"].shape == vis_in["vggt_images"].shape, (video, c, "VGGT input shape differs")
                donor_images[c] = d["vggt_images"].cuda()
        prompt = build_prompt(doc)
        text = m.inputs.text([prompt], vis_in["image_grid_thw"], padding_side="left")
        batch = {key: v.cuda() for key, v in {**vis_in, **text}.items()}
        inp = m.llm_inputs(batch)
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "gt": str(doc["ground_truth"]).strip()[0],
               "video": rel(video), "frame_indices": [int(i) for i in frame_idx], "n_input_tokens": int(batch["input_ids"].shape[1]),
               "donors": {c: donors[rel(video)][int(c[5:]) - 1] for c in donor_conditions},
               "options": list(doc["options"]), "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
               **({"pair": doc["pair"]} if "pair" in doc else {}), "runs": {}}
        for cond in args.conditions:
            condition(batch, cond, donor_images)
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
            finally:
                m._geo = None
            rec["runs"][cond] = read_answer(m, tok, doc, hs)
        rec["seconds"] = time.time() - t1
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        written += 1
        if written <= 3 or written % 20 == 0:
            show = {c: f"{r['margin']:+.2f} {r['pick']}" for c, r in rec["runs"].items()}
            print(f"  [{qi + 1}/{len(docs)}] {doc['id']} {doc['question_type'][21:]} gt {rec['gt']} {show} "
                  f"{time.time() - t1:.1f}s (total {time.time() - t0:.0f}s) mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
