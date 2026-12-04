"""Decoder states of ReVSI-32 prompts, saved for fitting and testing left/right and front/back readouts later. Forward
passes only; no patching, no training. The scene split is applied at analysis time, not here: every prompt is stored.

Prompts (all with the question's own 32-frame video, all 32 frames, the prompt of mvp.benchmarks.revsi):
  direction   every four-option toward question (object_rel_direction_forward_hard), on the original video and on the
              video mirrored left-right (every RGB frame flipped; Qwen vision features and VGGT recomputed on the flipped
              frames, as contrast B of patch_contrast.py). The mirrored label follows from the geometry: left and right
              exchanged, front and back kept (contrast_prep.MIRROR); the signed right coordinate changes sign.
  away        every four-option away question (object_rel_direction_backward_hard), original video only (the diagnostic)
  size        the published object_size_estimation question about the target instance of a toward question (one
              instance: queried_object_ids == [target]), original and mirrored video. The question names the object
              but does not ask where it is (neutral control).
  count       the published object_counting_single question whose only instance is that target (same rule), original
              and mirrored video (neutral control, few questions)

Positions (token indices of the full prompt, chat template included):
  target  the tokens of the target object's name: in a direction or away question its mention in "is the <T> to my";
          in a size question "of the <T>, measured"; in a counting question "How many <T>(s)". A token belongs to the
          name when its characters overlap the name's (as word_tokens of mllp's token_states.py); "clean" is False
          when a token reaches past the name (e.g. merged with "(s").
  last    t, the last prompt position (the answer is read here)

Sites, every layer kept (layer-contiguous arrays, np.load(..., mmap_mode="r")[l] reads one layer):
  res@l   output of decoder layer l (after the fusion, where there is one; patch_donor.Hooks), l = 0..23
  mix@l   output of the softmax self-attention of layer l before the residual addition, l in 3, 7, 11, 15, 19, 23
States are computed under bf16 autocast and stored as float16. Logits are float32: the option letters at t for the
four-option prompts, the 10 most likely tokens at t for every prompt.

Integrity checks on the first prompt of every run (the job stops if one fails):
  final   the model's final norm of res@23 at t equals the last hidden state at t
  layer   res@15 = res@14 + mix@15 + mlp@15 at t and at the target (no fusion after layers 14 and 15)
  tokens  the decoded target tokens contain the target name; printed for the first prompts

Output results/explainability/revsi/states/<run>/:
  res_target_last.npy, res_target_mean.npy, res_last.npy   float16 [24, N, d]
  mix_target_last.npy, mix_last.npy                         float16 [6, N, d]   (layers in meta.json)
  records.jsonl   one line per row: row, prompt kind, condition (original / mirrored), question id, scene, room,
                  dataset, run, seed, frame indices, prompt sha256, token positions, clean, target names, labels
                  (quadrant, side, front/back, signed right and forward coordinates), option logits, top tokens,
                  toward/away pair, matched direction question of a neutral prompt
  meta.json       shapes, layers, prompt list sha256, code revision

Stage "question" (--stage question; a follow-up to the two sites above, added after their confirmation results were
seen): the same prompts, rows and checkpoints, with the residual state of every layer at two positions before the
answer options. The question is complete there and no option letter has been shown, so a letter cannot yet stand for a
quadrant:
  qend    the last token of the question, "?" (the question text ends "... to my front-left, front-right, back-left, or
          back-right?"; for a neutral question the "?" that ends it)                                       primary
  preopt  the last token before the first option letter: the line break after "Options:" (for a neutral question,
          which has no options, the line break after the question)                                         comparison
Both are asserted on every row (the token at qend is "?", the token after preopt is "A" or "Answer"). Output
res_qend.npy, res_preopt.npy (float16 [24, N, d]), records_question.jsonl (row, positions, option logits, pick, and the
largest difference of an option logit and of res@23 at t from the first extraction of the same row) and
meta_question.json. The row order is the one of the first extraction (plan sha256 asserted equal).

  python -m mvp.mechanistic_interpretability.shared.states --run 2B_v10_xa3_qknu_s0
  python -m mvp.mechanistic_interpretability.shared.states --run 2B_v10_xa3_qknu_s0 --stage question
"""
import argparse, collections, hashlib, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.contrast_prep import MIRROR
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import MCA_POST, MEDIA, PRE, letters, prompt, snapshot

NA_POST = "Answer the question using a single integer or decimal number."     # mvp.benchmarks.revsi on main
FRAMES = 32
N_LAYERS = 24
SOFT = [3, 7, 11, 15, 19, 23]


def room(s):
    """Rooms for the split: two visits of one ScanNet or MultiScan room are one room; the ScanNet++ pair that looks like
    one room (object names and floor area, revsi_labels audit) is one room."""
    if s.startswith("scene_"):
        return "_".join(s.split("_")[:2])
    if s.startswith("scene"):
        return s.split("_")[0]
    return {"bde1e479ad": "21d970d8de"}.get(s, s)


def plan(prep):
    """The ordered list of prompts (one dict per row), grouped by video and condition."""
    import pandas as pd
    df = pd.read_parquet(f"{snapshot()}/32_frame/test-00000-of-00001.parquet")
    lab = {r["id"]: r for r in json.load(open(f"{ROOT}/{prep}/labels.json"))["labels"]}
    pairs = json.load(open(f"{ROOT}/{prep}/pairs.json"))["pairs"]
    pair_of = {p[k]: i for i, p in enumerate(pairs) for k in ("toward", "away")}
    q = {int(r["id"]): r for r in df.to_dict("records")}
    single = collections.defaultdict(list)                                  # (scene, instance) -> neutral questions
    for r in q.values():
        if r["question_type"] in ("object_size_estimation", "object_counting_single") and len(r["queried_object_ids"]) == 1:
            single[(r["scene_id"], int(r["queried_object_ids"][0]))].append(int(r["id"]))
    rows = []
    for i in sorted(lab):
        L = lab[i]
        if not L["four"]:
            continue
        kind = "away" if L["away"] else "direction"
        side, fb = L["answer"].split("-")[1], L["answer"].split("-")[0]
        base = {"id": i, "scene": L["scene"], "room": room(L["scene"]), "dataset": L["dataset"], "target_name": L["names"][2],
                "names": L["names"], "pair": pair_of.get(i), "question": q[i]["question"], "options": L["options"], "gt": L["gt"]}
        for cond in (("original", "mirrored") if kind == "direction" else ("original",)):
            mir = cond == "mirrored"
            quad = MIRROR[L["answer"]] if mir else L["answer"]
            gt = {v: k for k, v in letters(L["options"]).items()}[quad]
            rows.append({**base, "kind": kind, "condition": cond, "gt": gt, "quadrant": quad, "side": quad.split("-")[1],
                         "front_back": fb, "right": -L["right"] if mir else L["right"], "forward": L["forward"],
                         "letter_to_direction": letters(L["options"])})
        if kind == "direction":
            for n in sorted(single.get((L["scene"], L["ids"][2]), [])):
                kn = "size" if q[n]["question_type"] == "object_size_estimation" else "count"
                for cond in ("original", "mirrored"):
                    mir = cond == "mirrored"
                    rows.append({"id": n, "scene": L["scene"], "room": room(L["scene"]), "dataset": L["dataset"],
                                 "target_name": L["names"][2], "names": [L["names"][2]], "pair": None, "question": q[n]["question"],
                                 "options": None, "gt": str(q[n]["ground_truth"]), "kind": kn, "condition": cond, "matched": i,
                                 "quadrant": MIRROR[L["answer"]] if mir else L["answer"], "side": (MIRROR[L["answer"]] if mir else L["answer"]).split("-")[1],
                                 "front_back": fb, "right": -L["right"] if mir else L["right"], "forward": L["forward"]})
    order = {"direction": 0, "away": 1, "size": 2, "count": 3}
    rows.sort(key=lambda r: (r["scene"], r["condition"], order[r["kind"]], r["id"], r.get("matched") or 0))
    for k, r in enumerate(rows):
        r["row"] = k
        r["video"] = f"{MEDIA}/{r['scene']}.mp4"
        r["prompt"] = prompt(r["question"], r["options"]) if r["options"] else PRE + "\n" + r["question"] + "\n" + NA_POST
    return rows


def name_span(row):
    """(start, end) of the target name in the prompt text."""
    text, name = row["prompt"], row["target_name"]
    key = {"direction": f"is the {name} to my", "away": f"is the {name} to my", "size": f"of the {name}, measured",
           "count": f"How many {name}(s)"}[row["kind"]]
    assert text.count(key) == 1, (row["id"], key)
    a = text.index(key) + key.index(name)
    return a, a + len(name)


def offsets(tok, ids, prompt_text, image_token_id):
    """(index of the first token after the video, character offsets of the tokens from there on in prompt coordinates:
    token start + k covers the characters off[k]..off[k + 1])."""
    vis = [i for i, x in enumerate(ids) if x == image_token_id]
    start = vis[-1] + 1
    pieces = [tok.decode([x]) for x in ids[start:]]
    text = "".join(pieces)
    at = text.index(prompt_text.split("\n", 1)[0])                       # the prompt starts after <|vision_end|>
    assert text[at:at + len(prompt_text)] == prompt_text, "the decoded prompt differs from the prompt text"
    return start, np.cumsum([0] + [len(p) for p in pieces]) - at


def question_tokens(tok, ids, row, image_token_id):
    """(qend, preopt): the last token of the question, and the last token before the first option letter (or, without
    options, before the answer instruction)."""
    text, q = row["prompt"], row["question"]
    start, off = offsets(tok, ids, text, image_token_id)
    assert text.count(q) == 1
    a = text.index(q); b = a + len(q)
    own = [k for k in range(len(off) - 1) if off[k] < b and off[k + 1] > a]
    qend = own[-1]
    assert off[qend + 1] == b and tok.decode([ids[start + qend]]) == "?", (row["row"], tok.decode([ids[start + qend]]))
    key = "\nOptions:\n" if row["options"] else "\n"
    nxt = text.index(key, b) + len(key)                                  # first character of "A. ..." or of the instruction
    assert nxt == b + len(key)
    pre = max(k for k in range(len(off) - 1) if off[k] < nxt)
    assert off[pre + 1] == nxt and pre > qend and tok.decode([ids[start + pre]]) == "\n", (row["row"], tok.decode([ids[start + pre]]))
    assert tok.decode([ids[start + pre + 1]]).strip() == ("A" if row["options"] else "Answer"), (row["row"], tok.decode([ids[start + pre + 1]]))
    return start + qend, start + pre


def target_tokens(tok, ids, prompt_text, span, image_token_id):
    """Token positions whose characters overlap the name, and whether they all lie inside it."""
    start, off = offsets(tok, ids, prompt_text, image_token_id)
    a, b = span
    own = [k for k in range(len(off) - 1) if off[k] < b and off[k + 1] > a]
    # a token may start with the space before the name (not counted as overlap) but must not reach past the name
    clean = all(off[k + 1] <= b and (off[k] >= a or prompt_text[off[k]:a].isspace()) for k in own)
    return [start + k for k in own], clean


def main():
    import torch
    from PIL import Image
    from mvp.fusion.inputs import uniform_frames
    from mvp.fusion.model import FusionVL
    from mvp.mechanistic_interpretability.activation_patching.patch_donor import Hooks
    from mvp.mechanistic_interpretability.activation_patching.patch_modules import component_sites
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/revsi")
    ap.add_argument("--out", default="results/explainability/revsi/states")
    ap.add_argument("--rev", default="", help="git revision of the code")
    ap.add_argument("--limit", type=int, help="only the first N rows (smoke test; writes to <out>/smoke)")
    ap.add_argument("--stage", default="answer", choices=["answer", "question"],
                    help="answer: the target-word and last-position states; question: res@l at qend and preopt")
    args = ap.parse_args()
    Q = args.stage == "question"
    sfx = "_question" if Q else ""
    rows = plan(args.prep)
    if args.limit:
        rows, args.out = rows[:args.limit], f"{args.out}/smoke"
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    N = len(rows)
    plan_sha = hashlib.sha256(json.dumps([[r["row"], r["kind"], r["condition"], r["id"], r["prompt"]] for r in rows]).encode()).hexdigest()

    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    tok = m.processor.tokenizer
    image_token_id = m.qwen.config.image_token_id
    layers = m.qwen.model.language_model.layers
    assert len(layers) == N_LAYERS and all(layers[l].block_type == "full_attention" for l in SOFT)
    sites, _ = component_sites(m)
    fused = sorted(m.pairs) if m.vggt is not None else []
    assert all(l < 14 for l in fused), f"fusion after layer {fused}: the layer check assumes none after 14 and 15"
    letter_id = {a: tok(a, add_special_tokens=False).input_ids for a in "ABCD"}
    assert all(len(v) == 1 for v in letter_id.values())
    d = m.qwen.config.text_config.hidden_size if hasattr(m.qwen.config, "text_config") else m.qwen.config.hidden_size

    meta_path = f"{out}/meta{sfx}.json"
    first = None
    assert not Q or args.limit or os.path.exists(f"{out}/meta.json"), "the question stage follows the first extraction"
    if Q and os.path.exists(f"{out}/meta.json"):                             # the first extraction of the same rows
        m0 = json.load(open(f"{out}/meta.json"))
        assert m0["plan_sha256"] == plan_sha and m0["rows"] == N, "the prompt list differs from the first extraction"
        first = {"recs": [json.loads(l) for l in open(f"{out}/records.jsonl")], "res_last": np.load(f"{out}/res_last.npy", mmap_mode="r")}
        first["recs"] = {r["row"]: r for r in first["recs"]}
        assert len(first["recs"]) == N
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        assert meta["plan_sha256"] == plan_sha and meta["rows"] == N, "the prompt list changed since the arrays were made"
        mode = "r+"
    else:
        meta = {"rule": "see src/mvp/mechanistic_interpretability/shared/states.py", "run": args.run, "step": args.step, "rev": args.rev, "rows": N, "d": d,
                "res_layers": list(range(N_LAYERS)), "mix_layers": [] if Q else SOFT, "fusion_after_layers": fused, "arm": m.arm,
                "stage": args.stage,
                "plan_sha256": plan_sha, "kinds": dict(collections.Counter(f"{r['kind']}/{r['condition']}" for r in rows))}
        json.dump(meta, open(meta_path, "w"), indent=1)
        mode = "w+"
    arr = {}
    names = ((("res_qend", N_LAYERS), ("res_preopt", N_LAYERS)) if Q else
             (("res_target_last", N_LAYERS), ("res_target_mean", N_LAYERS), ("res_last", N_LAYERS), ("mix_target_last", len(SOFT)), ("mix_last", len(SOFT))))
    for name, nl in names:
        arr[name] = np.lib.format.open_memmap(f"{out}/{name}.npy", mode=mode, dtype=np.float16, shape=(nl, N, d))
    rec_path = f"{out}/records{sfx}.jsonl"
    done = set()
    if os.path.exists(rec_path):
        for l in open(rec_path):
            try:
                done.add(json.loads(l)["row"])
            except json.JSONDecodeError:                                     # a line cut by a stopped job: redone
                pass
    fh = open(rec_path, "a")
    print(f"{args.run}: arm {m.arm}, fusion after {fused}, {torch.cuda.get_device_name(0)}, {N} rows "
          f"{meta['kinds']}, {len(done)} done, loaded in {time.time() - t0:.0f}s", flush=True)

    record = [f"res@{l}" for l in range(N_LAYERS)] + ([] if Q else [f"mix@{l}" for l in SOFT] + ["mlp@15"])
    key, vis_in, frame_idx, checked = None, None, None, False
    for r in rows:
        if r["row"] in done:
            continue
        if (r["video"], r["condition"]) != key:
            key = (r["video"], r["condition"])
            frames, frame_idx = uniform_frames(r["video"], FRAMES)
            assert len(frames) == FRAMES, (r["video"], len(frames))
            if r["condition"] == "mirrored":
                frames = [f.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for f in frames]
            vis_in = m.inputs.visual(frames)
        batch = {k: v.cuda() for k, v in {**vis_in, **m.inputs.text([r["prompt"]], vis_in["image_grid_thw"], padding_side="left")}.items()}
        inp = m.llm_inputs(batch)
        ids = batch["input_ids"][0].tolist()
        pos, clean = target_tokens(tok, ids, r["prompt"], name_span(r), image_token_id)
        assert pos and r["target_name"].replace(" ", "") in "".join(tok.decode([ids[p]]) for p in pos).replace(" ", ""), (r["row"], [tok.decode([ids[p]]) for p in pos])
        t = len(ids) - 1
        m._geo = None
        if m.vggt is not None:
            m.set_geometry(batch)
        try:
            with Hooks(m, sites, record=record) as h, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
        finally:
            m._geo = None
        rec = h.rec
        if Q:
            qend, pre = question_tokens(tok, ids, r, image_token_id)
            assert pos[-1] < qend < pre < t
            for l in range(N_LAYERS):
                x = rec[f"res@{l}"]
                arr["res_qend"][l, r["row"]] = x[qend].float().cpu().numpy()
                arr["res_preopt"][l, r["row"]] = x[pre].float().cpu().numpy()
            lg = hs[0, t].float() @ m.qwen.lm_head.weight.float().T
            z = {a: lg[letter_id[a][0]].item() for a in letters(r["options"])} if r["options"] else None
            out_rec = {"row": r["row"], "id": r["id"], "kind": r["kind"], "condition": r["condition"], "scene": r["scene"],
                       "n_tokens": len(ids), "last": t, "target_last": pos[-1], "qend": qend, "preopt": pre,
                       "tokens_qend_to_preopt": [tok.decode([ids[p]]) for p in range(qend, pre + 2)],
                       "logits": z, "pick": max(z, key=z.get) if z else None,
                       "prompt_sha256": hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest()}
            if first is not None:
                f0 = first["recs"][r["row"]]
                assert f0["prompt_sha256"] == out_rec["prompt_sha256"] and f0["last"] == t and f0["target_positions"][-1] == pos[-1]
                x23 = rec["res@23"][t].float().cpu().numpy(); x0 = np.asarray(first["res_last"][23, r["row"]], np.float32)
                out_rec["first"] = {"pick": f0["pick"], "max_logit_diff": max(abs(z[a] - f0["logits"][a]) for a in z) if z else None,
                                    "res23_t_rel_diff": float(np.abs(x23 - x0).max() / np.abs(x0).max())}
            if r["row"] < 3:
                print(f"  row {r['row']} {r['kind']}/{r['condition']} id {r['id']}: qend {qend}, preopt {pre}, t {t}, tokens "
                      f"{out_rec['tokens_qend_to_preopt']}, pick {out_rec['pick']}, first {out_rec.get('first')}", flush=True)
            fh.write(json.dumps(out_rec) + "\n"); fh.flush()
            if r["row"] % 100 == 0:
                for a in arr.values():
                    a.flush()
                print(f"  [{r['row'] + 1}/{N}] {time.time() - t0:.0f}s, mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
            continue
        if not checked:
            norm = m.qwen.model.language_model.norm
            fin = (norm(rec["res@23"][t:t + 1].unsqueeze(0)).float()[0, 0] - hs[0, t].float()).abs().max().item()
            lay = max((rec["res@15"][p].float() - rec["res@14"][p].float() - rec["mix@15"][p].float() - rec["mlp@15"][p].float()).abs().max().item()
                      / rec["res@15"][p].float().abs().max().item() for p in (t, pos[-1]))
            print(f"  checks: final norm max |diff| {fin:.2e}; res@15 - (res@14 + mix@15 + mlp@15) max rel {lay:.2e}", flush=True)
            assert fin < 1e-2 and lay < 2e-2, "hook check failed"
            checked = True
        for l in range(N_LAYERS):
            x = rec[f"res@{l}"]
            arr["res_target_last"][l, r["row"]] = x[pos[-1]].float().cpu().numpy()
            arr["res_target_mean"][l, r["row"]] = x[pos].float().mean(0).cpu().numpy()
            arr["res_last"][l, r["row"]] = x[t].float().cpu().numpy()
        for j, l in enumerate(SOFT):
            arr["mix_target_last"][j, r["row"]] = rec[f"mix@{l}"][pos[-1]].float().cpu().numpy()
            arr["mix_last"][j, r["row"]] = rec[f"mix@{l}"][t].float().cpu().numpy()
        lg = hs[0, t].float() @ m.qwen.lm_head.weight.float().T
        top = lg.topk(10)
        z = {a: lg[letter_id[a][0]].item() for a in letters(r["options"])} if r["options"] else None
        out_rec = {k: v for k, v in r.items() if k not in ("prompt", "video")}
        out_rec.update(run=args.run, seed=int(args.run.rsplit("_s", 1)[1]), frame_indices=[int(i) for i in frame_idx],
                       prompt_sha256=hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest(), n_tokens=len(ids), last=t,
                       target_positions=pos, target_tokens=[tok.decode([ids[p]]) for p in pos], clean=clean, logits=z,
                       pick=max(z, key=z.get) if z else None, top=[[tok.decode([int(i)]), float(v)] for v, i in zip(top.values, top.indices)])
        if r["row"] < 3:
            print(f"  row {r['row']} {r['kind']}/{r['condition']} id {r['id']}: target tokens {out_rec['target_tokens']} at {pos}, clean {clean}, "
                  f"t {t} ({tok.decode([ids[t]])!r}), pick {out_rec['pick']}, top {out_rec['top'][0][0]!r}", flush=True)
        fh.write(json.dumps(out_rec) + "\n"); fh.flush()
        if r["row"] % 100 == 0:
            for a in arr.values():
                a.flush()
            print(f"  [{r['row'] + 1}/{N}] {time.time() - t0:.0f}s, mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
    for a in arr.values():
        a.flush()
    if Q and first is not None:
        fh.close()
        R = [json.loads(l) for l in open(rec_path)]
        assert sorted(x["row"] for x in R) == list(range(N)), "rows missing or repeated"
        four = [x for x in R if x["logits"]]
        chk = {"rows": len(R), "four_option_rows": len(four), "same_pick_as_first": sum(x["pick"] == x["first"]["pick"] for x in four),
               "max_logit_diff": max(x["first"]["max_logit_diff"] for x in four),
               "median_logit_diff": float(np.median([x["first"]["max_logit_diff"] for x in four])),
               "max_res23_t_rel_diff": max(x["first"]["res23_t_rel_diff"] for x in R)}
        json.dump({**json.load(open(meta_path)), "agreement_with_first_extraction": chk}, open(meta_path, "w"), indent=1)
        print("agreement with the first extraction:", chk, flush=True)
    print(f"done {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
