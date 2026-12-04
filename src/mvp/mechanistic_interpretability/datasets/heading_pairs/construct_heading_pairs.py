"""CPU selection check of the ReVSI observer-heading study and the item list its runs read. No model is loaded: the
tokenizer and image processor of Qwen3.5-2B, the benchmark's 3D annotation and its videos only. A follow-up to the mirror
study (interchange, das_method): there the source of an edit was the same question on the mirrored video; here
it is another question about the same video in which the observer faces another object.

The inputs are the frozen manifests of the hand-off archive (copied unchanged to <out>/handoff/, hashes checked against
its SHA256SUMS). Nothing is filtered here: every disagreement is written to <out>/select/check.json and printed.

Terms
  heading pair   two generated four-option questions about one video with the same anchor (where the observer stands) and
                 the same target, and two facing objects. Member 0 and member 1 are heading_index 1 and 2 of the manifest.
                 Both members show the same option list. side-only: the correct quadrant differs in left/right only;
                 front/back-only: in front/back only.
  reflection     the same question on the video with every frame flipped left-right; the correct side is exchanged
  spans          token ranges [lo, hi) of the anchor, facing and target names, relative to the first token of the question
                 ("If"), as in the manifest
  parts          a partition of the question tokens (first token of the question .. "?"), used by every edit:
                   prefix  "If I am standing by the <anchor>"     identical in both members of a heading pair
                   facing  the facing name
                   target  the target name
                   pre     the other tokens before the target name (" and facing the", ", is the")
                   post    the tokens after the target name (" to my front-left, ... or back-right?")

Checks (check.json): hashes; the room partition of the packaged split; object ids against names; quadrants and angular
margins recomputed from the 3D boxes (revsi_labels.coordinates); pair types, option letters and the reflected labels; the
published question where the manifest names one; videos and their 32 frame indices; and, on the fully rendered input
(system prompt, 32 frames, chat template), the spans, the alignment of the two members (same tokens outside the facing
name, facing names of equal length), the option lines (four lines of five tokens, also with permuted letters) and the
query token of the colour and direction prompts.

Output <out>/select/: items.json (pairs, their members and reflected labels, parts; the colour/direction contexts),
check.json.

  python -m mvp.mechanistic_interpretability.datasets.heading_pairs.construct_heading_pairs --handoff <extracted archive> [--out results/explainability/revsi/heading_v1]
"""
import argparse, collections, csv, hashlib, json, os, shutil, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.activation_patching.contrast_prep import MIRROR
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import TAIL, segments
from mvp.mechanistic_interpretability.datasets.orientation_subspace_dataset.revsi_labels import MEDIA, TEXT, coordinates, letters, prompt, snapshot
from mvp.mechanistic_interpretability.shared.states import FRAMES, offsets
from mvp.mechanistic_interpretability.shared.steering import QUADS

OUT = "results/explainability/revsi/heading_v1"
COPIED = ("README.md", "SHA256SUMS", "agent", "inputs", "plan/Study_plan.md", "plan/revsi_heading_protocol.md", "tools")
PARTS = ("prefix", "facing", "pre", "target", "post")
SHIFTS = (1, 2, 3)                                    # label-only control: line j shows the letter j + shift (mod 4)
sha_file = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
option_list = lambda texts, shift=0: [f"{'ABCD'[(j + shift) % 4]}. {t}" for j, t in enumerate(texts)]


def read_csv(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def quadrant(c):
    return ("front" if c["forward"] > 0 else "back") + "-" + ("right" if c["right"] > 0 else "left")


def name_spans(tok, ids, text, question, image_token_id):
    """Token ranges [lo, hi) of the three names of a question, absolute; a token belongs to a name when its characters
    overlap the name's. clean: no token reaches past a name."""
    start, off = offsets(tok, ids, text, image_token_id)
    a0, mt = text.index(question), TEXT.search(question)
    out, clean = {}, True
    for role, g in (("anchor", 1), ("facing", 2), ("target", 3)):
        a, b = a0 + mt.start(g), a0 + mt.end(g)
        own = [k for k in range(len(off) - 1) if off[k] < b and off[k + 1] > a]
        assert own == list(range(own[0], own[-1] + 1))
        clean &= all(off[k + 1] <= b and (off[k] >= a or text[off[k]:a].isspace()) for k in own)
        out[role] = [start + own[0], start + own[-1] + 1]
    return out, clean


def parts_of(spans, q0, qend):
    """The partition of the question tokens q0..qend into PARTS, as lists of absolute ranges."""
    a, f, t = spans["anchor"], spans["facing"], spans["target"]
    assert q0 < a[0] < a[1] < f[0] < f[1] < t[0] < t[1] <= qend, (spans, q0, qend)
    P = {"prefix": [[q0, a[1]]], "facing": [f], "pre": [[a[1], f[0]], [f[1], t[0]]], "target": [t], "post": [[t[1], qend + 1]]}
    cover = sorted(x for rs in P.values() for lo, hi in rs for x in range(lo, hi))
    assert cover == list(range(q0, qend + 1))
    return P


CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heading_pairs.csv")


def write_csv(out=OUT):
    """heading_pairs.csv from the frozen item list (<out>/select/items.json): one row per heading pair, both members."""
    I = json.load(open(f"{ROOT}/{out}/select/items.json"))
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "pair_id", "pair_type", "dataset", "room", "scene", "video", "anchor", "target", "options",
                    "facing_0", "question_0", "answer_0", "letter_0", "facing_1", "question_1", "answer_1", "letter_1"])
        for p in I["pairs"]:
            m0, m1 = p["members"]
            w.writerow([p["pair"], p["pair_id"], p["pair_type"], p["dataset"], p["room"], p["scene"], os.path.relpath(p["video"], ROOT),
                        p["anchor"], p["target"], " | ".join(p["options"]),
                        m0["facing"], m0["question"], m0["quadrant"], m0["letter"], m1["facing"], m1["question"], m1["quadrant"], m1["letter"]])
    types = [p["pair_type"] for p in I["pairs"]]
    print(f"{len(types)} pairs in {len({p['room'] for p in I['pairs']})} rooms ({types.count('side-only')} side-only, "
          f"{types.count('front/back-only')} front/back-only) -> {os.path.relpath(CSV, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="only write the dataset csv from the frozen item list")
    ap.add_argument("--handoff", help="the extracted hand-off archive (required unless --csv)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--prep", default="results/explainability/revsi")
    args = ap.parse_args()
    if args.csv:
        return write_csv(args.out)
    assert args.handoff, "--handoff is required"
    out, H = f"{ROOT}/{args.out}", os.path.abspath(args.handoff)
    os.makedirs(f"{out}/select", exist_ok=True)
    bad = []                                                               # every discrepancy, never filtered silently

    def note(what, **k):
        bad.append({"what": what, **k})
        print("DISCREPANCY", what, k, flush=True)

    # ---- the frozen inputs: hashes, copied unchanged ----
    sums = {l.split(None, 1)[1].strip(): l.split()[0] for l in open(f"{H}/SHA256SUMS")}
    for rel, h in sums.items():
        if sha_file(f"{H}/{rel}") != h:
            note("hash", file=rel)
    dst = f"{out}/handoff"
    for rel in COPIED:
        s, d = f"{H}/{rel}", f"{dst}/{rel}"
        if os.path.exists(d):
            continue                                                       # the packaged inputs are never overwritten
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copytree(s, d) if os.path.isdir(s) else shutil.copy2(s, d)
    for rel, h in sums.items():
        if os.path.exists(f"{dst}/{rel}") and sha_file(f"{dst}/{rel}") != h:
            note("hash of the copy", file=rel)
    split_sha = sha_file(f"{ROOT}/{args.prep}/split.json")
    if split_sha != sums["inputs/split.json"]:
        note("split hash", repo=split_sha, packaged=sums["inputs/split.json"])
    split = json.load(open(f"{dst}/inputs/split.json"))
    room_of = {s: k for k, v in split["rooms"].items() for s in v["scenes"]}
    pairs_csv = read_csv(f"{dst}/inputs/revsi_heading_confirmation.csv")
    mirror_csv = read_csv(f"{dst}/inputs/revsi_heading_mirror_shortcut_test.csv")
    colour_csv = read_csv(f"{dst}/inputs/revsi_colour_direction_contexts.csv")

    # ---- geometry and published questions ----
    import pandas as pd
    root = snapshot()
    ann = {s["scene_id"]: {o["id"]: o for o in s["objects"]} for s in json.load(open(f"{root}/metadata/3d_annotation.json"))}
    vis = {k: {v["object_id"]: v for v in vs} for k, vs in json.load(open(f"{root}/metadata/obj_visibility.json")).items()}
    frame_idx = json.load(open(f"{root}/metadata/sampled_video_frame_idx.json"))
    df = pd.read_parquet(f"{root}/32_frame/test-00000-of-00001.parquet")
    pub = {int(r["id"]): r for r in df.to_dict("records")}
    mir = collections.defaultdict(dict)
    for r in mirror_csv:
        mir[r["pair_id"]][int(r["heading_index"]), r["video_condition"]] = r
    centre = lambda sc, i: np.array(ann[sc][i]["obb"]["center"], float)

    pairs = []
    for k, r in enumerate(pairs_csv):
        sc, pid = r["scene_id"], r["pair_id"]
        ida, idt, idf = int(r["anchor_id"]), int(r["target_id"]), [int(r["facing_1_id"]), int(r["facing_2_id"])]
        if sc not in ann or split["scenes"].get(sc) != "confirmation" or room_of.get(sc) != r["room_id"]:
            note("scene, partition or room", pair=pid, scene=sc, partition=split["scenes"].get(sc), room=room_of.get(sc))
        names = {"anchor": r["anchor"], "target": r["target"], "facing": [r["facing_1"], r["facing_2"]]}
        got = {"anchor": ann[sc][ida]["name"], "target": ann[sc][idt]["name"], "facing": [ann[sc][i]["name"] for i in idf]}
        if got != names or len({ida, idt, *idf}) != 4:
            note("object names", pair=pid, manifest=names, annotation=got)
        if not all(vis[sc][i]["visibility_32"] for i in (ida, idt, *idf)):
            note("an object is not visible in the 32 frames", pair=pid)
        texts = [r[f"option_{a}"] for a in "ABCD"]
        opts = option_list(texts)
        if sorted(texts) != sorted(QUADS):
            note("option texts", pair=pid, options=texts)
        members = []
        for j in (0, 1):
            c = coordinates(centre(sc, ida), centre(sc, idf[j]), centre(sc, idt), False, "z")
            q, question = quadrant(c), r[f"prompt_{j + 1}"]
            margin = min(abs(c["angle"]) % 90, 90 - abs(c["angle"]) % 90)
            mt = TEXT.search(question)
            if not mt or list(mt.groups()) != [names["anchor"], names["facing"][j], names["target"]] or "opposite direction" in question:
                note("question text", pair=pid, member=j, question=question)
            if q != r[f"quadrant_{j + 1}"] or abs(margin - float(r[f"angular_margin_{j + 1}_deg"])) > 1e-3:
                note("quadrant or margin", pair=pid, member=j, recomputed=[q, margin], manifest=[r[f"quadrant_{j + 1}"], r[f"angular_margin_{j + 1}_deg"]])
            letter = {v: a for a, v in letters(opts).items()}[r[f"quadrant_{j + 1}"]]
            if letter != r[f"answer_letter_{j + 1}"]:
                note("answer letter", pair=pid, member=j, letter=letter, manifest=r[f"answer_letter_{j + 1}"])
            pid_pub = r[f"matching_published_id_{j + 1}"]
            if pid_pub:
                p = pub[int(pid_pub)]
                same = p["question"] == question and p["scene_id"] == sc and [int(i) for i in p["queried_object_ids"]] == [ida, idf[j], idt]
                if not same or letters([str(o) for o in p["options"]])[str(p["ground_truth"]).strip()] != r[f"quadrant_{j + 1}"]:
                    note("published question", pair=pid, member=j, published=int(pid_pub))
            m = {}
            for cond, exp in (("original", r[f"quadrant_{j + 1}"]), ("horizontal_reflection_all_frames", MIRROR[r[f"quadrant_{j + 1}"]])):
                row = mir[pid].get((j + 1, cond))
                ok = row is not None and row["question"] == question and row["expected_quadrant"] == exp and \
                    row["correct_letter"] == {v: a for a, v in letters(opts).items()}[exp] and int(row["facing_id"]) == idf[j] and \
                    f"{row['expected_front_back']}-{row['expected_side']}" == exp and all(row[f"option_{a}"] == r[f"option_{a}"] for a in "ABCD")
                if not ok:
                    note("reflection manifest row", pair=pid, member=j, condition=cond)
                m[cond] = exp
            members.append({"question": question, "prompt": prompt(question, opts), "facing_id": idf[j], "facing": names["facing"][j],
                            "quadrant": r[f"quadrant_{j + 1}"], "letter": letter, "quadrant_reflected": m["horizontal_reflection_all_frames"],
                            "right": c["right"], "forward": c["forward"], "angle": c["angle"], "margin_deg": float(margin),
                            "published_id": int(pid_pub) if pid_pub else None})
        q1, q2 = members[0]["quadrant"], members[1]["quadrant"]
        fb, lr = q1.split("-")[0] != q2.split("-")[0], q1.split("-")[1] != q2.split("-")[1]
        kind = {(False, True): "side-only", (True, False): "front/back-only"}.get((fb, lr))
        if kind != r["pair_type"]:
            note("pair type", pair=pid, recomputed=kind, manifest=r["pair_type"])
        pairs.append({"pair": k, "pair_id": pid, "room": r["room_id"], "dataset": r["dataset"], "scene": sc, "video": f"{MEDIA}/{sc}.mp4",
                      "pair_type": r["pair_type"], "stratum": r["stratum"], "order_in_room": int(r["room_axis_selection_order"]),
                      "anchor_id": ida, "target_id": idt, "anchor": names["anchor"], "target": names["target"],
                      "option_texts": texts, "options": opts, "members": members,
                      "manifest_spans": {x: [int(r[f"{x}_start"]), int(r[f"{x}_stop"])] for x in ("anchor", "facing", "target")},
                      "qa_token_count": int(r["qa_token_count"])})
    if len(mirror_csv) != 4 * len(pairs) or any(len(v) != 4 for v in mir.values()):
        note("reflection manifest size", rows=len(mirror_csv))

    contexts = []
    for k, r in enumerate(colour_csv):
        sc = r["scene_id"]
        ids = {x: int(r[f"{x}_id"]) for x in ("anchor", "facing", "target")}
        c = coordinates(centre(sc, ids["anchor"]), centre(sc, ids["facing"]), centre(sc, ids["target"]), False, "z")
        if any(ann[sc][i]["name"] != r[x] for x, i in ids.items()) or quadrant(c) != r["direction_label"] or room_of.get(sc) != r["room_id"] \
                or split["scenes"].get(sc) != "confirmation":
            note("colour/direction context", context=r["context_id"])
        lead = f"If I am standing by the {r['anchor']} and facing the {r['facing']}, consider the {r['target']}."
        if r["direction_prompt"] != lead + "\nWhat is its direction?\nAnswer:" or r["colour_prompt"] != lead + "\nWhat is its colour?\nAnswer:":
            note("colour/direction prompt text", context=r["context_id"])
        if r["colour_label"] or r["colour_label_status"] != "unverified":
            note("a colour label is present; the manifest was described as having none", context=r["context_id"])
        contexts.append({"context": k, "context_id": r["context_id"], "room": r["room_id"], "dataset": r["dataset"], "scene": sc,
                         "video": f"{MEDIA}/{sc}.mp4", "ids": ids, "names": {x: r[x] for x in ids}, "direction_label": r["direction_label"],
                         "source_pair_ids": r["source_pair_ids"].split(";") if r["source_pair_ids"] else [],
                         "prompts": {"direction": r["direction_prompt"], "colour": r["colour_prompt"]}})

    # ---- the rendered input: tokens of every prompt after the video of its scene ----
    from transformers import AutoProcessor
    from mvp.fusion.inputs import EVAL_PIXELS, InputBuilder, uniform_frames
    builder = InputBuilder(AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B", **EVAL_PIXELS))
    tok, img = builder.tok, builder.image_token_id
    scenes, tk = {}, {"pairs": 0, "aligned": 0, "spans_equal_manifest": 0, "label_orders": 0, "contexts": 0, "query_same_position": 0}
    for sc in sorted({p["scene"] for p in pairs} | {c["scene"] for c in contexts}):
        path = f"{MEDIA}/{sc}.mp4"
        if not os.path.exists(path):
            note("video missing", scene=sc)
            continue
        frames, idx = uniform_frames(path, FRAMES)
        grid = builder.visual(frames)["image_grid_thw"]
        n_per = [int(h // 2) * int(w // 2) for _, h, w in grid.tolist()]
        scenes[sc] = {"frames": len(frames), "frame_indices": [int(i) for i in idx], "source_frame_indices": frame_idx.get(sc, {}).get("32-frame"),
                      "size": list(frames[0].size), "grid_thw": grid[0].tolist(), "visual_tokens": int(sum(n_per))}
        if len(frames) != FRAMES or len(set(map(tuple, grid.tolist()))) != 1:
            note("frames", scene=sc, n=len(frames))
        render = lambda text: builder.text([text], grid, padding_side="left")["input_ids"][0].tolist()
        for p in [p for p in pairs if p["scene"] == sc]:
            S = []
            for mb in p["members"]:
                ids = render(mb["prompt"])
                g = segments(tok, ids, {"prompt": mb["prompt"], "question": mb["question"]}, img)
                sp, clean = name_spans(tok, ids, mb["prompt"], mb["question"], img)
                q0, qend = g["seg"]["anchor"][0], g["qend"]
                opt = [tok.decode([x]) for x in ids[qend + 5:qend + 25]]
                lines_ok = all(opt[5 * j] == "ABCD"[j] and opt[5 * j + 1] == "." and opt[5 * j + 4] == "\n"
                               and "".join(opt[5 * j + 2:5 * j + 4]).strip() == p["option_texts"][j] for j in range(4))
                if not (clean and g["straddle"] == 0 and g["T"] - qend == TAIL and g["seg"]["options"] == [qend + 5, qend + 24] and g["seg"]["instr"][0] == qend + 24 and lines_ok):
                    note("tokens of the prompt", pair=p["pair_id"], clean=clean, straddle=g["straddle"], tail=g["T"] - qend, options=opt)
                S.append({"ids": ids, "g": g, "sp": sp, "q0": q0, "qend": qend, "rel": {x: [r[0] - q0, r[1] - q0] for x, r in sp.items()}})
            a, b = S
            f0, f1 = a["sp"]["facing"]
            aligned = len(a["ids"]) == len(b["ids"]) and a["sp"] == b["sp"] and a["ids"][:f0] == b["ids"][:f0] and a["ids"][f1:] == b["ids"][f1:] \
                and a["ids"][f0:f1] != b["ids"][f0:f1]
            tk["pairs"] += 1
            tk["aligned"] += aligned
            if not aligned:
                note("the two members are not aligned token by token", pair=p["pair_id"])
            eq = a["rel"] == p["manifest_spans"] == b["rel"]
            tk["spans_equal_manifest"] += eq
            if not eq:
                note("spans differ from the manifest", pair=p["pair_id"], rendered=a["rel"], manifest=p["manifest_spans"])
            P = parts_of(a["sp"], a["q0"], a["qend"])
            p.update(spans=a["rel"], v=a["g"]["v"], q0=a["q0"], qend=a["qend"], T=a["g"]["T"],
                     parts={x: [[lo - a["q0"], hi - a["q0"]] for lo, hi in rs] for x, rs in P.items()},
                     n_question=a["qend"] + 1 - a["q0"], n_text=a["g"]["T"] - a["g"]["v"],
                     ids_sha256=[hashlib.sha256(json.dumps(s["ids"]).encode()).hexdigest() for s in S])
            for sh in SHIFTS:                                              # label-only control: same lines, other letters
                o = option_list(p["option_texts"], sh)
                ids = render(prompt(p["members"][0]["question"], o))
                qend = a["qend"]
                opt = [tok.decode([x]) for x in ids[qend + 5:qend + 25]]
                same = len(ids) == len(a["ids"]) and all(ids[i] == a["ids"][i] for i in range(len(ids)) if i not in [qend + 5 + 5 * j for j in range(4)])
                ok = same and [opt[5 * j] for j in range(4)] == [x[0] for x in o]
                tk["label_orders"] += ok
                if not ok:
                    note("label-only prompt", pair=p["pair_id"], shift=sh, options=opt)
        for c in [c for c in contexts if c["scene"] == sc]:
            Q = {}
            for task, text in c["prompts"].items():
                ids = render(text)
                start, off = offsets(tok, ids, text, img)
                kq = max(k for k in range(len(off) - 1) if off[k] < len(text))          # the token holding the last character, ":"
                piece = tok.decode([ids[start + kq]])
                lead = text.split("\n", 1)[0]
                mt = __import__("re").search(r"standing by the (.+?) and facing the (.+?), consider the (.+?)\.$", lead)
                sp = {}
                for role, gi in (("anchor", 1), ("facing", 2), ("target", 3)):
                    own = [k for k in range(len(off) - 1) if off[k] < mt.end(gi) and off[k + 1] > mt.start(gi)]
                    sp[role] = [start + own[0], start + own[-1] + 1]
                if not piece.endswith(":") or off[kq + 1] != len(text) or list(mt.groups()) != [c["names"][x] for x in ("anchor", "facing", "target")]:
                    note("query token of a colour/direction prompt", context=c["context_id"], task=task, piece=piece)
                Q[task] = {"ids": ids, "query": start + kq, "piece": piece, "spans": sp, "T": len(ids), "after": [tok.decode([x]) for x in ids[start + kq + 1:]]}
            d, cl = Q["direction"], Q["colour"]
            same = d["query"] == cl["query"] and d["ids"][d["query"]] == cl["ids"][cl["query"]] and d["T"] == cl["T"]
            n_diff = sum(x != y for x, y in zip(d["ids"], cl["ids"])) if d["T"] == cl["T"] else None
            tk["contexts"] += 1
            tk["query_same_position"] += same
            if not same or n_diff != 1 or d["spans"] != cl["spans"]:
                note("the two prompts of a context differ in more than the task word", context=c["context_id"], query=[d["query"], cl["query"]], differing_tokens=n_diff)
            c.update(query={t: Q[t]["query"] for t in Q}, T={t: Q[t]["T"] for t in Q}, spans=d["spans"], query_piece=d["piece"], after_query=d["after"],
                     ids_sha256={t: hashlib.sha256(json.dumps(Q[t]["ids"]).encode()).hexdigest() for t in Q})
    counts = collections.Counter((p["room"], p["pair_type"]) for p in pairs)
    summary = {"pairs": len(pairs), "side_only": sum(p["pair_type"] == "side-only" for p in pairs),
               "front_back_only": sum(p["pair_type"] == "front/back-only" for p in pairs), "rooms": len({p["room"] for p in pairs}),
               "scenes": len({p["scene"] for p in pairs}), "pairs_by_room_and_type": {f"{r} | {t}": n for (r, t), n in sorted(counts.items())},
               "inputs_with_reflection": len(mirror_csv), "contexts": len(contexts),
               "scene_targets": len({(c["scene"], c["ids"]["target"]) for c in contexts}),
               "min_margin_deg": min(m["margin_deg"] for p in pairs for m in p["members"]), "token_checks": tk,
               "qa_token_count_minus_question_tokens": dict(collections.Counter(p["qa_token_count"] - p.get("n_question", 0) for p in pairs)),
               "discrepancies": len(bad)}
    head = {"rule": "see src/mvp/mechanistic_interpretability/datasets/heading_pairs/construct_heading_pairs.py", "handoff_sha256": sums, "split_sha256": split_sha, "snapshot": root,
            "tokenizer": "Qwen/Qwen3.5-2B", "parts": list(PARTS), "label_shifts": list(SHIFTS), "quadrants": list(QUADS)}
    json.dump({**head, "scenes": scenes, "pairs": pairs, "contexts": contexts}, open(f"{out}/select/items.json", "w"), indent=1)
    json.dump({**head, "summary": summary, "scenes": scenes, "discrepancies": bad}, open(f"{out}/select/check.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("written:", f"{out}/select")


if __name__ == "__main__":
    main()
