"""SAM 3 object masks for the videos of the heading study (GPU; no model other than SAM 3). For every video of
select/items.json and every object name that a heading pair or a colour context of that video uses (anchor, facing
object, target), the masks of the 32 frames the decoder sees, pooled to the merged visual grid.

The masks come from segmentation by a text prompt (the object's category name), not from the datasets' annotated
boxes, and are not verified by hand: a frame can hold another instance of the category, a wrong object or miss the
object. The contact sheets (sheets/<scene>/<name>.png) are for looking at them; every number that uses the masks
carries this caveat. The object ids of the questions are not used (the questions name an object by its category).

Output <out>/ (results/explainability/revsi/masks_v1):
  <scene>.npz    one array per name: coverage of each visual token (fraction of its area inside the mask, frame by
                 frame, each frame row by row over its merged grid), plus frame_of_cell, row_of_cell, col_of_cell
  masks.json     per scene: frame indices, grid, and per name and frame whether detected, the number of instances
                 united (at most 3), their scores, the area fraction of the frame and the mask centre (x, y in 0..1,
                 x from the left edge of the original, unreflected frame)
  sheets/<scene>/<name>.png   up to eight frames with the mask outlined, evenly spaced among the frames with a detection

  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.object_masks [--out results/explainability/revsi/masks_v1]
"""
import argparse, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT

ITEMS = "results/explainability/revsi/heading_v1/select/items.json"
OUT = "results/explainability/revsi/masks_v1"
FRAMES, MAX_INST, SHEET = 32, 3, 8
slug = lambda s: s.replace(" ", "_").replace("/", "_")


def names_of(I):
    """{scene: {name: sorted roles it has in a pair or context}} and {scene: video}."""
    N, video = {}, {}
    for p in I["pairs"]:
        video[p["scene"]] = p["video"]
        for role, nm in (("anchor", p["anchor"]), ("target", p["target"]), *(("facing", m["facing"]) for m in p["members"])):
            N.setdefault(p["scene"], {}).setdefault(nm, set()).add(role)
    for c in I["contexts"]:
        video[c["scene"]] = c["video"]
        for role, nm in c["names"].items():
            N.setdefault(c["scene"], {}).setdefault(nm, set()).add(role)
    return {s: {n: sorted(r) for n, r in sorted(v.items())} for s, v in N.items()}, video


def centre(m):
    """Area fraction and centre (x, y in 0..1) of a boolean mask [H, W]; None where empty."""
    if not m.any():
        return 0.0, None, None
    ys, xs = np.nonzero(m)
    return float(m.mean()), float((xs.mean() + 0.5) / m.shape[1]), float((ys.mean() + 0.5) / m.shape[0])


def sheet(frames, masks, det, name, path):
    """Frames with a detection (evenly spaced, at most SHEET), the mask tinted and its boxes drawn."""
    from PIL import Image, ImageDraw
    have = [t for t, m in enumerate(masks) if m.any()]
    pick = [have[i] for i in sorted(set(np.linspace(0, len(have) - 1, min(SHEET, len(have))).round().astype(int)))] if have else []
    w = 320
    tiles = []
    for t in pick:
        im = frames[t].convert("RGB")
        a = np.asarray(im).astype(np.float32)
        a[masks[t]] = 0.45 * a[masks[t]] + 0.55 * np.array([255, 40, 160], np.float32)
        im2 = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(im2)
        for s, b in det[t]:
            d.rectangle(b, outline=(255, 255, 0), width=3)
        im2 = im2.resize((w, round(w * im.size[1] / im.size[0])))
        ImageDraw.Draw(im2).text((6, 4), f"frame {t}  n={len(det[t])}  s={det[t][0][0] if det[t] else 0}", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        tiles.append(im2)
    if not tiles:
        tiles = [Image.new("RGB", (w, 60), (255, 255, 255))]
        ImageDraw.Draw(tiles[0]).text((6, 20), f"{name}: no detection in any frame", fill=(0, 0, 0))
    h = max(t.size[1] for t in tiles)
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    S = Image.new("RGB", (cols * w, rows * h + 24), (255, 255, 255))
    ImageDraw.Draw(S).text((6, 4), f"{name}: {len(have)} of {len(masks)} frames with a detection", fill=(0, 0, 0))
    for i, t in enumerate(tiles):
        S.paste(t, ((i % cols) * w, 24 + (i // cols) * h))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    S.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--thr", type=float, default=0.5, help="SAM 3 score threshold (as detail.py and object_masks.py)")
    ap.add_argument("--rev", default="")
    args = ap.parse_args()
    from transformers import AutoProcessor
    from mvp.explain import one_question as OQ
    from mvp.fusion.inputs import EVAL_PIXELS, InputBuilder, uniform_frames
    I = json.load(open(f"{ROOT}/{ITEMS}"))
    N, video = names_of(I)
    out = f"{ROOT}/{args.out}"
    os.makedirs(out, exist_ok=True)
    builder = InputBuilder(AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B", **EVAL_PIXELS))
    info_p = f"{out}/masks.json"
    info = json.load(open(info_p)) if os.path.exists(info_p) else {"scenes": {}}
    info.update(source="segmentation: SAM 3 with the category name as text prompt; not verified by hand", model="facebook/sam3", revision=OQ.SAM3_REV,
                threshold=args.thr, max_instances=MAX_INST, rev=args.rev, items=ITEMS,
                centre="x, y in 0..1 from the left and top edge of the original frame; for the reflected video x -> 1 - x")
    t0 = time.time()
    for sc in sorted(N):
        if sc in info["scenes"] and os.path.exists(f"{out}/{sc}.npz") and sorted(info["scenes"][sc]["objects"]) == sorted(N[sc]):
            continue
        frames, idx = uniform_frames(video[sc], FRAMES)
        grids = builder.visual(frames)["image_grid_thw"].tolist()
        assert len(frames) == FRAMES and grids[0] == I["scenes"][sc]["grid_thw"] and [int(i) for i in idx] == I["scenes"][sc]["frame_indices"], (sc, grids[0], list(idx)[:4])
        cells, pix, det = OQ.object_masks_sam3(frames, {n: "/".join(r) for n, r in N[sc].items()}, grids, args.thr, MAX_INST, "cuda")
        hw = [(g[1] // 2, g[2] // 2) for g in grids]
        fr = np.concatenate([np.full(h * w, t) for t, (h, w) in enumerate(hw)])
        row = np.concatenate([np.repeat(np.arange(h), w) for h, w in hw])
        col = np.concatenate([np.tile(np.arange(w), h) for h, w in hw])
        assert all(len(c) == len(fr) == I["scenes"][sc]["visual_tokens"] for c in cells.values())
        np.savez_compressed(f"{out}/{sc}.npz", **cells, frame_of_cell=fr, row_of_cell=row, col_of_cell=col)
        obj = {}
        for n in N[sc]:
            ac = [centre(m) for m in pix[n]]
            obj[n] = {"roles": N[sc][n], "frames_detected": int(sum(m.any() for m in pix[n])), "detected": [bool(m.any()) for m in pix[n]],
                      "instances": [len(d) for d in det[n]], "scores": [[s for s, _ in d] for d in det[n]], "boxes": [[b for _, b in d] for d in det[n]],
                      "area": [a for a, _, _ in ac], "cx": [x for _, x, _ in ac], "cy": [y for _, _, y in ac],
                      "coverage_sum": float(np.asarray(cells[n]).sum())}
            sheet(frames, pix[n], det[n], n, f"{out}/sheets/{sc}/{slug(n)}.png")
        info["scenes"][sc] = {"video": video[sc], "frame_indices": [int(i) for i in idx], "source_frame_indices": I["scenes"][sc]["source_frame_indices"], "size": list(frames[0].size), "grid_thw": grids[0],
                              "merged_grid": list(hw[0]), "objects": obj}
        json.dump(info, open(info_p, "w"), indent=1)
        print(f"{sc}: {[(n, o['frames_detected']) for n, o in obj.items()]} {time.time() - t0:.0f}s", flush=True)
    print(f"masks done {time.time() - t0:.0f}s -> {info_p}", flush=True)


if __name__ == "__main__":
    main()
