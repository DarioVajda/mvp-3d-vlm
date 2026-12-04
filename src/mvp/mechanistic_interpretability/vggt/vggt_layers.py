"""Patch-token similarity inside VGGT at every aggregator layer. SpatialStack (arXiv 2603.27437, Fig. 2 and App. F.1)
shows the cosine similarity between one patch and all others for a few layers of one image; this script computes the
same maps for all 24 layers and 32 frames, and statistics of them over many videos.

VGGT's aggregator is one residual stream that alternates a frame block (attention inside a frame) and a global block
(attention over all frames). The token it caches for layer l is the stream after frame block l concatenated with the
stream after global block l (2 x 1024). Views of a layer: "frame", "global", and "concat" (what SpatialStack and the
fusion arms read). Layer index 0 of the saved arrays is the DINOv2 patch embedding that enters block 0 (the same in all
three views); index l + 1 is aggregator layer l.

Per video (32 uniform frames, prepared as in fusion/inputs.py), layer, view, and for raw and centred tokens (centred =
minus the mean patch token of the video at that layer and view), with u the unit-normalised tokens:

  cos_frame   mean of u_i . u_j over pairs of patches of the same frame            (how alike the patches of a frame are)
  cos_cross   the same over pairs from different frames
  curve2d     mean u_i . u_j of same-frame pairs, by grid distance (G2 bins, in patches)
  curve3s/3c  mean u_i . u_j of same-frame / cross-frame pairs, by 3D distance (G3 bins)
  rho3s/3c    Spearman correlation between u_i . u_j and 3D distance, same-frame / cross-frame pairs
  nn_hit      share of anchors whose most similar patch in another frame lies within R3 of them in 3D, over the anchors
              that have such a patch; nn_chance is the share of other-frame patches within R3 (the rate of a random pick)
  obj_same    per SAM 3 object: P(u_i . u_j > u_i . u_k), i and j on the object, k off it, all in one frame   (AUC)
  obj_cross   the same with j and k in another frame than i
and, for the raw tokens only:
  mean_share  |mean token|^2 / mean |token|^2      (share of the token energy in the offset common to all patches)
  eff_rank    (sum of eigenvalues)^2 / sum of squared eigenvalues of the token covariance (participation ratio)

Pairs are (anchor, any patch) for A anchors drawn among the patches with a confident 3D point. 3D points are VGGT's own
point-head output averaged per patch, in units of the median distance between horizontally adjacent patches (as in
fusion/points.py, at patch instead of cell resolution); low-confidence patches are left out of everything that uses 3D.
Object masks are the per-cell SAM 3 coverages of detail.py / object_masks.py; a patch is on the object when its cell's
coverage is >= 0.5 and off it when the coverage is 0.

  python -m mvp.mechanistic_interpretability.vggt.vggt_layers --masks results/explainability/detail_v10/2B_v10_xa3_qknu_s0 --out results/explainability/vggt_similarity
"""
import argparse, glob, json, os, sys, time, zlib
sys.path.insert(0, "src")
import numpy as np
import torch
import torch.nn.functional as F

from mvp.benchmarks.vsibench import load_vsibench
from mvp.mechanistic_interpretability import ROOT
from mvp.fusion.inputs import EVAL_PIXELS, InputBuilder, uniform_frames
from mvp.fusion.points import FLOOR

VGGT_ID = "facebook/VGGT-1B"
PATCH = 14
VIEWS = ["frame", "global", "concat"]
G2 = [0.5, 1.5, 2.5, 4.5, 8.5, 16.5, float("inf")]  # grid distance: 1, 2, 3-4, 5-8, 9-16, > 16 patches
G3 = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf")]
R3 = 2.0  # "same place" radius for the nearest-neighbour test, in adjacent-patch units


def patch_points(pts, conf, Hp, Wp, low_q=0.1):
    """pts [T, H, W, 3], conf [T, H, W] -> xyz [T * Hp * Wp, 3] in adjacent-patch units, confident [T * Hp * Wp]."""
    T = pts.shape[0]
    p = pts[:, :Hp * PATCH, :Wp * PATCH].float().reshape(T, Hp, PATCH, Wp, PATCH, 3).mean((2, 4))
    c = conf[:, :Hp * PATCH, :Wp * PATCH].float().reshape(T, Hp, PATCH, Wp, PATCH).mean((2, 4))
    floor = c <= FLOOR
    ok = ~floor & (c >= torch.quantile(c[~floor], low_q)) if (~floor).any() else ~floor
    gap = (p[:, :, 1:] - p[:, :, :-1]).norm(dim=-1)[ok[:, :, 1:] & ok[:, :, :-1]]
    scale = gap.median().clamp_min(1e-6)
    return (p / scale).reshape(-1, 3), ok.reshape(-1), float(scale)


def rank(x):
    r = torch.empty(len(x), dtype=torch.float64, device=x.device)
    r[x.argsort()] = torch.arange(len(x), dtype=torch.float64, device=x.device)
    return r


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def auc(pos, neg):
    """P(a value of pos > a value of neg), from the ranks of the pooled values."""
    if len(pos) < 20 or len(neg) < 20:
        return float("nan")
    r = rank(torch.cat([pos, neg]))
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 - 1) / 2) / (n1 * n2))


def binned(S, idx, bins, counts):
    """Mean of S over each bin; idx: flat positions of the pairs in S, bins: their bin, counts: pairs per bin."""
    s = torch.bincount(bins, weights=S.reshape(-1)[idx].double(), minlength=len(counts))
    return (s / counts.clamp_min(1)).masked_fill(counts == 0, float("nan"))


class Geometry:
    """Pairs (anchor, patch) of one video and their distances; the same for every layer."""

    def __init__(self, xyz, ok, T, Hp, Wp, n_anchor, n_pairs, gen):
        dev = xyz.device
        N, P = T * Hp * Wp, Hp * Wp
        self.T, self.P, self.N = T, P, N
        cand = ok.nonzero()[:, 0]
        self.a = cand[torch.randperm(len(cand), generator=gen, device=dev)[:n_anchor]]
        A = len(self.a)
        frame = torch.arange(N, device=dev) // P
        rc = torch.stack([(torch.arange(N, device=dev) % P) // Wp, torch.arange(N, device=dev) % Wp], 1).float()
        self.frame = frame
        notself = torch.arange(N, device=dev)[None] != self.a[:, None]
        self.same = (frame[None] == frame[self.a][:, None]) & notself  # [A, N]
        other = frame[None] != frame[self.a][:, None]
        d2 = torch.cdist(rc[self.a], rc)
        d3 = torch.cdist(xyz[self.a], xyz, compute_mode="donot_use_mm_for_euclid_dist")
        self.d3 = d3
        self.same3, self.cross3 = self.same & ok[None], other & ok[None]
        e2, e3 = torch.tensor(G2, device=dev), torch.tensor(G3, device=dev)
        self.i2 = self.same.reshape(-1).nonzero()[:, 0]
        self.b2 = torch.bucketize(d2.reshape(-1)[self.i2], e2[1:-1].contiguous())
        self.n2 = torch.bincount(self.b2, minlength=len(G2) - 1).double()
        self.i3s = self.same3.reshape(-1).nonzero()[:, 0]
        self.b3s = torch.bucketize(d3.reshape(-1)[self.i3s], e3[1:-1].contiguous(), right=True)
        self.n3s = torch.bincount(self.b3s, minlength=len(G3) - 1).double()
        self.i3c = self.cross3.reshape(-1).nonzero()[:, 0]
        self.b3c = torch.bucketize(d3.reshape(-1)[self.i3c], e3[1:-1].contiguous(), right=True)
        self.n3c = torch.bincount(self.b3c, minlength=len(G3) - 1).double()
        pick = lambda i: i[torch.randperm(len(i), generator=gen, device=dev)[:n_pairs]]
        self.ps, self.pc = pick(self.i3s), pick(self.i3c)
        self.rs, self.rc = rank(d3.reshape(-1)[self.ps]), rank(d3.reshape(-1)[self.pc])
        near = (d3 < R3) & self.cross3
        self.covis = near.any(1)  # anchors that are seen again in another frame
        self.chance = float((near.sum(1) / self.cross3.sum(1).clamp_min(1))[self.covis].mean()) if self.covis.any() else float("nan")
        self.ar = torch.arange(A, device=dev)


def object_pairs(cov, geo, gen, n_anchor=64, min_patches=8):
    """cov [N]: SAM 3 coverage of one object per patch. Anchors on the object and the four pair masks, or None."""
    on, off = cov >= 0.5, cov == 0
    if int(on.sum()) < min_patches:
        return None
    frames_on = torch.zeros(geo.T, dtype=torch.bool, device=cov.device)
    frames_on[geo.frame[on]] = True
    off = off & frames_on[geo.frame]  # background only in the frames that show the object
    cand = on.nonzero()[:, 0]
    a = cand[torch.randperm(len(cand), generator=gen, device=cov.device)[:n_anchor]]
    samef = geo.frame[None] == geo.frame[a][:, None]
    notself = torch.arange(geo.N, device=cov.device)[None] != a[:, None]
    return {"a": a, "pos_same": on[None] & samef & notself, "neg_same": off[None] & samef,
            "pos_cross": on[None] & ~samef, "neg_cross": off[None] & ~samef,
            "n_patches": int(on.sum()), "n_frames": int(frames_on.sum())}


def roi_of(cov, geo, Hp, Wp):
    """The object patch nearest to the object's centroid, in the frame that shows most of the object."""
    on = cov >= 0.5
    per_frame = torch.bincount(geo.frame[on], minlength=geo.T)
    f = int(per_frame.argmax())
    idx = (on & (geo.frame == f)).nonzero()[:, 0]
    rc = torch.stack([(idx % geo.P) // Wp, idx % Wp], 1).float()
    return int(idx[(rc - rc.mean(0)).norm(dim=-1).argmin()])


def layer_stats(X, geo, objs, rois):
    """X [N, C] patch tokens of one layer and view. Returns the statistics and the ROI maps, for raw and centred."""
    X = X.float()
    N, T, P = geo.N, geo.T, geo.P
    mean = X.mean(0)
    Xc = (X - mean).double()
    cov = Xc.T @ Xc
    res = {"mean_share": float(mean.norm() ** 2 / X.norm(dim=-1).pow(2).mean()),
           "eff_rank": float(cov.diagonal().sum() ** 2 / cov.pow(2).sum())}
    del cov, Xc
    keys = ["cos_frame", "cos_cross", "rho3s", "rho3c", "nn_hit", "nn_med"]
    res.update({k: [] for k in keys + ["curve2d", "curve3s", "curve3c", "obj", "maps"]})
    for Y in (X, X - mean):
        U = F.normalize(Y, dim=-1)
        sf = U.double().view(T, P, -1).sum(1)  # sum of the unit tokens of each frame
        q = sf.pow(2).sum(-1)
        res["cos_frame"].append(float(((q - P) / (P * (P - 1))).mean()))
        res["cos_cross"].append(float((sf.sum(0).pow(2).sum() - q.sum()) / (N * N - T * P * P)))
        S = U[geo.a] @ U.T  # [A, N]
        res["curve2d"].append(binned(S, geo.i2, geo.b2, geo.n2).cpu().numpy())
        res["curve3s"].append(binned(S, geo.i3s, geo.b3s, geo.n3s).cpu().numpy())
        res["curve3c"].append(binned(S, geo.i3c, geo.b3c, geo.n3c).cpu().numpy())
        flat = S.reshape(-1)
        res["rho3s"].append(corr(rank(flat[geo.ps]), geo.rs))
        res["rho3c"].append(corr(rank(flat[geo.pc]), geo.rc))
        j = S.masked_fill(~geo.cross3, float("-inf")).argmax(1)
        dnn = geo.d3[geo.ar, j][geo.covis]
        res["nn_hit"].append(float((dnn < R3).float().mean()) if len(dnn) else float("nan"))
        res["nn_med"].append(float(dnn.median()) if len(dnn) else float("nan"))
        del S, flat
        o = []
        for ob in objs:
            So = U[ob["a"]] @ U.T
            o.append([auc(So[ob["pos_same"]], So[ob["neg_same"]]), auc(So[ob["pos_cross"]], So[ob["neg_cross"]])])
        res["obj"].append(o)
        res["maps"].append((U[rois] @ U.T).half().cpu().numpy() if len(rois) else None)
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="results/explainability/detail_v10/2B_v10_xa3_qknu_s0", help="directory of <id>_masks.npz")
    ap.add_argument("--out", default="results/explainability/vggt_similarity")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--anchors", type=int, default=2048)
    ap.add_argument("--pairs", type=int, default=200_000, help="pairs sampled for each Spearman correlation")
    ap.add_argument("--map_ids", type=int, nargs="*", default=[3584], help="questions whose ROI maps are saved")
    ap.add_argument("--limit", type=int, default=0, help="only the first n videos (smoke test)")
    args = ap.parse_args()
    from transformers import AutoProcessor
    from vggt.models.vggt import VGGT
    dev = "cuda"
    builder = InputBuilder(AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B", **EVAL_PIXELS))
    full = VGGT.from_pretrained(VGGT_ID).to(dev).eval()
    agg, head = full.aggregator, full.point_head
    L = agg.depth
    agg.cached_layer_indices = set(range(L))
    embed = {}
    agg.patch_embed.register_forward_hook(
        lambda m, a, out: embed.__setitem__("x", out["x_norm_patchtokens"] if isinstance(out, dict) else out))

    by_id = load_vsibench("full").set_index("id", drop=False)
    qids = sorted(int(os.path.basename(p).split("_")[0]) for p in glob.glob(f"{ROOT}/{args.masks}/*_masks.npz"))
    videos = {}
    for q in qids:
        videos.setdefault(by_id.loc[q, "video_path"], []).append(q)
    names = sorted(videos)[:args.limit or None]
    for q in args.map_ids:  # the videos whose maps are saved always run
        if by_id.loc[q, "video_path"] not in names:
            names.append(by_id.loc[q, "video_path"])
    out_dir = f"{ROOT}/{args.out}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"{len(qids)} questions with masks, {len(videos)} videos, running {len(names)}; {L} layers", flush=True)

    scal = ["cos_frame", "cos_cross", "rho3s", "rho3c", "nn_hit", "nn_med"]
    R = {k: [] for k in scal + ["curve2d", "curve3s", "curve3c", "mean_share", "eff_rank"]}
    meta, obj_rows, obj_auc = [], [], []
    t0 = time.time()
    for vi, path in enumerate(names):
        frames, fidx = uniform_frames(path, args.frames)
        vis = builder.visual(frames)
        grid = vis["image_grid_thw"]
        assert (grid == grid[0]).all(), "frames of one video must share a size"
        T, Hp, Wp = len(frames), int(grid[0, 1]), int(grid[0, 2])
        images = vis["vggt_images"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            toks, ps = agg(images[None])
        with torch.autocast("cuda", enabled=False):  # fp32, as VGGT runs its heads
            sel = [t.float() if i in head.intermediate_layer_idx else None for i, t in enumerate(toks)]
            pts, conf = head(sel, images=images[None].float(), patch_start_idx=ps)
            del sel
        xyz, ok, scale = patch_points(pts[0], conf[0], Hp, Wp)
        gen = torch.Generator(device=dev).manual_seed(zlib.crc32(os.path.basename(path).encode()))
        geo = Geometry(xyz, ok, T, Hp, Wp, args.anchors, args.pairs, gen)

        objs, names_o, rois, roi_names = [], [], [], []
        for q in videos.get(path, []):
            m = np.load(f"{ROOT}/{args.masks}/{q}_masks.npz")
            for phrase in m.files:
                if phrase == "frame_of_cell":
                    continue
                cells = torch.from_numpy(m[phrase].astype(np.float32)).to(dev)
                assert cells.numel() == T * (Hp // 2) * (Wp // 2), (q, phrase, cells.shape)
                cov = cells.reshape(T, Hp // 2, Wp // 2).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(-1)
                if phrase in names_o:  # the object already counts once for this video; it may still need a map
                    if q in args.map_ids and phrase not in roi_names and bool((cov >= 0.5).any()):
                        rois.append(roi_of(cov, geo, Hp, Wp))
                        roi_names.append(phrase)
                    continue
                ob = object_pairs(cov, geo, gen)
                if ob is None:
                    continue
                objs.append(ob)
                names_o.append(phrase)
                obj_rows.append({"video": os.path.basename(path), "id": q, "object": phrase,
                                 "n_patches": ob["n_patches"], "n_frames": ob["n_frames"]})
                if q in args.map_ids:
                    rois.append(roi_of(cov, geo, Hp, Wp))
                    roi_names.append(phrase)
        rois_t = torch.tensor(rois, dtype=torch.long, device=dev)

        per = {k: np.full((L + 1, 3, 2) + s, np.nan) for k, s in
               [(k, ()) for k in scal] + [("curve2d", (len(G2) - 1,)), ("curve3s", (len(G3) - 1,)), ("curve3c", (len(G3) - 1,))]}
        per.update({k: np.full((L + 1, 3), np.nan) for k in ("mean_share", "eff_rank")})
        oa = np.full((len(objs), L + 1, 3, 2, 2), np.nan)
        maps = np.zeros((len(rois), L + 1, 3, 2, geo.N), np.float16)
        for li in range(L + 1):
            if li == 0:
                x = embed["x"].reshape(geo.N, -1)
                views = [x, x, x]
            else:
                x = toks[li - 1][0, :, ps:].reshape(geo.N, -1)
                C = x.shape[-1] // 2
                views = [x[:, :C], x[:, C:], x]
            for wi, X in enumerate(views):
                if li == 0 and wi > 0:  # the patch embedding is one vector; copy the first view
                    for k in per:
                        per[k][0, wi] = per[k][0, 0]
                    oa[:, 0, wi], maps[:, 0, wi] = oa[:, 0, 0], maps[:, 0, 0]
                    continue
                r = layer_stats(X, geo, objs, rois_t)
                for k in scal + ["curve2d", "curve3s", "curve3c"]:
                    per[k][li, wi] = np.array(r[k])
                per["mean_share"][li, wi], per["eff_rank"][li, wi] = r["mean_share"], r["eff_rank"]
                if objs:
                    oa[:, li, wi] = np.array(r["obj"]).transpose(1, 0, 2)  # [variant, obj, 2] -> [obj, variant, 2]
                for v in range(2):
                    if len(rois):
                        maps[:, li, wi, v] = r["maps"][v]
        for k in R:
            R[k].append(per[k])
        obj_auc.append(oa)
        meta.append({"video": os.path.basename(path), "dataset": path.split("/")[-2], "frame_idx": [int(i) for i in fidx],
                     "grid": [T, Hp, Wp], "scale": scale, "confident": float(ok.float().mean()), "anchors": int(len(geo.a)),
                     "covisible_anchors": int(geo.covis.sum()), "nn_chance": geo.chance, "objects": names_o})
        if len(rois):
            stem = os.path.basename(path).replace(".mp4", "")
            np.savez_compressed(f"{out_dir}/maps_{stem}.npz", maps=maps, rois=np.array(rois), objects=np.array(roi_names),
                                images=(images.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy(),
                                xyz=xyz.cpu().numpy(), confident=ok.cpu().numpy(), grid=np.array([T, Hp, Wp]))
        print(f"{vi + 1}/{len(names)} {os.path.basename(path)} {Hp}x{Wp} objects {len(objs)} confident {meta[-1]['confident']:.2f} "
              f"covisible {meta[-1]['covisible_anchors']}/{len(geo.a)} | nn_hit raw concat L4/11/17/23 "
              f"{[round(float(per['nn_hit'][l + 1, 2, 0]), 2) for l in (4, 11, 17, 23)]} {time.time() - t0:.0f}s", flush=True)
        del toks, pts, conf, geo, objs, images
        torch.cuda.empty_cache()
    np.savez_compressed(f"{out_dir}/metrics.npz", **{k: np.stack(v) for k, v in R.items()},
                        obj_auc=np.concatenate(obj_auc) if obj_auc else np.zeros((0, L + 1, 3, 2, 2)))
    json.dump({"model": VGGT_ID, "layers": L, "views": VIEWS, "variants": ["raw", "centred"], "grid_bins": G2,
               "dist3_bins": G3, "r3": R3, "frames": args.frames, "anchors": args.anchors, "pairs": args.pairs,
               "videos": meta, "objects": obj_rows,
               "axes": {"scalars": "[video, layer + 1 (0 = patch embedding), view, variant]",
                        "curves": "[video, layer + 1, view, variant, bin]", "mean_share / eff_rank": "[video, layer + 1, view]",
                        "obj_auc": "[object, layer + 1, view, variant, (same frame, other frames)]"}},
              open(f"{out_dir}/meta.json", "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
