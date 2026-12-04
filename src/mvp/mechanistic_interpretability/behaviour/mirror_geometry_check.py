"""How close the "mirror" geometry condition of fusion_conditions.py is to a true mirror image of the clean geometry.

The mirror condition (patch_both.set_mirrored_geometry) runs VGGT on the left-right mirrored frames and flips its
outputs back onto the cells of the video. VGGT is not built to be reflection-equivariant, so this measures, per video,
what the model then receives. No decoder pass; VGGT, its point head and the fusion mergers only.

Notation (per video, camera-0 frame of VGGT): X = clean points, Y = points of the mirrored frames flipped back onto
the same pixels, S = diag(-1, 1, 1) (the reflection x -> -x). For an exactly equivariant VGGT and a centred principal
point, Y = s S X for a scale s.

  points (pixel level; the checkpoint with VGGT's point head, pe="3d"), on pixels confident in both runs
    fit_S, fit_I       Y ~ s S X and Y ~ s X, s by least squares; residual RMS / RMS of centred Y
    fit_improper,      best similarity transform Y ~ s R X + t with det R = -1 (a reflection) or +1 (a rotation)
    fit_proper         (Umeyama), same residual; angle_deg: rotation angle of R S for the best reflection R
    err_cells_S        |Y - s S X| in cell units (VGGT units / the clean video's ScenePoints.scale): median, p90
  cells (what SpaceTime-VLM receives: ScenePoints of the merged cells, cell units)
    xyz_S, xyz_I       median |xyz_mirror - S xyz_clean| and |xyz_mirror - xyz_clean| (no fit)
    dist               mean |dist_mirror - dist_clean| over pairs of cells confident in both, (as the 3D-distance
                       bias sees them, clipped at d_max); the same for each donor against clean, as the reference
    low_jaccard        agreement of the low-confidence cells
  features (VGGT aggregator patch tokens at the layers the fusion reads)
    cos_mirror         mean cosine over patches of the flipped-back mirrored features and the clean features
    cos_unflipped      the same without the flip back (positions misaligned), cos_donor: each donor against clean
  merged geometry tokens (m._geo after set_geometry / set_mirrored_geometry, per fusion site and checkpoint)
    rel_mirror, rel_donor   |g - g_clean|_F / |g_clean|_F;  ratio = rel_mirror / mean of rel_donor

VGGT is frozen and the same in every checkpoint: features, points and cells are measured once, with the checkpoint
that loads the point head (SpaceTime-VLM); the merged geometry tokens are measured for every checkpoint.
Bootstrap intervals over videos (10,000 draws, seed 0), as aggregate.py.
Checks: the ScenePoints rebuilt here equal those of the model's own set_geometry and set_mirrored_geometry (exact);
the geometry tokens rebuilt from the features here match the model's within 1e-2 of their largest magnitude (bf16);
a repeated clean VGGT pass (reported).
Videos: those of the 211-question sample of fusion_conditions.py (patch_both.sample, 70 per difficulty, seed 0, + 3584).

  python -m mvp.mechanistic_interpretability.behaviour.mirror_geometry_check --runs 2B_v10_xa3_qknu_s0 2B_v9_fmix_additive_s0
"""
import argparse, json, os, sys, time
sys.path.insert(0, "src")
import numpy as np
import torch
from mvp.benchmarks.vsibench import load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.fusion.points import FLOOR, cell_points
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.behaviour.fusion_conditions import FRAMES
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample, set_mirrored_geometry

S = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)


@torch.no_grad()
def vggt_raw(m, images):
    """Aggregator outputs, patch start, and (with the point head) points [T, H, W, 3] and confidence [T, H, W]."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, ps = m.vggt(images[None])
    pts = conf = None
    if m.point_head is not None:
        with torch.autocast("cuda", enabled=False):
            toks = [o.float() if o is not None else None for o in out]
            pts, conf = m.point_head(toks, images=images[None].float(), patch_start_idx=ps)
        pts, conf = pts[0], conf[0]
    return out, ps, pts, conf


def patches(out, ps, L, images, grid):
    """Patch tokens of VGGT layer L, [T, h, w, D] (frames are not padded: asserted by set_mirrored_geometry)."""
    Hp, Wp = images.shape[-2] // 14, images.shape[-1] // 14
    tok = out[L][0]
    _, h, w = grid[0].tolist()
    return tok[:, ps:].reshape(len(tok), Hp, Wp, -1)[:, :h, :w].float()


def quantile(x, q):
    """torch.quantile on at most 4M values (an even stride through x, deterministic)."""
    x = x.flatten().float()
    return torch.quantile(x[::len(x) // 4_000_000 + 1], q).item()


def confident(conf, q=0.1):
    """Pixels above VGGT's confidence floor and at or above the 10th percentile of the others (as cell_points)."""
    floor = conf <= FLOOR
    rest = conf[~floor]
    return ~floor & (conf >= quantile(rest, q)) if len(rest) else torch.zeros_like(floor)


def scale_fit(X, Y):
    """s minimising |Y - s X|; residual RMS / RMS of centred Y."""
    s = (X * Y).sum() / (X * X).sum()
    return s, ((Y - s * X).square().sum(1).mean().sqrt() / (Y - Y.mean(0)).square().sum(1).mean().sqrt()).item()


def umeyama(X, Y, det):
    """Best similarity Y ~ s R X + t with det R = det (+1 or -1); returns relative residual and R."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = torch.linalg.svd(Yc.T @ Xc / len(X))
    E = torch.eye(3, dtype=X.dtype, device=X.device)
    E[2, 2] = det * torch.sign(torch.det(U @ Vt))
    R = U @ E @ Vt
    s = (D * E.diagonal()).sum() / Xc.square().sum(1).mean()
    res = Yc - s * Xc @ R.T
    return (res.square().sum(1).mean().sqrt() / Yc.square().sum(1).mean().sqrt()).item(), R


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((torch.trace(R).item() - 1) / 2, -1, 1))))


def pair_dist_diff(a, b):
    """Mean |dist_a - dist_b| over the pairs of cells confident in both, off the diagonal (cell units, clipped at
    d_max as the 3D-distance bias sees them); with b None, the mean of dist_a itself."""
    ok = ~a.low if b is None else ~a.low & ~b.low
    i = ok.nonzero().squeeze(1)
    da = a.dist[i][:, i]
    off = ~torch.eye(len(i), dtype=torch.bool, device=da.device)
    return (da if b is None else da - b.dist[i][:, i]).abs()[off].mean().item()


def boot(vals, n=10_000, seed=0):
    v = np.asarray(vals, float)
    r = np.random.default_rng(seed)
    means = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return {"mean": float(v.mean()), "ci": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "median": float(np.median(v)), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["2B_v10_xa3_qknu_s0", "2B_v9_fmix_additive_s0"])
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--prep", default="results/explainability/forward_conditions")
    ap.add_argument("--limit", type=int, help="videos (smoke test)")
    ap.add_argument("--rev", default="")
    ap.add_argument("--out", default="results/explainability/mirror_geometry")
    args = ap.parse_args()
    from mvp.fusion.model import FusionVL
    torch.manual_seed(0)

    docs = sample(load_vsibench("full"), 70, [3584])
    videos = sorted({d["video_path"] for d in docs})[:args.limit]
    rel = lambda v: os.path.relpath(v, ROOT)
    donors = json.load(open(f"{ROOT}/{args.prep}/donors.json"))["donors"]
    os.makedirs(f"{ROOT}/{args.out}", exist_ok=True)
    summary = {"videos": len(videos), "frames": FRAMES, "code_rev": args.rev, "runs": {}}
    for run in args.runs:
        t0 = time.time()
        m = FusionVL.load(f"{ROOT}/results/train/{run}/branches/step{args.step}/final.pt", grad_ckpt=False)
        m = m.cuda().eval().requires_grad_(False)
        layers = sorted(set(m.pairs.values()))
        print(f"{run}: arm {m.arm}, pe {m.pe}, point head {m.point_head is not None}, VGGT layers {layers}, "
              f"{len(videos)} videos, {torch.cuda.get_device_name(0)}, loaded in {time.time() - t0:.0f}s", flush=True)
        rows, checks = [], {"cells_clean_differ_from_model": 0, "cells_mirror_differ_from_model": 0,
                            "geo_clean_rebuilt_max_rel": 0.0, "geo_mirror_rebuilt_max_rel": 0.0, "vggt_repeat_max_abs": 0.0}
        path = f"{ROOT}/{args.out}/{run}.jsonl"
        fh = open(path, "w")
        for vi, video in enumerate(videos):
            t1 = time.time()
            batch = m.inputs.visual(uniform_frames(video, FRAMES)[0])
            batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
            images, grid = batch["vggt_images"], batch["image_grid_thw"]
            dimg = {}
            for j, dv in enumerate(donors[rel(video)]):
                d = m.inputs.visual(uniform_frames(f"{ROOT}/{dv}", FRAMES)[0])
                assert torch.equal(d["image_grid_thw"].cuda(), grid) and d["vggt_images"].shape == images.shape, (video, dv)
                dimg[f"donor{j + 1}"] = d["vggt_images"].cuda()

            # the model's own geometry for each condition
            geo = {}
            m.set_geometry(batch); geo["clean"] = ({k: v.float().clone() for k, v in m._geo.items()}, m._pts)
            set_mirrored_geometry(m, batch); geo["mirror"] = ({k: v.float().clone() for k, v in m._geo.items()}, m._pts)
            for c, im in dimg.items():
                m.set_geometry({**batch, "vggt_images": im}); geo[c] = ({k: v.float().clone() for k, v in m._geo.items()}, m._pts)
            m._geo = m._pts = None

            row = {"video": rel(video), "grid": grid.tolist(), "n_cells": int(sum(h * w for _, h, w in grid.tolist()) // m.inputs.merge ** 2)}
            g0 = geo["clean"][0]
            row["geo"] = {k: {c: ((geo[c][0][k] - g0[k]).norm() / g0[k].norm()).item() for c in geo if c != "clean"} for k in g0}

            if m.point_head is not None:   # VGGT itself (the same frozen VGGT in every checkpoint): once, with the point head
                oc, ps, pc, cc = vggt_raw(m, images)
                oc2, _, _, _ = vggt_raw(m, images)
                checks["vggt_repeat_max_abs"] = max(checks["vggt_repeat_max_abs"], max((oc[L] - oc2[L]).abs().max().item() for L in layers))
                del oc2
                om, _, pm, cm = vggt_raw(m, images.flip(-1))
                od = {c: vggt_raw(m, im)[:2] for c, im in dimg.items()}
                cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
                feat = {}
                for L in layers:
                    fc, fm = patches(oc, ps, L, images, grid), patches(om, ps, L, images, grid)
                    feat[L] = {"cos_mirror": cos(fm.flip(2), fc), "cos_unflipped": cos(fm, fc),
                               **{f"cos_{c}": cos(patches(o, p_, L, dimg[c], grid), fc) for c, (o, p_) in od.items()}}
                row["features"] = feat

                # the geometry tokens of the model, rebuilt from these features (mirror: flipped back as set_mirrored_geometry)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for nm, o in (("clean", oc), ("mirror", om)):
                        for k, L in m.pairs.items():
                            fr = patches(o, ps, L, images, grid).to(o[L].dtype)
                            fr = fr.flip(2) if nm == "mirror" else fr
                            mine = torch.cat([m.mergers[str(k)](f) for f in fr]).float()
                            ref = geo[nm][0][str(k)]
                            checks[f"geo_{nm}_rebuilt_max_rel"] = max(checks[f"geo_{nm}_rebuilt_max_rel"],
                                                                      ((mine - ref).abs().max() / ref.abs().max()).item())

                # points (pixel level) and cells (what SpaceTime-VLM receives)
                pmf, cmf = pm.flip(2), cm.flip(2)
                sc_clean = cell_points(pc, cc, grid, m.pe_dmax, merge=m.inputs.merge)
                sc_mirror = cell_points(pmf, cmf, grid, m.pe_dmax, merge=m.inputs.merge)
                for nm, mine, theirs in (("clean", sc_clean, geo["clean"][1]), ("mirror", sc_mirror, geo["mirror"][1])):
                    checks[f"cells_{nm}_differ_from_model"] += int(not (torch.equal(mine.xyz, theirs.xyz) and torch.equal(mine.dist, theirs.dist)))
                ok = confident(cc) & confident(cmf)
                X, Y = pc[ok].double(), pmf[ok].double()
                Sd = S.to(X.device)
                sS, fS = scale_fit(X * Sd, Y)
                _, fI = scale_fit(X, Y)
                fimp, Rimp = umeyama(X, Y, -1)
                fpro, _ = umeyama(X, Y, +1)
                err = ((Y - sS * X * Sd).norm(dim=1) / sc_clean.scale).float()
                xa, xb = sc_clean, sc_mirror
                both = ~xa.low & ~xb.low
                row["points"] = {"pixels": int(ok.sum()), "share_confident": ok.float().mean().item(), "scale_S": sS.item(),
                                 "fit_S": fS, "fit_I": fI, "fit_improper": fimp, "fit_proper": fpro,
                                 "angle_deg": angle_deg(Rimp @ torch.diag(Sd)),
                                 "err_cells_S_median": err.median().item(), "err_cells_S_p90": quantile(err, 0.9)}
                row["cells"] = {"xyz_S": (xb.xyz[both] - xa.xyz[both] * Sd.float()).norm(dim=1).median().item(),
                                "xyz_I": (xb.xyz[both] - xa.xyz[both]).norm(dim=1).median().item(),
                                "scale_ratio": xb.scale / xa.scale,
                                "low_jaccard": ((xa.low & xb.low).sum() / (xa.low | xb.low).sum().clamp_min(1)).item(),
                                "dist_mirror": pair_dist_diff(xb, xa),
                                **{f"dist_{c}": pair_dist_diff(geo[c][1], xa) for c in dimg},
                                "mean_dist_clean": pair_dist_diff(xa, None)}
                del oc, om, od
            row["seconds"] = time.time() - t1
            rows.append(row)
            fh.write(json.dumps(row) + "\n"); fh.flush()
            msg = f"  [{vi + 1}/{len(videos)}] {rel(video)}: geo |g - g_clean| / |g_clean| " + \
                  json.dumps({k: {c: round(v, 3) for c, v in d.items()} for k, d in row["geo"].items()})
            if "points" in row:
                p, f = row["points"], row["features"][layers[-1]]
                msg += (f"; points fit_S {p['fit_S']:.3f} fit_I {p['fit_I']:.3f} improper {p['fit_improper']:.3f} proper {p['fit_proper']:.3f}"
                        f"; cells dist mirror {row['cells']['dist_mirror']:.2f} donor1 {row['cells']['dist_donor1']:.2f}"
                        f"; VGGT layer {layers[-1]} cos mirror {f['cos_mirror']:.3f} unflipped {f['cos_unflipped']:.3f} donor1 {f['cos_donor1']:.3f}")
            print(msg + f" {row['seconds']:.0f}s", flush=True)
        fh.close()

        S_ = {"checks": checks}
        S_["geo"] = {k: {c: boot([r["geo"][k][c] for r in rows]) for c in rows[0]["geo"][k]} for k in rows[0]["geo"]}
        S_["geo_ratio_mirror_to_donors"] = {k: boot([r["geo"][k]["mirror"] / np.mean([r["geo"][k][f"donor{j}"] for j in (1, 2, 3)]) for r in rows])
                                            for k in rows[0]["geo"]}
        if "points" in rows[0]:
            S_["features"] = {L: {key: boot([r["features"][L][key] for r in rows]) for key in rows[0]["features"][L]} for L in layers}
            S_["points"] = {key: boot([r["points"][key] for r in rows]) for key in rows[0]["points"]}
            S_["cells"] = {key: boot([r["cells"][key] for r in rows]) for key in rows[0]["cells"]}
        summary["runs"][run] = S_
        if m.point_head is None:
            checks = {}                                   # nothing rebuilt without the point head
        S_["checks"] = checks
        print(f"{run} checks {checks}", flush=True)
        del m; torch.cuda.empty_cache()
    tol = {"cells_clean_differ_from_model": 0, "cells_mirror_differ_from_model": 0, "geo_clean_rebuilt_max_rel": 1e-2,
           "geo_mirror_rebuilt_max_rel": 1e-2, "vggt_repeat_max_abs": float("inf")}   # VGGT repeat: reported only
    summary["tolerance"] = {k: v for k, v in tol.items() if v != float("inf")}
    bad = {r: {k: v for k, v in s["checks"].items() if v > tol[k]} for r, s in summary["runs"].items()}
    json.dump(summary, open(f"{ROOT}/{args.out}/summary.json", "w"), indent=1)
    print("CHECKS", "PASSED" if not any(bad.values()) else f"FAILED {bad}", flush=True)
    if any(bad.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
