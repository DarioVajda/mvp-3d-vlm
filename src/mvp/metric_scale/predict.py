"""Run one metric depth model on the frames of mvp.metric_scale.prep and save its depth on the LiDAR grid.

  .venv-depth-<env>/bin/python -m mvp.metric_scale.predict --model <name> [--scenes ...]     # GPU job

Each model runs in its own venv (slurm/metric_scale_envs.sh; Depth Anything V2 uses the project's .venv). A model is run in up to three ways, depending on what it accepts:
  noK    the image only (the model estimates its own camera)
  Kvggt  with the intrinsics VGGT estimated (what the scene-sheet pipeline can use)
  Kgt    with the ARKit intrinsics (an upper bound: perfect focal length)
Multi-view models (Depth Anything 3 nested, MapAnything) get all frames of a scene at once.

Output results/metric_scale/pred/<model>/<variant>/<scene>.npz: depth float32 [F,h,w] in metres on the LiDAR grid
(NaN = no prediction), focal float32 [F] (the focal length the model used or predicted, video pixels; NaN if none).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

DATA = Path("data/metric_scale")
OUT = Path("results/metric_scale/pred")
THIRD = Path("third_party")


def to_grid(depth, shape):
    """[H,W] depth at the frame's field of view -> the LiDAR grid; non-finite or <= 0 becomes NaN."""
    d = np.asarray(depth, np.float32).copy()
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return cv2.resize(d, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def fov_x(K, W):
    return float(np.degrees(2 * np.arctan(W / (2 * K[0, 0]))))


# Every backend: load() -> model; run(model, frames [F,H,W,3] uint8, Ks [F,3,3] or None) -> (depth [F,H',W'], focal [F])
# depth may be at any resolution with the frame's field of view.

class MoGe2:
    variants = ("noK", "Kvggt", "Kgt")
    ckpt = "Ruicheng/moge-2-vitl-normal"

    def load(self):
        from moge.model.v2 import MoGeModel
        return MoGeModel.from_pretrained(self.ckpt).cuda().eval()

    def run(self, model, frames, Ks):
        depths, focals = [], []
        W = frames.shape[2]
        for i, f in enumerate(frames):
            x = torch.tensor(f / 255, dtype=torch.float32, device="cuda").permute(2, 0, 1)
            out = model.infer(x, fov_x=None if Ks is None else fov_x(Ks[i], W))
            depths.append(out["depth"].float().cpu().numpy())
            focals.append(float(out["intrinsics"][0, 0]) * W)  # normalised intrinsics
        return depths, focals


class MetricAnythingPoint(MoGe2):
    """MetricAnything's prompt-free point-map student, a MoGe-2 architecture, loaded with the copy of MoGe that
    ships with it (models/student_pointmap/moge, as its infer.py does)."""
    variants = ("noK", "Kvggt", "Kgt")
    ckpt = "yjh001/metricanything_student_pointmap"

    def load(self):
        sys.path.insert(0, str(THIRD / "depth_metricanything/models/student_pointmap"))
        from moge.model.v2 import MoGeModel
        assert "student_pointmap" in sys.modules["moge"].__file__
        return MoGeModel.from_pretrained(self.ckpt).cuda().eval()


class UniDepthV2:
    variants = ("noK", "Kvggt", "Kgt")

    def load(self):
        from unidepth.models import UniDepthV2 as M
        return M.from_pretrained("lpiccinelli/unidepth-v2-vitl14").cuda().eval()

    def run(self, model, frames, Ks):
        from unidepth.utils.camera import Pinhole
        depths, focals = [], []
        for i, f in enumerate(frames):
            rgb = torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)
            cam = None if Ks is None else Pinhole(K=torch.from_numpy(Ks[i]).float()[None])
            out = model.infer(rgb, cam)
            depths.append(out["depth"].squeeze().float().cpu().numpy())
            focals.append(float(out["intrinsics"].squeeze()[0, 0]))
        return depths, focals


class DepthPro:
    """Apple's reference implementation (ml-depth-pro) with the apple/DepthPro checkpoint. infer(f_px=...) uses the
    given focal length; without it, the model's own field-of-view estimate."""
    variants = ("noK", "Kvggt", "Kgt")

    def load(self):
        import dataclasses
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
        from huggingface_hub import hf_hub_download
        cfg = dataclasses.replace(DEFAULT_MONODEPTH_CONFIG_DICT,
                                  checkpoint_uri=hf_hub_download("apple/DepthPro", "depth_pro.pt"))
        model, self.transform = depth_pro.create_model_and_transforms(config=cfg, device=torch.device("cuda"),
                                                                      precision=torch.float32)  # fp16 saturates many pixels at the 10 km cap
        return model.eval()

    def run(self, model, frames, Ks):
        depths, focals = [], []
        for i, f in enumerate(frames):
            out = model.infer(self.transform(np.ascontiguousarray(f)), f_px=None if Ks is None else torch.tensor(float(Ks[i][0, 0]), device="cuda"))
            depths.append(out["depth"].float().cpu().numpy())
            focals.append(float(out["focallength_px"]))
        return depths, focals


class DA2MetricIndoor:
    """Depth Anything V2 metric (Hypersim fine-tune, indoor). It takes no camera."""
    variants = ("noK",)

    def load(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
        self.proc = AutoImageProcessor.from_pretrained(name)
        return AutoModelForDepthEstimation.from_pretrained(name).cuda().eval()

    def run(self, model, frames, Ks):
        depths = []
        H, W = frames.shape[1:3]
        for f in frames:
            inp = self.proc(images=f, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model(**inp)
            post = self.proc.post_process_depth_estimation(out, target_sizes=[(H, W)])[0]
            depths.append(post["predicted_depth"].float().cpu().numpy())
        return depths, [np.nan] * len(frames)


class Metric3D:
    """Metric3D v2 via torch.hub from the pinned clone; preprocessing and the canonical-camera conversion follow
    its hubconf.py example. It needs a focal length, so there is no noK variant."""
    variants = ("Kvggt", "Kgt")
    hub_name = "metric3d_vit_large"
    input_size = (616, 1064)

    def load(self):
        return torch.hub.load(str(THIRD / "depth_metric3d"), self.hub_name, pretrain=True, source="local").cuda().eval()

    def run(self, model, frames, Ks):
        mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
        std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
        depths = []
        h0, w0 = frames.shape[1:3]
        for i, f in enumerate(frames):
            scale = min(self.input_size[0] / h0, self.input_size[1] / w0)
            rgb = cv2.resize(f, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR)
            h, w = rgb.shape[:2]
            ph, pw = self.input_size[0] - h, self.input_size[1] - w
            pad = [ph // 2, ph - ph // 2, pw // 2, pw - pw // 2]
            rgb = cv2.copyMakeBorder(rgb, *pad, cv2.BORDER_CONSTANT, value=[123.675, 116.28, 103.53])
            x = ((torch.from_numpy(rgb.transpose(2, 0, 1)).float() - mean) / std)[None].cuda()
            pred, _, _ = model.inference({"input": x})
            pred = pred.squeeze()[pad[0]: pred.shape[-2] - pad[1], pad[2]: pred.shape[-1] - pad[3]]
            depths.append((pred * Ks[i][0, 0] * scale / 1000.0).clamp(0, 300).float().cpu().numpy())
        return depths, [float(K[0, 0]) for K in Ks]


class Metric3DGiant(Metric3D):
    hub_name = "metric3d_vit_giant2"


class DA3Metric:
    """Depth Anything 3 monocular metric model. Its output is in canonical units: metric = focal * output / 300, with
    the focal length (mean of fx, fy) in pixels of the processed image (the README's rule, as in its nested model)."""
    variants = ("Kvggt", "Kgt")

    def load(self):
        from depth_anything_3.api import DepthAnything3
        return DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").cuda().eval()

    def run(self, model, frames, Ks):
        H, W = frames.shape[1:3]
        depths = []
        for i, f in enumerate(frames):
            d = model.inference([f]).depth[0]
            h, w = d.shape
            focal = (Ks[i][0, 0] * w / W + Ks[i][1, 1] * h / H) / 2
            depths.append(d * focal / 300.0)
        return depths, [float(K[0, 0]) for K in Ks]


class DA3Nested:
    """Depth Anything 3 nested (any-view giant + metric large): all frames of a video in one pass; the multi-view
    depth is scaled to the metric branch by least squares, so the output is in metres. Images only."""
    variants = ("noK",)

    def load(self):
        from depth_anything_3.api import DepthAnything3
        return DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE-1.1").cuda().eval()

    def run(self, model, frames, Ks):
        pred = model.inference(list(frames), ref_view_strategy="middle")
        W = frames.shape[2]
        focals = pred.intrinsics[:, 0, 0] * W / pred.depth.shape[-1]
        return list(pred.depth), list(focals)


class MapAnything:
    """MapAnything (facebook/map-anything), all frames of a video in one pass, metric output. Frames are resized to
    504x378 (exactly 4:3, so nothing is cropped); with K, the intrinsics are given for every view."""
    variants = ("noK", "Kvggt", "Kgt")

    def load(self):
        from mapanything.models import MapAnything as M
        return M.from_pretrained("facebook/map-anything").cuda().eval()

    def run(self, model, frames, Ks):
        from mapanything.utils.image import preprocess_inputs
        H, W = frames.shape[1:3]
        views = []
        for i, f in enumerate(frames):
            v = {"img": torch.from_numpy(np.ascontiguousarray(f))}
            if Ks is not None:
                v["intrinsics"] = torch.from_numpy(Ks[i]).float()
            views.append(v)
        size = (504, 378) if W > H else (378, 504)
        preds = model.infer(preprocess_inputs(views, resize_mode="fixed_size", size=size), memory_efficient_inference=True,
                            use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True)
        depths = [p["depth_z"][0, ..., 0].float().cpu().numpy() for p in preds]
        focals = [float(p["intrinsics"][0, 0, 0]) * W / size[0] for p in preds]
        return depths, focals


class MetricAnythingDepth:
    """MetricAnything's prompt-free depth-map student (a Depth Pro architecture): it needs the focal length in
    pixels (its fallback is a fixed 1000 px), so it is run with K only."""
    variants = ("Kvggt", "Kgt")

    def load(self):
        root = THIRD / "depth_metricanything/models/student_depthmap"
        sys.path.insert(0, str(root))
        from depth_model import MetricAnythingDepthMap
        cwd = os.getcwd()
        os.chdir(root)  # its DINOv3 backbone is built with torch.hub.load("network", source="local")
        try:
            model = MetricAnythingDepthMap.from_pretrained("yjh001/metricanything_student_depthmap",
                                                           filename="student_depthmap.pt")
        finally:
            os.chdir(cwd)
        return model.cuda().eval()

    def run(self, model, frames, Ks):
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
        depths = []
        for i, f in enumerate(frames):
            x = (torch.from_numpy(np.ascontiguousarray(f)).cuda().permute(2, 0, 1).float() / 255 - mean) / std
            depths.append(model.infer(x[None], f_px=float(Ks[i][0, 0]))["depth"].float().cpu().numpy())
        return depths, [float(K[0, 0]) for K in Ks]


BACKENDS = {"moge2": MoGe2, "metricanything_point": MetricAnythingPoint, "unidepth_v2": UniDepthV2,
            "depthpro": DepthPro, "da2_metric_indoor": DA2MetricIndoor, "metric3d_large": Metric3D,
            "metric3d_giant": Metric3DGiant, "da3_metric": DA3Metric, "da3_nested": DA3Nested,
            "mapanything": MapAnything, "metricanything_depth": MetricAnythingDepth}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reverse", action="store_true",
                    help="scenes in reverse order, so a second job can work from the other end (finished files are skipped)")
    args = ap.parse_args()
    be = BACKENDS[args.model]()
    variants = args.variants or be.variants
    scenes = args.scenes or sorted(p.stem for p in DATA.glob("*.npz"))
    scenes = scenes[: args.limit][:: -1 if args.reverse else 1]
    t0 = time.time()
    model = be.load()
    print(f"[{args.model}] loaded in {time.time() - t0:.0f} s", flush=True)
    for v in variants:
        out_dir = OUT / args.model / v
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for s in scenes:
            if (out_dir / f"{s}.npz").exists():
                continue
            z = np.load(DATA / f"{s}.npz")
            Ks = None if v == "noK" else z["K_vggt" if v == "Kvggt" else "K_gt"]
            with torch.no_grad():
                depths, focals = be.run(model, z["frames"], Ks)
            grid = z["gt_depth"].shape[1:]
            tmp = out_dir / f"{s}.{os.getpid()}.tmp.npz"  # written whole, then renamed: never a partial file
            np.savez(tmp, depth=np.stack([to_grid(d, grid) for d in depths]), focal=np.array(focals, np.float32))
            os.replace(tmp, out_dir / f"{s}.npz")
        print(f"[{args.model}/{v}] {len(scenes)} scenes in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(THIRD))
    main()
