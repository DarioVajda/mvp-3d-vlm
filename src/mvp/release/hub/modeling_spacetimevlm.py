"""SpaceTimeVLM: Qwen3.5 with 3D geometry from VGGT-1B, read through cross-attention after the first decoder layers.

For one video (a list of frames):
  1. Qwen3.5's vision encoder turns each frame into visual tokens (one per 28 x 28 px cell);
  2. VGGT-1B's aggregator runs on the same frames (resized to the same cell grid); its point head gives a 3D point per
     pixel, averaged per cell and rescaled so that one unit is about one cell on a typical surface;
  3. after decoder layers 0, 1 and 2, every visual token attends over geometry tokens of all frames (VGGT layers
     11, 17 and 23, one merged token per cell) with a 3D RoPE on (frame, x, y, z) and a learned 3D-distance bias, and
     the result is added to the visual token.

Usage:
  model = AutoModel.from_pretrained("DarioVajda/SpaceTimeVLM-2B", trust_remote_code=True, device_map="cuda")
  model.chat("room.mp4", "How many chairs are in the room?")

VGGT and the cross-attention run in float32 weights under bfloat16 autocast, as in training; Qwen3.5 runs in bfloat16.
"""
import importlib
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration

from .configuration_spacetimevlm import SpaceTimeVLMConfig, SpaceTimeVLMMoeConfig
from .vggt_heads_dpt_head import DPTHead
from .vggt_models_aggregator import _RESNET_MEAN, _RESNET_STD, Aggregator

SYSTEM_PROMPT = "You are a helpful assistant."
VGGT_PATCH = 14
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


# ---- frames ----
def _indices(n, k):
    """k uniformly spaced indices of n (all of them if n <= k)."""
    return np.arange(n) if n <= k else np.linspace(0, n - 1, k).astype(int)


def load_frames(video, num_frames=32):
    """k uniformly spaced frames as RGB PIL images, from a video file (decord, or PyAV if decord is not installed or
    fails), a directory of frame images (sorted by name), a list of image paths or a list of PIL images."""
    if isinstance(video, (list, tuple)):
        items = [v if isinstance(v, Image.Image) else Image.open(v) for v in (video[i] for i in _indices(len(video), num_frames))]
        return [im.convert("RGB") for im in items]
    video = str(video)
    if os.path.isdir(video):
        paths = sorted(os.path.join(video, p) for p in os.listdir(video) if p.lower().endswith(IMAGE_SUFFIXES))
        assert paths, f"no images in {video}"
        return [Image.open(paths[i]).convert("RGB") for i in _indices(len(paths), num_frames)]
    # decord and PyAV are optional (imported by name, so that transformers does not require them for remote code)
    try:
        decord = importlib.import_module("decord")
        vr = decord.VideoReader(video, ctx=decord.cpu(0))
        idx = _indices(len(vr), num_frames)
        return [Image.fromarray(f) for f in vr.get_batch(idx.tolist()).asnumpy()]
    except Exception:  # decord missing, or its decoder fails on this file (some VP9 videos)
        av = importlib.import_module("av")
        with av.open(video) as c:
            n = sum(1 for _ in c.decode(video=0))
        assert n, f"no frames in {video}"
        want, out = set(_indices(n, num_frames).tolist()), {}
        with av.open(video) as c:
            for i, f in enumerate(c.decode(video=0)):
                if i in want:
                    out[i] = f.to_image().convert("RGB")
        return [out[i] for i in sorted(want)]


# ---- 3D points of the merged cells (VGGT point head) ----
@dataclass
class ScenePoints:
    xyz: torch.Tensor   # [N, 3] float32, cell units, first camera's frame
    low: torch.Tensor   # [N] bool, low-confidence cells
    dist: torch.Tensor  # [N, N] float32, clipped 3D distance between cells, low-confidence keys at d_max
    scale: float        # VGGT units per cell


CONF_FLOOR = 1 + 1e-6  # cell confidence at or below this: every pixel of the cell at VGGT's confidence floor


def pairwise_dist(xyz, block=16384):
    """Exact Euclidean distances [N, N], in blocks (one cdist over more than 65,535 points exceeds a CUDA limit)."""
    return torch.cat([torch.cat([torch.cdist(xyz[i:i + block], xyz[j:j + block], compute_mode="donot_use_mm_for_euclid_dist")
                                 for j in range(0, len(xyz), block)], 1) for i in range(0, len(xyz), block)])


def cell_points(points, conf, grid, d_max=10.0, patch=14, merge=2, low_q=0.1):
    """points [T, H, W, 3], conf [T, H, W] of one video (VGGT point head); grid: image_grid_thw [T, 3] in patches.
    Per merged cell (2 x 2 patches, one visual token): the mean point, rescaled by the median distance between
    horizontally adjacent confident cells; cells at the confidence floor or below the 10th percentile are low."""
    cell = patch * merge
    xyz, cconf, pairs = [], [], []
    for t, (_, h, w) in enumerate(grid.tolist()):
        hc, wc = h // merge, w // merge
        p = points[t, :hc * cell, :wc * cell].float().reshape(hc, cell, wc, cell, 3).mean((1, 3))
        c = conf[t, :hc * cell, :wc * cell].float().reshape(hc, cell, wc, cell).mean((1, 3))
        xyz.append(p.reshape(-1, 3))
        cconf.append(c.reshape(-1))
        pairs.append((p, c))
    xyz, cconf = torch.cat(xyz), torch.cat(cconf)
    floor = cconf <= CONF_FLOOR
    rest = cconf[~floor]
    thr = torch.quantile(rest, low_q) if len(rest) else cconf.new_tensor(float("inf"))
    low = floor | (cconf < thr)
    gaps = []
    for p, c in pairs:
        good = (c > CONF_FLOOR) & (c >= thr)
        ok = good[:, :-1] & good[:, 1:]
        gaps.append((p[:, 1:] - p[:, :-1]).norm(dim=-1)[ok])
    gaps = torch.cat(gaps)
    scale = (gaps.median() if len(gaps) else (xyz[1:] - xyz[:-1]).norm(dim=-1).median()).clamp_min(1e-6)
    xyz = xyz / scale
    dist = pairwise_dist(xyz).clamp_max(d_max)
    dist[:, low] = d_max
    dist.fill_diagonal_(0.0)
    return ScenePoints(xyz=xyz, low=low, dist=dist, scale=scale.item())


# ---- geometry modules ----
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class GeometryMerger(nn.Module):
    """VGGT patch tokens of one frame [h, w, in_dim] -> one geometry token per 2x2 window [(h/2)*(w/2), out_dim], in the
    row-major order of Qwen's merged visual tokens: RMSNorm, 2x2 concat, MLP."""

    def __init__(self, in_dim=2048, hidden=4096, out_dim=2048, merge=2):
        super().__init__()
        self.merge = merge
        self.ln = RMSNorm(in_dim)
        self.mlp = nn.Sequential(nn.Linear(in_dim * merge * merge, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, grid):
        h, w, c = grid.shape
        m = self.merge
        return self.mlp(self.ln(grid).view(h // m, m, w // m, m, c).permute(0, 2, 1, 3, 4).reshape(-1, m * m * c))


def per_head(init, heads):
    if isinstance(init, (int, float)):
        return torch.full((heads,), float(init))
    lo, hi = init
    return torch.logspace(math.log10(lo), math.log10(hi), heads)


class AlignedXAttn(nn.Module):
    """Visual tokens (queries) attend over the geometry tokens of the whole video (keys / values):

      out = W_o softmax(Q K^T / sqrt(d) - nu_h * min(|xyz_i - xyz_j|, d_max)) V

    with Q, K rotated by a 3D RoPE: 8 rotary pairs each for (t~, x, y, z); t~ = t * (train_frames - 1) / (T - 1) puts
    any number of frames on the training range, x, y, z in cell units with wavelengths 1.5 to 100 cells. The update is
    added to the visual tokens only."""

    AXES_3D = (8, 8, 8, 8)
    W3D = (1.5, 100.0)
    QUERY_CHUNK = 4096  # query rows per attention call on long videos

    def __init__(self, dim, heads, rope=True, local_bias=True, train_frames=8, theta=100.0, nu=1.5):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.rope, self.local_bias, self.train_frames, self.theta = rope, local_bias, train_frames, theta
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim, bias=False) for _ in range(4))
        if local_bias:
            self.nu = nn.Parameter(per_head(nu, heads))
        if rope:
            assert 2 * sum(self.AXES_3D) <= self.head_dim, (self.AXES_3D, self.head_dim)
            axis, freq = self.rope_tables()
            self.register_buffer("rope_axis", axis, persistent=False)
            self.register_buffer("rope_freq", freq, persistent=False)

    def rope_tables(self, device=None):
        """(axis index, frequency) of each rotary pair. Constants: not in the weights, rebuilt on load."""
        n_t, n_s = self.AXES_3D[0], self.AXES_3D[1]
        axis = torch.cat([torch.full((n,), a) for a, n in enumerate(self.AXES_3D)])
        w = torch.logspace(math.log10(self.W3D[0]), math.log10(self.W3D[1]), n_s)
        freq = torch.cat([self.theta ** (-torch.arange(n_t, dtype=torch.float) / n_t)] + [2 * math.pi / w] * 3)
        return axis.to(device), freq.to(device)

    @staticmethod
    def positions(grid, merge=2):
        """(t, r, c) of the merged visual tokens of one video, in token order: [N, 3]."""
        out = []
        for t, (_, h, w) in enumerate(grid.tolist()):
            r, c = torch.meshgrid(torch.arange(h // merge), torch.arange(w // merge), indexing="ij")
            out.append(torch.stack([torch.full_like(r, t), r, c], -1).reshape(-1, 3))
        return torch.cat(out).to(grid.device)

    def rotary(self, pos, pts):
        T = int(pos[:, 0].max()) + 1
        p = pos.float()
        p[:, 0] = p[:, 0] * (self.train_frames - 1) / max(T - 1, 1)
        p = torch.cat([p[:, :1], pts.xyz.float()], 1)
        ang = p[:, self.rope_axis] * self.rope_freq
        return ang.cos(), ang.sin()

    @staticmethod
    def apply_rotary(x, cos, sin):
        n = cos.shape[-1]
        x1, x2, rest = x[..., :n], x[..., n:2 * n], x[..., 2 * n:]
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1)

    def bias(self, dtype, pts, rows=slice(None)):
        return -(self.nu[:, None, None] * pts.dist[rows])[None].to(dtype)

    def keys(self, g, pos, pts):
        """Rotated keys and values of the geometry tokens g [N, D]: [1, H, N, d] each."""
        split = lambda t: t.view(1, len(g), self.heads, self.head_dim).transpose(1, 2)
        gn = self.norm_kv(g)[None]
        k, v = split(self.k(gn)), split(self.v(gn))
        if self.rope:
            k = self.apply_rotary(k, *self.rotary(pos, pts))
        return k, v

    def forward(self, y, pos, pts, kv):  # y [B, N, D] visual tokens of one video; kv = keys(...)
        B, N, D = y.shape
        k, v = kv
        q = self.q(self.norm_q(y)).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        if self.rope:
            q = self.apply_rotary(q, *self.rotary(pos, pts))
        k, v = k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)
        if self.local_bias and N > self.QUERY_CHUNK:  # the [B, H, N, N] bias is built a block of query rows at a time
            out = torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + self.QUERY_CHUNK], k, v,
                                                            attn_mask=self.bias(q.dtype, pts, slice(i, i + self.QUERY_CHUNK)))
                             for i in range(0, N, self.QUERY_CHUNK)], 2)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias(q.dtype, pts) if self.local_bias else None)
        return self.o(out.transpose(1, 2).reshape(B, N, D))


class Geometry(nn.Module):
    """VGGT-1B's aggregator and point head (frozen, from facebook/VGGT-1B) and, per injection point, a merger and the
    cross-attention."""

    def __init__(self, config):
        super().__init__()
        g, tc = config.geometry, config.text_config
        self.vggt = Aggregator(img_size=g["vggt_img_size"], patch_size=g["vggt_patch_size"], embed_dim=g["vggt_embed_dim"])
        self.point_head = DPTHead(dim_in=2 * g["vggt_embed_dim"], output_dim=4, activation="inv_log", conf_activation="expp1")
        self.vggt.cached_layer_indices = set(g["vggt_layers"]) | set(self.point_head.intermediate_layer_idx)
        D = tc.hidden_size
        keys = [str(k) for k in g["fusion_after"]]
        self.mergers = nn.ModuleDict({k: GeometryMerger(g["vggt_dim"], g["merger_hidden"], D) for k in keys})
        self.aligned = nn.ModuleDict({k: AlignedXAttn(D, D // 128, g["rope3"], g["local_bias"], g["train_frames"],
                                                      g["theta"], g["bias_nu"]) for k in keys})


class SpaceTimeVLMMixin:
    """The geometry branch on top of a Qwen3.5 conditional-generation model (dense or MoE)."""

    _keep_in_fp32_modules_strict = ["geometry"]

    def _setup_geometry(self, config):
        g = config.geometry
        self.geometry = Geometry(config)
        self.pairs = dict(zip(g["fusion_after"], g["vggt_layers"]))
        self.pe_dmax = g["pe_dmax"]
        self.merge = config.vision_config.spatial_merge_size
        self._geo = self._pos = self._pts = self._visual_mask = None
        self._processor = None
        layers = self.model.language_model.layers
        for k in g["fusion_after"]:
            layers[k].register_forward_hook(self._make_hook(str(k)))
        self.model.register_forward_pre_hook(self._capture_ids, with_kwargs=True)

    def _init_weights(self, module):
        # Non-persistent constants are not in the checkpoint: rebuild them (also for a freshly built model).
        if isinstance(module, Aggregator):
            dev = module.camera_token.device
            module._resnet_mean = torch.tensor(_RESNET_MEAN, device=dev).view(1, 1, 3, 1, 1)
            module._resnet_std = torch.tensor(_RESNET_STD, device=dev).view(1, 1, 3, 1, 1)
        elif isinstance(module, AlignedXAttn):
            if module.rope:
                module.rope_axis, module.rope_freq = module.rope_tables(module.q.weight.device)
        else:
            super()._init_weights(module)

    # ---- inputs ----
    @property
    def processor(self):
        if self._processor is None:
            g = self.config.geometry
            self._processor = AutoProcessor.from_pretrained(self.config._name_or_path, trust_remote_code=True,
                                                            min_pixels=g["min_pixels"], max_pixels=g["max_pixels"])
            self._processor.tokenizer.padding_side = "left"
        return self._processor

    def visual_inputs(self, frames):
        """Qwen pixel values and grids of the frames, and VGGT's input [T, 3, H, W] in [0, 1]: each frame resized to
        Qwen's patch grid x 14 px, padded with 1.0 at the bottom / right if the frames differ in size."""
        from torchvision.transforms import functional as TF
        out = self.processor.image_processor(images=frames, return_tensors="pt")
        grid = out["image_grid_thw"]
        vggt = [TF.to_tensor(f.convert("RGB").resize((int(w) * VGGT_PATCH, int(h) * VGGT_PATCH), Image.Resampling.BICUBIC))
                for f, (_, h, w) in zip(frames, grid.tolist())]
        H, W = max(t.shape[1] for t in vggt), max(t.shape[2] for t in vggt)
        vggt = torch.stack([F.pad(t, (0, W - t.shape[2], 0, H - t.shape[1]), value=1.0) for t in vggt])
        return {"pixel_values": out["pixel_values"], "image_grid_thw": grid, "vggt_images": vggt}

    def prompt_text(self, question, n_images):
        """System prompt, the frames as images, then the question; thinking off. A question with one "<image>"
        placeholder per frame gets each frame at its placeholder instead."""
        parts = question.split("<image>")
        if len(parts) == 1:
            content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": question}]
        else:
            assert len(parts) == n_images + 1, (len(parts) - 1, n_images)
            content = [{"type": "text", "text": parts[0]}] if parts[0] else []
            for p in parts[1:]:
                content += [{"type": "image"}] + ([{"type": "text", "text": p}] if p else [])
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}, {"role": "user", "content": content}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def text_inputs(self, questions, grid):
        """Left-padded token ids of B questions about the same frames."""
        tok = self.processor.tokenizer
        image_token = self.processor.image_token
        n_tok = (grid.prod(-1) // self.merge ** 2).tolist()
        rows = []
        for q in questions:
            parts = self.prompt_text(q, len(grid)).split(image_token)
            assert len(parts) == len(grid) + 1, (len(parts) - 1, len(grid))
            text = parts[0] + "".join(image_token * n + p for n, p in zip(n_tok, parts[1:]))
            rows.append(tok(text, add_special_tokens=False).input_ids)
        L = max(map(len, rows))
        ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(rows), L), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, L - len(r):] = torch.tensor(r)
            mask[i, L - len(r):] = 1
        return {"input_ids": ids, "attention_mask": mask, "mm_token_type_ids": (ids == self.config.image_token_id).int()}

    def prepare(self, frames, questions):
        """Model inputs for B questions (a list of strings) about one list of frames."""
        vis = self.visual_inputs(frames)
        return {**vis, **self.text_inputs(questions, vis["image_grid_thw"])}

    # ---- geometry ----
    @torch.no_grad()
    def set_geometry(self, images, grid):
        """Runs VGGT on the frames [T, 3, H, W] and the mergers: the geometry tokens, positions and 3D points of one
        video, read by the hooks in the next forward passes."""
        geo_mod = self.geometry
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, ps = geo_mod.vggt(images[None])
        with torch.autocast("cuda", enabled=False):  # VGGT runs its heads in float32
            toks = [o.float() if o is not None else None for o in out]
            pts, conf = geo_mod.point_head(toks, images=images[None].float(), patch_start_idx=ps)
        self._pts = cell_points(pts[0], conf[0], grid, self.pe_dmax, merge=self.merge)
        Hp, Wp = images.shape[-2] // VGGT_PATCH, images.shape[-1] // VGGT_PATCH
        self._geo = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k, L in self.pairs.items():
                tok = out[L][0]  # [T, 5 + P, 2048]
                patches = tok[:, ps:].reshape(len(tok), Hp, Wp, -1)
                self._geo[str(k)] = torch.cat([geo_mod.mergers[str(k)](patches[t, :h, :w])
                                               for t, (_, h, w) in enumerate(grid.tolist())])
        self._pos = AlignedXAttn.positions(grid, self.merge)

    def clear_geometry(self):
        self._geo = self._pos = self._pts = None

    def _capture_ids(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        self._visual_mask = None if ids is None else ids == self.config.image_token_id

    def _make_hook(self, key):
        def hook(module, args, out):
            """Decoder layer k: add the cross-attention update to the visual tokens of its output."""
            h = out[0] if isinstance(out, tuple) else out
            m = self._visual_mask
            if self._geo is None or m is None or m.shape != h.shape[:2] or not m.any():
                return None  # no geometry set, or a decoding step (no visual tokens)
            geo = self._geo[key]
            n = int(m[0].sum())
            assert n == len(geo) and bool((m.sum(1) == n).all()), "visual tokens != geometry tokens"
            att = self.geometry.aligned[key]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kv = att.keys(geo, self._pos, self._pts)
                delta = torch.zeros_like(h)
                delta[m] = att(h[m].view(h.shape[0], n, -1), self._pos, self._pts, kv).reshape(-1, h.shape[-1]).to(h.dtype)
                new = h + delta
            return (new, *out[1:]) if isinstance(out, tuple) else new
        return hook

    # ---- generation ----
    def _llm_inputs(self, batch):
        B = batch["input_ids"].shape[0]
        feats = self.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"], return_dict=True)
        feats = tuple(feats.pooler_output) * B  # the vision encoder runs once; its tokens are shared by the B questions
        return dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    mm_token_type_ids=batch["mm_token_type_ids"], image_grid_thw=batch["image_grid_thw"].repeat(B, 1),
                    mm_encoder_outputs={"image": BaseModelOutputWithPooling(pooler_output=feats)})

    @torch.no_grad()
    def answer(self, batch, max_new_tokens=256, return_outputs=False, **generate_kwargs):
        """Greedy answers to the questions of a prepare() batch. return_outputs: the generate() output instead."""
        batch = {k: v.to(self.device) for k, v in batch.items()}
        tok = self.processor.tokenizer
        stop = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.set_geometry(batch["vggt_images"], batch["image_grid_thw"])
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.generate(**self._llm_inputs(batch), max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, eos_token_id=stop,
                                    pad_token_id=tok.pad_token_id, **generate_kwargs)
        finally:
            self.clear_geometry()
        if return_outputs:
            return out
        seqs = out.sequences if hasattr(out, "sequences") else out
        return [s.strip() for s in tok.batch_decode(seqs[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]

    def chat(self, video, question, num_frames=None, max_new_tokens=256, **generate_kwargs):
        """Answer one question (a string) or several (a list, batched) about a video: a video file, a directory of
        frames, or a list of images / image paths. num_frames uniformly spaced frames are used (32 by default)."""
        frames = load_frames(video, num_frames or self.config.geometry["num_frames"])
        questions = [question] if isinstance(question, str) else list(question)
        answers = self.answer(self.prepare(frames, questions), max_new_tokens=max_new_tokens, **generate_kwargs)
        return answers[0] if isinstance(question, str) else answers


class SpaceTimeVLMForConditionalGeneration(SpaceTimeVLMMixin, Qwen3_5ForConditionalGeneration):
    config_class = SpaceTimeVLMConfig

    def __init__(self, config):
        super().__init__(config)
        self._setup_geometry(config)
        self.post_init()


class SpaceTimeVLMMoeForConditionalGeneration(SpaceTimeVLMMixin, Qwen3_5MoeForConditionalGeneration):
    config_class = SpaceTimeVLMMoeConfig

    def __init__(self, config):
        super().__init__(config)
        self._setup_geometry(config)
        self.post_init()
