"""Qwen3.5 with LoRA and VGGT geometry fusion: one module for training and evaluation (docs/idea.md, "Arms").

Arms:
  base      the untouched Qwen3.5 (zero-shot arms 0a/0b)
  lora      LoRA only, no geometry (control 1)
  additive  SpatialStack's recipe: VGGT layer L_k -> its own AdditiveMerger -> added at the visual-token positions
            to the output of decoder layer k (control 2)
  xattn     same inputs and injection points, with the merger replaced by PerceiverResampler(VGGT layer L_k) +
            a cross-attention block whose output is added to the output of decoder layer k (arm 4)
  xattn_aligned  the additive arm's mergers (not zero-initialised), read through AlignedXAttn: each visual token
            attends over all geometry tokens of the video instead of receiving its own one by addition; options
            rope3 (3-axis RoPE on frame, row, col) and local_bias (learned locality bias, init lam, mu); pe="3d"
            makes both 3D (RoPE on frame, x, y, z and a 3D-distance bias, init nu) from VGGT's point head, which is
            then loaded too (mvp.fusion.points)
  hybrid    additive + xattn_aligned on one merger per injection point: the merger's trunk (RMSNorm, Linear, GELU) is
            shared, with two output layers on it, the additive one (zero-initialised, added to its own visual token
            as in the additive arm) and one for AlignedXAttn's keys / values (default init, as in xattn_aligned);
            h_n += G_add[n] + AlignedXAttn(h_n, G_xa). Same options as xattn_aligned; at init it adds nothing
  text_queries (xattn_aligned / hybrid): every other (non-padding) token of the sequence (the question, the chat
            template and, in generation, every decoded token) also reads the geometry through the same AlignedXAttn,
            with no position signal (AlignedXAttn.text); no new parameters, so the init is the same as without it.
            In generate() the geometry keys / values of each injection point are computed once per video and reused
            at every decoding step

Defaults follow the released SpatialStack checkpoint: VGGT layers (11, 17, 23) paired in order with decoder layers
(0, 1, 2) (their geometry_encoder_layers / geometry_fusion_layers). The fusion runs in a forward hook on those decoder
layers, so the Qwen module tree, its checkpoint names and its gradient checkpointing are untouched; with checkpointing
on, the hooks are recomputed in backward too. VGGT is frozen, kept inside the model and run on the fly on the same
frames Qwen sees, once per video: a forward first computes the geometry of its frames (merged tokens or latents per
injection point), then the LLM pass reads it through the hooks.

  model = FusionVL("Qwen/Qwen3.5-2B", "xattn").cuda()
  per_question_loss = model(batch)        # batch from InputBuilder.build(frames, questions, answers)
  answers = model.generate(batch)         # batch built with padding_side="left", no answers

Pilot checkpoints (24 Oct, one shared merger / resampler, pre-hooks on the softmax layers, tanh gates) still load:
`load` translates their config and state names (see _upgrade).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling

from mvp.fusion.inputs import EVAL_PIXELS, InputBuilder
from mvp.fusion.modules import AdditiveMerger, AlignedXAttn, GatedXAttnDense, PerceiverResampler
from mvp.fusion.points import cell_points

ARMS = ("base", "lora", "additive", "xattn", "xattn_aligned", "hybrid")
ALIGNED = ("xattn_aligned", "hybrid")  # the arms with AlignedXAttn
# All linear layers of the language model except Gated DeltaNet's in_proj_a / in_proj_b, which output one scalar per
# head (16-32 wide), narrower than the rank. In the MoE models (Qwen3.5-35B-A3B) the MLP is the shared expert (the
# router, mlp.gate, stays frozen); the routed experts are stacked 3D parameters, adapted separately (EXPERT_TARGETS).
LORA_TARGETS = (r".*layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                r"|mlp\.(gate|up|down)_proj|mlp\.shared_expert\.(gate|up|down)_proj)")
EXPERT_TARGETS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
VGGT_ID = "facebook/VGGT-1B"


class FusionVL(nn.Module):
    def __init__(self, model_id, arm, lora_r=64, lora_alpha=128, lora_dropout=0.05, vggt_layers=(11, 17, 23),
                 fusion_after=(0, 1, 2), gate="none", resampler_dim=1024, resampler_layers=8, resampler_heads=8,
                 num_latents=256, special_tokens=False, rope3=True, local_bias=True, bias_lam=1.5, bias_mu=3.0,
                 train_frames=8, pe="grid", bias_nu=1.5, pe_dmax=10.0, text_queries=False, pixels=None,
                 grad_ckpt=False, expert_r=8):
        super().__init__()
        assert arm in ARMS, arm
        assert not text_queries or arm in ALIGNED, "text_queries needs an AlignedXAttn arm"
        pixels = pixels or EVAL_PIXELS
        self.qwen = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
        self.qwen.requires_grad_(False)
        tc = self.qwen.config.text_config
        D = tc.hidden_size
        vggt_layers, fusion_after = list(vggt_layers), list(fusion_after)
        if len(vggt_layers) == 1:
            vggt_layers = vggt_layers * len(fusion_after)
        assert len(vggt_layers) == len(fusion_after) == len(set(fusion_after)), (vggt_layers, fusion_after)
        assert all(0 <= k < tc.num_hidden_layers for k in fusion_after), fusion_after
        self.config = dict(model_id=model_id, arm=arm, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           vggt_layers=vggt_layers, fusion_after=fusion_after, gate=gate, resampler_dim=resampler_dim,
                           resampler_layers=resampler_layers, resampler_heads=resampler_heads, num_latents=num_latents,
                           special_tokens=special_tokens)
        moe = getattr(tc, "num_experts", 0) > 1
        if moe and arm != "base":  # dense configs stay as they were
            self.config.update(expert_r=expert_r)
        if arm in ALIGNED:
            self.config.update(rope3=rope3, local_bias=local_bias, bias_lam=bias_lam, bias_mu=bias_mu,
                               train_frames=train_frames)
            if pe != "grid":  # v5 (grid) configs stay as they were
                self.config.update(pe=pe, bias_nu=bias_nu, pe_dmax=pe_dmax)
            if text_queries:  # older configs stay as they were
                self.config.update(text_queries=True)
        self.text_queries = text_queries
        self.pe, self.pe_dmax = (pe, pe_dmax) if arm in ALIGNED else ("grid", pe_dmax)
        self.arm = arm
        self.pairs = dict(zip(fusion_after, vggt_layers))  # decoder layer k -> VGGT layer whose features it receives
        self.processor = AutoProcessor.from_pretrained(model_id, **pixels)
        self.processor.tokenizer.padding_side = "left"
        self.inputs = InputBuilder(self.processor)

        if arm != "base":
            from peft import LoraConfig, inject_adapter_in_model
            inject_adapter_in_model(LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                               target_modules=LORA_TARGETS), self.qwen.model.language_model)
            if moe:
                # A separate LoRA per routed expert, rank expert_r (total rank / active experts, Schulman et al. 2025,
                # "LoRA Without Regret"), same scaling alpha / r as above. PEFT folds it into the expert weights
                # (W + BA), so it cannot have dropout. Same adapter name: PEFT only runs the active adapter, "default".
                inject_adapter_in_model(LoraConfig(r=expert_r, lora_alpha=expert_r * lora_alpha / lora_r, lora_dropout=0.0,
                                                   target_modules=[], target_parameters=EXPERT_TARGETS),
                                        self.qwen.model.language_model)
            for n, p in self.qwen.named_parameters():
                if "lora_" in n:
                    p.data = p.data.float()  # fp32 trainable weights; matmuls run under bf16 autocast
                    p.requires_grad_(True)

        self.vggt = self.point_head = None
        if arm not in ("base", "lora"):
            from vggt.models.vggt import VGGT
            full = VGGT.from_pretrained(VGGT_ID)
            self.vggt = full.aggregator  # the other heads are not needed
            self.vggt.cached_layer_indices = set(vggt_layers)  # keep only the layers we read
            self.vggt.requires_grad_(False).eval()
            if self.pe == "3d":  # per-pixel 3D points for the 3D position signals; reads aggregator layers 4/11/17/23
                self.point_head = full.point_head.requires_grad_(False).eval()
                self.vggt.cached_layer_indices |= set(self.point_head.intermediate_layer_idx)
            del full
        keys = [str(k) for k in fusion_after]
        if arm == "xattn":
            self.resamplers = nn.ModuleDict({k: PerceiverResampler(2048, resampler_dim, D, num_latents, resampler_layers,
                                                                   resampler_heads) for k in keys})
            self.blocks = nn.ModuleDict({k: GatedXAttnDense(D, D // 128, gate) for k in keys})
        if arm == "additive":
            self.mergers = nn.ModuleDict({k: AdditiveMerger(2048, 4096, D) for k in keys})
        if arm == "xattn_aligned":
            self.mergers = nn.ModuleDict({k: AdditiveMerger(2048, 4096, D, zero_init=False) for k in keys})
        if arm == "hybrid":
            self.mergers = nn.ModuleDict({k: AdditiveMerger(2048, 4096, D, xa_head=True) for k in keys})
        if arm in ALIGNED:
            self.aligned = nn.ModuleDict({k: AlignedXAttn(D, D // 128, rope3, local_bias, bias_lam, bias_mu, train_frames,
                                                          pe=pe, nu=bias_nu) for k in keys})
        self._pos = None          # ALIGNED: (t, r, c) of the current video's visual tokens [N, 3]
        self._pts = None          # ALIGNED, pe="3d": ScenePoints of the current video's merged cells
        self.collect_attn = False  # ALIGNED: record AlignedXAttn.attn_stats on the next forward (dev diagnostics)
        self.attn_stats = {}

        self._geo = None          # geometry of the current video per injection point: {k: latents [L, D] or merged tokens [N_visual, D]}
        self._visual_mask = None  # [B, T] visual-token positions of the current forward's input_ids
        self._valid = None        # [B, T] non-padding positions of the current forward (attention_mask), or None
        self._rows = None         # packed micro-batch: questions per video (rows in order), else None (one video)
        self._kv = None           # text_queries, in generate(): {(k, video): AlignedXAttn.keys of the video}, else None
        # Evaluation: reuse the geometry of the last video when the next batch has the same VGGT input (the questions of a
        # video come in several batches). Off by default; only in eval mode without gradients; exact (torch.equal).
        self.geometry_cache = False
        self._geo_cache = None    # (vggt_images, image_grid_thw on the CPU, (geo, pos, pts)) of the last video
        self.stats = {}           # {k: ||added||/||h|| of the last forward}, how far the injection point has opened
        if arm not in ("base", "lora"):
            layers = self.qwen.model.language_model.layers
            for k in fusion_after:
                layers[k].register_forward_hook(self._make_hook(str(k)))
            self.qwen.model.register_forward_pre_hook(self._capture_ids, with_kwargs=True)
        if grad_ckpt:
            self.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # ---- geometry ----
    def train(self, mode=True):
        # Qwen stays in train mode during training (HF gradient checkpointing only runs in train mode; Qwen3.5's
        # attention dropout is 0); VGGT is always in eval mode
        super().train(mode)
        if self.vggt is not None:
            self.vggt.eval()
        if self.point_head is not None:
            self.point_head.eval()
        return self

    @torch.no_grad()
    def vggt_frames(self, images, grid):
        """{VGGT layer: per frame (special tokens [5, 2048], patch grid [h, w, 2048])} for the layers in use, and the
        ScenePoints of the merged cells when the point head is loaded (pe="3d"), else None."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, ps = self.vggt(images[None])
        scene = None
        if self.point_head is not None:  # fp32, as VGGT runs its heads (autocast off)
            with torch.autocast("cuda", enabled=False):
                toks = [o.float() if o is not None else None for o in out]
                pts, conf = self.point_head(toks, images=images[None].float(), patch_start_idx=ps)
            scene = cell_points(pts[0], conf[0], grid, self.pe_dmax, merge=self.inputs.merge)
        Hp, Wp = images.shape[-2] // 14, images.shape[-1] // 14
        res = {}
        for L in set(self.pairs.values()):
            tok = out[L][0]  # [T, 5 + P, 2048]
            patches = tok[:, ps:].reshape(len(tok), Hp, Wp, -1)
            res[L] = [(tok[t, :ps], patches[t, :h, :w]) for t, (_, h, w) in enumerate(grid.tolist())]
        return res, scene

    def _geometry(self, images, grid):
        """(geometry per injection point, positions, ScenePoints) of one video: see set_geometry. With geometry_cache
        (eval mode, no gradients), the result for the same images and grid as the previous call is reused."""
        cache = self.geometry_cache and not self.training and not torch.is_grad_enabled()
        if cache and self._geo_cache is not None:
            im, g, res = self._geo_cache
            if (im.shape == images.shape and im.dtype == images.dtype and im.device == images.device
                    and torch.equal(im, images) and torch.equal(g, grid.cpu())):
                return res
        res = self._geometry_uncached(images, grid)
        self._geo_cache = (images.clone(), grid.cpu().clone(), res) if cache else None
        return res

    def _geometry_uncached(self, images, grid):
        per_layer, pts = self.vggt_frames(images, grid)
        geo = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k, L in self.pairs.items():
                frames = per_layer[L]
                if self.arm == "xattn":
                    x = torch.cat([torch.cat([s, p.reshape(-1, p.shape[-1])]) if self.config["special_tokens"]
                                   else p.reshape(-1, p.shape[-1]) for s, p in frames])
                    geo[str(k)] = self.resamplers[str(k)](x)
                elif self.arm == "hybrid":  # (tokens to add, key / value tokens)
                    add, xa = zip(*[self.mergers[str(k)](p) for _, p in frames])
                    geo[str(k)] = (torch.cat(add), torch.cat(xa))
                else:
                    geo[str(k)] = torch.cat([self.mergers[str(k)](p) for _, p in frames])
        pos = AlignedXAttn.positions(grid, self.inputs.merge) if self.arm in ALIGNED else None
        return geo, pos, pts

    def set_geometry(self, batch):
        """One video (batch["vggt_images"] a tensor): self._geo, _pos, _pts of that video. A packed micro-batch
        (InputBuilder.pack: a list of videos, batch["rows"] questions each): lists of them, one per video, and
        self._rows, so the hooks give each row its own video's geometry."""
        self._rows = batch.get("rows")
        if self._rows is None:
            self._geo, self._pos, self._pts = self._geometry(batch["vggt_images"], batch["image_grid_thw"])
            return
        grids = batch["image_grid_thw"].split(list(batch["n_images"]))
        self._geo, self._pos, self._pts = map(list, zip(*[self._geometry(v, g) for v, g in zip(batch["vggt_images"], grids)]))

    def _capture_ids(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        self._visual_mask = None if ids is None else ids == self.inputs.image_token_id
        am = kwargs.get("attention_mask")  # [B, past + T] in generation: the last T columns are this forward's tokens
        assert am is None or am.dim() == 2, "expects a 2D attention_mask"
        self._valid = None if am is None or ids is None else am[:, -ids.shape[1]:].bool()

    def _inject(self, key, v, h, m, valid, geo, pos, pts):
        """Layer k's output h [B, T, D] for B questions about one video (index v of a packed micro-batch) plus that
        video's geometry: (new h, the reference for the opening statistic), or None if nothing is added."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.arm == "xattn":
                return self.blocks[key](h, geo).to(h.dtype), h
            tq = None  # text queries: every non-visual, non-padding token
            if self.text_queries:
                tq = ~m if valid is None else ~m & valid
            if not m.any() and (tq is None or not tq.any()):
                return None  # decoding steps after the prefill: no visual tokens
            add, geo = geo if self.arm == "hybrid" else (None, geo)
            delta = torch.zeros_like(h)
            kv = None
            if self.arm in ALIGNED:  # keys / values of the video, once per forward (or per video, in generate)
                kv = self._kv.get((key, v)) if self._kv is not None else None
                if kv is None:
                    kv = self.aligned[key].keys(geo, pos, pts)
                    if self._kv is not None:
                        self._kv[(key, v)] = kv
            if m.any():
                n = int(m[0].sum())
                assert n == len(geo) and bool((m.sum(1) == n).all()), "visual tokens != VGGT windows"
                if self.arm in ALIGNED:  # visual tokens attend over the geometry tokens of the video
                    y = h[m].view(h.shape[0], n, -1)
                    if self.collect_attn and not torch.is_grad_enabled() and v == 0:
                        self.attn_stats[key] = self.aligned[key].attn_stats(y, geo, pos, pts)
                    delta[m] = self.aligned[key](y, geo, pos, pts, kv).reshape(-1, h.shape[-1]).to(h.dtype)
                    if add is not None:  # hybrid: plus each token's own cell, unaveraged
                        delta[m] += add.to(h.dtype).repeat(h.shape[0], 1)
                else:
                    delta[m] = geo.to(h.dtype).repeat(h.shape[0], 1)
            if tq is not None and tq.any():  # text tokens attend over the same keys, with no position
                delta[tq] = self.aligned[key].text(h[tq], kv).to(h.dtype)
            return h + delta, (h[m] if tq is None else h[m | tq])

    def _make_hook(self, key):
        def hook(module, args, out):
            """Forward hook on decoder layer k: adds the geometry of each row's video to the layer's output."""
            if self._geo is None:
                return None
            h = out[0] if isinstance(out, tuple) else out
            m, valid = self._visual_mask, self._valid
            if self.arm != "xattn":
                if self.text_queries:  # a decoding step must still see its token ids
                    assert m is not None and m.shape == h.shape[:2], "text_queries needs input_ids in every forward"
                if m is None or m.shape != h.shape[:2]:
                    return None
            if self._rows is None:  # one video
                res = self._inject(key, 0, h, m, valid, self._geo[key], self._pos, self._pts)
                if res is None:
                    return None
                new, ref = res
            else:  # a packed micro-batch: the next self._rows[v] rows are about video v
                news, refs, start = [], [], 0
                for v, r in enumerate(self._rows):
                    rows = slice(start, start + r)
                    start += r
                    res = self._inject(key, v, h[rows], None if m is None else m[rows],
                                       None if valid is None else valid[rows], self._geo[v][key], self._pos[v], self._pts[v])
                    news.append(h[rows] if res is None else res[0])
                    refs.append(h[rows][m[rows]] if res is None else res[1].reshape(-1, h.shape[-1]))
                assert start == len(h), (start, len(h))
                new, ref = torch.cat(news), torch.cat(refs)
            if (torch.is_grad_enabled() or not self.training) and (self.arm == "xattn" or m.any()):  # not per decoded token
                self.stats[key] = ((new - h).norm() / ref.norm().clamp(min=1e-6)).item()
            return (new, *out[1:]) if isinstance(out, tuple) else new
        return hook

    # ---- LLM ----
    @torch.no_grad()
    def image_features(self, batch, B):
        """Qwen vision encoder once per video; the merged tokens are repeated for the questions about it (all B, or
        batch["rows"][v] for video v of a packed micro-batch)."""
        out = self.qwen.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"], return_dict=True)
        feats = tuple(out.pooler_output)
        if batch.get("rows") is None:
            feats = feats * B
        else:
            ends = torch.tensor(list(batch["n_images"])).cumsum(0).tolist()
            feats = tuple(f for e, n, r in zip(ends, batch["n_images"], batch["rows"]) for _ in range(r) for f in feats[e - n:e])
        return {"image": BaseModelOutputWithPooling(pooler_output=feats)}

    def llm_inputs(self, batch):
        B = batch["input_ids"].shape[0]
        grid = batch["image_grid_thw"]
        if batch.get("rows") is None:
            grid = grid.repeat(B, 1)
        else:
            grid = torch.cat([g.repeat(r, 1) for g, r in zip(grid.split(list(batch["n_images"])), batch["rows"])])
        return dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    mm_token_type_ids=batch["mm_token_type_ids"], image_grid_thw=grid,
                    mm_encoder_outputs=self.image_features(batch, B))

    def forward(self, batch):
        """Mean answer-token loss of each question, [B]. Logits are only computed at supervised positions."""
        self._geo = self._rows = None
        if self.vggt is not None:
            self.set_geometry(batch)  # kept until the next forward: checkpointed layers re-read it in backward
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = self.qwen.model(**self.llm_inputs(batch), use_cache=False).last_hidden_state
            targets = batch["labels"][:, 1:]
            sel = targets != -100
            logits = self.qwen.lm_head(hs[:, :-1][sel])
        tok_loss = F.cross_entropy(logits.float(), targets[sel], reduction="none")
        rows = sel.nonzero()[:, 0]
        n = sel.sum(1).clamp(min=1)
        return torch.zeros(len(n), device=tok_loss.device).index_add(0, rows, tok_loss) / n

    @torch.no_grad()
    def generate(self, batch, max_new_tokens=16):
        self._geo = self._rows = None
        if self.vggt is not None:
            self.set_geometry(batch)
        self._kv = {} if self.text_queries else None  # filled in the prefill, read at every decoding step
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.qwen.generate(**self.llm_inputs(batch), max_new_tokens=max_new_tokens, do_sample=False,
                                         temperature=None, top_p=None, top_k=None, **stop_tokens(self.processor.tokenizer))
        finally:
            self._geo = self._kv = None
        out = out[:, batch["input_ids"].shape[1]:]
        return [s.strip() for s in self.processor.batch_decode(out, skip_special_tokens=True)]

    # ---- state ----
    def gates(self):
        if self.arm != "xattn":
            return {}
        return {k: g for k, b in self.blocks.items() if (g := b.gates())}

    def bias_slopes(self):
        """xattn_aligned / hybrid with local_bias: {k: {"lam": mean over heads, "mu": ...}} of the learned locality slopes, or
        {k: {"nu": ...}} for the 3D-distance bias."""
        if self.arm not in ALIGNED or not self.config["local_bias"]:
            return {}
        if self.pe == "3d":
            return {k: {"nu": b.nu.mean().item()} for k, b in self.aligned.items()}
        return {k: {"lam": b.lam.mean().item(), "mu": b.mu.mean().item()} for k, b in self.aligned.items()}

    def fusion_modules(self):
        """{k: the new module(s) at injection point k}, for diagnostics."""
        if self.arm == "xattn":
            return {k: (self.resamplers[k], self.blocks[k]) for k in self.blocks}
        if self.arm == "additive":
            return {k: (self.mergers[k],) for k in self.mergers}
        if self.arm in ALIGNED:
            return {k: (self.mergers[k], self.aligned[k]) for k in self.mergers}
        return {}

    def trainable_state(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def save(self, path):
        torch.save({"config": self.config, "state": self.trainable_state()}, path)

    @classmethod
    def load(cls, path, **overrides):
        ckpt = torch.load(path, map_location="cpu")
        config, state = _upgrade(ckpt["config"], ckpt["state"])
        model = cls(**{**config, **overrides})
        missing, unexpected = model.load_state_dict(state, strict=False)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        assert not unexpected and not (trainable & set(missing)), (unexpected, sorted(trainable & set(missing))[:5])
        return model


def _upgrade(config, state):
    """Pilot checkpoints: one `merger` / `resampler` shared by pre-hooks on `fusion_layers`, tanh gates, special tokens.
    A pre-hook on layer i is a forward hook on layer i - 1; the shared module is copied to every injection point."""
    if "fusion_after" in config:
        return config, state
    config = dict(config)
    pre = config.pop("fusion_layers")
    after = [i - 1 for i in pre]
    config.update(vggt_layers=[config.pop("vggt_layer")] * len(after), fusion_after=after, gate="tanh")
    config.setdefault("special_tokens", True)
    new = {}
    for n, v in state.items():
        head, _, rest = n.partition(".")
        if head in ("merger", "resampler"):
            for k in after:
                new[f"{head}s.{k}.{rest}"] = v.clone()
        elif head == "blocks":
            i, _, rest = rest.partition(".")
            new[f"blocks.{int(i) - 1}.{rest}"] = v
        else:
            new[n] = v
    return config, new


def stop_tokens(tok):
    """Qwen3.5 ships no generation_config.json, so generate() stops only at the config's eos, <|endoftext|>. The base
    model emits it right after <|im_end|>; a model fine-tuned to end its answer with <|im_end|> does not, and runs on
    into invented turns. Stop at either."""
    ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    return {"eos_token_id": ids, "pad_token_id": tok.pad_token_id}


def count_params(model):
    groups = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            g = "lora" if "lora_" in n else n.split(".")[0]
            groups[g] = groups.get(g, 0) + p.numel()
    return groups
