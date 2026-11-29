"""SpaceTimeVLM configuration: a Qwen3.5 configuration plus the geometry branch (VGGT-1B and the 3D cross-attention).

The dense models (2B, 4B, 9B) extend Qwen3_5Config, the mixture-of-experts model (35B-A3B) Qwen3_5MoeConfig. All
geometry settings are in one dict, `geometry`; the defaults below are the released models' settings.
"""
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

GEOMETRY_DEFAULTS = {
    "vggt_layers": [11, 17, 23],     # VGGT aggregator layers read by the cross-attention, paired in order with
    "fusion_after": [0, 1, 2],       # the decoder layers whose output receives them
    "vggt_img_size": 518,            # VGGT-1B's aggregator settings
    "vggt_patch_size": 14,
    "vggt_embed_dim": 1024,
    "vggt_dim": 2048,                # aggregator output width (frame + global attention, concatenated)
    "merger_hidden": 4096,           # geometry merger: 2x2 VGGT patches -> hidden -> LLM width
    "rope3": True,                   # 3D RoPE on (frame, x, y, z) in the cross-attention
    "local_bias": True,              # learned 3D-distance attention bias
    "bias_nu": [0.1, 6.0],           # its initial slopes (log-spaced over the heads); the learned ones are in the weights
    "pe_dmax": 10.0,                 # distance clip, in merged-cell units
    "train_frames": 8,               # frames per video in training: the frame axis of RoPE is rescaled to this range
    "theta": 100.0,                  # RoPE base of the frame axis
    "min_pixels": 256 * 28 * 28,     # evaluation pixel limits per frame (Qwen image processor)
    "max_pixels": 1605632,
    "num_frames": 32,                # frames sampled per video by default (the evaluation setting)
}


class SpaceTimeVLMConfig(Qwen3_5Config):
    model_type = "spacetimevlm"
    geometry: dict | None = None

    def __post_init__(self, **kwargs):
        self.geometry = {**GEOMETRY_DEFAULTS, **(self.geometry or {})}
        super().__post_init__(**kwargs)


class SpaceTimeVLMMoeConfig(Qwen3_5MoeConfig):
    model_type = "spacetimevlm_moe"
    geometry: dict | None = None

    def __post_init__(self, **kwargs):
        self.geometry = {**GEOMETRY_DEFAULTS, **(self.geometry or {})}
        super().__post_init__(**kwargs)
