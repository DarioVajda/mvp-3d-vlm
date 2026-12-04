"""A released SpaceTimeVLM checkpoint from the Hugging Face Hub (--hub), behind the part of FusionVL's interface that
the eval scripts use: model.inputs builds the batches and model.generate answers them.

The batches are FusionVL's (mvp.fusion.inputs.InputBuilder on the released model's processor, which has the same pixel
limits as EVAL_PIXELS); mvp.release.build checked that the released model's own prepare() gives bitwise the same
input_ids, pixel_values and vggt_images. Answers come from the released model's answer(): greedy, the same stop tokens.
"""
from transformers import AutoModel

from mvp.fusion.inputs import InputBuilder


class HubModel:
    arm = "xattn_aligned"

    def __init__(self, repo):
        self.model = AutoModel.from_pretrained(repo, trust_remote_code=True, device_map="cuda").eval()
        self.processor = self.model.processor
        self.inputs = InputBuilder(self.processor)
        self.config = {"model_id": repo, "arm": self.arm}
        self.geometry_cache = False  # not used: the released model runs VGGT once per batch

    def cuda(self):
        return self

    def eval(self):
        return self

    def generate(self, batch, max_new_tokens=16):
        return self.model.answer(batch, max_new_tokens=max_new_tokens)
