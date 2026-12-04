"""Model card (README.md) and license notice of a released SpaceTimeVLM checkpoint (mvp.release.build)."""
import json

REPO = "DarioVajda/SpaceTimeVLM-{size}"
SIZES = ("2B", "4B", "9B", "35B-A3B")
BENCH = ("vsi_f32_full", "mmsibench", "mindcube", "viewspatial", "sitebench", "cvbench")  # eval summary files, table order
COLUMNS = ("Avg.", "VSI-Bench", "MMSI-Bench", "MindCube", "ViewSpatial", "SITE", "CV-Bench")

# Results across six spatial benchmarks (%): rows of the paper's table. Avg. is the mean of the six overall scores.
BASELINES = [
    ("Qwen2.5-VL-7B", 40.31, 29.30, 26.80, 36.00, 36.80, 37.60, 75.40),
    ("Qwen3-VL-8B", 47.73, 57.90, 28.80, 29.80, 39.00, 45.80, 85.10),
    ("Qwen3.5-2B", 42.83, 45.72, 26.30, 34.86, 36.28, 31.45, 82.34),
    ("Qwen3.5-4B", 50.36, 53.00, 31.80, 44.67, 40.22, 45.36, 87.11),
    ("Qwen3.5-9B", 52.87, 60.80, 31.90, 44.10, 44.07, 48.27, 88.06),
    ("Qwen3.5-35B-A3B", 55.18, 63.79, 34.60, 39.81, 47.79, 56.09, 89.01),
    None,
    ("Cambrian-S-7B", 47.28, 67.50, 25.80, 39.60, 40.90, 33.00, 76.90),
    ("VLM-3R-7B", 45.40, 60.90, 27.90, 40.00, 40.50, 31.30, 71.80),
    ("VG-LLM-8B", 51.05, 62.20, 30.00, 36.10, 45.80, 50.50, 81.70),
    ("GeoThinker-7B", 60.43, 68.50, 31.70, 83.60, 41.90, 54.80, 82.10),
    ("GeoThinker-8B", 62.23, 72.60, 30.90, 83.00, 45.90, 55.90, 85.10),
    ("DK-VLM-7B", 60.84, 69.42, 29.95, 83.81, 44.98, 57.47, 79.38),
    ("DK-VLM-8B", 64.09, 74.33, 30.79, 83.83, 51.25, 59.81, 84.52),
    None,
]
OURS = {
    "2B": (57.85, 69.22, 27.40, 90.95, 46.44, 34.40, 78.67),
    "4B": (61.94, 71.97, 30.60, 92.57, 47.23, 44.74, 84.54),
    "9B": (64.50, 73.29, 32.20, 94.19, 49.66, 50.56, 87.08),
    "35B-A3B": (66.95, 73.22, 35.90, 94.95, 53.77, 55.54, 88.31),
}


def check_scores(summaries):
    """summaries: {size: {bench: overall}} from the eval summary files; the table must match them."""
    for size, row in OURS.items():
        got = [round(summaries[size][b], 2) for b in BENCH]
        assert list(row[1:]) == got, (size, row, got)
        assert abs(row[0] - sum(row[1:]) / 6) < 0.006, (size, row)


def results_table(size):
    """Markdown table; this model's row marked and in bold, best per column in bold, second best underlined."""
    rows = [r for r in BASELINES if r] + [(f"SpaceTimeVLM-{s}", *v) for s, v in OURS.items()]
    ranked = [sorted({r[c] for r in rows}, reverse=True)[:2] for c in range(1, 8)]
    lines = ["| Model | " + " | ".join(COLUMNS) + " |", "|---|" + "---:|" * 7]

    def cell(v, c):
        s = f"{v:.2f}"
        return f"**{s}**" if v == ranked[c][0] else f"<u>{s}</u>" if v == ranked[c][1] else s

    for r in BASELINES + [(f"SpaceTimeVLM-{s}", *v) for s, v in OURS.items()]:
        if r is None:
            lines.append("| | | | | | | | |")
            continue
        name = r[0]
        if name == f"SpaceTimeVLM-{size}":
            name = f"➡️ **{name} (this model)**"
        lines.append(f"| {name} | " + " | ".join(cell(v, c) for c, v in enumerate(r[1:])) + " |")
    return "\n".join(lines)


EXAMPLE_QUESTION = "How many chairs are in this room?"
EXAMPLE_FRAMES = (2, 14, 16, 18)  # seconds into examples/room.mp4 shown in examples/expected_output.jpg
# Each model's answer to EXAMPLE_QUESTION on examples/room.mp4 (chat() with the defaults), checked on the Hub copies.
EXAMPLE_ANSWERS = {"2B": "6", "4B": "There are 6 chairs in the room.", "9B": "6",
                   "35B-A3B": "There are 6 chairs in the room."}


def readme(size, base_id, qwen_revision, vggt_revision):
    repo = REPO.format(size=size)
    vsi = OURS[size][1]
    return f"""---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: video-text-to-text
base_model:
- {base_id}
- facebook/VGGT-1B
tags:
- spatial-reasoning
- 3d
- video
- multimodal
- vggt
- qwen3.5
---

# SpaceTimeVLM-{size}

SpaceTimeVLM gives a video language model a 3D view of the scene. It is [{base_id}](https://huggingface.co/{base_id})
with the frozen geometry encoder of [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) read through a 3D-aware
cross-attention:

1. Qwen3.5's vision encoder turns each frame into visual tokens (one per 28 x 28 px cell).
2. VGGT-1B runs on the same frames. Its point head gives a 3D point per pixel, which is averaged per cell, so every
   visual token gets a position in the scene.
3. After decoder layers 0, 1 and 2, every visual token attends over the geometry tokens of all frames (VGGT layers
   11, 17 and 23, one token per cell), with a rotary embedding on (frame, x, y, z) and a learned 3D-distance bias.
   The result is added to the visual token.

The language model was fine-tuned with LoRA (merged into the weights here); the mergers and the cross-attention were
trained from scratch; VGGT is unchanged. VSI-Bench: **{vsi:.2f}** (32 frames).

## Usage

```bash
pip install torch torchvision transformers==5.20.1 accelerate decord
```

```python
from huggingface_hub import hf_hub_download
from transformers import AutoModel

video = hf_hub_download("{repo}", "examples/room.mp4")  # a 29 s walkthrough of a dining room and kitchen
model = AutoModel.from_pretrained("{repo}", trust_remote_code=True, device_map="cuda")
print(model.chat(video, "How many chairs are in this room?"))
```

### Expected output

```
{EXAMPLE_ANSWERS[size]}
```

![Four frames of the example video, the question and this model's answer](https://huggingface.co/{repo}/resolve/main/examples/expected_output.jpg)

Four of the video's frames (at {", ".join(str(t) for t in EXAMPLE_FRAMES[:-1])} and {EXAMPLE_FRAMES[-1]} s); the model itself sees 32 frames
sampled uniformly over the 29 s. There are six chairs: two on each long side of the dining table and one at each end.

The example video is an excerpt of [UE4Arch.com - Viennese apartment](https://commons.wikimedia.org/wiki/File:UE4Arch.com_-_Viennese_apartment.webm)
by UE4Arch.com (CC BY-SA 4.0), cut to 82-111 s and scaled to 960 x 540; see `examples/README.md`. Use your own video by
passing its path instead.

`chat` takes a video file, a directory of frames, or a list of images (paths or PIL images), and one question or a
list of questions about the same video (answered in one batch). It samples 32 uniformly spaced frames by default
(`num_frames=...`). Answers are greedy; `max_new_tokens` defaults to 256. For full control, `model.prepare(frames,
questions)` builds the inputs and `model.answer(batch, **generate_kwargs)` decodes them.

The benchmark scores below use the lmms-eval prompts, for example for VSI-Bench:

```python
q = "These are frames of a video.\\nHow many chairs are in this room?\\nPlease answer the question using a single word or phrase."
q = "These are frames of a video.\\nWhich is closer to the sofa, the lamp or the table?\\nOptions:\\nA. lamp\\nB. table\\nAnswer with the option's letter from the given choices directly."
```

**Requirements:** a CUDA GPU, `transformers==5.20.1` (the version it was tested with), `torch`, `torchvision`, `accelerate`, and
`decord` or `av` to read videos. Install `flash-linear-attention` and `causal-conv1d` for Qwen3.5's fast linear-attention
kernels; without them it falls back to a slow PyTorch path. Qwen3.5 runs in bfloat16; VGGT and the cross-attention
keep float32 weights and run under bfloat16 autocast, as in training.

## Results

Results across six spatial benchmarks (%). Avg. is the mean of the six overall scores. Higher is better. **Bold** and
<u>underlined</u> mark the best and second best results in each column.

{results_table(size)}

## Training

- Base: {base_id} (revision `{qwen_revision[:12]}`), VGGT-1B (revision `{vggt_revision[:12]}`, frozen).
- LoRA rank 64, alpha 128 on all linear layers of the language model{" (and rank 8 per routed expert)" if "A3B" in size else ""}; the vision encoder is frozen.
- 500k question-answer pairs over videos and image sets (spatial and general video understanding), with 8, 16 or 32
  frames per sample (60 / 30 / 10 %); 17,201 steps (warmup-stable-decay schedule).

## License and credits

This model combines:
- [Qwen3.5]({f"https://huggingface.co/{base_id}"}) by the Qwen team (Apache 2.0, `LICENSE-QWEN`);
- [VGGT](https://github.com/facebookresearch/vggt) by Meta (the code is under the VGGT License, `LICENSE-VGGT`; the
  VGGT-1B weights are released for non-commercial use). The VGGT modules in `vggt_*.py` are copied from the VGGT
  repository with only their imports changed.

Because of the VGGT weights, the model as a whole is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only). The example video
(`examples/room.mp4`) is not part of the model; it is under CC BY-SA 4.0 (see `examples/README.md`).
"""


LICENSE = """SpaceTimeVLM model weights and code

The model as a whole is licensed under the Creative Commons Attribution-NonCommercial 4.0 International license
(CC BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/legalcode

It contains components under their own licenses:
  - Qwen3.5 (weights, tokenizer and processor files): Apache License 2.0, see LICENSE-QWEN.
  - VGGT (vggt_*.py, copied from https://github.com/facebookresearch/vggt with only their imports changed): VGGT
    License, see LICENSE-VGGT. The VGGT-1B weights are released by Meta for non-commercial use.

The example video (examples/room.mp4) is not part of the model; it is licensed separately, see examples/README.md.
"""


def summaries_of(branch_eval_dir):
    return {b: json.load(open(f"{branch_eval_dir}/{b}_summary.json"))["overall"] for b in BENCH}


EXAMPLE_README = """# Example video

`room.mp4` is an excerpt of "UE4Arch.com - Viennese apartment" by UE4Arch.com
(https://ue4arch.com/), from Wikimedia Commons:
https://commons.wikimedia.org/wiki/File:UE4Arch.com_-_Viennese_apartment.webm

Changes: cut to 82-111 s, scaled to 960 x 540, 15 frames per second, re-encoded as H.264 without audio.

License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0),
https://creativecommons.org/licenses/by-sa/4.0/. This excerpt is under the same license. It is not part of the
SpaceTimeVLM model, which is licensed separately (see ../LICENSE).
"""
