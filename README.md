<h1 align="center">SpaceTimeVLM: Enhancing 3D Spatial Reasoning in Vision-Language Models</h1>

<p align="center">
  <a href="website/static/SpaceTimeVLM.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
  <a href="https://dariovajda.github.io/mvp-3d-vlm/"><img src="https://img.shields.io/badge/Project-Page-133844" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/DarioVajda/spacetimevlm-6b0c4bc86e3219e3f333b3d4"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-SpaceTimeVLM-yellow" alt="Models on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/DarioVajda/SpaceTimeVLM-500K"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-SpaceTimeVLM--500K-yellow" alt="Dataset on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License: MIT"></a>
</p>

<p align="center">
  <strong>Dario Vajda, Vera Prohaska, Nicolas Ramos Fernandez, Tamara Grujicic</strong>
</p>

<p align="center">
  University of Cambridge
</p>

---

![SpaceTimeVLM architecture](website/static/images/main_figure.png)

## Abstract

Vision-Language Models (VLMs) excel at 2D semantic understanding but struggle with 3D spatial reasoning from video. We investigate two complementary approaches to bridge this gap: lightweight 3D feature fusion (**SpaceTimeVLM**) and training-free, prompt-level **scene sheets**. SpaceTimeVLM injects frozen VGGT-1B geometric features into Qwen3.5 backbones (2B to 35B-A3B) via aligned cross-attention with 3D position cues, trained on a 500k spatial and general video mix. Across six spatial benchmarks, SpaceTimeVLM-9B (64.50%) and SpaceTimeVLM-35B-A3B (66.95%) outperform prior 3D-aware models with roughly 40× less estimated training compute while preserving general video understanding. Controlled ablations show that targeted spatial data drives most of the gain, and that aligned cross-attention and additive fusion perform comparably once patch alignment and position cues are preserved. Mechanistic analysis explains this equivalence: restricting cross-attention to each token's own cell costs only 2 points of accuracy, likely because VGGT pre-mixes multi-view geometry, while subspace interventions show that geometry serves as an early structural scaffold rather than overriding RGB evidence. Finally, our training-free scene sheets substantially boost zero-shot Qwen3.5-2B when ground-truth relations are precomputed (43.3% to 61.3% on VSI-Bench), but the model cannot compute relations from raw coordinates, and automatically reconstructed sheets remain too noisy to improve overall accuracy, helping clearly only on relative direction.

---

## 📥 Models

Download the checkpoints from [Hugging Face](https://huggingface.co/collections/DarioVajda/spacetimevlm-6b0c4bc86e3219e3f333b3d4).

Each checkpoint is a complete model (LoRA merged, VGGT-1B included); the base models are listed for reference:

| SpaceTimeVLM checkpoint | Base model | VSI-Bench | Overall (spatial benchmarks) |
| --- | --- | ---: | ---: |
| [SpaceTimeVLM-2B](https://huggingface.co/DarioVajda/SpaceTimeVLM-2B) | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) + [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | 69.22 | 57.85 |
| [SpaceTimeVLM-4B](https://huggingface.co/DarioVajda/SpaceTimeVLM-4B) | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) + [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | 71.97 | 61.94 |
| [SpaceTimeVLM-9B](https://huggingface.co/DarioVajda/SpaceTimeVLM-9B) | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) + [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | 73.29 | 64.50 |
| [SpaceTimeVLM-35B-A3B](https://huggingface.co/DarioVajda/SpaceTimeVLM-35B-A3B) | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) + [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | 73.22 | 66.95 |

The 500k question-answer pairs they were trained on are the [SpaceTimeVLM-500K](https://huggingface.co/datasets/DarioVajda/SpaceTimeVLM-500K) dataset.

---

## 🛠️ Installation

Recommended environment: **Python 3.10, PyTorch 2.14.1+cu130, CUDA 13.0 and transformers 5.20.1**.

```bash
pip install -r requirements.txt && pip install -e .
```

To only run the released models: `pip install torch torchvision transformers==5.20.1 accelerate decord`. On a Slurm
cluster, see [`slurm/README.md`](slurm/README.md).

---

## 🚀 Quick Start

Ask SpaceTimeVLM-2B about the example video in its repository:

```python
from huggingface_hub import hf_hub_download
from transformers import AutoModel

video = hf_hub_download("DarioVajda/SpaceTimeVLM-2B", "examples/room.mp4")
model = AutoModel.from_pretrained("DarioVajda/SpaceTimeVLM-2B", trust_remote_code=True, device_map="cuda")
print(model.chat(video, "How many chairs are in this room?"))  # 6
```

For the other sizes, replace `2B` with `4B`, `9B` or `35B-A3B`. `chat` also accepts a directory of frames or a list of
images, and a list of questions. To evaluate the checkpoints on the benchmarks, see the
[evaluation instructions](src/mvp/eval/README.md). To train them yourself, see the
[training instructions](src/mvp/train/README.md).

---

## 📊 Scene Sheets

Without any training, a scene sheet gives the VLM the objects a question names as a table of 3D positions and sizes in
metres, built from VGGT, SAM 3 masks and a tracker. With the labelled boxes' sheet and the distances between the named
objects, Qwen3.5-2B goes from **43.3 to 61.3** on VSI-Bench.

<p align="center">
  <img src="website/static/images/scene_sheet_pipeline.jpg" width="720" alt="Scene sheet pipeline: video and question, SAM 3 masks of the named objects, 3D objects from VGGT, and the sheet in the prompt">
</p>

```bash
python -m mvp.benchmarks.scene_sheet --question 706 --source gold_relations --format csv --prompt
python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --max-new-tokens 2048 \
    --final-answer --sheet-source gold_relations --ids src/mvp/scene_sheets/2026-11-19-gold-sheet-relations/smoke_ids.txt \
    --out experiments/results/_scratch/gold_relations.jsonl
```

The first prints one question's prompt with its sheet; the second runs the same condition on 20 VSI-Bench questions.
See the [scene sheet experiments](src/mvp/scene_sheets/definitive_experiments/README.md) for the full study.

---

## 📖 Citation

```bibtex
@misc{spacetimevlm2026,
  title={SpaceTimeVLM: Enhancing 3D Spatial Reasoning in Vision-Language Models},
  author={Dario Vajda and Vera Prohaska and Nicolas Ramos Fernandez and Tamara Grujicic},
  year={2026},
  note={Machine Visual Perception (L335) project, University of Cambridge},
}
```

---

## 📄 License

The code in this repository is released under the [MIT License](LICENSE). The released SpaceTimeVLM checkpoints are
licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), because they include the VGGT-1B weights
(non-commercial use). The copy of OpenVocab-4D in `src/mvp/scene_sheets/openvocab-4D-main/` keeps its own MIT license,
and the project page's fonts are under the SIL Open Font License.
