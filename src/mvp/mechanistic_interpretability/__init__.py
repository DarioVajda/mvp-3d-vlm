"""Mechanistic interpretability of the geometry-fused VLM (SpaceTimeVLM against Additive and LoRA-only), in the order of
the paper's section: datasets, behaviour, activation patching, attention tests, the mirror layer map, the orientation
subspace (DAS), the RGB x geometry 2x2, the heading-pair swaps and the VGGT layers.

ROOT is the repository root; scripts read and write results/ relative to it, so they run from any directory.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
