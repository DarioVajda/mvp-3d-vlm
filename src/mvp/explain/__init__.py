"""Explainability analyses of the fusion arms (saliency, attention, J-lens, object words, attention-swap ablation)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JLENS = Path(os.environ.get("JLENS_DIR", ROOT / "third_party" / "jacobian-lens"))
