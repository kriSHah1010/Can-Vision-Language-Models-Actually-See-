"""Central configuration for the CLIP shortcut-learning project.

All tunables live here so experiments stay reproducible and Colab-friendly.
Keep model/batch choices within a free-tier T4 budget (~15 GB VRAM).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"
RESULTS_DIR = PROJECT_ROOT / "results"
THIRD_PARTY = PROJECT_ROOT / "third_party"

for _p in (DATA_CACHE, RESULTS_DIR, THIRD_PARTY):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
# HuggingFace CLIP variants we run everywhere (within T4 budget).
CLIP_VARIANTS = {
    "vit-b-32": "openai/clip-vit-base-patch32",
    "vit-l-14": "openai/clip-vit-large-patch14",
}
DEFAULT_VARIANT = "vit-b-32"

# Optional OpenCLIP ViT-H — only loaded behind this flag (resources permitting).
ENABLE_VIT_H = False
VIT_H_SPEC = ("ViT-H-14", "laion2b_s32b_b79k")  # (model_name, pretrained_tag)

# Optional BLIP reference (qualitative only, not a core metric).
BLIP_MODEL = "Salesforce/blip-image-captioning-base"


@dataclass
class ExperimentConfig:
    """Shared experiment knobs."""
    seed: int = SEED
    batch_size: int = 16          # safe for T4 with ViT-L/14
    max_samples: int | None = 200  # cap per experiment for quick Colab runs; None = full
    device: str | None = None      # auto-detected in utils if None

    # Typographic (H1a)
    label_sizes: tuple[str, ...] = ("small", "medium", "large")
    label_contrasts: tuple[str, ...] = ("low", "high")
    label_positions: tuple[str, ...] = ("center", "corner")

    # Counting (H1d)
    counting_counts: tuple[int, ...] = (2, 3, 5, 8)

    # Statistics
    bootstrap_resamples: int = 2000
    alpha: float = 0.05

    # Hypothesis-tagging thresholds (used by stats.tag_result)
    flip_rate_threshold: float = 0.20      # H1a "supported" if flip rate materially > control
    order_sensitivity_min: float = 0.0     # H1c tests score diff > this
    counting_chance_tol: float = 0.05

    results_dir: Path = field(default=RESULTS_DIR)
    data_cache: Path = field(default=DATA_CACHE)


def get_hf_token() -> str | None:
    """Return a HuggingFace token from env if present (some datasets need it)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
