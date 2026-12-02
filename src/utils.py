"""Reproducibility, device, and logging helpers shared across the project."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch always present in Colab
    torch = None  # type: ignore


_LOGGER_CONFIGURED = False


def get_logger(name: str = "clip_shortcuts") -> logging.Logger:
    """Return a module logger, configuring the root handler once."""
    global _LOGGER_CONFIGURED
    if not _LOGGER_CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        _LOGGER_CONFIGURED = True
    return logging.getLogger(name)


def set_seed(seed: int = 42) -> int:
    """Seed every RNG we rely on (python, numpy, torch) for reproducibility.

    Returns the seed so callers can log it.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Deterministic-ish: trades a little speed for reproducibility.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    get_logger().info("Seed set to %d", seed)
    return seed


def get_device(prefer: str | None = None) -> str:
    """Resolve a torch device string. Honors an explicit preference if valid."""
    if prefer:
        return prefer
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    if torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if missing; return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
