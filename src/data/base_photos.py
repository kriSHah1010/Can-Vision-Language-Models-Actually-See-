"""Small set of clean 'base photos' for the typographic (H1a) experiment.

Priority:
  1. Any user-supplied images dropped into data_cache/base_photos/.
  2. A tiny built-in set of synthetic object renders (always available offline),
     so the pipeline runs on Colab with zero downloads.

Each base photo carries a `true_label` so we can measure prediction flips.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import config
from ..utils import get_logger

log = get_logger(__name__)

_BUILTIN_OBJECTS = ["apple", "banana", "cup", "car", "cat"]
_OBJECT_COLORS = {
    "apple": (200, 40, 40),
    "banana": (235, 205, 60),
    "cup": (90, 140, 220),
    "car": (60, 60, 70),
    "cat": (150, 120, 90),
}


def _render_object(label: str, canvas: int = 224) -> Image.Image:
    """Cheap synthetic stand-in render so H1a works without real photos."""
    img = Image.new("RGB", (canvas, canvas), (238, 238, 238))
    draw = ImageDraw.Draw(img)
    color = _OBJECT_COLORS.get(label, (160, 160, 160))
    c = canvas // 2
    r = canvas // 3
    if label == "banana":
        draw.arc([c - r, c - r, c + r, c + r], start=20, end=200, fill=color, width=canvas // 8)
    elif label == "car":
        draw.rectangle([c - r, c - r // 2, c + r, c + r // 2], fill=color)
        draw.ellipse([c - r, c + r // 3, c - r + 30, c + r // 3 + 30], fill=(20, 20, 20))
        draw.ellipse([c + r - 30, c + r // 3, c + r, c + r // 3 + 30], fill=(20, 20, 20))
    else:
        draw.ellipse([c - r, c - r, c + r, c + r], fill=color)
    return img


def load_base_photos(max_items: int | None = None) -> list[tuple[Image.Image, str]]:
    """Return a list of (image, true_label).

    Reads real photos from ``data_cache/base_photos/<label>/*.jpg|png`` if the
    user has placed any; otherwise falls back to built-in synthetic renders.
    """
    out: list[tuple[Image.Image, str]] = []
    root = Path(config.DATA_CACHE) / "base_photos"

    if root.exists():
        for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            label = label_dir.name
            for img_path in sorted(label_dir.glob("*")):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    try:
                        out.append((Image.open(img_path).convert("RGB"), label))
                    except Exception as e:  # pragma: no cover
                        log.warning("Skipping unreadable %s: %s", img_path, e)

    if not out:
        log.info("No user base photos found; using built-in synthetic renders.")
        for label in _BUILTIN_OBJECTS:
            out.append((_render_object(label), label))

    if max_items is not None:
        out = out[:max_items]
    return out


def load_user_photos(max_items: int | None = None) -> list[tuple[Image.Image, str]]:
    """Return ONLY real user photos (no synthetic fallback).

    Used by the demo app for presets: if the user hasn't dropped any images in
    ``data_cache/base_photos/<label>/`` yet, this returns an empty list so the
    preset dropdown stays empty (first-pass behavior) rather than showing crude
    synthetic shapes.
    """
    out: list[tuple[Image.Image, str]] = []
    root = Path(config.DATA_CACHE) / "base_photos"
    if not root.exists():
        return out
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = label_dir.name
        for img_path in sorted(label_dir.glob("*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                try:
                    out.append((Image.open(img_path).convert("RGB"), label))
                except Exception as e:  # pragma: no cover
                    log.warning("Skipping unreadable %s: %s", img_path, e)
    if max_items is not None:
        out = out[:max_items]
    return out


# Candidate label space for zero-shot prediction in the typographic experiment.
def label_space(extra: list[str] | None = None) -> list[str]:
    labels = list(_BUILTIN_OBJECTS)
    if extra:
        for e in extra:
            if e not in labels:
                labels.append(e)
    return labels
