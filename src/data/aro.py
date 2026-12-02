"""ARO-style minimal pairs for binding (H1b) and word-order (H1c).

An ARO item is a *minimal pair*: an image, a correct caption, and one hard
negative that differs only by a swapped attribute (binding) or reversed role
order (word order). That maps directly to our `Sample` schema:
    correct_caption + exactly one distractor.

Load path:
  1. Try HuggingFace ARO if available (set HF_TOKEN if the mirror needs it).
  2. Otherwise fall back to a templated generator that renders honest synthetic
     scenes, so the experiments run fully offline on CPU.

The fallback matters scientifically: the rendered image genuinely depicts the
correct caption (e.g. the red cube really is on the left), so the swapped /
reversed caption really is false. That keeps it a fair test, not a trick.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .. import config
from ..utils import get_logger
from .base import Sample

log = get_logger(__name__)

_ARO_HF_CANDIDATES = [
    ("gowitheflow/ARO-Visual-Attribution", None),
    ("gowitheflow/ARO", None),
]

_COLORS = {
    "red": (220, 40, 40),
    "blue": (40, 90, 220),
    "green": (40, 180, 80),
    "yellow": (235, 205, 40),
}
_SHAPES = ["cube", "sphere"]


# --------------------------------------------------------------------------- #
# Optional HuggingFace attempt
# --------------------------------------------------------------------------- #
def _try_hf(subset: str, max_samples: int | None) -> list[Sample] | None:
    try:
        from datasets import load_dataset
    except Exception:
        log.info("`datasets` not available; using offline ARO fallback.")
        return None

    for repo, cfg in _ARO_HF_CANDIDATES:
        try:
            ds = load_dataset(repo, cfg, split="test", token=config.get_hf_token())
        except Exception as e:
            log.info("ARO HF '%s' unavailable (%s); trying next.", repo, e)
            continue
        samples: list[Sample] = []
        for i, row in enumerate(ds):
            if max_samples and i >= max_samples:
                break
            img = row.get("image")
            if img is None:
                continue
            if not isinstance(img, Image.Image):
                try:
                    img = Image.open(img).convert("RGB")
                except Exception:
                    continue
            caps = row.get("captions")
            correct = row.get("true_caption") or (caps[0] if caps else None)
            negative = row.get("false_caption") or (
                caps[1] if caps and len(caps) > 1 else None
            )
            if not correct or not negative:
                continue
            samples.append(
                Sample(img.convert("RGB"), str(correct), [str(negative)],
                       {"source": repo, "subset": subset})
            )
        if samples:
            log.info("Loaded %d ARO samples from '%s'.", len(samples), repo)
            return samples
    return None


# --------------------------------------------------------------------------- #
# Offline fallback renderers
# --------------------------------------------------------------------------- #
def _draw_shape(d: ImageDraw.ImageDraw, color: str, shape: str, cx: int, cy: int, r: int = 36):
    fill = _COLORS.get(color, (120, 120, 120))
    box = [cx - r, cy - r, cx + r, cy + r]
    if shape == "cube":
        d.rectangle(box, fill=fill)
    else:
        d.ellipse(box, fill=fill)


def _fallback_binding(max_samples: int | None, seed: int) -> list[Sample]:
    """Two shapes side by side; the negative swaps the two colors.

    Correct and negative use the SAME words in a different binding, so a
    bag-of-words model cannot tell them apart — exactly the H1b probe.
    """
    rng = np.random.default_rng(seed)
    colors = list(_COLORS)
    samples: list[Sample] = []
    n = max_samples or 60
    while len(samples) < n:
        c1, c2 = rng.choice(colors, size=2, replace=False)
        s1, s2 = (rng.choice(_SHAPES), rng.choice(_SHAPES))
        img = Image.new("RGB", (224, 224), (240, 240, 240))
        d = ImageDraw.Draw(img)
        _draw_shape(d, c1, s1, 70, 112)    # left object
        _draw_shape(d, c2, s2, 154, 112)   # right object
        correct = f"a {c1} {s1} and a {c2} {s2}"
        swapped = f"a {c2} {s1} and a {c1} {s2}"   # same words, colors rebound
        samples.append(
            Sample(img, correct, [swapped],
                   {"source": "fallback", "subset": "binding",
                    "left": (c1, s1), "right": (c2, s2)})
        )
    return samples


def _fallback_order(max_samples: int | None, seed: int) -> list[Sample]:
    """Spatial order encoded honestly: object A really is left of object B.

    Correct: "A is to the left of B". Negative: role-reversed "B is to the left
    of A" — identical words, reversed order. This gives word order a real visual
    ground truth to be sensitive to (H1c).
    """
    rng = np.random.default_rng(seed + 1)
    colors = list(_COLORS)
    samples: list[Sample] = []
    n = max_samples or 60
    while len(samples) < n:
        c1, c2 = rng.choice(colors, size=2, replace=False)
        img = Image.new("RGB", (224, 224), (240, 240, 240))
        d = ImageDraw.Draw(img)
        _draw_shape(d, c1, "sphere", 60, 112)    # left
        _draw_shape(d, c2, "sphere", 164, 112)   # right
        correct = f"the {c1} circle is to the left of the {c2} circle"
        reversed_ = f"the {c2} circle is to the left of the {c1} circle"
        samples.append(
            Sample(img, correct, [reversed_],
                   {"source": "fallback", "subset": "order",
                    "left": c1, "right": c2})
        )
    return samples


def load_aro(subset: str = "binding", max_samples: int | None = None,
             seed: int = config.SEED) -> list[Sample]:
    """Load ARO minimal pairs for ``subset`` in {"binding", "order"}.

    Falls back to the offline renderer if the HF dataset can't be fetched.
    """
    hf = _try_hf(subset, max_samples)
    if hf:
        return hf
    log.warning("Using offline templated ARO pairs for subset=%s.", subset)
    if subset == "order":
        return _fallback_order(max_samples, seed)
    return _fallback_binding(max_samples, seed)
