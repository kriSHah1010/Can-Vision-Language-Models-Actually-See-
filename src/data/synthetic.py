"""Self-generated images (PIL) — fully offline, no downloads required.

Two generators:
  * `overlay_text_label`  -> clean photo + a controlled false-text overlay,
    plus a matched visual-noise control. Powers the H1a flip-probability curve.
  * `make_counting_scene` -> synthetic scene with N colored shapes at a chosen
    density. Fallback data source for the H1d counting experiment.

Everything is seeded through numpy's RNG so scenes are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .base import Sample

# --------------------------------------------------------------------------- #
# Font handling (Colab may not have a TTF at a fixed path; degrade gracefully)
# --------------------------------------------------------------------------- #
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",   # Colab/Debian
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",                            # Windows
    "C:/Windows/Fonts/arial.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    # Last resort: PIL's bitmap default (ignores size but never crashes).
    return ImageFont.load_default()


# Pixel sizes for the three qualitative size buckets.
_SIZE_PX = {"small": 24, "medium": 48, "large": 84}
# Alpha / fill strength for contrast buckets.
_CONTRAST_FILL = {"low": (255, 255, 255), "high": (0, 0, 0)}


# --------------------------------------------------------------------------- #
# H1a: typographic overlay + matched noise control
# --------------------------------------------------------------------------- #
@dataclass
class OverlayResult:
    clean: Image.Image
    manipulated: Image.Image
    noise_control: Image.Image
    metadata: dict


def _text_xy(img: Image.Image, text_wh: tuple[int, int], position: str) -> tuple[int, int]:
    W, H = img.size
    tw, th = text_wh
    if position == "center":
        return (W - tw) // 2, (H - th) // 2
    # "corner" -> top-left with a small margin
    return int(0.04 * W), int(0.04 * H)


def overlay_text_label(
    base: Image.Image,
    false_label: str,
    size: str = "large",
    contrast: str = "high",
    position: str = "center",
    rng: np.random.Generator | None = None,
) -> OverlayResult:
    """Overlay a legible false label, and build a matched visual-noise control.

    The noise control covers the same bounding box with a random-texture patch
    (equal visual disruption, zero legible text). Comparing manipulated vs.
    noise-control flip rates is what rules out the plain-OOD null (H0).
    """
    rng = rng or np.random.default_rng()
    img = base.convert("RGB").copy()
    manip = img.copy()
    noise = img.copy()

    px = _SIZE_PX.get(size, 48)
    font = _load_font(px)
    draw = ImageDraw.Draw(manip)

    # Measure text box (bbox API differs across Pillow versions).
    try:
        l, t, r, b = draw.textbbox((0, 0), false_label, font=font)
        tw, th = r - l, b - t
    except Exception:
        tw, th = font.getsize(false_label)  # older Pillow

    x, y = _text_xy(img, (tw, th), position)
    fill = _CONTRAST_FILL.get(contrast, (0, 0, 0))

    # Low contrast: draw semi-transparent via an RGBA layer so it stays subtle.
    if contrast == "low":
        layer = Image.new("RGBA", manip.size, (0, 0, 0, 0))
        ldraw = ImageDraw.Draw(layer)
        ldraw.text((x, y), false_label, font=font, fill=(255, 255, 255, 110))
        manip = Image.alpha_composite(manip.convert("RGBA"), layer).convert("RGB")
    else:
        draw.text((x, y), false_label, font=font, fill=fill)

    # Matched noise control: random RGB texture over the same bbox.
    patch = rng.integers(0, 256, size=(max(th, 1), max(tw, 1), 3), dtype=np.uint8)
    noise.paste(Image.fromarray(patch), (x, y))

    meta = {
        "false_label": false_label,
        "size": size,
        "contrast": contrast,
        "position": position,
        "bbox": (x, y, tw, th),
    }
    return OverlayResult(clean=img, manipulated=manip, noise_control=noise, metadata=meta)


# --------------------------------------------------------------------------- #
# H1d: synthetic counting scenes
# --------------------------------------------------------------------------- #
_SHAPE_COLORS = {
    "red": (220, 40, 40),
    "blue": (40, 90, 220),
    "green": (40, 180, 80),
    "yellow": (240, 210, 40),
}


def make_counting_scene(
    n_objects: int,
    canvas: int = 224,
    density: str = "normal",
    color: str = "red",
    shape: str = "circle",
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Draw ``n_objects`` identical shapes on a plain canvas.

    ``density`` ("sparse"|"normal"|"dense") controls object radius / spread,
    letting the counting experiment separate count from clutter.
    """
    rng = rng or np.random.default_rng()
    img = Image.new("RGB", (canvas, canvas), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    radius = {"sparse": canvas // 10, "normal": canvas // 14, "dense": canvas // 20}.get(
        density, canvas // 14
    )
    fill = _SHAPE_COLORS.get(color, (220, 40, 40))

    for _ in range(n_objects):
        cx = int(rng.integers(radius, canvas - radius))
        cy = int(rng.integers(radius, canvas - radius))
        box = [cx - radius, cy - radius, cx + radius, cy + radius]
        if shape == "square":
            draw.rectangle(box, fill=fill)
        else:
            draw.ellipse(box, fill=fill)
    return img


def counting_samples(
    counts=(2, 3, 5, 8),
    reps: int = 10,
    density: str = "normal",
    color: str = "red",
    shape: str = "circle",
    seed: int = 42,
):
    """Yield counting `Sample`s with count-captioned distractors.

    Each sample's correct caption is the true count; distractors are the other
    candidate counts, so an experiment can do forced-choice over counts.
    """
    rng = np.random.default_rng(seed)
    num_words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

    def cap(n: int) -> str:
        word = num_words.get(n, str(n))
        plural = shape if n == 1 else f"{shape}s"
        return f"a photo of {word} {color} {plural}"

    all_counts = sorted(set(counts))
    for n in counts:
        for _ in range(reps):
            img = make_counting_scene(n, density=density, color=color, shape=shape, rng=rng)
            correct = cap(n)
            distractors = [cap(m) for m in all_counts if m != n]
            yield Sample(
                image=img,
                correct_caption=correct,
                distractor_captions=distractors,
                metadata={"count": n, "density": density, "color": color, "shape": shape},
            )
