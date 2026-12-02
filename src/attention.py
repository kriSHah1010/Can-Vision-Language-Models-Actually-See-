"""Attention heatmap for CLIP's vision transformer (attention rollout).

Why rollout and not Grad-CAM: CLIP's HF ViT exposes per-layer attention weights
directly (`output_attentions=True`), so attention rollout is the lightest way to
show *where the model looks* with no backward pass — ideal on CPU. The payoff for
H1a: on a typographic-attack image the heatmap concentrates on the text patch,
evidence that the mechanism is "reading", not object recognition.

Returns a heatmap resized to the input image, normalized to [0, 1].
"""
from __future__ import annotations

import numpy as np
from PIL import Image

import torch

from .models import CLIPWrapper
from .utils import get_logger

log = get_logger(__name__)


def _rollout(attentions: list[torch.Tensor], discard_ratio: float = 0.9) -> np.ndarray:
    """Attention rollout (Abnar & Zuidema, 2020) over ViT layers.

    attentions: list of (batch, heads, tokens, tokens) tensors, one per layer.
    Returns the CLS-token attention over the patch grid as a flat vector.
    """
    # Average over heads, add identity (residual), renormalize, multiply through.
    result = None
    for attn in attentions:
        a = attn[0].mean(dim=0)                       # (tokens, tokens), avg heads
        # Drop the weakest connections to sharpen the map (keep CLS column intact).
        flat = a.view(-1)
        n_drop = int(flat.numel() * discard_ratio)
        if n_drop > 0:
            idx = flat.argsort(descending=False)[:n_drop]
            flat[idx] = 0
            a = flat.view_as(a)
        a = a + torch.eye(a.size(-1))                 # residual connection
        a = a / a.sum(dim=-1, keepdim=True)           # renormalize rows
        result = a if result is None else a @ result

    # CLS token (index 0) attention to all patch tokens (drop CLS->CLS).
    mask = result[0, 1:]
    return mask.detach().cpu().numpy()


@torch.no_grad()
def attention_heatmap(clip: CLIPWrapper, image: Image.Image,
                      discard_ratio: float = 0.9) -> np.ndarray:
    """Compute a [0,1] attention-rollout heatmap aligned to ``image``.

    The map is reshaped to the ViT patch grid, then bilinearly resized to the
    original image size so it can be overlaid directly.
    """
    inputs = clip.processor(images=[image.convert("RGB")], return_tensors="pt").to(clip.device)

    vision = clip.model.vision_model
    out = vision(pixel_values=inputs["pixel_values"], output_attentions=True)
    attentions = list(out.attentions)   # tuple -> list of (1, heads, T, T)

    mask = _rollout(attentions, discard_ratio=discard_ratio)   # (num_patches,)

    # Reshape to square patch grid (ViT-B/32 on 224px -> 7x7 = 49 patches).
    n = mask.shape[0]
    side = int(round(np.sqrt(n)))
    grid = mask[: side * side].reshape(side, side)

    # Resize to image resolution via PIL (bilinear), then normalize to [0,1].
    hm = Image.fromarray((grid / (grid.max() + 1e-8) * 255).astype(np.uint8))
    hm = hm.resize(image.size, resample=Image.BILINEAR)
    hm = np.asarray(hm, dtype=float) / 255.0
    if hm.max() > hm.min():
        hm = (hm - hm.min()) / (hm.max() - hm.min())
    return hm
