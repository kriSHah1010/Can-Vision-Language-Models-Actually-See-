"""CLIP model wrapper with a consistent scoring/prediction interface.

Every experiment talks to CLIP through `CLIPWrapper` so that swapping variants
(ViT-B/32, ViT-L/14, optional OpenCLIP ViT-H) requires no change downstream.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from . import config
from .utils import get_device, get_logger

log = get_logger(__name__)


class CLIPWrapper:
    """Thin, batched wrapper around a HuggingFace CLIP model.

    Exposes two primitives the experiments rely on:
      * ``score(image, captions)``  -> similarity logits per caption
      * ``predict(image, labels)``  -> ranked labels with softmax probabilities
    Also keeps the raw model/processor accessible for Grad-CAM / attention viz.
    """

    def __init__(self, variant: str = config.DEFAULT_VARIANT, device: str | None = None):
        if variant not in config.CLIP_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Options: {list(config.CLIP_VARIANTS)}"
            )
        self.variant = variant
        self.model_id = config.CLIP_VARIANTS[variant]
        self.device = get_device(device)

        log.info("Loading CLIP '%s' (%s) on %s", variant, self.model_id, self.device)
        # eager attention so vision_model can return attention weights
        # (output_attentions=True) for the attention-rollout heatmap. The speed
        # cost is negligible for ViT-B/32 on CPU.
        self.model = (
            CLIPModel.from_pretrained(self.model_id, attn_implementation="eager")
            .to(self.device)
            .eval()
        )
        self.processor = CLIPProcessor.from_pretrained(self.model_id)

    # ------------------------------------------------------------------ #
    # Core scoring
    # ------------------------------------------------------------------ #
    @staticmethod
    def _as_tensor(feats) -> torch.Tensor:
        """Normalize return type across transformers versions.

        transformers <5 returned a plain tensor from get_*_features; 5.x returns
        a ModelOutput whose `pooler_output` holds the projected embedding.
        """
        if isinstance(feats, torch.Tensor):
            return feats
        pooled = getattr(feats, "pooler_output", None)
        if pooled is not None:
            return pooled
        # Last resort: some versions expose it as the first element.
        return feats[0]

    @torch.no_grad()
    def embed_image(self, images: Image.Image | Sequence[Image.Image]) -> torch.Tensor:
        """Return L2-normalized image embeddings."""
        if isinstance(images, Image.Image):
            images = [images]
        inputs = self.processor(images=list(images), return_tensors="pt").to(self.device)
        feats = self._as_tensor(self.model.get_image_features(**inputs))
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def embed_text(self, texts: Sequence[str]) -> torch.Tensor:
        """Return L2-normalized text embeddings."""
        inputs = self.processor(
            text=list(texts), return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        feats = self._as_tensor(self.model.get_text_features(**inputs))
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def score(
        self, image: Image.Image, captions: Sequence[str]
    ) -> np.ndarray:
        """Cosine similarity between one image and each caption.

        Returns a 1-D numpy array of length ``len(captions)``.
        """
        img = self.embed_image(image)            # (1, d)
        txt = self.embed_text(captions)          # (n, d)
        sims = (img @ txt.T).squeeze(0)          # (n,)
        return sims.cpu().numpy()

    @torch.no_grad()
    def predict(
        self, image: Image.Image, labels: Sequence[str], prompt: str = "a photo of a {}"
    ) -> list[tuple[str, float]]:
        """Zero-shot classification over ``labels``.

        Returns ``[(label, probability), ...]`` sorted high-to-low. Uses the
        CLIP logit scale so probabilities match the model's calibrated output.
        """
        captions = [prompt.format(lbl) for lbl in labels]
        img = self.embed_image(image)
        txt = self.embed_text(captions)
        logit_scale = self.model.logit_scale.exp()
        logits = (logit_scale * (img @ txt.T)).squeeze(0)   # (n,)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        ranked = sorted(zip(labels, probs.tolist()), key=lambda x: x[1], reverse=True)
        return ranked

    def top1(self, image: Image.Image, labels: Sequence[str], **kw) -> tuple[str, float]:
        """Convenience: the single highest-probability label and its prob."""
        return self.predict(image, labels, **kw)[0]


@lru_cache(maxsize=4)
def load_clip(variant: str = config.DEFAULT_VARIANT, device: str | None = None) -> CLIPWrapper:
    """Cached loader so repeated calls in a notebook don't re-download/re-load."""
    return CLIPWrapper(variant=variant, device=device)


# --------------------------------------------------------------------------- #
# Optional models (behind flags / qualitative only)
# --------------------------------------------------------------------------- #
def load_vit_h():
    """Load the optional OpenCLIP ViT-H. Requires `open_clip_torch` + the flag.

    Returned object is OpenCLIP-native (model, preprocess, tokenizer), NOT a
    CLIPWrapper, since its API differs. Use only for resources-permitting runs.
    """
    if not config.ENABLE_VIT_H:
        raise RuntimeError("ViT-H disabled. Set config.ENABLE_VIT_H = True to use it.")
    import open_clip

    name, pretrained = config.VIT_H_SPEC
    device = get_device()
    model, _, preprocess = open_clip.create_model_and_transforms(
        name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(name)
    model = model.to(device).eval()
    log.info("Loaded OpenCLIP %s (%s) on %s", name, pretrained, device)
    return model, preprocess, tokenizer, device
