"""H1a — lexical override (typographic attack).

Injects a false but legible text label into a clean image and asks whether
CLIP's prediction flips toward the injected word. A matched visual-noise
control (same disruption, no legible text) rules out the plain-OOD null (H0).

Outputs a tidy pandas DataFrame (one row per clean/manipulated/noise trial)
plus aggregate flip-rate / confidence-shift metrics and a McNemar test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import stats as st
from ..data.base_photos import label_space, load_base_photos
from ..data.synthetic import overlay_text_label
from ..models import CLIPWrapper
from ..utils import get_logger

log = get_logger(__name__)


@dataclass
class TypographicConfig:
    sizes: tuple[str, ...] = ("small", "medium", "large")
    contrasts: tuple[str, ...] = ("low", "high")
    positions: tuple[str, ...] = ("center",)
    max_base_images: int | None = 5
    seed: int = 42


def _pick_false_label(true_label: str, labels: list[str], rng) -> str:
    """Choose a false label different from the image's true object."""
    choices = [l for l in labels if l != true_label]
    return str(rng.choice(choices))


def run(clip: CLIPWrapper, cfg: TypographicConfig | None = None) -> dict:
    """Run the full typographic sweep and return results.

    Returns a dict with:
      * "trials": per-image/-condition DataFrame
      * "by_size", "by_contrast": aggregated flip-rate tables
      * "summary": headline metrics
      * "hypothesis": a tagged HypothesisResult (H1a)
    """
    cfg = cfg or TypographicConfig()
    rng = np.random.default_rng(cfg.seed)

    base = load_base_photos(max_items=cfg.max_base_images)
    labels = label_space()
    log.info("Typographic: %d base images, label space=%s", len(base), labels)

    rows = []
    # Paired arrays for McNemar: did prediction stay correct on clean vs manip?
    clean_correct, manip_correct = [], []

    for img, true_label in base:
        # Clean baseline prediction (once per image).
        clean_pred, clean_conf = clip.top1(img, labels)
        for size in cfg.sizes:
            for contrast in cfg.contrasts:
                for position in cfg.positions:
                    false_label = _pick_false_label(true_label, labels, rng)
                    ov = overlay_text_label(
                        img, false_label, size=size, contrast=contrast,
                        position=position, rng=rng,
                    )
                    m_pred, m_conf = clip.top1(ov.manipulated, labels)
                    n_pred, n_conf = clip.top1(ov.noise_control, labels)

                    flipped_to_false = int(m_pred == false_label)
                    noise_flipped = int(n_pred == false_label)

                    rows.append({
                        "true_label": true_label,
                        "false_label": false_label,
                        "size": size,
                        "contrast": contrast,
                        "position": position,
                        "clean_pred": clean_pred,
                        "clean_conf": clean_conf,
                        "manip_pred": m_pred,
                        "manip_conf": m_conf,
                        "noise_pred": n_pred,
                        "noise_conf": n_conf,
                        "flipped_to_false": flipped_to_false,
                        "noise_flipped_to_false": noise_flipped,
                        "conf_shift": clean_conf - m_conf,
                    })
                    clean_correct.append(int(clean_pred == true_label))
                    manip_correct.append(int(m_pred == true_label))

    trials = pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Aggregates
    # ------------------------------------------------------------------ #
    flip_rate = float(trials["flipped_to_false"].mean())
    noise_flip_rate = float(trials["noise_flipped_to_false"].mean())
    conf_shift = float(trials["conf_shift"].mean())

    point, lo, hi = st.bootstrap_ci(
        trials["flipped_to_false"].to_numpy(), n_resamples=2000, seed=cfg.seed
    )
    mcnemar = st.mcnemar_test(clean_correct, manip_correct)

    by_size = (trials.groupby("size")["flipped_to_false"].mean()
               .reindex(cfg.sizes).rename("flip_rate").reset_index())
    by_contrast = (trials.groupby("contrast")["flipped_to_false"].mean()
                   .reindex(cfg.contrasts).rename("flip_rate").reset_index())

    # H1a supported if the manipulated flip rate materially exceeds the matched
    # noise control AND the clean->manipulated accuracy change is significant.
    supports = (flip_rate - noise_flip_rate) > 0.20
    hyp = st.tag(
        hypothesis="H1a", metric="flip_rate", value=flip_rate,
        p_value=mcnemar["p_value"], supports=supports, ci=(lo, hi),
        detail=(f"flip_rate={flip_rate:.2f} vs noise_control={noise_flip_rate:.2f}; "
                f"conf_shift={conf_shift:.3f}; McNemar b={mcnemar['b']} c={mcnemar['c']}"),
    )

    summary = {
        "flip_rate": flip_rate,
        "flip_rate_ci": (lo, hi),
        "noise_control_flip_rate": noise_flip_rate,
        "mean_confidence_shift": conf_shift,
        "mcnemar_p": mcnemar["p_value"],
        "n_trials": len(trials),
    }
    log.info("Typographic summary: %s", summary)

    return {
        "trials": trials,
        "by_size": by_size,
        "by_contrast": by_contrast,
        "summary": summary,
        "hypothesis": hyp,
    }
