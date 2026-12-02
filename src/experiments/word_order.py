"""H1c — order insensitivity.

Reversing the roles in a caption flips its meaning ("A is to the left of B" ->
"B is to the left of A"), but if CLIP ignores word order it scores both nearly
the same. We measure how much the similarity actually moves.

Metric: order-sensitivity score = sim(correct) - sim(reversed), per pair.
  * If CLIP respects order, this is reliably positive -> H1c NOT supported.
  * If the score hovers around 0, CLIP is order-insensitive -> supports H1c.
We test whether the median score is > 0 with a one-sided Wilcoxon signed-rank
test, and report the effect size (mean/median score).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import stats as st
from ..data.aro import load_aro
from ..models import CLIPWrapper
from ..utils import get_logger

log = get_logger(__name__)


@dataclass
class WordOrderConfig:
    max_samples: int | None = 60
    seed: int = 42
    # If the median sensitivity score is below this, we call CLIP order-blind.
    insensitivity_band: float = 0.01


def run(clip: CLIPWrapper, cfg: WordOrderConfig | None = None) -> dict:
    """Run the word-order experiment and return results + tagged verdict."""
    cfg = cfg or WordOrderConfig()
    samples = load_aro(subset="order", max_samples=cfg.max_samples, seed=cfg.seed)
    log.info("Word-order: %d minimal pairs", len(samples))

    rows = []
    for s in samples:
        correct_cap = s.correct_caption
        reversed_cap = s.distractor_captions[0]
        sims = clip.score(s.image, [correct_cap, reversed_cap])
        correct_sim, reversed_sim = float(sims[0]), float(sims[1])
        rows.append({
            "correct_caption": correct_cap,
            "reversed_caption": reversed_cap,
            "correct_sim": correct_sim,
            "reversed_sim": reversed_sim,
            "sensitivity": correct_sim - reversed_sim,  # order-sensitivity score
            "correct_wins": int(correct_sim > reversed_sim),
        })

    trials = pd.DataFrame(rows)
    n = len(trials)
    scores = trials["sensitivity"].to_numpy()

    mean_score = float(scores.mean())
    median_score = float(np.median(scores))
    pairwise_acc = float(trials["correct_wins"].mean())

    point, lo, hi = st.bootstrap_ci(scores, statistic=np.mean,
                                    n_resamples=2000, seed=cfg.seed)
    wilcox = st.wilcoxon_gt_zero(scores)

    # H1c (order insensitivity, the shortcut) is supported when the sensitivity
    # score is NOT reliably > 0 (median within the insensitivity band OR the
    # Wilcoxon test fails to show score > 0).
    order_blind = (wilcox["p_value"] >= 0.05) or (abs(median_score) < cfg.insensitivity_band)
    hyp = st.tag(
        hypothesis="H1c", metric="order_sensitivity_score", value=mean_score,
        p_value=wilcox["p_value"], supports=False, ci=(lo, hi),
        detail=(f"mean_sensitivity={mean_score:.4f}, median={median_score:.4f}; "
                f"pairwise_acc={pairwise_acc:.2f}; Wilcoxon p={wilcox['p_value']:.3g}"),
    )
    hyp.verdict = ("supports H1c (order-insensitive)" if order_blind
                   else "fails to reject H0 (CLIP is order-sensitive)")

    summary = {
        "mean_sensitivity": mean_score,
        "median_sensitivity": median_score,
        "sensitivity_ci": (lo, hi),
        "pairwise_accuracy": pairwise_acc,
        "wilcoxon_p": wilcox["p_value"],
        "n_pairs": n,
    }
    log.info("Word-order summary: %s", summary)
    return {"trials": trials, "summary": summary, "hypothesis": hyp}
