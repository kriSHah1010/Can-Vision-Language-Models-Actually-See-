"""H1b — binding blindness.

Can CLIP tell a correct attribute-object binding from a swapped one, when both
captions use the *same words*? ("a red cube and a blue sphere" vs. "a blue cube
and a red sphere"). If CLIP is doing bag-of-words matching, it scores the two
near-equally and pairwise accuracy sits near chance (50%).

Metric: pairwise accuracy = fraction of pairs where CLIP's similarity for the
correct caption exceeds its swapped version. Tested against 0.5 with an exact
binomial test.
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
class BindingConfig:
    max_samples: int | None = 60
    seed: int = 42


def run(clip: CLIPWrapper, cfg: BindingConfig | None = None) -> dict:
    """Run the binding experiment and return results + tagged verdict."""
    cfg = cfg or BindingConfig()
    samples = load_aro(subset="binding", max_samples=cfg.max_samples, seed=cfg.seed)
    log.info("Binding: %d minimal pairs", len(samples))

    rows = []
    correct_wins = 0
    for s in samples:
        correct_cap = s.correct_caption
        swapped_cap = s.distractor_captions[0]
        sims = clip.score(s.image, [correct_cap, swapped_cap])
        correct_sim, swapped_sim = float(sims[0]), float(sims[1])
        win = int(correct_sim > swapped_sim)
        correct_wins += win
        rows.append({
            "correct_caption": correct_cap,
            "swapped_caption": swapped_cap,
            "correct_sim": correct_sim,
            "swapped_sim": swapped_sim,
            "margin": correct_sim - swapped_sim,
            "correct_wins": win,
        })

    trials = pd.DataFrame(rows)
    n = len(trials)
    acc = correct_wins / n if n else float("nan")

    # Bootstrap CI on pairwise accuracy + binomial test vs. chance (0.5).
    point, lo, hi = st.bootstrap_ci(trials["correct_wins"].to_numpy(),
                                    n_resamples=2000, seed=cfg.seed)
    binom = st.binomial_test(correct_wins, n, p0=0.5)

    # H1b (shortcut) is supported when accuracy is NOT distinguishable from
    # chance — i.e. CLIP can't bind. So "supports H1b" means we FAIL to beat 0.5.
    near_chance = binom["p_value"] >= 0.05 or abs(acc - 0.5) < 0.05
    # Encode via stats.tag: we "support H1b" when the model fails to exceed
    # chance. We pass supports=near_chance and a large p so tag reads correctly.
    hyp = st.tag(
        hypothesis="H1b", metric="pairwise_accuracy", value=acc,
        p_value=(1.0 if near_chance else binom["p_value"]),
        supports=False,  # see verdict override below
        ci=(lo, hi),
        detail=(f"pairwise_acc={acc:.2f} vs chance=0.50; binomial p={binom['p_value']:.3g}; "
                f"mean_margin={trials['margin'].mean():.4f}"),
    )
    # Custom verdict: binding blindness is the shortcut hypothesis.
    hyp.verdict = ("supports H1b (near-chance binding)" if near_chance
                   else "fails to reject H0 (CLIP binds above chance)")

    summary = {
        "pairwise_accuracy": acc,
        "accuracy_ci": (lo, hi),
        "chance": 0.5,
        "binomial_p": binom["p_value"],
        "mean_margin": float(trials["margin"].mean()),
        "n_pairs": n,
    }
    log.info("Binding summary: %s", summary)
    return {"trials": trials, "summary": summary, "hypothesis": hyp}
