"""Statistical utilities shared by all experiments.

Everything here operates on paired/binary outcomes or rate metrics and returns
plain Python floats/dicts so results serialize cleanly to CSV/JSON.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


# --------------------------------------------------------------------------- #
# Confidence intervals
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    values, statistic=np.mean, n_resamples: int = 2000, alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap (point, lo, hi) for any statistic over ``values``.

    Returns the observed statistic plus the (1-alpha) percentile interval.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples)
    n = arr.size
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        boot[i] = statistic(sample)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return (float(statistic(arr)), lo, hi)


# --------------------------------------------------------------------------- #
# Paired binary tests
# --------------------------------------------------------------------------- #
def mcnemar_test(correct_before, correct_after) -> dict:
    """McNemar's test for paired binary outcomes (e.g. clean vs manipulated).

    Inputs are 0/1 arrays of equal length. Uses the exact binomial form on the
    discordant pairs, which is appropriate for the small samples we run here.
    """
    before = np.asarray(correct_before, dtype=int)
    after = np.asarray(correct_after, dtype=int)
    # b: right->wrong, c: wrong->right
    b = int(np.sum((before == 1) & (after == 0)))
    c = int(np.sum((before == 0) & (after == 1)))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0, "statistic": 0.0}
    # Exact two-sided binomial on min(b,c).
    p = float(sps.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    stat = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0  # continuity-corrected chi-sq
    return {"b": b, "c": c, "statistic": float(stat), "p_value": p}


def binomial_test(successes: int, n: int, p0: float = 0.5) -> dict:
    """Two-sided exact binomial test of a success rate against chance ``p0``."""
    if n == 0:
        return {"rate": float("nan"), "p_value": 1.0}
    res = sps.binomtest(successes, n, p0, alternative="two-sided")
    return {"rate": successes / n, "p_value": float(res.pvalue)}


def wilcoxon_gt_zero(diffs) -> dict:
    """One-sample Wilcoxon signed-rank test that median(diffs) > 0.

    Used by the word-order experiment (H1c): are correct captions scored
    higher than role-reversed ones by a significant margin?
    """
    arr = np.asarray(diffs, dtype=float)
    arr = arr[arr != 0]  # Wilcoxon drops zeros
    if arr.size < 1:
        return {"median": float(np.median(diffs)) if len(diffs) else float("nan"),
                "p_value": 1.0, "n": int(arr.size)}
    try:
        stat, p = sps.wilcoxon(arr, alternative="greater")
    except Exception:
        return {"median": float(np.median(arr)), "p_value": 1.0, "n": int(arr.size)}
    return {"median": float(np.median(arr)), "statistic": float(stat),
            "p_value": float(p), "n": int(arr.size)}


# --------------------------------------------------------------------------- #
# Hypothesis tagging
# --------------------------------------------------------------------------- #
@dataclass
class HypothesisResult:
    """One row in the auto-tagged results table."""
    hypothesis: str          # e.g. "H1a"
    metric: str
    value: float
    ci_low: float
    ci_high: float
    p_value: float
    verdict: str             # "supports H1x" / "fails to reject H0"
    detail: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def tag(hypothesis: str, metric: str, value: float, p_value: float,
        supports: bool, ci: tuple[float, float] = (float("nan"), float("nan")),
        alpha: float = 0.05, detail: str = "") -> HypothesisResult:
    """Build a tagged result row.

    ``supports`` is the experiment's directional call; we additionally require
    statistical significance (p < alpha) before stamping "supports H1x".
    """
    if supports and p_value < alpha:
        verdict = f"supports {hypothesis}"
    else:
        verdict = "fails to reject H0"
    return HypothesisResult(
        hypothesis=hypothesis, metric=metric, value=float(value),
        ci_low=float(ci[0]), ci_high=float(ci[1]), p_value=float(p_value),
        verdict=verdict, detail=detail,
    )
