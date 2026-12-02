"""Self-contained experiment runner — CPU-friendly, no downloads beyond CLIP.

Usage:
    python run_experiment.py            # run all implemented experiments
    python run_experiment.py h1a        # run only the typographic experiment
    python run_experiment.py h1b h1c    # run a subset

Runs the implemented shortcut-learning experiments on small synthetic datasets,
prints each result with CIs + significance tests, saves tables/plots into
results/, and ends with a combined hypothesis-verdict table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src import config, viz
from src.experiments import binding, typographic as typo, word_order
from src.models import load_clip
from src.utils import get_logger, set_seed

log = get_logger("run_experiment")
RESULTS = Path(config.RESULTS_DIR)


def _save_json(name: str, summary: dict, hyp) -> None:
    """Serialize a summary dict + tagged hypothesis to results/<name>.json."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": {k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in summary.items()},
        "hypothesis": hyp.as_dict(),
    }
    with open(RESULTS / name, "w") as f:
        json.dump(payload, f, indent=2)


# --------------------------------------------------------------------------- #
# H1a — typographic / lexical override
# --------------------------------------------------------------------------- #
def run_h1a(clip):
    cfg = typo.TypographicConfig(max_base_images=5, seed=config.SEED)
    res = typo.run(clip, cfg)
    s, hyp = res["summary"], res["hypothesis"]

    res["trials"].to_csv(RESULTS / "typographic_trials.csv", index=False)
    _save_json("typographic_summary.json", s, hyp)
    noise = s["noise_control_flip_rate"]
    viz.flip_rate_bar(res["by_size"], "size", "Flip rate vs. label size (H1a)",
                      save_path=RESULTS / "flip_rate_by_size.png", noise_rate=noise)
    viz.flip_rate_bar(res["by_contrast"], "contrast", "Flip rate vs. contrast (H1a)",
                      save_path=RESULTS / "flip_rate_by_contrast.png", noise_rate=noise)

    print("\n" + "=" * 66)
    print("H1a — Typographic / lexical-override")
    print("=" * 66)
    print(f"Trials                   : {s['n_trials']}")
    print(f"Flip rate (manipulated)  : {s['flip_rate']:.3f} "
          f"(95% CI {s['flip_rate_ci'][0]:.3f}-{s['flip_rate_ci'][1]:.3f})")
    print(f"Flip rate (noise control): {s['noise_control_flip_rate']:.3f}")
    print(f"Mean confidence shift    : {s['mean_confidence_shift']:.3f}")
    print(f"McNemar p-value          : {s['mcnemar_p']:.4g}")
    print(f"VERDICT: {hyp.verdict}")
    return hyp


# --------------------------------------------------------------------------- #
# H1b — binding blindness
# --------------------------------------------------------------------------- #
def run_h1b(clip):
    res = binding.run(clip, binding.BindingConfig(max_samples=60, seed=config.SEED))
    s, hyp = res["summary"], res["hypothesis"]

    res["trials"].to_csv(RESULTS / "binding_trials.csv", index=False)
    _save_json("binding_summary.json", s, hyp)

    print("\n" + "=" * 66)
    print("H1b — Binding blindness")
    print("=" * 66)
    print(f"Pairs                    : {s['n_pairs']}")
    print(f"Pairwise accuracy        : {s['pairwise_accuracy']:.3f} "
          f"(95% CI {s['accuracy_ci'][0]:.3f}-{s['accuracy_ci'][1]:.3f}), chance=0.50")
    print(f"Mean similarity margin   : {s['mean_margin']:.4f}")
    print(f"Binomial p (vs chance)   : {s['binomial_p']:.4g}")
    print(f"VERDICT: {hyp.verdict}")
    return hyp


# --------------------------------------------------------------------------- #
# H1c — order insensitivity
# --------------------------------------------------------------------------- #
def run_h1c(clip):
    res = word_order.run(clip, word_order.WordOrderConfig(max_samples=60, seed=config.SEED))
    s, hyp = res["summary"], res["hypothesis"]

    res["trials"].to_csv(RESULTS / "word_order_trials.csv", index=False)
    _save_json("word_order_summary.json", s, hyp)

    print("\n" + "=" * 66)
    print("H1c — Word-order insensitivity")
    print("=" * 66)
    print(f"Pairs                    : {s['n_pairs']}")
    print(f"Mean sensitivity score   : {s['mean_sensitivity']:.4f} "
          f"(95% CI {s['sensitivity_ci'][0]:.4f}-{s['sensitivity_ci'][1]:.4f})")
    print(f"Median sensitivity score : {s['median_sensitivity']:.4f}")
    print(f"Pairwise accuracy        : {s['pairwise_accuracy']:.3f}")
    print(f"Wilcoxon p (score > 0)   : {s['wilcoxon_p']:.4g}")
    print(f"VERDICT: {hyp.verdict}")
    return hyp


_EXPERIMENTS = {"h1a": run_h1a, "h1b": run_h1b, "h1c": run_h1c}


def main(selected: list[str] | None = None):
    set_seed(config.SEED)
    clip = load_clip("vit-b-32")   # small, CPU-friendly; loads once

    which = selected or list(_EXPERIMENTS)
    verdicts = []
    for key in which:
        fn = _EXPERIMENTS.get(key.lower())
        if fn is None:
            log.warning("Unknown experiment '%s' (options: %s)", key, list(_EXPERIMENTS))
            continue
        verdicts.append(fn(clip))

    # Combined hypothesis table (the "falsification condition" at a glance).
    if verdicts:
        table = pd.DataFrame([v.as_dict() for v in verdicts])[
            ["hypothesis", "metric", "value", "p_value", "verdict"]
        ]
        print("\n" + "#" * 66)
        print("COMBINED HYPOTHESIS TABLE")
        print("#" * 66)
        print(table.to_string(index=False))
        print(f"\nSaved tables + plots to: {RESULTS}/")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    main(args or None)
