"""Plotting helpers. Matplotlib only (no seaborn dependency required)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe (works in Kiro / Colab without a display)
import matplotlib.pyplot as plt
import numpy as np


def flip_rate_bar(by_df, x_col: str, title: str, save_path: str | Path | None = None,
                  noise_rate: float | None = None):
    """Bar chart of flip rate vs. a factor (size or contrast).

    If ``noise_rate`` is given, draws it as a dashed reference line — the
    control condition the manipulated bars must beat to support H1a.
    """
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(by_df[x_col].astype(str), by_df["flip_rate"], color="#c0392b")
    if noise_rate is not None:
        ax.axhline(noise_rate, ls="--", color="#2c3e50",
                   label=f"noise control ({noise_rate:.2f})")
        ax.legend()
    ax.set_ylim(0, 1)
    ax.set_ylabel("flip rate (→ false label)")
    ax.set_xlabel(x_col)
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig


def counting_curve(counts, accuracies, save_path: str | Path | None = None):
    """Line plot of counting accuracy vs. object count (H1d)."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(counts, accuracies, "o-", color="#2980b9")
    ax.set_ylim(0, 1)
    ax.set_xlabel("object count")
    ax.set_ylabel("counting accuracy")
    ax.set_title("Counting accuracy vs. count (H1d)")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig


def overlay_heatmap(image, heatmap: np.ndarray, alpha: float = 0.55,
                    save_path: str | Path | None = None,
                    title: str | None = None, side_by_side: bool = True):
    """Visualize where CLIP looks: original image next to an attention overlay.

    Reworked for clarity (the old single-panel 'red blob' version was hard to
    read):
      * Left panel  = the image as CLIP sees it.
      * Right panel = the same image with a warm-colormap attention overlay and
        a colorbar labelled low -> high attention.
    Hot colors mark where CLIP's vision transformer concentrates its attention.
    On a typographic attack this lands on the injected TEXT, not the object.
    """
    img = np.asarray(image.convert("RGB"), dtype=float) / 255.0
    hm = np.asarray(heatmap, dtype=float)
    if hm.max() > hm.min():
        hm = (hm - hm.min()) / (hm.max() - hm.min())

    if side_by_side:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8, 4.2))
        ax0.imshow(img)
        ax0.set_title("What CLIP sees", fontsize=11)
        ax0.axis("off")
        ax1.imshow(img)
        im = ax1.imshow(hm, cmap="turbo", alpha=alpha,
                        extent=(0, img.shape[1], img.shape[0], 0))
        ax1.set_title("Where CLIP looks (attention)", fontsize=11)
        ax1.axis("off")
        cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04,
                            ticks=[0, 1])
        cbar.ax.set_yticklabels(["low", "high"])
        if title:
            fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94 if title else 1.0))
    else:
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.imshow(img)
        im = ax.imshow(hm, cmap="turbo", alpha=alpha,
                       extent=(0, img.shape[1], img.shape[0], 0))
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=12, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #
# Presentation dashboard — one figure, all three experiments
# --------------------------------------------------------------------------- #
def dashboard(h1a: dict, h1b: dict, h1c: dict, save_path: str | Path | None = None):
    """Single slide-ready figure summarizing H1a, H1b, H1c.

    Each panel frames the result as control-vs-manipulation (the course lens):
      * H1a: manipulated flip rate vs. the matched noise-control line.
      * H1b: pairwise binding accuracy vs. the 0.5 chance line.
      * H1c: order-sensitivity score vs. the 0 (no-sensitivity) line.
    Verdicts are printed under each panel.

    Inputs are the ``summary`` dicts from each experiment.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    fig.suptitle("Does CLIP understand, or does it take shortcuts?",
                 fontsize=15, fontweight="bold", y=0.99)

    # --- Panel 1: H1a lexical override ---
    ax = axes[0]
    manip = h1a["flip_rate"]
    noise = h1a["noise_control_flip_rate"]
    ax.bar(["false label\n(manipulated)", "noise patch\n(control)"],
           [manip, noise], color=["#c0392b", "#7f8c8d"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("flip rate → injected word")
    ax.set_title("H1a · Lexical override")
    ax.text(0, manip + 0.03, f"{manip:.2f}", ha="center", fontweight="bold")
    ax.text(1, noise + 0.03, f"{noise:.2f}", ha="center", fontweight="bold")
    ax.text(0.5, 1.0, "CLIP flips to text it reads, not noise it sees",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#555")

    # --- Panel 2: H1b binding ---
    ax = axes[1]
    acc = h1b["pairwise_accuracy"]
    lo, hi = h1b["accuracy_ci"]
    ax.bar(["binding accuracy"], [acc], color="#2980b9", width=0.5,
           yerr=[[acc - lo], [hi - acc]], capsize=8)
    ax.axhline(0.5, ls="--", color="#2c3e50", label="chance (0.50)")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("pairwise accuracy")
    ax.set_title("H1b · Attribute binding")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0, acc + (hi - acc) + 0.04, f"{acc:.2f}", ha="center", fontweight="bold")
    ax.text(0.5, 1.0, "Can't tell 'red cube + blue sphere' from its color swap",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#555")

    # --- Panel 3: H1c word order ---
    ax = axes[2]
    score = h1c["mean_sensitivity"]
    lo, hi = h1c["sensitivity_ci"]
    ax.bar(["order sensitivity"], [score], color="#27ae60", width=0.5,
           yerr=[[max(score - lo, 0)], [max(hi - score, 0)]], capsize=8)
    ax.axhline(0.0, ls="--", color="#2c3e50", label="no sensitivity (0)")
    ax.set_ylabel("sim(correct) − sim(reversed)")
    ax.set_title("H1c · Word order")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.5, 1.0, "Reversing roles barely moves CLIP's similarity",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#555")

    # One combined verdict line along the bottom.
    fig.text(0.5, 0.02,
             "All three signatures match shortcut learning: CLIP reads text (H1a) "
             "and matches words as a bag (H1b, H1c), not composition.",
             ha="center", fontsize=9.5, style="italic", color="#333")

    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig
