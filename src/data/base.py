"""Shared sample schema for every dataset loader.

Each loader yields `Sample` objects so experiments can consume any source
identically:  (image, correct_caption, [distractor_captions], metadata).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

from PIL import Image


@dataclass
class Sample:
    """One evaluation item in the canonical format."""
    image: Image.Image
    correct_caption: str
    distractor_captions: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def all_captions(self) -> list[str]:
        """Correct caption first, then distractors."""
        return [self.correct_caption, *self.distractor_captions]

    def as_tuple(self):
        """Legacy tuple view: (image, correct, [distractors], metadata)."""
        return (self.image, self.correct_caption, self.distractor_captions, self.metadata)


def take(samples: Iterable[Sample], n: int | None) -> Iterator[Sample]:
    """Yield at most ``n`` samples (all if ``n`` is None). Keeps runs Colab-fast."""
    if n is None:
        yield from samples
        return
    for i, s in enumerate(samples):
        if i >= n:
            return
        yield s
