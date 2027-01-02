"""Exact foreground pixel confusion for binary segmentation evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import torch

FOREGROUND_METRIC_VERSION = "pixel_micro_v1_strict_gt_0.5_zero_undefined"


@dataclass(frozen=True)
class ForegroundConfusion:
    """Integer pixel counts; no smoothing or implicit empty success."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.tp, self.fp, self.fn, self.tn)):
            raise ValueError("Pixel confusion counts must be nonnegative integers.")

    @property
    def pixels(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def __add__(self, other: ForegroundConfusion) -> ForegroundConfusion:
        if not isinstance(other, ForegroundConfusion):
            return NotImplemented
        return ForegroundConfusion(
            self.tp + other.tp, self.fp + other.fp,
            self.fn + other.fn, self.tn + other.tn,
        )

    @classmethod
    @torch.no_grad()
    def from_logits(
        cls, logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5,
    ) -> ForegroundConfusion:
        """Count matching NCHW binary masks at a strict probability threshold."""
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("Threshold must be a finite number in [0, 1].")
        if not 0 <= threshold <= 1 or not math.isfinite(threshold):
            raise ValueError("Threshold must be a finite number in [0, 1].")
        if (
            logits.ndim != 4 or logits.shape[1] != 1
            or logits.shape != targets.shape or logits.numel() == 0
            or logits.device != targets.device or not logits.is_floating_point()
            or targets.is_complex()
        ):
            raise ValueError("Expected matching nonempty (B, 1, H, W) binary segmentation tensors.")
        if not bool(torch.isfinite(logits).all() & ((targets == 0) | (targets == 1)).all()):
            raise ValueError("Expected finite logits and exact binary targets (0 or 1).")

        # Preserve strict > and the existing sigmoid dtype, including the boundary.
        preds = torch.sigmoid(logits) > threshold
        gt = targets == 1
        tp, fp, fn = torch.stack((
            torch.count_nonzero(preds & gt),
            torch.count_nonzero(preds & ~gt),
            torch.count_nonzero(~preds & gt),
        )).tolist()
        return cls(tp, fp, fn, logits.numel() - tp - fp - fn)

    def scores(self) -> Tuple[float, float, float, float]:
        """Return foreground micro (IoU, Dice, precision, recall).

        Undefined denominators yield 0, not perfect foreground scores.
        A wholly empty collection has no evaluation and raises.
        """
        if not self.pixels:
            raise ValueError("Cannot score an empty pixel collection.")

        def ratio(numerator: int, denominator: int) -> float:
            return numerator / denominator if denominator else 0.0

        return (
            ratio(self.tp, self.tp + self.fp + self.fn),
            ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            ratio(self.tp, self.tp + self.fp),
            ratio(self.tp, self.tp + self.fn),
        )
