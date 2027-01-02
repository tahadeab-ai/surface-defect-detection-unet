"""Inference and Post-Processing Module.

Performs defect quantification, OpenCV contour extraction, defect area percentage
calculation and semi-transparent overlays. Benchmark artifact generation is unavailable.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    from src.dataset import get_fixed_evaluation_transforms, get_validation_transforms
    from src.model import load_model_checkpoint
    HAS_TORCH = True
    no_grad = torch.no_grad
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    def no_grad():  # type: ignore
        def decorator(fn):
            return fn
        return decorator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# Fixed tile size bounds explicit blend temporaries independently of image size.
_OVERLAY_TILE_EDGE = 256


def _blend_defect_overlay(image: np.ndarray, filtered_mask: np.ndarray) -> np.ndarray:
    """Preserve the original RGB tint and rounding without full-image scratch."""
    overlay = image.copy()
    height, width = filtered_mask.shape
    for y in range(0, height, _OVERLAY_TILE_EDGE):
        for x in range(0, width, _OVERLAY_TILE_EDGE):
            rows = slice(y, min(y + _OVERLAY_TILE_EDGE, height))
            cols = slice(x, min(x + _OVERLAY_TILE_EDGE, width))
            # One Boolean per pixel, broadcast over RGB only when copying.
            selected = filtered_mask[rows, cols] != 0
            if not selected.any():
                del selected
                continue
            tile = image[rows, cols]
            red_tint = np.empty(tile.shape, dtype=image.dtype)
            red_tint[:] = (255, 30, 30)
            alpha = 0.45
            blended = cv2.addWeighted(tile, 1 - alpha, red_tint, alpha, 0)
            np.copyto(overlay[rows, cols], blended, where=selected[:, :, None])
            # Do not retain prior tile scratch while allocating the next tile.
            del blended, red_tint, selected
    return overlay


class DefectSegmenter:
    """Prototype inference engine for industrial surface defect segmentation."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model: Optional[nn.Module] = None,
        encoder_name: str = "resnet34",
        device: Optional[str] = None,
        threshold: float = 0.50,
        min_contour_area: int = 15,
        target_size: Tuple[int, int] = (256, 256),
        *,
        preprocessing_profile: str = "legacy-clahe-uniform-1to2-v1",
    ) -> None:
        """Initialize the DefectSegmenter.

        Args:
            checkpoint_path: Path to an existing trained PyTorch checkpoint (.pth).
            model: Explicit pre-instantiated model, for caller-controlled use.
                If neither is supplied, inference is unavailable; no random model is created.
            encoder_name: Backbone encoder name.
            device: Inference device ('cuda' or 'cpu').
            threshold: Confidence threshold for binary mask extraction.
            min_contour_area: Minimum area in pixels to filter out noise blobs.
            target_size: Input resolution (height, width).
            preprocessing_profile: Historical stochastic preprocessing by default.
                The fixed eval-clahe2-lab-rgb-v1 profile is opt-in for an
                explicitly supplied model only, not a checkpoint-loading path.
        """
        if type(preprocessing_profile) is not str or preprocessing_profile not in (
            "legacy-clahe-uniform-1to2-v1", "eval-clahe2-lab-rgb-v1"
        ):
            raise ValueError("Unknown defect preprocessing profile.")
        fixed_evaluation = preprocessing_profile == "eval-clahe2-lab-rgb-v1"
        if fixed_evaluation and (model is None or checkpoint_path is not None):
            raise ValueError("Fixed evaluation requires an explicitly supplied model and no checkpoint path.")
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for DefectSegmenter. Install torch via requirements.txt.")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.threshold = threshold
        self.min_contour_area = min_contour_area
        if len(target_size) != 2 or any(type(size) is not int or size <= 0 for size in target_size):
            raise ValueError("Target size must contain two positive integers.")
        self.target_size = tuple(target_size)
        self.preprocessing_profile = preprocessing_profile
        if fixed_evaluation:
            self.transform = get_fixed_evaluation_transforms(image_size=self.target_size)

        if model is not None:
            self.model = model.to(self.device).eval()
        else:
            if checkpoint_path is None or not os.path.isfile(checkpoint_path):
                raise FileNotFoundError("An existing trained checkpoint is required for defect inference.")
            self.model = load_model_checkpoint(
                checkpoint_path=checkpoint_path,
                encoder_name=encoder_name,
                device=str(self.device),
            )

        if not fixed_evaluation:
            self.transform = get_validation_transforms(image_size=self.target_size)

    @no_grad()
    def predict_image(
        self,
        image_input: np.ndarray,
        threshold: Optional[float] = None,
        *,
        min_contour_area: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Process a single RGB industrial surface image and compute quantitative defect diagnostics.

        Args:
            image_input: RGB image as numpy array of shape (H, W, 3), dtype uint8.
            threshold: Optional override for defect classification threshold.
            min_contour_area: Optional request-local minimum contour area.
                Omitting it preserves the segmenter's configured default.

        Returns:
            Dict containing:
                - 'prob_map': Probability map (float32, 0.0 to 1.0, shape HxW)
                - 'binary_mask': Binary defect mask (uint8, 0 or 255, shape HxW)
                - 'overlay': Annotated RGB image with red overlay and contour outlines
                - 'defect_count': Integer number of detected defect instances
                - 'defect_area_pct': Percentage of surface covered by defects
                - 'latency_ms': Execution latency in milliseconds
                - 'status': "PASS" or "FAIL"
                - 'contours': List of OpenCV contour coordinates
        """
        t0 = time.perf_counter()
        if (
            not isinstance(image_input, np.ndarray)
            or image_input.ndim != 3
            or image_input.shape[2] != 3
            or image_input.shape[0] == 0
            or image_input.shape[1] == 0
            or image_input.dtype != np.uint8
        ):
            raise ValueError("Defect inference requires a non-empty RGB uint8 image.")
        thresh = float(threshold if threshold is not None else self.threshold)
        if not math.isfinite(thresh) or not 0.0 <= thresh <= 1.0:
            raise ValueError("Defect inference threshold must be finite and between 0 and 1.")
        # Snapshot request-local options before preprocessing. Do not mutate
        # the configured default or consult shared settings during postprocessing.
        min_area = float(self.min_contour_area if min_contour_area is None else min_contour_area)
        if not math.isfinite(min_area) or min_area < 0.0 or not min_area.is_integer():
            raise ValueError("Minimum contour area must be a finite nonnegative integer.")

        original_h, original_w = image_input.shape[:2]

        # 1. Albumentations transform with CLAHE and normalization
        augmented = self.transform(image=image_input)
        img_tensor = augmented["image"].unsqueeze(0).to(self.device)
        if (
            not isinstance(img_tensor, torch.Tensor)
            or tuple(img_tensor.shape) != (1, 3, *self.target_size)
            or not img_tensor.is_floating_point()
            or not bool(torch.isfinite(img_tensor).all().item())
        ):
            raise ValueError("Image preprocessing returned an invalid model input.")

        # 2. Forward pass through U-Net
        logits = self.model(img_tensor)
        expected_shape = (1, 1, *self.target_size)
        if (
            not isinstance(logits, torch.Tensor)
            or tuple(logits.shape) != expected_shape
            or not logits.is_floating_point()
            or not bool(torch.isfinite(logits).all().item())
        ):
            raise ValueError("Model returned invalid defect logits.")
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        if probs.shape != self.target_size or not bool(np.isfinite(probs).all()):
            raise ValueError("Model returned invalid defect probabilities.")

        # Resize probability map back to original input resolution if needed
        if (original_h, original_w) != (self.target_size[0], self.target_size[1]):
            prob_map = cv2.resize(probs, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        else:
            prob_map = probs

        if (
            prob_map.shape != (original_h, original_w)
            or not bool(np.isfinite(prob_map).all())
            or bool(np.any((prob_map < 0.0) | (prob_map > 1.0)))
        ):
            raise ValueError("Model returned invalid resized defect probabilities.")

        # 3. Threshold to binary mask
        raw_binary = (prob_map >= thresh).astype(np.uint8)

        # 4. Morphological noise filtering & OpenCV Contours
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean_binary = cv2.morphologyEx(raw_binary, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(clean_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        filtered_mask = np.zeros_like(clean_binary)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                valid_contours.append(cnt)
                cv2.drawContours(filtered_mask, [cnt], -1, 1, -1)

        total_pixels = original_h * original_w
        defect_pixels = int(np.sum(filtered_mask))
        defect_area_pct = (defect_pixels / max(total_pixels, 1)) * 100.0
        defect_count = len(valid_contours)

        # 5. Generate Semi-Transparent Overlay with Crisp Contours
        overlay = _blend_defect_overlay(image_input, filtered_mask)

        # Draw bright yellow/cyan boundary contour lines
        cv2.drawContours(overlay, valid_contours, -1, (255, 235, 20), 2)

        # Preserve the legacy programmatic status field for existing callers,
        # but never render a quality verdict or opaque badge over image pixels.
        # A retained region is a model prediction, not a certified conclusion.
        status = "FAIL" if defect_area_pct >= 0.50 or defect_count > 0 else "PASS"

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "prob_map": prob_map,
            "binary_mask": (filtered_mask * 255).astype(np.uint8),
            "overlay": overlay,
            "defect_count": defect_count,
            "defect_area_pct": defect_area_pct,
            "latency_ms": latency_ms,
            "status": status,
            "contours": valid_contours,
        }


def generate_visual_artifacts(
    history: Optional[Dict[str, List[float]]] = None,
    segmenter: Optional[DefectSegmenter] = None,
    sample_pairs: Optional[List[Tuple[str, str]]] = None,
    assets_dir: str = "assets",
) -> Dict[str, str]:
    """Disabled until a measured, provenance-bound evaluator is implemented.

    The former implementation generated synthetic predictions and hardcoded
    evaluation values even when real model/history inputs were supplied.
    Preserve the call signature so callers receive an explicit failure rather
    than silently overwriting archived benchmark-looking files.
    """
    raise RuntimeError(
        "Benchmark artifact generation is disabled; measured evaluation evidence is required."
    )


if __name__ == "__main__":
    raise SystemExit(
        "Benchmark artifact generation is disabled. Use app/app.py with a trusted local checkpoint."
    )
