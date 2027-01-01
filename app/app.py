"""Interactive Gradio Web Application for Industrial Surface Defect Inspection.

Provides real-time defect segmentation, confidence threshold control, OpenCV contour
highlighting, and research-only submitted-image prediction summaries.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np

# Ensure root directory is on PYTHONPATH
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.inference import DefectSegmenter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# A missing or rejected checkpoint is an unavailable inspection engine,
# not a random model. Do not expose exception details or file paths in UI.
CHECKPOINT_PATH = os.path.join(ROOT_DIR, "checkpoints", "best_unet_resnet34.pth")
MODEL_UNAVAILABLE_STATUS = "## ⚠️ **MODEL UNAVAILABLE — no inspection performed**"
INSPECTION_UNAVAILABLE_STATUS = "## ⚠️ **INSPECTION UNAVAILABLE — no result**"


def initialize_segmenter(checkpoint_path: str) -> Optional[DefectSegmenter]:
    try:
        return DefectSegmenter(
            checkpoint_path=checkpoint_path,
            encoder_name="resnet34",
            threshold=0.50,
            min_contour_area=15,
        )
    except Exception:
        # Fail closed for absent, unreadable, corrupt, incompatible, or
        # otherwise unusable checkpoints. Never substitute a different model.
        logger.warning("Defect inspection model unavailable. Verify the local checkpoint and restart.")
        return None


segmenter = initialize_segmenter(CHECKPOINT_PATH)


def create_sample_surface_images() -> List[str]:
    """Generate synthetic demo textures (not benchmark samples)."""
    sample_dir = os.path.join(ROOT_DIR, "assets", "demo_samples")
    os.makedirs(sample_dir, exist_ok=True)
    sample_paths = []

    samples_meta = [
        ("scratch_defect.png", "scratch"),
        ("pitting_defect.png", "pitting"),
        ("clean_surface.png", "clean"),
    ]

    for fname, defect_type in samples_meta:
        fpath = os.path.join(sample_dir, fname)
        if not os.path.exists(fpath):
            img = np.random.normal(135, 18, (256, 256, 3)).clip(0, 255).astype(np.uint8)
            if defect_type == "scratch":
                pts = np.array([[40, 50], [120, 110], [170, 170], [210, 220]], dtype=np.int32)
                cv2.polylines(img, [pts], isClosed=False, color=(35, 35, 35), thickness=4)
            elif defect_type == "pitting":
                for pt in [(75, 80), (130, 120), (180, 160), (90, 190)]:
                    cv2.circle(img, pt, 10, (25, 25, 25), -1)
            # 'clean' remains pristine metallic texture
            cv2.imwrite(fpath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        sample_paths.append(fpath)

    return sample_paths


MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 4096
MAX_IMAGE_PIXELS = 4096 * 4096  # Decompression bomb protection


def validate_image_input(image: np.ndarray) -> Optional[str]:
    """Validate uploaded image size and dimensions before inference.

    Returns:
        Error message string if invalid, or None if valid.
    """
    if image.ndim < 2:
        return "Image must have at least 2 dimensions."
    height, width = image.shape[:2]
    if height > MAX_IMAGE_DIMENSION or width > MAX_IMAGE_DIMENSION:
        return f"Image dimensions ({width}x{height}) exceed maximum allowed ({MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION})."
    if height * width > MAX_IMAGE_PIXELS:
        return f"Image pixel count ({height * width}) exceeds maximum allowed ({MAX_IMAGE_PIXELS})."
    if image.nbytes > MAX_IMAGE_BYTES:
        return f"Image size ({image.nbytes / (1024 * 1024):.1f} MB) exceeds maximum allowed ({MAX_IMAGE_BYTES // (1024 * 1024)} MB)."
    return None


def inspect_surface(
    image: Optional[np.ndarray],
    threshold: float,
    min_area: int,
    max_coverage_pass: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str, str, str, str]:
    """Process uploaded image and return annotated visual outputs and diagnostic metrics.

    Args:
        image: Uploaded image as numpy array (RGB).
        threshold: Confidence threshold for defect segmentation.
        min_area: Minimum pixel area to retain contour.
        max_coverage_pass: Max allowed defect coverage percentage for PASS grade.

    Returns:
        Tuple of (overlay_image, binary_mask, status_badge, defect_count_str, coverage_str, latency_str).
    """
    if segmenter is None:
        return None, None, MODEL_UNAVAILABLE_STATUS, "—", "—", "—"

    if image is None:
        return None, None, "⚪ NO INPUT", "—", "—", "—"

    try:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] == 0
            or image.shape[1] == 0
            or image.dtype != np.uint8
        ):
            raise ValueError("Invalid inspection image.")
        validation_error = validate_image_input(image)
        if validation_error is not None:
            return None, None, f"## ⚠️ **INVALID INPUT — {validation_error}**", "—", "—", "—"

        confidence = float(threshold)
        area = float(min_area)
        max_coverage = float(max_coverage_pass)
        if (
            not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0
            or not math.isfinite(area) or not area.is_integer() or area < 0
            or not math.isfinite(max_coverage) or not 0.0 <= max_coverage <= 100.0
        ):
            raise ValueError("Invalid inspection settings.")
        segmenter.min_contour_area = int(area)
        res = segmenter.predict_image(image, threshold=confidence)

        overlay = res["overlay"]
        mask = res["binary_mask"]
        defect_area_pct = float(res["defect_area_pct"])
        defect_count = res["defect_count"]
        latency = float(res["latency_ms"])
        if (
            not isinstance(overlay, np.ndarray)
            or overlay.shape != image.shape
            or overlay.dtype != np.uint8
            or not isinstance(mask, np.ndarray)
            or mask.shape != image.shape[:2]
            or mask.dtype != np.uint8
            or not bool(np.all((mask == 0) | (mask == 255)))
            or type(defect_count) is not int
            or defect_count < 0
            or not math.isfinite(defect_area_pct)
            or not 0.0 <= defect_area_pct <= 100.0
            or not math.isfinite(latency)
            or latency < 0.0
        ):
            raise ValueError("Invalid inspection result.")
        defect_pixels = int(np.count_nonzero(mask))
        measured_coverage = defect_pixels / mask.size * 100.0
        if (
            not math.isclose(defect_area_pct, measured_coverage, rel_tol=0.0, abs_tol=1e-6)
            or (defect_count == 0) != (defect_pixels == 0)
            or defect_count > defect_pixels
        ):
            raise ValueError("Inspection result counters do not match the mask.")

        # Preserve the existing prototype QA rule. Per-request contour
        # ownership and coverage-policy consistency are separate work.
        if defect_area_pct > max_coverage or defect_count > 0:
            status_md = "## 🔴 **FAIL — DEFECT DETECTED**"
        else:
            status_md = "## 🟢 **PASS — SURFACE NOMINAL**"

        count_str = f"**{defect_count}** blobs"
        coverage_str = f"**{defect_area_pct:.3f}%**"
        latency_str = f"**{latency:.1f} ms**"
        return overlay, mask, status_md, count_str, coverage_str, latency_str
    except Exception:
        # Any invalid setting, malformed output, or inference error clears
        # the previously displayed prediction instead of producing a verdict.
        logger.warning("Defect inspection failed; no result is available.")
        return None, None, INSPECTION_UNAVAILABLE_STATUS, "—", "—", "—"

def _empty_snapshot(status: str) -> Tuple[Any, ...]:
    """Every unavailable presentation has no old image, metric, or result."""
    return (
        None, None, None, status,
        "#### Regions\n—", "#### Mask coverage\n—",
        "#### Run time\n—", "No analyzed submission.",
    )


def inspect_snapshot(image: Optional[np.ndarray], threshold: float, min_area: int) -> Tuple[Any, ...]:
    """Present one explicit submitted image and immutable settings; not a QA verdict.

    The result panel represents the last completed submission, not the live input.
    It deliberately includes a copy of that input, even if the user changes the
    upload or sliders while the analysis is in flight.
    """
    if segmenter is None:
        return _empty_snapshot(MODEL_UNAVAILABLE_STATUS)
    if image is None:
        return _empty_snapshot("### Add an image to analyze")
    try:
        if (
            not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or not image.shape[0] or not image.shape[1] or image.dtype != np.uint8
        ):
            return _empty_snapshot("### Invalid image. Choose an RGB image.")
        validation_error = validate_image_input(image)
        if validation_error is not None:
            return _empty_snapshot(f"### Invalid image: {validation_error}")
        confidence, area = float(threshold), float(min_area)
        if (
            not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0
            or not math.isfinite(area) or not area.is_integer() or area < 0.0
        ):
            return _empty_snapshot("### Invalid analysis settings.")
        submitted = image.copy()
        # Keep an independent view of the exact submitted source. The legacy
        # engine's fourth argument is retained for API compatibility only;
        # its prototype PASS/FAIL output is intentionally not shown here.
        overlay, mask, _, count, coverage, latency = inspect_surface(
            submitted.copy(), confidence, int(area), 0.50
        )
        if overlay is None or mask is None:
            return _empty_snapshot(INSPECTION_UNAVAILABLE_STATUS)
        status = (
            "### Predicted regions retained"
            if bool(np.any(mask)) else "### No regions retained at these settings"
        )
        details = (
            f"**Submitted image:** {submitted.shape[1]} × {submitted.shape[0]} px  \n"
            f"**Probability cutoff:** {confidence:.2f} · **Minimum contour area:** {int(area)} px²"
        )
        return (
            submitted, overlay, mask, status,
            f"#### Regions\n{count.removesuffix(' blobs')}", f"#### Mask coverage\n{coverage}",
            f"#### Run time\n{latency}", details,
        )
    except Exception:
        # Never preserve an older result beside a failed or invalid submission.
        return _empty_snapshot(INSPECTION_UNAVAILABLE_STATUS)


# -------------------------------------------------------------------------
# Gradio UI Construction
# -------------------------------------------------------------------------
demo_samples = create_sample_surface_images()

with gr.Blocks(title="Surface Inspection | U-Net Research Demo", analytics_enabled=False) as demo:
    gr.Markdown(
        "# Surface inspection\n"
        "Local U-Net research prototype for metallic surface images. "
        "Predictions are not certified quality, safety, or acceptance decisions."
    )
    if segmenter is None:
        gr.Markdown(
            "**Model unavailable.** Add a trusted, compatible local checkpoint "
            "to the documented checkpoints directory and restart. Analysis is disabled."
        )
    else:
        gr.Markdown(
            "**Local model loaded.** Readable checkpoint; calibration and real-world accuracy "
            "are not established by loading it."
        )

    with gr.Row():
        with gr.Column(scale=4, min_width=280):
            gr.Markdown("## 1. Prepare an image")
            input_image = gr.Image(
                type="numpy", image_mode="RGB", label="Surface image (upload or paste)",
                sources=["upload", "clipboard"], height=280,
            )
            gr.Markdown("Decoded RGB image: up to 4096 px on either side and 10 MiB in memory.")
            with gr.Accordion("Analysis settings", open=False):
                threshold_slider = gr.Slider(
                    minimum=0.10, maximum=0.90, value=0.50, step=0.05,
                    label="Defect probability cutoff",
                    info="Lower values may retain more predicted pixels; not a calibrated confidence guarantee.",
                )
                min_area_slider = gr.Slider(
                    minimum=5, maximum=100, value=15, step=5,
                    label="Minimum contour area (px²)",
                    info="Small predicted regions are filtered out.",
                )
            inspect_btn = gr.Button(
                "Analyze image", variant="primary", size="lg",
                interactive=segmenter is not None,
            )
            gr.Examples(
                examples=[[p, 0.50, 15] for p in demo_samples],
                inputs=[input_image, threshold_slider, min_area_slider],
                label="Synthetic example textures — not benchmark or verified labels",
                cache_examples=False,
                run_on_click=False,
                visible_columns=[0],
                example_labels=["Scratch texture", "Pitted texture", "Plain texture"],
            )
            gr.Markdown(
                "Selecting a texture loads the image and resets the settings to "
                "0.50 cutoff and 15 px². It does not analyze the image."
            )

        with gr.Column(scale=7, min_width=280):
            gr.Markdown(
                "## 2. Review last analyzed submission\n"
                "The result belongs only to the image and settings shown here. "
                "Editing the upload or sliders does not update these results until you analyze again."
            )
            status_box = gr.Markdown(
                "### Add an image to analyze" if segmenter is not None else MODEL_UNAVAILABLE_STATUS
            )
            snapshot_details = gr.Markdown("No analyzed submission.")
            with gr.Row():
                out_defect_count = gr.Markdown("#### Regions\n—", scale=1, min_width=104)
                out_defect_coverage = gr.Markdown("#### Mask coverage\n—", scale=1, min_width=104)
                out_latency = gr.Markdown("#### Run time\n—", scale=1, min_width=104)
            # Missing engines cannot populate results until a restart. Keep all
            # output labels and placeholders visible, but make empty panels compact.
            result_height = 160 if segmenter is None else 280
            with gr.Row():
                submitted_image = gr.Image(type="numpy", label="Analyzed source image", interactive=False, height=result_height)
                annotated_overlay = gr.Image(type="numpy", label="Predicted region overlay", interactive=False, height=result_height)
            with gr.Accordion("Binary prediction mask", open=False):
                binary_mask_output = gr.Image(
                    type="numpy", label="Binary mask (0 = background, 255 = retained region)",
                    image_mode="L", interactive=False, height=result_height,
                )
            gr.Markdown(
                "Regions are retained predictions; run time is processing time. "
                "Pixel coverage describes the retained image mask, not calibrated physical defect area. "
                "No retained regions does not establish that a surface is defect-free."
            )

    # One explicit queued event; uploading, changing settings, or selecting a
    # synthetic example never invokes a model. The result snapshot is bound
    # to the submitted event payload rather than the current input widgets.
    inspect_btn.click(
        fn=inspect_snapshot,
        inputs=[input_image, threshold_slider, min_area_slider],
        outputs=[submitted_image, annotated_overlay, binary_mask_output, status_box,
                 out_defect_count, out_defect_coverage, out_latency, snapshot_details],
        concurrency_limit=1, trigger_mode="once",
    )


if __name__ == "__main__":
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    raw_auth = os.environ.get("GRADIO_AUTH", "").strip()
    auth = tuple(raw_auth.split(":", 1)) if ":" in raw_auth else None
    if server_name == "0.0.0.0" and auth is None:
        logger.warning(
            "Gradio is bound to 0.0.0.0 without GRADIO_AUTH configured. "
            "Set GRADIO_AUTH='user:pass' for non-local deployments."
        )
    demo.launch(
        server_name=server_name,
        server_port=7860,
        share=False,
        show_error=False,
        auth=auth,
    )
