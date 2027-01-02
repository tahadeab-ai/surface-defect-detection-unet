"""Synthetic CPU bitwise overlay equivalence and explicit scratch bounds.

No checkpoint, dataset, model construction, or inference is used.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.inference import _blend_defect_overlay


def _baseline(image, mask):
    # Exact former full-image algorithm; independent of the new helper.
    overlay = image.copy()
    red_tint = np.zeros_like(image)
    red_tint[:, :] = (255, 30, 30)
    mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=2).astype(bool)
    alpha = 0.45
    overlay[mask_3ch] = cv2.addWeighted(
        image, 1 - alpha, red_tint, alpha, 0
    )[mask_3ch]
    return overlay


def _fixture(shape, layout, mask_kind):
    h, w = shape
    rng = np.random.default_rng(52465)
    if layout == "padded":
        image = rng.integers(0, 256, (h, w + 7, 3), dtype=np.uint8)[:, :w]
        mask = np.zeros((h, w + 11), dtype=np.uint8)[:, :w]
    elif layout == "reversed":
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)[::-1, ::-1]
        mask = np.zeros((h, w), dtype=np.uint8)[::-1, ::-1]
    elif layout == "channel_stride":
        image = rng.integers(0, 256, (h, w, 6), dtype=np.uint8)[:, :, ::2]
        mask = np.zeros((h, w * 2), dtype=np.uint8)[:, ::2]
    else:
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
    if mask_kind == "full":
        mask[:] = 1
    elif mask_kind == "random":
        mask[:] = rng.integers(0, 2, mask.shape, dtype=np.uint8)
    elif mask_kind == "boundary":
        # Cross both tile axes, including final partial tile.
        mask[254:259, 254:259] = 1
        mask[-1, -1] = 1
    elif mask_kind == "nonzero":
        # Preserve former nonzero-as-selected mask semantics.
        mask[::3, ::5] = 255
    return image, mask


@pytest.mark.parametrize("shape,layout,mask_kind", [
    ((1, 1), "contiguous", "empty"),
    ((1, 1), "contiguous", "full"),
    ((127, 255), "contiguous", "random"),
    ((256, 256), "contiguous", "full"),
    ((257, 257), "contiguous", "boundary"),
    ((519, 777), "contiguous", "empty"),
    ((519, 777), "contiguous", "full"),
    ((519, 777), "contiguous", "random"),
    ((261, 513), "padded", "boundary"),
    ((261, 513), "reversed", "random"),
    ((261, 513), "channel_stride", "nonzero"),
])
def test_bitwise_legacy_overlay_and_immutable_inputs(shape, layout, mask_kind):
    image, mask = _fixture(shape, layout, mask_kind)
    before_image, before_mask = image.copy(), mask.copy()
    expected = _baseline(image, mask)
    actual = _blend_defect_overlay(image, mask)
    assert actual.dtype == np.uint8 and actual.shape == image.shape
    assert np.array_equal(actual, expected)
    assert np.array_equal(image, before_image)
    assert np.array_equal(mask, before_mask)
    assert not np.shares_memory(actual, image)
    assert not np.shares_memory(actual, mask)


@pytest.mark.parametrize("optimized", [False, True])
def test_opencv_rounding_all_channel_byte_values_across_tiles(optimized):
    # Cover each 8-bit channel value explicitly, including boundary pixels.
    values = np.arange(256, dtype=np.uint8)
    image = np.zeros((257, 513, 3), dtype=np.uint8)
    image[:, :256, :] = values[None, :, None]
    image[:, 256:512, :] = values[::-1][None, :, None]
    image[:, -1, :] = (10, 50, 90)
    mask = np.ones(image.shape[:2], dtype=np.uint8)
    original = cv2.useOptimized()
    try:
        cv2.setUseOptimized(optimized)
        assert np.array_equal(_blend_defect_overlay(image, mask), _baseline(image, mask))
    finally:
        cv2.setUseOptimized(original)


@pytest.mark.parametrize("kind,expected_calls", [("empty", 0), ("sparse", 2), ("full", 12)])
def test_explicit_tile_scratch_dimensions_and_empty_skip(monkeypatch, kind, expected_calls):
    image, mask = _fixture((519, 777), "padded", "empty")
    if kind == "full":
        mask[:] = 1
    elif kind == "sparse":
        mask[0, 0] = mask[-1, -1] = 1
    expected = _baseline(image, mask)
    tint_sizes, blend_sizes, mask_sizes, tile_shapes = [], [], [], []
    real_empty, real_blend, real_copy = np.empty, cv2.addWeighted, np.copyto

    def empty(shape, *args, **kwargs):
        result = real_empty(shape, *args, **kwargs)
        assert len(shape) == 3 and shape[2] == 3
        assert 1 <= shape[0] <= 256 and 1 <= shape[1] <= 256
        tint_sizes.append(result.nbytes)
        return result

    def blend(tile, alpha, tint, beta, gamma):
        assert tile.shape == tint.shape
        assert tile.shape[0] <= 256 and tile.shape[1] <= 256
        assert alpha == 1 - 0.45 and beta == 0.45 and gamma == 0
        assert np.all(tint == np.array([255, 30, 30], dtype=np.uint8))
        result = real_blend(tile, alpha, tint, beta, gamma)
        tile_shapes.append(tile.shape)
        blend_sizes.append(result.nbytes)
        return result

    def copy(dst, src, **kwargs):
        where = kwargs["where"]
        assert where.dtype == bool
        assert where.shape == (*dst.shape[:2], 1)
        assert dst.shape == src.shape
        mask_sizes.append(where.nbytes)
        return real_copy(dst, src, **kwargs)

    monkeypatch.setattr(np, "empty", empty)
    monkeypatch.setattr(cv2, "addWeighted", blend)
    monkeypatch.setattr(np, "copyto", copy)
    actual = _blend_defect_overlay(image, mask)
    assert np.array_equal(actual, expected)
    assert len(tint_sizes) == len(blend_sizes) == len(mask_sizes) == expected_calls
    # Explicit Python-visible tint, blend, and Boolean mask buffers per
    # processed tile: 3 + 3 + 1 bytes/pixel. This is not process RSS or a
    # claim about internal OpenCV/NumPy allocations.
    assert all(t + b + m <= 7 * 256 * 256
               for t, b, m in zip(tint_sizes, blend_sizes, mask_sizes))
    if kind == "full":
        assert max(t + b + m for t, b, m in zip(tint_sizes, blend_sizes, mask_sizes)) == 458752
        assert tile_shapes[-1] == (7, 9, 3)
