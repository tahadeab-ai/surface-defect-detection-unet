"""CPU-only deterministic preprocessing reference tests; no real data or checkpoint."""
import os

# Set before importing Albumentations (qualification also exports this variable).
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from threading import Barrier

import albumentations as A
import cv2
import numpy as np
import pytest
import torch
from albumentations.pytorch import ToTensorV2

from src import dataset, inference

_FIXED = "eval-clahe2-lab-rgb-v1"
_LEGACY = "legacy-clahe-uniform-1to2-v1"
_SIZE = (57, 93)


def _rgb(offset=0, height=143, width=197):
    y, x = np.indices((height, width), dtype=np.int32)
    return np.stack([
        (3 * x + 7 * y + offset) % 256,
        (11 * x + 2 * y + 5 * offset) % 256,
        (5 * x + 13 * y + 3 * offset) % 256,
    ], axis=-1).astype(np.uint8)


def _mask(height=143, width=197):
    y, x = np.indices((height, width))
    return ((x > width // 3) & (y % 11 < 5)).astype(np.uint8)


def _fixed_reference(size):
    return A.Compose([
        A.CLAHE(clip_limit=(2.0, 2.0), tile_grid_size=(8, 8), p=1.0),
        A.Resize(height=size[0], width=size[1], interpolation=cv2.INTER_LINEAR,
                 mask_interpolation=cv2.INTER_NEAREST, area_for_downscale=None, p=1.0),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                    max_pixel_value=255.0, p=1.0),
        ToTensorV2(p=1.0),
    ], p=1.0, strict=True, seed=123)


def test_exact_cpu_reference_dependencies():
    assert A.__version__ == "2.0.8"
    assert pytest.__version__ == "8.3.5"
    assert version("albucore") == "0.0.24"
    assert version("opencv-python-headless") == "4.10.0.84"
    assert cv2.__version__ == "4.10.0"
    assert np.__version__ == "1.26.4"
    assert torch.__version__.split("+")[0] == "2.7.1"
    assert torch.version.cuda is None
    assert os.environ["NO_ALBUMENTATIONS_UPDATE"] == "1"


def test_legacy_factory_retains_scalar_clahe_range_and_sampled_parameters():
    legacy = dataset.get_validation_transforms(_SIZE)
    assert [type(t).__name__ for t in legacy.transforms] == [
        "CLAHE", "Resize", "Normalize", "ToTensorV2",
    ]
    clahe = legacy.transforms[0]
    assert clahe.clip_limit == (1.0, 2.0) and clahe.p == 1.0
    # Seed only this test transform, not the application or global RNG.
    clahe.set_random_seed(19)
    values = [clahe.get_params()["clip_limit"] for _ in range(16)]
    assert all(1.0 <= value <= 2.0 for value in values)
    assert len(set(values)) > 1


def test_fixed_profile_matches_pinned_reference_and_binary_rectangular_mask():
    rgb, mask = _rgb(), _mask()
    source_rgb, source_mask = rgb.copy(), mask.copy()
    transform = dataset.get_fixed_evaluation_transforms(_SIZE)
    actual = transform(image=rgb, mask=mask)
    expected = _fixed_reference(_SIZE)(image=rgb, mask=mask)
    image = actual["image"]
    assert image.dtype == torch.float32 and tuple(image.shape) == (3, *_SIZE)
    assert torch.isfinite(image).all() and torch.equal(image, expected["image"])
    assert actual["mask"].dtype == torch.uint8
    assert tuple(actual["mask"].shape) == _SIZE
    assert torch.equal(actual["mask"], expected["mask"])
    nearest = cv2.resize(mask, (_SIZE[1], _SIZE[0]), interpolation=cv2.INTER_NEAREST)
    assert torch.equal(actual["mask"], torch.from_numpy(nearest))
    assert set(torch.unique(actual["mask"]).tolist()) == {0, 1}
    assert np.array_equal(rgb, source_rgb) and np.array_equal(mask, source_mask)
    assert torch.equal(transform(image=rgb)["image"], image)


def test_fixed_repeat_interleave_independent_instances_without_global_rng_mutation():
    a, b = _rgb(offset=1), _rgb(offset=17)
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    fixed = dataset.get_fixed_evaluation_transforms(_SIZE)
    first = fixed(image=a)["image"]
    second = fixed(image=b)["image"]
    again = fixed(image=a)["image"]
    independent = dataset.get_fixed_evaluation_transforms(_SIZE)
    assert torch.equal(first, again)
    assert torch.equal(second, independent(image=b)["image"])
    assert torch.equal(first, independent(image=a)["image"])
    assert not torch.equal(first, second)
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_before[0] == np_after[0]
    assert np.array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_same_fixed_callable_concurrent_interleaved_requests():
    fixed = dataset.get_fixed_evaluation_transforms(_SIZE)
    images = [_rgb(offset=1), _rgb(offset=17), _rgb(offset=31), _rgb(offset=1)]
    originals = [image.copy() for image in images]
    expected = [fixed(image=image)["image"] for image in images]
    barrier = Barrier(len(images), timeout=10)

    def apply(index):
        barrier.wait()
        # Interleave repeated calls on the same immutable callable.
        return fixed(image=images[index])["image"], fixed(image=images[(index + 1) % len(images)])["image"]

    with ThreadPoolExecutor(max_workers=len(images)) as pool:
        futures = [pool.submit(apply, index) for index in range(len(images))]
        for index, future in enumerate(futures):
            first, second = future.result(timeout=20)
            assert torch.equal(first, expected[index])
            assert torch.equal(second, expected[(index + 1) % len(images)])
    assert all(np.array_equal(image, original) for image, original in zip(images, originals))


def test_fixed_callable_pickle_roundtrip_preserves_parameters():
    fixed = dataset.get_fixed_evaluation_transforms(_SIZE)
    # Round-trip only the locally created synthetic object, never external bytes.
    restored = pickle.loads(pickle.dumps(fixed))
    rgb = _rgb()
    assert torch.equal(fixed(image=rgb)["image"], restored(image=rgb)["image"])


@pytest.mark.parametrize("origin", ["direct", "restored"])
@pytest.mark.parametrize("runtime", ["missing", "wrong_version"])
def test_fixed_callable_rechecks_runtime_before_transform_dispatch(monkeypatch, origin, runtime):
    if origin == "direct":
        fixed = dataset._FixedEvaluationTransform(_SIZE)
    else:
        # Only locally created bytes; this is not an external pickle loader.
        fixed = pickle.loads(pickle.dumps(dataset.get_fixed_evaluation_transforms(_SIZE)))

    def unexpected_compose(*args, **kwargs):
        pytest.fail("Unqualified runtime must not dispatch Compose")

    monkeypatch.setattr(dataset.A, "Compose", unexpected_compose)
    if runtime == "missing":
        monkeypatch.setattr(dataset, "HAS_ALBUMENTATIONS", False)
        expected = ImportError
    else:
        monkeypatch.setattr(dataset.A, "__version__", "2.0.7")
        expected = ValueError
    with pytest.raises(expected, match="Albumentations 2.0.8"):
        fixed(image=_rgb())


def test_fixed_factory_refuses_absent_albumentations(monkeypatch):
    monkeypatch.setattr(dataset, "HAS_ALBUMENTATIONS", False)
    with pytest.raises(ImportError, match="Albumentations 2.0.8"):
        dataset.get_fixed_evaluation_transforms(_SIZE)


def test_fixed_factory_refuses_unqualified_albumentations_version(monkeypatch):
    monkeypatch.setattr(dataset.A, "__version__", "2.0.7")
    with pytest.raises(ValueError, match="Albumentations 2.0.8"):
        dataset.get_fixed_evaluation_transforms(_SIZE)


@pytest.mark.parametrize("size", [(0, 2), (True, 2), (2,), None],
                         ids=["zero", "boolean", "wrong_length", "none"])
def test_fixed_factory_refuses_invalid_target_size(size):
    with pytest.raises(ValueError, match="two positive integers"):
        dataset.get_fixed_evaluation_transforms(size)


@pytest.mark.parametrize("kind", ["float_rgb", "grayscale", "empty_rgb",
                                 "wrong_mask_shape", "invalid_mask_values", "float_mask"])
def test_fixed_callable_rejects_incompatible_rgb_or_mask(kind):
    fixed = dataset.get_fixed_evaluation_transforms(_SIZE)
    rgb, mask = _rgb(), None
    if kind == "float_rgb":
        rgb = rgb.astype(np.float32)
    elif kind == "grayscale":
        rgb = rgb[:, :, 0]
    elif kind == "empty_rgb":
        rgb = rgb[:0]
    elif kind == "wrong_mask_shape":
        mask = _mask()[:-1]
    elif kind == "invalid_mask_values":
        mask = _mask() * 255
    elif kind == "float_mask":
        mask = _mask().astype(np.float32)
    with pytest.raises(ValueError, match="Fixed evaluation requires"):
        fixed(image=rgb, mask=mask)


class _RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, image):
        self.inputs.append(image.detach().cpu().clone())
        return torch.zeros((image.shape[0], 1, *image.shape[-2:]),
                           dtype=image.dtype, device=image.device)


def test_fixed_lossless_decoded_rgb_dataset_matches_explicit_model_input(tmp_path):
    rgb, mask = _rgb(), _mask()
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    image_file, mask_file = images / "pair.png", masks / "pair.png"
    assert cv2.imwrite(str(image_file), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(mask_file), mask * 255)
    # Scope is identical decoded RGB, not encoded-file upload/EXIF parity.
    decoded = dataset._read_rgb(str(image_file))
    assert np.array_equal(decoded, rgb)
    ds = dataset.SurfaceDefectDataset(
        [str(image_file)], [str(mask_file)],
        transform=dataset.get_fixed_evaluation_transforms(_SIZE),
    )
    item = ds[0]
    model = _RecordingModel()
    segmenter = inference.DefectSegmenter(
        model=model, device="cpu", target_size=_SIZE, preprocessing_profile=_FIXED,
    )
    assert segmenter.preprocessing_profile == _FIXED
    result = segmenter.predict_image(decoded, threshold=0.75, min_contour_area=0)
    assert len(model.inputs) == 1
    assert torch.equal(model.inputs[0][0], item["image"])
    assert result["binary_mask"].shape == rgb.shape[:2]


@pytest.mark.parametrize("profile,provide_model,checkpoint,match", [
    ("unknown", True, None, "Unknown defect preprocessing profile"),
    (None, False, None, "Unknown defect preprocessing profile"),
    (_FIXED, False, "synthetic-marker.pth", "explicitly supplied model"),
    (_FIXED, True, "synthetic-marker.pth", "explicitly supplied model"),
], ids=["unknown", "non_string", "checkpoint_only", "mixed"])
def test_invalid_or_checkpoint_fixed_profile_rejected_before_loading(
    monkeypatch, profile, provide_model, checkpoint, match,
):
    def unexpected(*args, **kwargs):
        pytest.fail("Unknown or checkpoint fixed profile reached a model/transform")
    monkeypatch.setattr(inference, "load_model_checkpoint", unexpected)
    monkeypatch.setattr(inference, "get_fixed_evaluation_transforms", unexpected)
    monkeypatch.setattr(inference, "get_validation_transforms", unexpected)
    with pytest.raises(ValueError, match=match):
        inference.DefectSegmenter(model=object() if provide_model else None,
                                  checkpoint_path=checkpoint, device="cpu",
                                  preprocessing_profile=profile)


def test_legacy_default_checkpoint_loader_and_transform_remain_single_calls(monkeypatch, tmp_path):
    marker = tmp_path / "synthetic-marker.pth"
    marker.write_bytes(b"synthetic marker, no model weights")
    model = _RecordingModel()
    calls = []
    sentinel = object()

    def load(**kwargs):
        calls.append(("load", kwargs))
        return model

    def legacy(**kwargs):
        calls.append(("legacy", kwargs))
        return sentinel

    def unexpected(*args, **kwargs):
        pytest.fail("Legacy checkpoint path must not use fixed evaluation")

    monkeypatch.setattr(inference, "load_model_checkpoint", load)
    monkeypatch.setattr(inference, "get_validation_transforms", legacy)
    monkeypatch.setattr(inference, "get_fixed_evaluation_transforms", unexpected)
    segmenter = inference.DefectSegmenter(checkpoint_path=str(marker), device="cpu", target_size=_SIZE)
    assert segmenter.preprocessing_profile == _LEGACY
    assert segmenter.model is model and segmenter.transform is sentinel
    assert calls == [
        ("load", {"checkpoint_path": str(marker), "encoder_name": "resnet34", "device": "cpu"}),
        ("legacy", {"image_size": _SIZE}),
    ]
