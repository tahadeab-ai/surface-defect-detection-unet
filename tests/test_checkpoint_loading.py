"""Real CPU torch checkpoint decoding with tiny synthetic tensors only.

No external model weights, dataset, training, Gradio server, or U-Net allocation.
"""
import ast
import math
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import torch

from src import model as model_module


def _no_build(**kwargs):
    pytest.fail("An invalid or missing checkpoint must not allocate an architecture")


def test_missing_checkpoint_refused_before_build(tmp_path, monkeypatch):
    monkeypatch.setattr(model_module, "build_unet_model", _no_build)
    with pytest.raises(FileNotFoundError, match="trained checkpoint"):
        model_module.load_model_checkpoint(str(tmp_path / "missing.pth"), encoder_name="standard")


def test_corrupt_checkpoint_refused_before_build(tmp_path, monkeypatch):
    path = tmp_path / "invalid.pth"
    path.write_bytes(b"not-a-pytorch-checkpoint")
    monkeypatch.setattr(model_module, "build_unet_model", _no_build)
    with pytest.raises((pickle.UnpicklingError, RuntimeError, EOFError)):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


@pytest.mark.parametrize("payload", [None, {}, {"model_state_dict": []}, {"model_state_dict": {}}])
def test_non_state_dict_payload_refused_before_build(tmp_path, monkeypatch, payload):
    path = tmp_path / "invalid.pth"
    torch.save(payload, path)
    monkeypatch.setattr(model_module, "build_unet_model", _no_build)
    with pytest.raises(ValueError, match="state dictionary"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


def test_named_encoder_without_smp_never_falls_back(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.pth"
    torch.save({"weight": torch.zeros(1, 1)}, path)
    monkeypatch.setattr(model_module, "HAS_SMP", False)
    monkeypatch.setattr(model_module, "build_unet_model", _no_build)
    with pytest.raises(ImportError, match="segmentation_models_pytorch"):
        model_module.load_model_checkpoint(str(path), encoder_name="resnet34")


def test_actual_incompatible_state_dict_is_refused_by_strict_load(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.pth"
    torch.save({"model_state_dict": {"weight": torch.ones(2, 2), "bias": torch.ones(2)}}, path)
    calls = []
    def build(**kwargs):
        calls.append(kwargs)
        return torch.nn.Linear(1, 1)
    monkeypatch.setattr(model_module, "build_unet_model", build)
    with pytest.raises(RuntimeError, match="size mismatch"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")
    assert len(calls) == 1 and calls[0]["encoder_weights"] is None


@pytest.mark.parametrize("wrapped", [False, True])
def test_actual_compatible_state_dict_loads_exact_tensors_and_eval_state(tmp_path, monkeypatch, wrapped):
    state = {"weight": torch.tensor([[1.25]]), "bias": torch.tensor([-0.5])}
    path = tmp_path / "synthetic.pth"
    torch.save({"model_state_dict": state} if wrapped else state, path)
    calls = []
    def build(**kwargs):
        calls.append(kwargs)
        return torch.nn.Linear(1, 1)
    monkeypatch.setattr(model_module, "build_unet_model", build)
    loaded = model_module.load_model_checkpoint(str(path), encoder_name="standard", device="cpu")
    assert len(calls) == 1 and calls[0]["encoder_weights"] is None
    assert not loaded.training
    assert all(torch.equal(loaded.state_dict()[key], value) for key, value in state.items())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_actual_nonfinite_checkpoint_rejected_before_build(tmp_path, monkeypatch, bad):
    path = tmp_path / "nonfinite.pth"
    torch.save({"weight": torch.tensor([[bad]]), "bias": torch.zeros(1)}, path)
    monkeypatch.setattr(model_module, "build_unet_model", _no_build)
    with pytest.raises(ValueError, match="non-finite"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


def test_actual_non_tensor_checkpoint_state_refused_before_build(tmp_path, monkeypatch):
    path = tmp_path / "invalid.pth"
    torch.save({"weight": "not a tensor"}, path)
    monkeypatch.setattr(model_module, "build_unet_model", _no_build)
    with pytest.raises(ValueError, match="unsupported model state"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


@pytest.mark.parametrize("weight", [
    torch.tensor([[1e300]], dtype=torch.float64),
    torch.tensor([[1.25]], dtype=torch.float64),
    torch.tensor([[1+2j]], dtype=torch.complex64),
    torch.tensor([[1]], dtype=torch.int64),
])
def test_actual_dtype_conversion_is_refused_before_load_or_move(tmp_path, monkeypatch, weight):
    path = tmp_path / "wrong-dtype.pth"
    torch.save({"weight": weight, "bias": torch.zeros(1)}, path)

    class NoLoadOrMove(torch.nn.Linear):
        def load_state_dict(self, *args, **kwargs):
            pytest.fail("Dtype mismatch must be rejected before load")

        def to(self, device):
            pytest.fail("Dtype mismatch must be rejected before device move")

    monkeypatch.setattr(model_module, "build_unet_model", lambda **kwargs: NoLoadOrMove(1, 1))
    with pytest.raises(RuntimeError, match="dtype mismatch"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


@pytest.mark.parametrize("extra", [False, True])
def test_actual_key_mismatch_is_refused_before_load_or_move(tmp_path, monkeypatch, extra):
    path = tmp_path / "wrong-keys.pth"
    state = {"weight": torch.zeros(1, 1)}
    if extra:
        state.update({"bias": torch.zeros(1), "unexpected": torch.ones(1)})
    torch.save(state, path)

    class NoLoadOrMove(torch.nn.Linear):
        def load_state_dict(self, *args, **kwargs):
            pytest.fail("Key mismatch must be rejected before load")

        def to(self, device):
            pytest.fail("Key mismatch must be rejected before device move")

    monkeypatch.setattr(model_module, "build_unet_model", lambda **kwargs: NoLoadOrMove(1, 1))
    with pytest.raises(RuntimeError, match="key mismatch"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


def test_actual_post_load_nonfinite_buffer_rejected_before_device_move(tmp_path, monkeypatch):
    path = tmp_path / "post-load-invalid.pth"
    torch.save({"weight": torch.zeros(1, 1), "bias": torch.zeros(1),
                "running": torch.zeros(1)}, path)

    class PoisonedAfterLoad(torch.nn.Linear):
        def __init__(self):
            super().__init__(1, 1)
            self.register_buffer("running", torch.zeros(1))
            def poison(module, incompatible):
                module.running.fill_(float("inf"))
            self.register_load_state_dict_post_hook(poison)

        def to(self, device):
            pytest.fail("Non-finite loaded buffer must be rejected before device move")

    monkeypatch.setattr(model_module, "build_unet_model", lambda **kwargs: PoisonedAfterLoad())
    with pytest.raises(ValueError, match="Loaded model contains non-finite state"):
        model_module.load_model_checkpoint(str(path), encoder_name="standard")


def test_named_factory_without_smp_never_silently_changes_architecture(monkeypatch):
    monkeypatch.setattr(model_module, "HAS_SMP", False)
    monkeypatch.setattr(model_module, "StandardUNet", _no_build)
    with pytest.raises(ImportError, match="requested encoder"):
        model_module.build_unet_model(encoder_name="resnet34", encoder_weights=None)


def test_actual_torch_decoding_stages_on_cpu_before_requested_device_move(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.pth"
    state = {"weight": torch.tensor([[1.25]]), "bias": torch.tensor([-0.5])}
    torch.save(state, path)
    decode = torch.load
    calls = []

    def observed_load(*args, **kwargs):
        calls.append(("load", kwargs.copy()))
        return decode(*args, **kwargs)

    class RecordingModel(torch.nn.Linear):
        def to(self, device):
            # Do not touch CUDA; prove the requested move follows actual strict
            # CPU decode and the exact synthetic state has been loaded.
            assert all(torch.equal(self.state_dict()[key], value) for key, value in state.items())
            calls.append(("move", device))
            return self

    monkeypatch.setattr(model_module.torch, "load", observed_load)
    monkeypatch.setattr(model_module, "build_unet_model", lambda **kwargs: RecordingModel(1, 1))
    result = model_module.load_model_checkpoint(str(path), encoder_name="standard", device="cuda:0")
    assert not result.training
    assert calls == [("load", {"map_location": "cpu", "weights_only": True}), ("move", "cuda:0")]


def _actual_predict_method():
    path = Path(__file__).resolve().parents[1] / "src" / "inference.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    future = next(n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DefectSegmenter")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "predict_image")
    # Use actual torch and NumPy. These negatives stop before real morphology
    # or U-Net execution; the resize-specific case injects a deliberately
    # invalid resize result to the real source boundary.
    module = ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[]))
    namespace = {"torch": torch, "np": np, "math": math, "time": time,
                 "no_grad": torch.no_grad, "cv2": SimpleNamespace()}
    exec(compile(module, "src/inference.py", "exec"), namespace)
    return namespace


def _fake_segmenter(logits, image_tensor=None):
    return SimpleNamespace(
        threshold=0.5, min_contour_area=15, target_size=(2, 2), device=torch.device("cpu"),
        transform=lambda image: {"image": torch.zeros(3, 2, 2) if image_tensor is None else image_tensor},
        model=lambda value: logits,
    )


@pytest.mark.parametrize("logits", [
    torch.ones(1, 2, 2, 2),
    torch.full((1, 1, 2, 2), float("nan")),
    torch.full((1, 1, 2, 2), float("inf")),
    torch.zeros((1, 1, 2, 2), dtype=torch.int64),
])
def test_actual_inference_rejects_wrong_or_nonfinite_logits(logits):
    method = _actual_predict_method()["predict_image"]
    with pytest.raises(ValueError, match="invalid defect logits"):
        method(_fake_segmenter(logits), np.zeros((2, 2, 3), dtype=np.uint8))


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -0.1, 1.1])
def test_actual_inference_rejects_invalid_threshold_before_model(threshold):
    method = _actual_predict_method()["predict_image"]
    fake = _fake_segmenter(None)
    fake.model = _no_build
    with pytest.raises(ValueError, match="threshold"):
        method(fake, np.zeros((2, 2, 3), dtype=np.uint8), threshold=threshold)


@pytest.mark.parametrize("image_tensor", [
    torch.zeros(1, 2, 2), torch.full((3, 2, 2), float("nan")),
])
def test_actual_inference_rejects_invalid_preprocessed_tensor(image_tensor):
    method = _actual_predict_method()["predict_image"]
    fake = _fake_segmenter(None, image_tensor)
    fake.model = _no_build
    with pytest.raises(ValueError, match="invalid model input"):
        method(fake, np.zeros((2, 2, 3), dtype=np.uint8))


@pytest.mark.parametrize("bad_map", [
    np.full((3, 3), np.nan), np.zeros((1, 1)), np.full((3, 3), 2.0),
])
def test_actual_inference_rejects_invalid_resized_probability_map(bad_map):
    ns = _actual_predict_method()
    ns["cv2"] = SimpleNamespace(INTER_LINEAR=1, resize=lambda *args, **kwargs: bad_map)
    with pytest.raises(ValueError, match="invalid resized defect probabilities"):
        ns["predict_image"](_fake_segmenter(torch.zeros(1, 1, 2, 2)),
                            np.zeros((3, 3, 3), dtype=np.uint8))


def _synthetic_contour_scene(transform_hook=None):
    # A small and a large disconnected region. No model/checkpoint is loaded;
    # deterministic logits are supplied to the actual method with real CPU
    # torch/NumPy/OpenCV postprocessing.
    logits = torch.full((1, 1, 24, 24), -10.0)
    logits[0, 0, 2:7, 2:7] = 10.0
    logits[0, 0, 12:21, 12:21] = 10.0

    def transform(image):
        if transform_hook is not None:
            transform_hook()
        return {"image": torch.zeros(3, 24, 24)}

    fake = SimpleNamespace(
        threshold=0.5, min_contour_area=15, target_size=(24, 24),
        device=torch.device("cpu"), transform=transform, model=lambda tensor: logits,
    )
    return fake, np.zeros((24, 24, 3), dtype=np.uint8)


def test_actual_contour_override_preserves_default_and_exact_legacy_behavior():
    from src.inference import DefectSegmenter

    fake, image = _synthetic_contour_scene()
    predict = DefectSegmenter.predict_image
    before = predict(fake, image)
    low = predict(fake, image, min_contour_area=0)
    high = predict(fake, image, min_contour_area=100)
    explicit_default = predict(fake, image, min_contour_area=15)
    after = predict(fake, image)
    assert fake.min_contour_area == 15
    assert [low["defect_count"], before["defect_count"], high["defect_count"]] == [2, 1, 0]
    assert low["defect_area_pct"] > before["defect_area_pct"] > high["defect_area_pct"] == 0
    for candidate in (explicit_default, after):
        for key in ("prob_map", "binary_mask", "overlay"):
            assert np.array_equal(before[key], candidate[key])
        for key in ("defect_count", "defect_area_pct", "status"):
            assert before[key] == candidate[key]


def test_actual_concurrent_contour_overrides_are_request_local():
    from src.inference import DefectSegmenter

    rendezvous = Barrier(2)
    fake, image = _synthetic_contour_scene(lambda: rendezvous.wait(timeout=3))
    predict = DefectSegmenter.predict_image
    with ThreadPoolExecutor(max_workers=2) as pool:
        low = pool.submit(predict, fake, image.copy(), min_contour_area=0)
        high = pool.submit(predict, fake, image.copy(), min_contour_area=100)
        low_result, high_result = low.result(timeout=5), high.result(timeout=5)
    assert low_result["defect_count"] == 2 and high_result["defect_count"] == 0
    assert fake.min_contour_area == 15


def test_actual_contour_default_is_snapshotted_before_preprocessing():
    from src.inference import DefectSegmenter

    fake, image = _synthetic_contour_scene()
    original_transform = fake.transform

    def change_during_preprocess(image):
        fake.min_contour_area = 100
        return original_transform(image)

    fake.transform = change_during_preprocess
    first = DefectSegmenter.predict_image(fake, image)
    second = DefectSegmenter.predict_image(fake, image)
    assert first["defect_count"] == 1
    assert second["defect_count"] == 0


@pytest.mark.parametrize("min_area", [float("nan"), float("inf"), -1, 1.25])
def test_actual_invalid_contour_override_refuses_before_preprocessing(min_area):
    from src.inference import DefectSegmenter

    fake, image = _synthetic_contour_scene()
    fake.transform = _no_build
    fake.model = _no_build
    with pytest.raises(ValueError, match="Minimum contour area"):
        DefectSegmenter.predict_image(fake, image, min_contour_area=min_area)
    assert fake.min_contour_area == 15
