"""Fail-closed inference and UI-boundary tests without heavyweight UI imports.

These tests execute the actual source functions/classes selected from the AST
and explicitly synthetic dependencies. Real checkpoint deserialization is
covered separately in test_checkpoint_loading.py.
"""
import ast
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _definitions(path, names, namespace, *, class_method=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    selected = [node for node in tree.body
                if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in names:
            # Only exercise construction, not the unrelated inference pipeline.
            node.body = [child for child in node.body
                         if isinstance(child, ast.FunctionDef) and child.name == class_method]
            selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, filename=path, mode="exec"), namespace)
    return namespace


def _inference_namespace(loader, transform):
    return _definitions(
        "src/inference.py", {"DefectSegmenter"},
        {
            "HAS_TORCH": True,
            "torch": SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: False)),
            "nn": SimpleNamespace(Module=object), "os": os,
            "Optional": Optional, "Tuple": Tuple,
            "load_model_checkpoint": loader,
            "get_validation_transforms": transform,
        },
        class_method="__init__",
    )


def _app_namespace(factory, segmenter=None):
    return _definitions(
        "app/app.py",
        {"MODEL_UNAVAILABLE_STATUS", "INSPECTION_UNAVAILABLE_STATUS",
         "initialize_segmenter", "inspect_surface"},
        {
            "DefectSegmenter": factory, "segmenter": segmenter,
            "np": np, "math": math, "Optional": Optional, "Tuple": Tuple,
            "logger": logging.getLogger("test.admission"),
            "validate_image_input": lambda image: None,
        },
    )


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected model load, initialization, or inference")


@pytest.mark.parametrize("provided", [False, True])
def test_missing_checkpoint_never_loads_or_creates_a_model(tmp_path, provided):
    ns = _inference_namespace(_unexpected, _unexpected)
    missing = str(tmp_path / "missing.pth") if provided else None
    with pytest.raises(FileNotFoundError, match="trained checkpoint"):
        ns["DefectSegmenter"](checkpoint_path=missing)


def test_checkpoint_loader_error_propagates_without_fallback(tmp_path):
    path = tmp_path / "invalid.pth"
    path.write_bytes(b"synthetic invalid checkpoint")

    def rejected(**kwargs):
        assert kwargs["checkpoint_path"] == str(path)
        raise RuntimeError("rejected")

    ns = _inference_namespace(rejected, _unexpected)
    with pytest.raises(RuntimeError, match="rejected"):
        ns["DefectSegmenter"](checkpoint_path=str(path), device="cpu")


def test_explicit_model_and_loaded_model_remain_distinct(tmp_path):
    path = tmp_path / "synthetic.marker"
    path.write_bytes(b"not real weights")
    calls = []

    class ExplicitModel:
        def to(self, device):
            calls.append(("to", device))
            return self

        def eval(self):
            calls.append(("eval",))
            return self

    explicit = ExplicitModel()

    def load(**kwargs):
        calls.append(("loader", kwargs))
        return explicit

    ns = _inference_namespace(load, lambda **kwargs: "transform")
    external = ns["DefectSegmenter"](model=explicit, device="cpu")
    assert external.model is explicit and external.transform == "transform"
    assert calls == [("to", "cpu"), ("eval",)]
    loaded = ns["DefectSegmenter"](checkpoint_path=str(path), device="cpu")
    assert loaded.model is explicit
    assert calls[-1] == ("loader", {
        "checkpoint_path": str(path), "encoder_name": "resnet34", "device": "cpu",
    })


@pytest.mark.parametrize("failure", [FileNotFoundError, RuntimeError, ValueError, ImportError, EOFError])
def test_application_rejects_failed_model_load_without_leaking_details(failure, caplog):
    def fail(**kwargs):
        raise failure("PRIVATE/raw-checkpoint-detail")
    ns = _app_namespace(fail)
    assert ns["initialize_segmenter"]("local.pth") is None
    assert "PRIVATE/raw-checkpoint-detail" not in caplog.text
    assert "model unavailable" in caplog.text.lower()


def test_unavailable_model_returns_no_masks_metrics_or_verdict():
    ns = _app_namespace(_unexpected)
    for image in (None, object()):
        result = ns["inspect_surface"](image, 0.5, 15, 0.5)
        assert result == (None, None, ns["MODEL_UNAVAILABLE_STATUS"], "—", "—", "—")
        assert "PASS" not in result[2] and "FAIL" not in result[2]


def test_inference_failure_clears_previous_outputs(caplog):
    class BrokenModel:
        def predict_image(self, *args, **kwargs):
            raise RuntimeError("PRIVATE/raw-inference-detail")

    ns = _app_namespace(_unexpected, BrokenModel())
    result = ns["inspect_surface"](np.zeros((2, 2, 3), dtype=np.uint8), 0.5, 15, 0.5)
    assert result == (None, None, ns["INSPECTION_UNAVAILABLE_STATUS"], "—", "—", "—")
    assert "PRIVATE/raw-inference-detail" not in caplog.text


def test_loaded_segmenter_retains_existing_success_path_and_no_input_clears():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    overlay = image.copy()
    mask = np.zeros((2, 2), dtype=np.uint8)
    fake = SimpleNamespace(
        predict_image=lambda image, threshold, *, min_contour_area: {
            "overlay": overlay, "binary_mask": mask,
            "defect_area_pct": 0, "defect_count": 0, "latency_ms": 2,
        }
    )
    ns = _app_namespace(_unexpected, fake)
    no_input = ns["inspect_surface"](None, 0.5, 15, 0.5)
    assert no_input[0:2] == (None, None) and no_input[3:] == ("—", "—", "—")
    result = ns["inspect_surface"](image, 0.5, 15, 0.5)
    assert result[0] is overlay and result[1] is mask
    assert "PASS" in result[2] and result[3:] == ("**0** blobs", "**0.000%**", "**2.0 ms**")


def test_initial_run_control_cannot_enable_without_model():
    tree = ast.parse((ROOT / "app/app.py").read_text(encoding="utf-8"))
    button_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == "Button"]
    assert len(button_calls) == 1
    interactive = next(kw.value for kw in button_calls[0].keywords if kw.arg == "interactive")
    expected = ast.parse("segmenter is not None", mode="eval").body
    assert ast.dump(interactive) == ast.dump(expected)


@pytest.mark.parametrize("threshold,area,coverage", [
    (float("nan"), 15, 0.5), (float("inf"), 15, 0.5), (-0.1, 15, 0.5),
    (1.1, 15, 0.5), (0.5, float("nan"), 0.5), (0.5, 0.5, 0.5),
    (0.5, 15, float("nan")), (0.5, 15, -1),
])
def test_invalid_settings_refuse_before_predict(threshold, area, coverage):
    ns = _app_namespace(_unexpected, SimpleNamespace(predict_image=_unexpected))
    result = ns["inspect_surface"](np.zeros((2, 2, 3), dtype=np.uint8), threshold, area, coverage)
    assert result == (None, None, ns["INSPECTION_UNAVAILABLE_STATUS"], "—", "—", "—")


@pytest.mark.parametrize("key,invalid", [
    ("defect_area_pct", float("nan")), ("defect_area_pct", float("inf")),
    ("defect_area_pct", -1), ("latency_ms", float("nan")),
    ("defect_count", True), ("defect_count", -1),
    ("overlay", np.zeros((1, 2, 3), dtype=np.uint8)),
    ("binary_mask", np.zeros((1, 2), dtype=np.uint8)),
    ("binary_mask", np.full((2, 2), 1, dtype=np.uint8)),
    ("binary_mask", np.full((2, 2), 255, dtype=np.uint8)),
    ("defect_area_pct", 1.0), ("defect_count", 1),
])
def test_malformed_outputs_cannot_report_pass_or_stale_metrics(key, invalid):
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    payload = {"overlay": image.copy(), "binary_mask": np.zeros((2, 2), dtype=np.uint8),
               "defect_area_pct": 0, "defect_count": 0, "latency_ms": 1}
    payload[key] = invalid
    ns = _app_namespace(_unexpected, SimpleNamespace(predict_image=lambda *args, **kwargs: payload))
    result = ns["inspect_surface"](image, 0.5, 15, 0.5)
    assert result == (None, None, ns["INSPECTION_UNAVAILABLE_STATUS"], "—", "—", "—")


@pytest.mark.parametrize("with_inputs", [False, True])
def test_benchmark_artifact_entry_cannot_create_or_overwrite_outputs(tmp_path, with_inputs):
    archived = tmp_path / "prediction_grid.png"
    archived.write_bytes(b"retained archive")
    missing_dir = tmp_path / "not-created"
    ns = _definitions("src/inference.py", {"generate_visual_artifacts"}, {})
    kwargs = {"history": {"val_dice": [0.5]}, "segmenter": object(),
              "sample_pairs": [("synthetic", "synthetic")]} if with_inputs else {}
    for directory in (tmp_path, missing_dir):
        with pytest.raises(RuntimeError, match="disabled"):
            ns["generate_visual_artifacts"](assets_dir=str(directory), **kwargs)
    assert archived.read_bytes() == b"retained archive"
    assert list(tmp_path.iterdir()) == [archived]


def test_module_entry_and_examples_do_not_claim_benchmark_generation():
    module = ast.parse((ROOT / "src/inference.py").read_text(encoding="utf-8"))
    mains = [node for node in module.body if isinstance(node, ast.If)
             and ast.dump(node.test) == ast.dump(ast.parse('__name__ == "__main__"', mode="eval").body)]
    assert len(mains) == 1
    entry = ast.Module(body=mains, type_ignores=[])
    with pytest.raises(SystemExit, match="disabled"):
        exec(compile(ast.fix_missing_locations(entry), "src/inference.py", "exec"), {"__name__": "__main__"})
    app = (ROOT / "app/app.py").read_text(encoding="utf-8")
    assert "Synthetic example textures — not benchmark or verified labels" in app
    assert "Sample Benchmark Images" not in app


@pytest.mark.parametrize("image", [
    np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2, 4), dtype=np.uint8),
    np.zeros((2, 2, 3), dtype=np.float32), np.zeros((0, 2, 3), dtype=np.uint8),
])
def test_invalid_image_shape_dtype_or_empty_refused_before_predict(image):
    ns = _app_namespace(_unexpected, SimpleNamespace(predict_image=_unexpected))
    result = ns["inspect_surface"](image, 0.5, 15, 0.5)
    assert result == (None, None, ns["INSPECTION_UNAVAILABLE_STATUS"], "—", "—", "—")


def test_concurrent_programmatic_requests_do_not_mutate_segmenter_defaults():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    rendezvous = Barrier(2)

    class Engine:
        min_contour_area = 15

        def predict_image(self, image, threshold, *, min_contour_area=None):
            # Both callbacks have entered the actual app invocation before
            # inspecting settings. Cross-request mutation cannot hide here.
            rendezvous.wait(timeout=3)
            assert self.min_contour_area == 15
            assert (threshold, min_contour_area) in {(0.35, 5), (0.75, 80)}
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            if min_contour_area == 5:
                mask[0, 0] = 255
            return {"overlay": image.copy(), "binary_mask": mask,
                    "defect_area_pct": float(np.count_nonzero(mask)) / mask.size * 100.0,
                    "defect_count": int(bool(np.any(mask))), "latency_ms": 1.0}

    engine = Engine()
    inspect = _app_namespace(_unexpected, engine)["inspect_surface"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        low = pool.submit(inspect, image.copy(), 0.35, 5, 0.50)
        high = pool.submit(inspect, image.copy(), 0.75, 80, 0.50)
        low_result = low.result(timeout=5)
        high_result = high.result(timeout=5)
    assert "FAIL" in low_result[2] and low_result[3] == "**1** blobs"
    assert "PASS" in high_result[2] and high_result[3] == "**0** blobs"
    assert engine.min_contour_area == 15


def test_failed_request_does_not_change_default_or_retry(caplog):
    class Engine:
        min_contour_area = 15

        def __init__(self):
            self.calls = []

        def predict_image(self, image, threshold, *, min_contour_area):
            self.calls.append((threshold, min_contour_area))
            raise RuntimeError("PRIVATE/request-failure")

    engine = Engine()
    ns = _app_namespace(_unexpected, engine)
    result = ns["inspect_surface"](np.zeros((4, 4, 3), dtype=np.uint8), 0.4, 70, 0.5)
    assert result == (None, None, ns["INSPECTION_UNAVAILABLE_STATUS"], "—", "—", "—")
    assert engine.calls == [(0.4, 70)]
    assert engine.min_contour_area == 15
    assert "PRIVATE/request-failure" not in caplog.text
