"""Presentation-only tests against actual source; no model, Gradio server or data."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _presentation(segmenter, callback):
    tree = ast.parse((ROOT / "app/app.py").read_text(encoding="utf-8"))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and (
                target.id.startswith("MAX_IMAGE_") or target.id in {
                    "MODEL_UNAVAILABLE_STATUS", "INSPECTION_UNAVAILABLE_STATUS"
                }
            )
            for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {
            "validate_image_input", "_empty_snapshot", "inspect_snapshot"
        }:
            selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    namespace = {"np": np, "math": math, "segmenter": segmenter, "inspect_surface": callback}
    exec(compile(module, "app/app.py", "exec"), namespace)
    return namespace["inspect_snapshot"]


def _no_inference(*args, **kwargs):
    pytest.fail("No inference must run for unavailable, empty or invalid input")


def _image():
    return np.full((8, 12, 3), 120, dtype=np.uint8)


def _assert_empty(result):
    assert len(result) == 8
    assert result[:3] == (None, None, None)
    assert all(value.endswith("—") for value in result[4:7])
    assert result[7] == "No analyzed submission."


def test_model_unavailable_has_no_prediction_or_inference():
    result = _presentation(None, _no_inference)(_image(), 0.5, 15)
    _assert_empty(result)
    assert "MODEL UNAVAILABLE" in result[3]


def test_ready_empty_input_has_explicit_guidance_and_no_inference():
    result = _presentation(object(), _no_inference)(None, 0.5, 15)
    _assert_empty(result)
    assert "Add an image" in result[3]


@pytest.mark.parametrize("image", [
    "not RGB", np.zeros((8, 12), dtype=np.uint8),
    np.zeros((8, 12, 3), dtype=np.float32), np.zeros((0, 12, 3), dtype=np.uint8),
    np.zeros((4097, 1, 3), dtype=np.uint8), np.zeros((2048, 2048, 3), dtype=np.uint8),
])
def test_invalid_or_oversized_image_is_refused_before_snapshot_and_inference(image):
    result = _presentation(object(), _no_inference)(image, 0.5, 15)
    _assert_empty(result)
    assert "Invalid image" in result[3]


@pytest.mark.parametrize("threshold,area", [
    (float("nan"), 15), (float("inf"), 15), (-0.1, 15),
    (1.1, 15), (0.5, 1.25), (0.5, -1), (0.5, float("inf")),
])
def test_invalid_snapshot_settings_refuse_inference(threshold, area):
    result = _presentation(object(), _no_inference)(_image(), threshold, area)
    _assert_empty(result)
    assert "Invalid analysis settings" in result[3]


@pytest.mark.parametrize("retained", [False, True])
def test_model_result_is_neutral_and_bound_to_original_snapshot(retained):
    image = _image()
    original = image.copy()
    calls = []

    def callback(model_image, threshold, area, legacy_coverage):
        assert not np.shares_memory(image, model_image)
        calls.append((threshold, area, legacy_coverage))
        # A synthetic callback may mutate its own input; the submitted source
        # in the result must still retain the exact event payload.
        model_image.fill(42)
        mask = np.zeros((8, 12), dtype=np.uint8)
        if retained:
            mask[1:3, 2:5] = 255
        return (
            model_image.copy(), mask, "PASS — compatibility" if not retained else "FAIL — compatibility",
            "**1** blobs" if retained else "**0** blobs", "**6.250%**" if retained else "**0.000%**", "**8.0 ms**",
        )

    result = _presentation(object(), callback)(image, 0.45, 20)
    image.fill(99)  # simulated later widget edit after the request
    assert calls == [(0.45, 20, 0.50)]
    assert np.array_equal(result[0], original)
    assert np.all(result[1] == 42)
    assert bool(np.any(result[2])) == retained
    assert result[3] == ("### Predicted regions retained" if retained else "### No regions retained at these settings")
    assert "PASS" not in result[3] and "FAIL" not in result[3]
    assert result[4].startswith("#### Regions")
    assert result[5].startswith("#### Mask coverage")
    assert result[6].startswith("#### Run time")
    assert "12 × 8 px" in result[7] and "0.45" in result[7] and "20 px²" in result[7]


@pytest.mark.parametrize("failure", ["no-result", "exception"])
def test_failure_clears_previous_snapshot_and_hides_exception(failure):
    def callback(image, threshold, area, legacy):
        if failure == "exception":
            raise RuntimeError("private error details")
        return None, None, "private error details", "old count", "old area", "old time"
    result = _presentation(object(), callback)(_image(), 0.5, 15)
    _assert_empty(result)
    assert "INSPECTION UNAVAILABLE" in result[3]
    assert "private error" not in result[3] and "old" not in "".join(result[4:])


def test_source_has_one_explicit_event_and_no_automatic_inference():
    tree = ast.parse((ROOT / "app/app.py").read_text(encoding="utf-8"))
    events = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id in {
            "input_image", "inspect_btn", "threshold_slider", "min_area_slider"
        }
        and node.func.attr in {"click", "change", "input", "upload", "release"}
    ]
    assert len(events) == 1 and events[0].func.value.id == "inspect_btn" and events[0].func.attr == "click"
    kw = {item.arg: item.value for item in events[0].keywords}
    assert isinstance(kw["fn"], ast.Name) and kw["fn"].id == "inspect_snapshot"
    assert isinstance(kw["concurrency_limit"], ast.Constant) and kw["concurrency_limit"].value == 1
    assert isinstance(kw["trigger_mode"], ast.Constant) and kw["trigger_mode"].value == "once"
    assert [item.id for item in kw["inputs"].elts] == ["input_image", "threshold_slider", "min_area_slider"]
    assert [item.id for item in kw["outputs"].elts] == [
        "submitted_image", "annotated_overlay", "binary_mask_output", "status_box",
        "out_defect_count", "out_defect_coverage", "out_latency", "snapshot_details"
    ]
    examples = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Examples"
    ]
    assert len(examples) == 1
    args = {item.arg: item.value for item in examples[0].keywords}
    assert "fn" not in args and args["cache_examples"].value is False
    assert args["run_on_click"].value is False
    assert ast.literal_eval(args["visible_columns"]) == [0]
    assert ast.literal_eval(args["example_labels"]) == [
        "Scratch texture", "Pitted texture", "Plain texture"
    ]
    assert [item.id for item in args["inputs"].elts] == [
        "input_image", "threshold_slider", "min_area_slider"
    ]
    # The hidden settings columns still carry explicit reset values.
    example_row = args["examples"].elt
    assert isinstance(example_row, ast.List)
    assert isinstance(example_row.elts[0], ast.Name) and example_row.elts[0].id == "p"
    assert [ast.literal_eval(item) for item in example_row.elts[1:]] == [0.50, 15]


def test_source_overlay_no_longer_paints_quality_verdict_on_image():
    tree = ast.parse((ROOT / "src/inference.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DefectSegmenter")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "predict_image")
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_blend_defect_overlay")
    assert sum(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == helper.name for node in ast.walk(method)
    ) == 1
    cv2_calls = [
        node.func.attr for scope in (method, helper) for node in ast.walk(scope)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "cv2"
    ]
    assert "drawContours" in cv2_calls and "addWeighted" in cv2_calls
    assert "rectangle" not in cv2_calls and "putText" not in cv2_calls
