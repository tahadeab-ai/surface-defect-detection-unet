"""CPU synthetic logits and binary masks only; no checkpoints or training."""
import ast
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.metrics import FOREGROUND_METRIC_VERSION, ForegroundConfusion
from src.train import compute_batch_metrics, validate


def _batch():
    targets = torch.tensor([
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 0, 0, 0],
    ], dtype=torch.float32).reshape(3, 1, 2, 2)
    logits = torch.tensor([
        [8, -8, 8, -8],
        [8, 8, 8, -8],
        [0, -8, -8, -8],
    ], dtype=torch.float32).reshape_as(targets)
    return logits, targets


def test_integer_confusion_strict_threshold_and_exact_ratios():
    logits, targets = _batch()
    counts = ForegroundConfusion.from_logits(logits, targets)
    assert counts == ForegroundConfusion(tp=4, fp=1, fn=1, tn=6)
    assert counts.pixels == 12
    assert counts.scores() == (4 / 6, 8 / 10, 4 / 5, 4 / 5)
    assert all(type(value) is int for value in (counts.tp, counts.fp, counts.fn, counts.tn))


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_actual_validation_partition_invariant_with_unequal_final_batch(batch_size):
    logits, targets = _batch()
    loader = DataLoader([
        {"image": x, "mask": y} for x, y in zip(logits, targets)
    ], batch_size=batch_size, shuffle=False)
    model = nn.Identity()
    criterion = nn.BCEWithLogitsLoss()
    loss, *scores = validate(model, loader, criterion, torch.device("cpu"), use_amp=False)
    assert scores == [4 / 6, 8 / 10, 4 / 5, 4 / 5]
    assert loss == pytest.approx(sum(
        criterion(batch["image"], batch["mask"]).item() for batch in loader
    ) / len(loader))
    assert not model.training


def test_count_merge_order_and_background_only_extension():
    logits, targets = _batch()
    a, b, c = (ForegroundConfusion.from_logits(x.unsqueeze(0), y.unsqueeze(0))
               for x, y in zip(logits, targets))
    assert a + b + c == c + b + a == ForegroundConfusion.from_logits(logits, targets)
    assert c == ForegroundConfusion(tn=4)
    assert (a + b).scores() == (a + b + c).scores()
    assert compute_batch_metrics(logits[2:], targets[2:]) == (1.0, 1.0, 1.0, 1.0)
    assert c.scores() == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("prediction,target,expected", [
    (8.0, 1.0, ForegroundConfusion(tp=4)),
    (8.0, 0.0, ForegroundConfusion(fp=4)),
    (-8.0, 1.0, ForegroundConfusion(fn=4)),
    (-8.0, 0.0, ForegroundConfusion(tn=4)),
])
def test_all_four_binary_confusion_cells_and_zero_denominators(prediction, target, expected):
    logits = torch.full((1, 1, 2, 2), prediction)
    targets = torch.full_like(logits, target)
    result = ForegroundConfusion.from_logits(logits, targets)
    assert result == expected
    assert result.scores() == ((1.,) * 4 if expected.tp else (0.,) * 4)


def test_actual_validation_empty_loader_does_not_report_zero_or_success():
    with pytest.raises(ValueError, match="empty pixel collection"):
        validate(nn.Identity(), DataLoader([], batch_size=2), nn.BCEWithLogitsLoss(),
                 torch.device("cpu"), use_amp=False)


def test_zero_logit_boundary_and_noncontiguous_masks():
    logits, targets = _batch()
    assert ForegroundConfusion.from_logits(
        logits.transpose(2, 3), targets.transpose(2, 3)
    ) == ForegroundConfusion.from_logits(logits, targets)
    zero = torch.zeros((1, 1, 1, 1))
    assert ForegroundConfusion.from_logits(zero, torch.ones_like(zero)).fn == 1
    assert ForegroundConfusion.from_logits(zero, torch.ones_like(zero), threshold=0.49).tp == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_logits_rejected(value):
    logits, targets = _batch()
    logits[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="finite logits"):
        ForegroundConfusion.from_logits(logits, targets)


@pytest.mark.parametrize("value", [0.5, 2., -1., float("nan"), float("inf")])
def test_nonbinary_targets_rejected(value):
    logits, targets = _batch()
    targets[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="binary targets"):
        ForegroundConfusion.from_logits(logits, targets)


@pytest.mark.parametrize("value", [True, "0.5", float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_threshold_rejected(value):
    logits, targets = _batch()
    with pytest.raises(ValueError, match="Threshold"):
        ForegroundConfusion.from_logits(logits, targets, threshold=value)


@pytest.mark.parametrize("kind", ["channel", "shape", "rank", "empty", "nonfloat_logits", "complex_target"])
def test_incompatible_pixel_domains_rejected(kind):
    logits, targets = _batch()
    if kind == "channel":
        logits, targets = logits.repeat(1, 2, 1, 1), targets.repeat(1, 2, 1, 1)
    elif kind == "shape":
        targets = targets[:1]
    elif kind == "rank":
        logits, targets = logits[0], targets[0]
    elif kind == "empty":
        logits, targets = logits[:0], targets[:0]
    elif kind == "nonfloat_logits":
        logits = logits.to(torch.int64)
    else:
        targets = targets.to(torch.complex64)
    with pytest.raises(ValueError, match="matching nonempty"):
        ForegroundConfusion.from_logits(logits, targets)


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_manual_counts_rejected(value):
    with pytest.raises(ValueError, match="nonnegative integers"):
        ForegroundConfusion(tp=value)


def test_empty_counts_cannot_be_scored():
    with pytest.raises(ValueError, match="empty pixel collection"):
        ForegroundConfusion().scores()


def test_epoch_selection_and_version_wiring_source_contract():
    # Static contract, not a simulated training result. No optimizer/model run.
    source = (Path(__file__).resolve().parents[1] / "src" / "train.py").read_text(encoding="utf-8")
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    for name in ("train_one_epoch", "validate"):
        calls = [node for node in ast.walk(functions[name]) if isinstance(node, ast.Call)]
        assert any(isinstance(node.func, ast.Attribute) and node.func.attr == "from_logits" for node in calls)
        assert not any(isinstance(node.func, ast.Name) and node.func.id == "compute_batch_metrics" for node in calls)
    pipeline = functions["train_pipeline"]
    assert sum(isinstance(node, ast.Constant) and node.value == "foreground_metric_version"
               for node in ast.walk(pipeline)) == 2
    assert sum(isinstance(node, ast.Name) and node.id == "FOREGROUND_METRIC_VERSION"
               for node in ast.walk(pipeline)) == 3
    assert FOREGROUND_METRIC_VERSION == "pixel_micro_v1_strict_gt_0.5_zero_undefined"
    assert any(isinstance(node, ast.Compare) and ast.unparse(node) == "val_dice > best_val_dice"
               for node in ast.walk(pipeline))
    assert any(isinstance(node, ast.Call) and ast.unparse(node) == "scheduler.step(val_dice)"
               for node in ast.walk(pipeline))
