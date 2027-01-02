"""Checkpoint publication tests with owned temp paths and tiny CPU tensors only."""
import ast
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from src import checkpoint_io, model as model_module


def _payload(epoch):
    return {
        "epoch": epoch,
        "model_state_dict": {
            "weight": torch.tensor([[float(epoch)]]),
            "bias": torch.tensor([-0.5]),
        },
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "best_val_dice": 0.75,
        "foreground_metric_version": "fixture",
        "val_iou": 0.6,
        "config": {"fixture": True},
    }


def _stage_paths(root):
    return sorted(root.glob(".checkpoint-*.tmp"))


def test_actual_cpu_checkpoint_first_save_and_replace_preserve_loader_contract(tmp_path, monkeypatch):
    target = tmp_path / "best.pth"
    checkpoint_io.save_checkpoint_atomic(_payload(1), target)
    old = target.read_bytes()
    real_save = torch.save

    def observed_save(payload, stream):
        assert target.read_bytes() == old
        assert Path(stream.name).parent == tmp_path
        real_save(payload, stream)
        assert target.read_bytes() == old

    monkeypatch.setattr(checkpoint_io.torch, "save", observed_save)
    checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert target.read_bytes() != old and not _stage_paths(tmp_path)
    result = torch.load(target, map_location="cpu", weights_only=True)
    expected = _payload(2)
    assert result.keys() == expected.keys()
    assert all(result[key] == expected[key] for key in expected if key != "model_state_dict")
    assert all(torch.equal(result["model_state_dict"][key], value)
               for key, value in expected["model_state_dict"].items())
    monkeypatch.setattr(model_module, "build_unet_model", lambda **kwargs: torch.nn.Linear(1, 1))
    loaded = model_module.load_model_checkpoint(str(target), encoder_name="standard", device="cpu")
    assert not loaded.training
    assert all(torch.equal(loaded.state_dict()[key], value)
               for key, value in expected["model_state_dict"].items())


@pytest.mark.parametrize("failure", ["serialize", "interrupt", "fsync", "close", "replace"])
def test_failure_before_replace_preserves_prior_bytes_and_only_cleans_owned_temp(
    tmp_path, monkeypatch, failure
):
    target = tmp_path / "best.pth"
    torch.save(_payload(1), target)
    old = target.read_bytes()
    other = tmp_path / ".checkpoint-unrelated.tmp"
    other.write_bytes(b"unrelated synthetic entry")
    exc = KeyboardInterrupt if failure == "interrupt" else OSError

    def fail(*args, **kwargs):
        raise exc("fixture failure")

    if failure in {"serialize", "interrupt"}:
        def partial(payload, stream):
            stream.write(b"partial")
            assert target.read_bytes() == old
            fail()
        monkeypatch.setattr(checkpoint_io.torch, "save", partial)
    elif failure == "fsync":
        monkeypatch.setattr(checkpoint_io.os, "fsync", fail)
    elif failure == "close":
        original = checkpoint_io.tempfile.NamedTemporaryFile

        @contextmanager
        def close_error(*args, **kwargs):
            with original(*args, **kwargs) as stream:
                yield stream
            fail()

        monkeypatch.setattr(checkpoint_io.tempfile, "NamedTemporaryFile", close_error)
    else:
        monkeypatch.setattr(checkpoint_io.os, "replace", fail)

    with pytest.raises(exc, match="fixture failure"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert target.read_bytes() == old
    assert other.read_bytes() == b"unrelated synthetic entry"
    assert _stage_paths(tmp_path) == [other]


def test_explicit_flush_failure_preserves_prior_bytes_before_fsync_or_replace(tmp_path, monkeypatch):
    target = tmp_path / "best.pth"
    target.write_bytes(b"prior fixture")
    other = tmp_path / ".checkpoint-unrelated.tmp"
    other.write_bytes(b"unrelated fixture")
    original = checkpoint_io.tempfile.NamedTemporaryFile
    flushes = []

    class FlushFailure:
        def __init__(self, stream):
            self.stream = stream
            self.name = stream.name

        def fileno(self):
            return self.stream.fileno()

        def write(self, data):
            return self.stream.write(data)

        def flush(self):
            flushes.append("explicit")
            raise OSError("fixture explicit flush failure")

    @contextmanager
    def wrapped(*args, **kwargs):
        with original(*args, **kwargs) as stream:
            yield FlushFailure(stream)

    def serialize(payload, stream):
        # Controlled writer succeeds without flushing, so the injected error
        # occurs at the production helper's own stream.flush() call.
        stream.write(b"complete fixture bytes")

    def unexpected(*args, **kwargs):
        pytest.fail("Failed flush must precede fsync and replacement")

    monkeypatch.setattr(checkpoint_io.tempfile, "NamedTemporaryFile", wrapped)
    monkeypatch.setattr(checkpoint_io.torch, "save", serialize)
    monkeypatch.setattr(checkpoint_io.os, "fsync", unexpected)
    monkeypatch.setattr(checkpoint_io.os, "replace", unexpected)
    with pytest.raises(OSError, match="fixture explicit flush failure"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert flushes == ["explicit"]
    assert target.read_bytes() == b"prior fixture"
    assert other.read_bytes() == b"unrelated fixture" and _stage_paths(tmp_path) == [other]


def test_empty_serializer_output_never_replaces_existing_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "best.pth"
    target.write_bytes(b"old fixture")
    monkeypatch.setattr(checkpoint_io.torch, "save", lambda payload, stream: None)
    with pytest.raises(OSError, match="temporary file changed"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert target.read_bytes() == b"old fixture"
    assert not _stage_paths(tmp_path)


def test_partial_first_save_does_not_publish_new_destination(tmp_path, monkeypatch):
    target = tmp_path / "new.pth"

    def partial(payload, stream):
        stream.write(b"partial")
        raise OSError("fixture partial")

    monkeypatch.setattr(checkpoint_io.torch, "save", partial)
    with pytest.raises(OSError, match="fixture partial"):
        checkpoint_io.save_checkpoint_atomic(_payload(1), target)
    assert not target.exists() and not _stage_paths(tmp_path)


def test_observed_destination_replacement_refuses_to_clobber_it(tmp_path, monkeypatch):
    target = tmp_path / "best.pth"
    target.write_bytes(b"original fixture")
    original = torch.save
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"new independent fixture")

    def replace_during_save(payload, stream):
        original(payload, stream)
        os.replace(replacement, target)

    monkeypatch.setattr(checkpoint_io.torch, "save", replace_during_save)
    with pytest.raises(OSError, match="destination changed"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert target.read_bytes() == b"new independent fixture"
    assert not _stage_paths(tmp_path)


def test_changed_temporary_identity_is_not_published_or_unlinked(tmp_path, monkeypatch):
    target = tmp_path / "best.pth"
    target.write_bytes(b"old")
    moved = tmp_path / "moved-fixture"
    original = checkpoint_io._regular_identity
    swapped = []

    def replace_closed_temporary(path):
        if path.name.startswith(".checkpoint-") and not swapped:
            path.rename(moved)
            path.write_bytes(b"unrelated replacement")
            swapped.append(path)
        return original(path)

    monkeypatch.setattr(checkpoint_io, "_regular_identity", replace_closed_temporary)
    with pytest.raises(OSError, match="temporary file changed"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert target.read_bytes() == b"old"
    assert len(swapped) == 1 and swapped[0].read_bytes() == b"unrelated replacement"
    assert moved.is_file() and torch.load(moved, map_location="cpu", weights_only=True)["epoch"] == 2


def test_cleanup_failure_retains_original_exception_and_unpublished_owned_stage(tmp_path, monkeypatch):
    target = tmp_path / "best.pth"
    target.write_bytes(b"old")
    old_unlink = Path.unlink

    def refuse_stage_unlink(self, *args, **kwargs):
        if self.name.startswith(".checkpoint-"):
            raise OSError("fixture cleanup failure")
        return old_unlink(self, *args, **kwargs)

    def partial(payload, stream):
        stream.write(b"partial")
        raise OSError("fixture serialization failure")

    monkeypatch.setattr(Path, "unlink", refuse_stage_unlink)
    monkeypatch.setattr(checkpoint_io.torch, "save", partial)
    with pytest.raises(OSError, match="fixture serialization failure"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert target.read_bytes() == b"old"
    assert len(_stage_paths(tmp_path)) == 1


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory"])
def test_non_single_link_regular_destination_refused_before_save(tmp_path, monkeypatch, kind):
    target = tmp_path / "best.pth"
    other = tmp_path / "other"
    other.write_bytes(b"fixture")
    if kind == "symlink":
        target.symlink_to(other)
    elif kind == "hardlink":
        os.link(other, target)
    else:
        target.mkdir()

    def unexpected(*args, **kwargs):
        pytest.fail("Unqualified destination must not dispatch serialization")

    monkeypatch.setattr(checkpoint_io.torch, "save", unexpected)
    with pytest.raises(OSError, match="single-link regular file"):
        checkpoint_io.save_checkpoint_atomic(_payload(2), target)
    assert other.read_bytes() == b"fixture" and not _stage_paths(tmp_path)
    assert target.is_symlink() if kind == "symlink" else target.exists()


def test_training_best_checkpoint_call_uses_existing_payload_then_updates_best_metric():
    path = Path(__file__).resolve().parents[1] / "src" / "train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    training = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "train_pipeline")
    blocks = [node for node in ast.walk(training) if isinstance(node, ast.If)
              and ast.unparse(node.test) == "val_dice > best_val_dice"]
    assert len(blocks) == 1
    statements = blocks[0].body
    assert len(statements) == 3 and isinstance(statements[0], ast.Expr)
    call = statements[0].value
    assert isinstance(call, ast.Call) and ast.unparse(call.func) == "save_checkpoint_atomic"
    assert len(call.args) == 2 and not call.keywords
    assert ast.unparse(call.args[1]) == "best_ckpt_path"
    assert isinstance(call.args[0], ast.Dict)
    keys = [key.value for key in call.args[0].keys]
    assert keys == ["epoch", "model_state_dict", "optimizer_state_dict", "best_val_dice",
                    "foreground_metric_version", "val_iou", "config"]
    assert ast.unparse(call.args[0].values[keys.index("best_val_dice")]) == "val_dice"
    assert ast.unparse(statements[1]) == "best_val_dice = val_dice"
    assert ast.unparse(statements[2].value.func) == "logger.info"
