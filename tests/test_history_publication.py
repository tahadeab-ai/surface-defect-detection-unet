"""Synthetic history publication only; no model, training, or dataset."""
import ast
from contextlib import contextmanager
import json
import os
from pathlib import Path

import pytest

from src import history_io


def _history(loss=0.25):
    return {
        "foreground_metric_version": "fixture",
        "train_loss": [loss, 0.125],
        "val_loss": [0.5, 0.25],
        "train_iou": [0.2, 0.4],
        "val_iou": [0.1, 0.3],
        "train_dice": [0.3, 0.5],
        "val_dice": [0.2, 0.4],
        "learning_rates": [1e-4, 1e-5],
    }


def _stages(root):
    return sorted(root.glob(".training-history-*.tmp"))


def test_history_first_save_and_replacement_preserve_schema_format_and_other_files(tmp_path, monkeypatch):
    target = tmp_path / "training_history.json"
    checkpoint = tmp_path / "unrelated.pth"
    checkpoint.write_bytes(b"synthetic unrelated")
    history_io.save_training_history_atomic(_history(), target)
    old = target.read_bytes()
    real_dump = json.dump
    expected = _history(0.125)
    expected["foreground_metric_version"] = "fixture عربي"

    def observed_dump(payload, stream, **kwargs):
        assert Path(stream.name).parent == tmp_path
        assert target.read_bytes() == old
        assert kwargs == {"indent": 2, "allow_nan": False}
        real_dump(payload, stream, **kwargs)
        assert target.read_bytes() == old

    monkeypatch.setattr(history_io.json, "dump", observed_dump)
    history_io.save_training_history_atomic(expected, target)
    assert target.read_text(encoding="utf-8") == json.dumps(expected, indent=2)
    assert json.loads(target.read_text(encoding="utf-8")) == expected
    assert target.read_bytes() != old and not _stages(tmp_path)
    assert checkpoint.read_bytes() == b"synthetic unrelated"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "neg-inf"])
@pytest.mark.parametrize("existing", [False, True], ids=["first", "replace"])
def test_nonfinite_nested_metric_refuses_publication_without_rewriting_previous(tmp_path, value, existing):
    target = tmp_path / "training_history.json"
    if existing:
        target.write_bytes(b"prior historical fixture")
    with pytest.raises(ValueError):
        history_io.save_training_history_atomic(_history(value), target)
    if existing:
        assert target.read_bytes() == b"prior historical fixture"
    else:
        assert not target.exists()
    assert not _stages(tmp_path)


@pytest.mark.parametrize("failure", ["serialize", "interrupt", "flush", "fsync", "close", "replace"])
def test_failure_before_replace_keeps_previous_and_only_removes_owned_stage(tmp_path, monkeypatch, failure):
    target = tmp_path / "training_history.json"
    target.write_bytes(b"prior")
    unrelated = tmp_path / ".training-history-unrelated.tmp"
    unrelated.write_bytes(b"unrelated")
    original_temp = history_io.tempfile.NamedTemporaryFile
    exc = KeyboardInterrupt if failure == "interrupt" else OSError

    def fail(*args, **kwargs):
        raise exc("fixture failure")

    def unexpected(*args, **kwargs):
        pytest.fail("No later publication stage after an earlier failure")

    if failure in {"serialize", "interrupt"}:
        def partial(payload, stream, **kwargs):
            stream.write('{"partial":')
            assert target.read_bytes() == b"prior"
            fail()
        monkeypatch.setattr(history_io.json, "dump", partial)
        monkeypatch.setattr(history_io.os, "fsync", unexpected)
        monkeypatch.setattr(history_io.os, "replace", unexpected)
    elif failure == "flush":
        class FlushFailure:
            def __init__(self, stream):
                self.stream = stream
                self.name = stream.name

            def write(self, data):
                return self.stream.write(data)

            def fileno(self):
                return self.stream.fileno()

            def flush(self):
                fail()

        @contextmanager
        def wrapped(*args, **kwargs):
            with original_temp(*args, **kwargs) as stream:
                yield FlushFailure(stream)

        monkeypatch.setattr(history_io.tempfile, "NamedTemporaryFile", wrapped)
        monkeypatch.setattr(history_io.os, "fsync", unexpected)
        monkeypatch.setattr(history_io.os, "replace", unexpected)
    elif failure == "fsync":
        monkeypatch.setattr(history_io.os, "fsync", fail)
        monkeypatch.setattr(history_io.os, "replace", unexpected)
    elif failure == "close":
        @contextmanager
        def close_error(*args, **kwargs):
            with original_temp(*args, **kwargs) as stream:
                yield stream
            fail()
        monkeypatch.setattr(history_io.tempfile, "NamedTemporaryFile", close_error)
        monkeypatch.setattr(history_io.os, "replace", unexpected)
    else:
        monkeypatch.setattr(history_io.os, "replace", fail)

    with pytest.raises(exc, match="fixture failure"):
        history_io.save_training_history_atomic(_history(), target)
    assert target.read_bytes() == b"prior"
    assert unrelated.read_bytes() == b"unrelated" and _stages(tmp_path) == [unrelated]


def test_observed_destination_replacement_is_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "training_history.json"
    target.write_bytes(b"prior")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"independent fixture")
    original = json.dump

    def changed(payload, stream, **kwargs):
        original(payload, stream, **kwargs)
        os.replace(replacement, target)

    monkeypatch.setattr(history_io.json, "dump", changed)
    with pytest.raises(OSError, match="destination changed"):
        history_io.save_training_history_atomic(_history(), target)
    assert target.read_bytes() == b"independent fixture" and not _stages(tmp_path)


def test_swapped_temporary_is_neither_published_nor_deleted(tmp_path, monkeypatch):
    target = tmp_path / "training_history.json"
    target.write_bytes(b"prior")
    moved = tmp_path / "moved-fixture"
    original = history_io._regular_identity
    swapped = []

    def changed(path):
        if path.name.startswith(".training-history-") and not swapped:
            path.rename(moved)
            path.write_bytes(b"unrelated replacement")
            swapped.append(path)
        return original(path)

    monkeypatch.setattr(history_io, "_regular_identity", changed)
    with pytest.raises(OSError, match="temporary file changed"):
        history_io.save_training_history_atomic(_history(), target)
    assert target.read_bytes() == b"prior"
    assert len(swapped) == 1 and swapped[0].read_bytes() == b"unrelated replacement"
    assert json.loads(moved.read_text(encoding="utf-8")) == _history()


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory"])
def test_nonregular_or_link_destination_denied_before_serialization(tmp_path, monkeypatch, kind):
    target = tmp_path / "training_history.json"
    other = tmp_path / "other"
    other.write_bytes(b"unrelated")
    if kind == "symlink":
        target.symlink_to(other)
    elif kind == "hardlink":
        os.link(other, target)
    else:
        target.mkdir()

    def unexpected(*args, **kwargs):
        pytest.fail("Cannot serialize with an unqualified destination")

    monkeypatch.setattr(history_io.json, "dump", unexpected)
    with pytest.raises(OSError, match="single-link regular file"):
        history_io.save_training_history_atomic(_history(), target)
    assert other.read_bytes() == b"unrelated" and not _stages(tmp_path)
    assert target.is_symlink() if kind == "symlink" else target.exists()


def test_train_pipeline_publishes_history_before_success_log_and_return():
    path = Path(__file__).resolve().parents[1] / "src" / "train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pipeline = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "train_pipeline")
    tail = pipeline.body[-4:]
    assert ast.unparse(tail[0]) == "history_path = os.path.join(ckpt_dir, 'training_history.json')"
    assert ast.unparse(tail[1]) == "save_training_history_atomic(history, history_path)"
    assert ast.unparse(tail[2].value) == "logger.info('Saved training history to %s', history_path)"
    assert ast.unparse(tail[3]) == "return history"
