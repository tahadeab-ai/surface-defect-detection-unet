"""Failure-atomic publication of one local training history JSON file.

This deliberately leaves checkpoint publication and metric calculation unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Any


def _regular_identity(path: Path) -> tuple[int, int, int, int, int] | None:
    """Observe an existing regular, single-link file without following links."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_ino == 0:
        raise OSError("History path is not an identifiable single-link regular file.")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def save_training_history_atomic(
    history: dict[str, Any], destination: str | os.PathLike[str]
) -> None:
    """Replace history only after strict JSON serialization, flush, fsync and close.

    Keep the existing schema and formatting for finite values. A non-finite
    value raises instead of publishing non-standard JSON or silently changing
    a metric. The caller owns the existing output directory and is its single
    cooperating writer. Same-directory replacement is atomic on filesystems
    that support it, but is not a hostile/concurrent-writer CAS, directory-fsync
    durability guarantee, or transaction with any separately saved checkpoint.
    A replacement uses its own private inode; original mode/ACL/timestamps are
    not preserved by contract. Historical files are not migrated or rewritten.
    """
    target = Path(os.path.abspath(destination))
    original = _regular_identity(target)
    temporary: Path | None = None
    owned: tuple[int, int] | None = None
    published = False
    written: tuple[int, int, int, int, int] | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".training-history-", suffix=".tmp",
            dir=target.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_ino == 0:
                raise OSError("Unable to establish history temporary file identity.")
            owned = (info.st_dev, info.st_ino)
            json.dump(history, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            complete_handle = os.fstat(stream.fileno())
            if (not stat.S_ISREG(complete_handle.st_mode) or complete_handle.st_nlink != 1
                    or (complete_handle.st_dev, complete_handle.st_ino) != owned):
                raise OSError("History temporary file identity changed during serialization.")
            written = (complete_handle.st_dev, complete_handle.st_ino, complete_handle.st_size,
                       complete_handle.st_mtime_ns, complete_handle.st_ctime_ns)
        # Close before replacement (including Windows). Reprove the closed
        # identity and extent; closing may finalize timestamps.
        complete = _regular_identity(temporary)
        if complete is None or written is None or complete[:3] != written[:3] or complete[2] <= 0:
            raise OSError("History temporary file changed before publication.")
        if _regular_identity(target) != original:
            raise OSError("History destination changed before publication.")
        if _regular_identity(temporary) != complete:
            raise OSError("History temporary file changed before replacement.")
        os.replace(temporary, target)
        published = True
    finally:
        # No destination repair, no sweeping unrelated stages. If ownership
        # or cleanup is uncertain, retain the entry and primary exception.
        if not published and temporary is not None and owned is not None:
            try:
                present = _regular_identity(temporary)
                if present is not None and present[:2] == owned:
                    temporary.unlink()
            except OSError:
                pass
