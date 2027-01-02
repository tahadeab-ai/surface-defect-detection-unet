"""Failure-atomic checkpoint publication for a single local training writer.

A completed PyTorch checkpoint replaces its prior regular destination only
after serialization, flush, fsync and close. This is not a directory-fsync
or multi-file transaction, and does not authorize concurrent/hostile writers.
"""
from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile
from typing import Any

import torch


def _regular_identity(path: Path) -> tuple[int, int, int, int, int] | None:
    """Observe an existing regular, single-link file without following links."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_ino == 0:
        raise OSError("Checkpoint path is not an identifiable single-link regular file.")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def save_checkpoint_atomic(payload: Any, destination: str | os.PathLike[str]) -> None:
    """Publish existing checkpoint payload format without truncating old bytes.

    The caller already owns and creates the output directory. A unique
    temporary file in that directory ensures the replacement is same-volume.
    The local output directory must have one cooperating writer; metadata
    checks detect ordinary replacement but are not an atomic CAS against
    concurrent or malicious path mutation. On filesystems with atomic rename,
    readers see the old or complete new file. No power-loss directory durability
    or consistency with separately written training_history.json is promised.
    The replacement is a new private temporary-file inode, not a promise to
    preserve destination ACLs, permissions, timestamps or link aliases.
    """
    target = Path(os.path.abspath(destination))
    original = _regular_identity(target)
    temporary: Path | None = None
    owned: tuple[int, int] | None = None
    published = False
    written: tuple[int, int, int, int, int] | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", prefix=".checkpoint-", suffix=".tmp",
            dir=target.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_ino == 0:
                raise OSError("Unable to establish checkpoint temporary file identity.")
            owned = (info.st_dev, info.st_ino)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            complete_handle = os.fstat(stream.fileno())
            if (not stat.S_ISREG(complete_handle.st_mode) or complete_handle.st_nlink != 1
                    or (complete_handle.st_dev, complete_handle.st_ino) != owned):
                raise OSError("Checkpoint temporary file identity changed during serialization.")
            written = (complete_handle.st_dev, complete_handle.st_ino, complete_handle.st_size,
                       complete_handle.st_mtime_ns, complete_handle.st_ctime_ns)
        # On Windows and POSIX, close the serializer's file before replacing.
        complete = _regular_identity(temporary)
        # Closing may finalize timestamps on some filesystems; retain exact
        # handle identity and extent, then reprove closed metadata immediately
        # before replacement. This is not a hostile-writer mutation fence.
        if complete is None or written is None or complete[:3] != written[:3] or complete[2] <= 0:
            raise OSError("Checkpoint temporary file changed before publication.")
        if _regular_identity(target) != original:
            raise OSError("Checkpoint destination changed before publication.")
        if _regular_identity(temporary) != complete:
            raise OSError("Checkpoint temporary file changed before replacement.")
        os.replace(temporary, target)
        published = True
    finally:
        # Do not touch the destination on failure, nor sweep other temporary
        # files. Clean only this invocation's known regular temporary entry.
        # Preserve the primary exception if inspection/cleanup is uncertain.
        if not published and temporary is not None and owned is not None:
            try:
                present = _regular_identity(temporary)
                if present is not None and present[:2] == owned:
                    temporary.unlink()
            except OSError:
                pass
