"""A machine-wide lock for heavy jobs (Whisper, VLM batches) shared with other projects on the same host.

The lock is a directory: `mkdir` is atomic on every filesystem, so whoever creates it owns it. The owner
writes `<project> <iso time>` to `<lock>/owner`. A lock already owned by this project counts as held
(an operator may take it by hand around a batch of runs), so nested use never deadlocks.
"""

import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from app.core.logging import get_logger

PROJECT = "cricket-cuts"


class HeavyLockTimeoutError(TimeoutError):
    pass


class HeavyLock:
    def __init__(self, path: Path | None, wait_s: float = 3600.0, poll_s: float = 30.0) -> None:
        self._path = path
        self._wait = wait_s
        self._poll = poll_s
        self._acquired = False
        self._log = get_logger(__name__)

    def _owned_by_us(self) -> bool:
        assert self._path is not None
        try:
            return (self._path / "owner").read_text().startswith(PROJECT)
        except OSError:
            return False

    def __enter__(self) -> "HeavyLock":
        if self._path is None:
            return self
        deadline = time.monotonic() + self._wait
        while True:
            try:
                self._path.mkdir()
            except FileExistsError:
                if self._owned_by_us():
                    return self
                if time.monotonic() > deadline:
                    raise HeavyLockTimeoutError(f"heavy-job lock {self._path} still taken") from None
                self._log.info("heavy_lock_wait", path=str(self._path))
                time.sleep(self._poll)
                continue
            (self._path / "owner").write_text(f"{PROJECT} pid={os.getpid()} {datetime.now(UTC).isoformat()}\n")
            self._acquired = True
            return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._acquired and self._path is not None:
            shutil.rmtree(self._path, ignore_errors=True)
            self._acquired = False
