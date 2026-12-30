import hashlib
import shutil
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

from app.core.errors import UploadTooLargeError

_CHUNK = 1 << 20


class LocalStorage:
    """Uploads and per-job artifacts on a shared volume. The API writes uploads; workers write artifacts.

    An object store (S3/MinIO) can replace this behind the same methods once workers run on other hosts.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        (root / "uploads").mkdir(parents=True, exist_ok=True)
        (root / "jobs").mkdir(parents=True, exist_ok=True)

    def save_upload(self, stream: BinaryIO, filename: str, max_bytes: int) -> tuple[Path, str]:
        """Stream to disk while hashing; the file is named by its content hash so re-uploads dedupe."""
        suffix = Path(filename).suffix.lower()[:8] or ".mp4"
        tmp = self._root / "uploads" / f".incoming-{uuid4().hex}{suffix}"
        digest = hashlib.sha256()
        size = 0
        with tmp.open("wb") as fh:
            while chunk := stream.read(_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    fh.close()
                    tmp.unlink(missing_ok=True)
                    raise UploadTooLargeError(f"upload exceeds {max_bytes} bytes")
                digest.update(chunk)
                fh.write(chunk)
        sha = digest.hexdigest()
        final = self._root / "uploads" / f"{sha}{suffix}"
        if final.exists():
            tmp.unlink()
        else:
            tmp.replace(final)
        return final, sha

    def import_file(self, src: Path) -> tuple[Path, str]:
        with src.open("rb") as fh:
            return self.save_upload(fh, src.name, max_bytes=1 << 62)

    def work_dir(self, input_sha: str) -> Path:
        # Keyed by input, not job id: a second job on the same file reuses every cached stage.
        path = self._root / "jobs" / input_sha[:32]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def output_dir(self, job_id: UUID) -> Path:
        path = self._root / "jobs" / "out" / str(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def publish(self, src: Path, job_id: UUID) -> Path:
        dst = self.output_dir(job_id) / src.name
        shutil.copyfile(src, dst)
        return dst
