import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol
from uuid import UUID, uuid4

from app.core.errors import UploadTooLargeError

_CHUNK = 1 << 20


@dataclass(frozen=True)
class Artifact:
    """Where a client can fetch a stored file: a local path the API streams, or a (presigned) URL."""

    path: Path | None = None
    url: str | None = None


class Storage(Protocol):
    """Uploads and per-job artifacts. References (`ref`) are opaque strings stored on the job row."""

    def save_upload(self, stream: BinaryIO, filename: str, max_bytes: int) -> tuple[str, str]: ...

    def import_file(self, src: Path) -> tuple[str, str]: ...

    def local_input(self, ref: str) -> Path:
        """A local path to the input video for ffmpeg, downloading it first if needed."""
        ...

    def work_dir(self, input_sha: str) -> Path: ...

    def publish(self, src: Path, job_id: UUID) -> str: ...

    def locate(self, ref: str) -> Artifact: ...


class LocalStorage:
    """Uploads and per-job artifacts on a shared volume. The API writes uploads; workers write artifacts."""

    def __init__(self, root: Path) -> None:
        self._root = root
        (root / "uploads").mkdir(parents=True, exist_ok=True)
        (root / "jobs").mkdir(parents=True, exist_ok=True)

    def save_upload(self, stream: BinaryIO, filename: str, max_bytes: int) -> tuple[str, str]:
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
        return str(final), sha

    def import_file(self, src: Path) -> tuple[str, str]:
        with src.open("rb") as fh:
            return self.save_upload(fh, src.name, max_bytes=1 << 62)

    def local_input(self, ref: str) -> Path:
        return Path(ref)

    def work_dir(self, input_sha: str) -> Path:
        # Keyed by input, not job id: a second job on the same file reuses every cached stage.
        path = self._root / "jobs" / input_sha[:32]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def output_dir(self, job_id: UUID) -> Path:
        path = self._root / "jobs" / "out" / str(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def publish(self, src: Path, job_id: UUID) -> str:
        dst = self.output_dir(job_id) / src.name
        shutil.copyfile(src, dst)
        return str(dst)

    def locate(self, ref: str) -> Artifact:
        return Artifact(path=Path(ref))


class S3Storage:
    """Object storage (S3 or MinIO) for uploads and outputs, so API and workers can run on different hosts.

    Uploads are hashed on the way to a local cache, then put to `uploads/<sha256>.<ext>` (skipped when the
    object exists: re-uploads dedupe across hosts too). Workers fetch the input once into their cache; stage
    caches stay on the worker's disk. Outputs go to `jobs/<job_id>/`, and clients get presigned URLs signed
    for the public endpoint, so a browser can play the reel straight from the object store with range requests.
    """

    def __init__(self, client: Any, presigner: Any, bucket: str, cache_root: Path, url_ttl_s: int = 3600) -> None:
        self._s3 = client
        self._presigner = presigner
        self._bucket = bucket
        self._cache = LocalStorage(cache_root)
        self._ttl = url_ttl_s
        if not self._exists_bucket():
            self._s3.create_bucket(Bucket=bucket)

    def _exists_bucket(self) -> bool:
        try:
            self._s3.head_bucket(Bucket=self._bucket)
            return True
        except Exception:
            return False

    def _exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception:
            return False

    def _ref(self, key: str) -> str:
        return f"s3://{self._bucket}/{key}"

    def _key(self, ref: str) -> str:
        prefix = f"s3://{self._bucket}/"
        if not ref.startswith(prefix):
            raise ValueError(f"not an object in bucket {self._bucket}: {ref}")
        return ref[len(prefix) :]

    def save_upload(self, stream: BinaryIO, filename: str, max_bytes: int) -> tuple[str, str]:
        local, sha = self._cache.save_upload(stream, filename, max_bytes)
        key = f"uploads/{Path(local).name}"
        if not self._exists(key):
            self._s3.upload_file(local, self._bucket, key)
        return self._ref(key), sha

    def import_file(self, src: Path) -> tuple[str, str]:
        with src.open("rb") as fh:
            return self.save_upload(fh, src.name, max_bytes=1 << 62)

    def local_input(self, ref: str) -> Path:
        key = self._key(ref)
        path = self._cache.work_dir("inputs") / Path(key).name
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            self._s3.download_file(self._bucket, key, str(tmp))
            tmp.replace(path)
        return path

    def work_dir(self, input_sha: str) -> Path:
        return self._cache.work_dir(input_sha)

    def publish(self, src: Path, job_id: UUID) -> str:
        key = f"jobs/{job_id}/{src.name}"
        self._s3.upload_file(str(src), self._bucket, key)
        return self._ref(key)

    def locate(self, ref: str) -> Artifact:
        url = self._presigner.generate_presigned_url(
            "get_object", Params={"Bucket": self._bucket, "Key": self._key(ref)}, ExpiresIn=self._ttl
        )
        return Artifact(url=str(url))
