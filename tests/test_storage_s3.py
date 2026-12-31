import io
from pathlib import Path
from uuid import uuid4

import boto3
from moto import mock_aws

from app.services.storage import S3Storage


@mock_aws
def test_s3_storage_dedupes_uploads_and_serves_presigned_outputs(tmp_path: Path) -> None:
    s3 = boto3.client("s3", region_name="us-east-1")
    api = S3Storage(s3, s3, "cuts", tmp_path / "api")
    ref, sha = api.save_upload(io.BytesIO(b"fake video"), "match.MP4", max_bytes=1 << 20)
    assert ref == f"s3://cuts/uploads/{sha}.mp4"
    assert api.save_upload(io.BytesIO(b"fake video"), "again.mp4", max_bytes=1 << 20)[0] == ref

    worker = S3Storage(s3, s3, "cuts", tmp_path / "worker")  # another host: empty cache, fetches once
    local = worker.local_input(ref)
    assert local.read_bytes() == b"fake video" and local.is_relative_to(tmp_path / "worker")

    reel = tmp_path / "highlights.mp4"
    reel.write_bytes(b"reel")
    job_id = uuid4()
    out = worker.publish(reel, job_id)
    assert out == f"s3://cuts/jobs/{job_id}/highlights.mp4"
    url = api.locate(out).url
    assert url is not None and f"jobs/{job_id}/highlights.mp4" in url and "Signature" in url
