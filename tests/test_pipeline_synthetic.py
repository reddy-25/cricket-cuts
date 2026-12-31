"""End-to-end regression on the synthetic match: OCR, audio, fusion, cutting and the eval together."""

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import httpx
from fastapi.testclient import TestClient
from mcp_types import CallToolResult, TextContent

from app.core.config import Settings
from app.core.container import build_container
from app.evals.synthetic import evaluate_chapters, load_truth
from app.main import create_app
from app.mcp.client import CricketCutsClient
from app.mcp.server import build_server
from app.models.events import ChaptersDoc
from app.pipeline import media


def test_cli_slice_finds_every_event_and_caches_stages(synthetic_match: tuple[Path, Path], tmp_path: Path) -> None:
    video, truth = synthetic_match
    container = build_container(Settings(data_dir=tmp_path), local=True)
    job = container.job_service.submit_file(video)
    result = container.highlight_service().process(job.id)
    assert result is not None

    report = evaluate_chapters(result.chapters, load_truth(truth), tolerance_s=10)
    assert report.overall.precision == 1.0 and report.overall.recall == 1.0, report.summary()
    assert report.mean_abs_offset_s is not None and report.mean_abs_offset_s < 2.0

    assert result.highlights_path is not None
    reel = media.probe(result.highlights_path)
    assert abs(reel.duration_s - result.chapters.reel_duration_s) < 1.0
    assert result.chapters.reel_duration_s < media.probe(video).duration_s / 2

    # Resubmitting the same file reuses every cached stage.
    again = container.highlight_service().process(container.job_service.submit_file(video).id)
    assert again is not None and len(again.cached_stages) == 7


def test_api_upload_to_chapters(synthetic_match: tuple[Path, Path], tmp_path: Path) -> None:
    video, _ = synthetic_match
    container = build_container(Settings(data_dir=tmp_path), local=True)
    container.queue.handler = lambda job_id: container.highlight_service().process(job_id)  # type: ignore[attr-defined]
    with TestClient(create_app(container)) as client:
        assert client.get("/health").json()["status"] == "ok"
        with video.open("rb") as fh:
            created = client.post("/jobs", files={"file": ("match.mp4", fh, "video/mp4")})
        assert created.status_code == 202
        job_id = created.json()["id"]

        job = client.get(f"/jobs/{job_id}").json()
        assert job["status"] == "succeeded"
        wickets = client.get(f"/jobs/{job_id}/events", params={"type": "wicket"}).json()
        assert [round(w["t"]) for w in wickets] == [71, 161]
        doc = ChaptersDoc.model_validate(json.loads(client.get(f"/jobs/{job_id}/chapters").content))
        assert len(doc.chapters) == 6
        assert client.get(f"/jobs/{job_id}/highlights").headers["content-type"] == "video/mp4"
        # The web UI seeks the reel to a chapter, which needs byte-range responses.
        part = client.get(f"/jobs/{job_id}/highlights", headers={"Range": "bytes=0-99"})
        assert part.status_code == 206 and len(part.content) == 100
        assert "EventSource" in client.get("/").text
        assert client.post(f"/jobs/{job_id}/cancel").status_code == 409
        assert client.get("/jobs/00000000-0000-0000-0000-000000000000").status_code == 404


def test_mcp_tools_make_highlights_and_list_wickets(synthetic_match: tuple[Path, Path], tmp_path: Path) -> None:
    video, _ = synthetic_match
    container = build_container(Settings(data_dir=tmp_path), local=True)
    container.queue.handler = lambda job_id: container.highlight_service().process(job_id)  # type: ignore[attr-defined]
    with TestClient(create_app(container)) as http:
        server = build_server(CricketCutsClient(cast(httpx.Client, http)), "http://test")

        def call(name: str, **args: object) -> Any:
            result = asyncio.run(server.call_tool(name, args))
            assert isinstance(result, CallToolResult) and not result.is_error, result
            return json.loads("".join(c.text for c in result.content if isinstance(c, TextContent)))

        job = call("make_highlights", path=str(video))
        assert job["status"] == "succeeded" and job["chapters"] == 6
        assert call("job_status", job_id=job["id"])["progress"] == 1.0
        wickets = call("list_events", job_id=job["id"], type="wicket")
        assert [round(w["t"]) for w in wickets["events"]] == [71, 161]
