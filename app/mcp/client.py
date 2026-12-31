import time
from pathlib import Path
from typing import Any

import httpx

TERMINAL = {"succeeded", "failed", "cancelled"}


class CricketCutsClient:
    """Typed wrapper over the HTTP API, so the MCP server holds no pipeline code and no database access."""

    def __init__(self, http: httpx.Client) -> None:
        self._http = http

    def submit(self, path: Path) -> dict[str, Any]:
        with path.open("rb") as fh:
            resp = self._http.post("/jobs", files={"file": (path.name, fh, "video/mp4")})
        resp.raise_for_status()
        return dict(resp.json())

    def job(self, job_id: str) -> dict[str, Any]:
        resp = self._http.get(f"/jobs/{job_id}")
        resp.raise_for_status()
        return dict(resp.json())

    def events(self, job_id: str, event_type: str | None = None) -> list[dict[str, Any]]:
        resp = self._http.get(f"/jobs/{job_id}/events", params={"type": event_type} if event_type else None)
        resp.raise_for_status()
        return list(resp.json())

    def wait(self, job_id: str, timeout_s: float, poll_s: float = 2.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        job = self.job(job_id)
        while job["status"] not in TERMINAL and time.monotonic() < deadline:
            time.sleep(poll_s)
            job = self.job(job_id)
        return job
