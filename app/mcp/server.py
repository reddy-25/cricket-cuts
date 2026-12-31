"""MCP server: lets an assistant say "make highlights of this file" or "list the wickets".

Tools are thin controllers over `CricketCutsClient` (the HTTP API), so they work against the compose stack
or any remote deployment. Run over stdio for desktop clients, or streamable HTTP on port 8302.
"""

import argparse
from pathlib import Path
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer

from app.core.config import McpSettings
from app.mcp.client import CricketCutsClient

EventName = Literal["four", "six", "wicket", "milestone", "excitement"]


def _summary(job: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "status", "stage", "progress", "attempts", "error", "original_filename")
    return {k: job.get(k) for k in keys}


def build_server(client: CricketCutsClient, api_url: str) -> MCPServer:
    server = MCPServer(
        "cricket-cuts",
        instructions="Automatic cricket highlights. Submit a match video with make_highlights, follow it with "
        "job_status, then read chapters with list_events. Times are seconds in the source video (t) and in "
        "the highlights reel (reel_t).",
    )

    @server.tool()
    def make_highlights(path: str, wait_s: float = 0) -> dict[str, Any]:
        """Submit a match video (a file path on this machine) for highlights. Returns the job; set wait_s to
        block up to that many seconds for it to finish. Long matches take minutes, so prefer job_status."""
        video = Path(path).expanduser()
        if not video.is_file():
            raise ValueError(f"no such file: {video}")
        submitted = client.submit(video)
        job = client.wait(submitted["id"], wait_s) if wait_s > 0 else client.job(submitted["id"])
        out = _summary(job)
        if job["status"] == "succeeded":
            out["reel_url"] = f"{api_url}/jobs/{job['id']}/highlights"
            out["chapters"] = len(client.events(job["id"]))
        return out

    @server.tool()
    def job_status(job_id: str) -> dict[str, Any]:
        """Status, current stage and progress (0-1) of a highlights job."""
        return _summary(client.job(job_id))

    @server.tool()
    def list_events(job_id: str, type: EventName | None = None) -> dict[str, Any]:
        """Detected moments of a finished job, optionally one type ("wicket" lists the wickets)."""
        events = client.events(job_id, type)
        return {"job_id": job_id, "type": type, "count": len(events), "events": events}

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cricket-cuts-mcp")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    args = parser.parse_args(argv)
    settings = McpSettings()
    client = CricketCutsClient(httpx.Client(base_url=settings.api_url, timeout=600))
    server = build_server(client, settings.api_url)
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
