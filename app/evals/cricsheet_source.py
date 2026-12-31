"""Fetch one Cricsheet match by id. Cricsheet publishes matches only inside bulk zips, so the smallest
likely zips are tried first and cached; the match JSON is extracted next to them. Nothing is committed."""

import zipfile
from pathlib import Path

import httpx

from app.core.logging import get_logger

BASE = "https://cricsheet.org/downloads"
# Smallest first: recent matches, then T20 internationals, IPL, all T20s, and finally everything (~150 MB).
ZIPS = ("recently_played_30_json", "it20s_json", "ipl_json", "t20s_json", "odis_json", "all_json")


class CricsheetNotFoundError(LookupError):
    pass


def resolve(ref: str, cache_dir: Path, client: httpx.Client | None = None) -> Path:
    """`ref` is a path to a Cricsheet JSON file or a numeric match id (the number in the cricsheet.org URL)."""
    path = Path(ref)
    if path.suffix == ".json" and path.exists():
        return path
    if not ref.isdigit():
        raise CricsheetNotFoundError(f"{ref!r} is neither a JSON file nor a Cricsheet match id")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{ref}.json"
    if target.exists():
        return target
    log = get_logger(__name__)
    http = client or httpx.Client(timeout=120, follow_redirects=True)
    for name in ZIPS:
        archive = cache_dir / f"{name}.zip"
        if not archive.exists():
            log.info("cricsheet_download", zip=name)
            part = archive.with_suffix(".part")
            with http.stream("GET", f"{BASE}/{name}.zip") as resp:
                resp.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        fh.write(chunk)
            part.replace(archive)
        with zipfile.ZipFile(archive) as zf:
            if f"{ref}.json" in zf.namelist():
                target.write_bytes(zf.read(f"{ref}.json"))
                return target
    raise CricsheetNotFoundError(f"match {ref} not found in {', '.join(ZIPS)}")
