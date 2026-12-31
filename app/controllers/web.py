from importlib.resources import files
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(tags=["web"])
_INDEX = Path(str(files("app") / "web" / "index.html"))


@router.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The single-page UI: upload, live SSE progress, and a chapter list that seeks the reel."""
    return FileResponse(_INDEX, media_type="text/html")
