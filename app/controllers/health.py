from typing import Annotated

from fastapi import APIRouter, Depends, Response
from sqlalchemy import text

from app.controllers.deps import get_container
from app.core.container import Container

router = APIRouter(tags=["health"])


@router.get("/health")
def health(response: Response, container: Annotated[Container, Depends(get_container)]) -> dict[str, str]:
    checks: dict[str, str] = {}
    if container.engine is not None:
        try:
            with container.engine.connect() as conn:
                conn.execute(text("select 1"))
            checks["postgres"] = "ok"
        except Exception as exc:
            checks["postgres"] = f"error: {type(exc).__name__}"
    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    if status != "ok":
        response.status_code = 503
    return {"status": status, **checks}
