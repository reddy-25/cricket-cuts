from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.controllers import health, jobs, web
from app.core.config import Settings
from app.core.container import Container, build_container
from app.core.errors import InvalidTransitionError, NotFoundError, ScoreboardNotFoundError, UploadTooLargeError
from app.core.logging import configure_logging


def create_app(container: Container | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container is None:
            settings = Settings()
            configure_logging(settings.log_level, settings.log_json)
            app.state.container = build_container(settings)
        else:
            app.state.container = container
        yield
        engine = app.state.container.engine
        if engine is not None:
            engine.dispose()

    app = FastAPI(title="Cricket Cuts", version="0.1.0", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(jobs.router)
    app.include_router(web.router)

    errors: dict[type[Exception], int] = {
        NotFoundError: 404,
        InvalidTransitionError: 409,
        UploadTooLargeError: 413,
        ScoreboardNotFoundError: 422,
    }
    for exc_type, code in errors.items():

        def handler(_: Request, exc: Exception, code: int = code) -> JSONResponse:
            return JSONResponse(status_code=code, content={"error": type(exc).__name__, "detail": str(exc)})

        app.add_exception_handler(exc_type, handler)
    return app


app = create_app()
