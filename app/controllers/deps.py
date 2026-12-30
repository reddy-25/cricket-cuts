from typing import cast

from fastapi import Request

from app.core.container import Container
from app.services.jobs import JobService


def get_container(request: Request) -> Container:
    return cast(Container, request.app.state.container)


def get_job_service(request: Request) -> JobService:
    return get_container(request).job_service
