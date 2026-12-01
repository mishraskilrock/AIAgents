"""FastAPI application and health/authentication middleware."""

from __future__ import annotations

import hmac
import ipaddress
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ai_qa_agent.api.config_routes import router as config_router
from ai_qa_agent.api.models import HealthResponse
from ai_qa_agent.api.project_registry import ProjectRegistry
from ai_qa_agent.api.run_manager import RunManager
from ai_qa_agent.api.run_routes import router as run_router

_MAX_REQUEST_BYTES = 2 * 1024 * 1024


def create_app(
    registry: ProjectRegistry | None = None,
    run_manager: RunManager | None = None,
) -> FastAPI:
    """Create an API instance with localhost access and remote bearer-key auth."""
    selected_registry = (
        registry
        or (
            run_manager.registry
            if run_manager is not None
            else ProjectRegistry(
                registry_path=os.getenv(
                    "AI_QA_AGENT_PROJECTS_CONFIG",
                    str(Path("config") / "projects.yaml"),
                )
            )
        )
    )
    selected_manager = run_manager or RunManager(selected_registry)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            selected_manager.close()

    application = FastAPI(
        title="AI QA Agent API",
        version="0.1.0",
        description="Trigger and monitor deterministic UI/API test runs.",
        lifespan=lifespan,
    )
    application.state.project_registry = selected_registry
    application.state.run_manager = selected_manager

    @application.middleware("http")
    async def enforce_request_limits_and_authentication(
        request: Request,
        call_next,
    ):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                body_size = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
            if body_size > _MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request body exceeds the 2 MiB limit."},
                )

        configured_key = os.getenv("AI_QA_AGENT_API_KEY", "")
        remote_client = not _is_loopback(
            request.client.host if request.client is not None else ""
        )
        if configured_key or remote_client:
            supplied = request.headers.get("authorization", "")
            expected = f"Bearer {configured_key}"
            if not configured_key or not hmac.compare_digest(supplied, expected):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "A valid bearer API key is required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    @application.get("/health", response_model=HealthResponse)
    @application.get("/api/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        """Return basic liveness status without exposing configuration."""
        return HealthResponse()

    application.include_router(config_router)
    application.include_router(run_router)
    return application


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.split("%", maxsplit=1)[0]).is_loopback
    except ValueError:
        return False


app = create_app()
