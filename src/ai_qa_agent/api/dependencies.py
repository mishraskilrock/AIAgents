"""FastAPI dependencies for shared API services."""

from __future__ import annotations

from fastapi import Request

from ai_qa_agent.api.project_registry import ProjectRegistry
from ai_qa_agent.api.run_manager import RunManager


def get_project_registry(request: Request) -> ProjectRegistry:
    """Return the registry associated with the current application."""
    return request.app.state.project_registry


def get_run_manager(request: Request) -> RunManager:
    """Return the run manager associated with the current application."""
    return request.app.state.run_manager
