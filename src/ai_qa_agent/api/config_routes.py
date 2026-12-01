"""Read-only project and environment configuration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from ai_qa_agent.api.dependencies import get_project_registry
from ai_qa_agent.api.models import ProjectConfigResponse, ProjectSummary
from ai_qa_agent.api.project_registry import (
    ProjectRegistry,
    ProjectRegistryError,
)

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.get("", response_model=list[ProjectSummary])
def list_projects(
    registry: ProjectRegistry = Depends(get_project_registry),
) -> list[ProjectSummary]:
    """List configured projects and environment identifiers."""
    return registry.list_projects()


@router.get("/{project_id}/config", response_model=ProjectConfigResponse)
def read_project_config(
    project_id: str,
    environment_id: str = Query(min_length=1, max_length=100),
    registry: ProjectRegistry = Depends(get_project_registry),
) -> ProjectConfigResponse:
    """Return selected safe settings without SMTP or other credentials."""
    try:
        return registry.read_config(project_id, environment_id)
    except ProjectRegistryError as exc:
        status_code = 404 if "not configured" in str(exc) else 422
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
