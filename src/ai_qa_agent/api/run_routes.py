"""Start and monitor asynchronous test executions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from ai_qa_agent.api.dependencies import get_run_manager
from ai_qa_agent.api.models import (
    ReportLocationResponse,
    RunResultsResponse,
    RunStatusResponse,
    StartRunRequest,
    StartRunResponse,
)
from ai_qa_agent.api.project_registry import ProjectRegistryError
from ai_qa_agent.api.run_manager import (
    RunManager,
    RunNotFoundError,
    RunNotReadyError,
    RunRecord,
)
from ai_qa_agent.test_requests import TestRequestError

router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.post(
    "",
    response_model=StartRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_run(
    request: StartRunRequest,
    manager: RunManager = Depends(get_run_manager),
) -> StartRunResponse:
    """Queue test cases for the selected, allowlisted configuration."""
    try:
        record = manager.submit(
            request.project_id,
            request.environment_id,
            request.test_cases,
        )
    except ProjectRegistryError as exc:
        status_code = 404 if "not configured" in str(exc) else 422
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except (TestRequestError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return StartRunResponse(
        execution_id=record.execution_id,
        status="queued",
        status_url=f"/api/runs/{record.execution_id}",
    )


@router.get("", response_model=list[RunStatusResponse])
def list_runs(
    project_id: str | None = Query(default=None, max_length=100),
    environment_id: str | None = Query(default=None, max_length=100),
    manager: RunManager = Depends(get_run_manager),
) -> list[RunStatusResponse]:
    """List current and persisted run summaries, optionally filtered."""
    try:
        records = manager.list_runs(project_id, environment_id)
    except ProjectRegistryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [_status_response(record) for record in records]


@router.get("/{execution_id}", response_model=RunStatusResponse)
def get_run_status(
    execution_id: str,
    manager: RunManager = Depends(get_run_manager),
) -> RunStatusResponse:
    """Return queued/running/completed/failed status and summary."""
    try:
        return _status_response(manager.get(execution_id))
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProjectRegistryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{execution_id}/results", response_model=RunResultsResponse)
def get_run_results(
    execution_id: str,
    manager: RunManager = Depends(get_run_manager),
) -> RunResultsResponse:
    """Return sanitized result details after the run has finished."""
    try:
        return RunResultsResponse.model_validate(manager.results(execution_id))
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ProjectRegistryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/{execution_id}/report",
    response_model=ReportLocationResponse,
)
def get_report_location(
    execution_id: str,
    manager: RunManager = Depends(get_run_manager),
) -> ReportLocationResponse:
    """Return authenticated API download routes for generated report formats."""
    try:
        record = manager.get(execution_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if record.status not in {"completed", "failed"}:
        raise HTTPException(status_code=409, detail="Reports are not ready.")
    available = record.report_paths

    def report_url(report_format: str) -> str | None:
        return (
            f"/api/runs/{execution_id}/reports/{report_format}"
            if isinstance(available.get(report_format), str)
            else None
        )

    return ReportLocationResponse(
        execution_id=execution_id,
        html_url=report_url("html"),
        json_url=report_url("json"),
        junit_url=report_url("junit"),
    )


@router.get(
    "/{execution_id}/reports/{report_format}",
    response_class=FileResponse,
)
def download_report(
    execution_id: str,
    report_format: Literal["html", "json", "junit"],
    manager: RunManager = Depends(get_run_manager),
) -> FileResponse:
    """Stream a single generated report after validating its stored path."""
    try:
        path: Path = manager.report_path(execution_id, report_format)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    media_types = {
        "html": "text/html",
        "json": "application/json",
        "junit": "application/xml",
    }
    return FileResponse(
        path,
        media_type=media_types[report_format],
        filename=path.name,
    )


def _status_response(record: RunRecord) -> RunStatusResponse:
    return RunStatusResponse.model_validate(
        record.model_dump(exclude={"report_paths", "report_directory"})
    )
