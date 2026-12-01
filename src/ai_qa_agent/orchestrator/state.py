"""Serializable shared state for the QA agent workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class WorkflowError(TypedDict):
    """A safe, stage-specific workflow error."""

    stage: str
    message: str


class QAAgentState(TypedDict, total=False):
    """JSON-compatible state passed between workflow nodes and checkpoints."""

    run_id: str
    config_path: str
    dotenv_path: str | None
    started_at: str
    finished_at: str
    status: str
    errors: list[WorkflowError]
    configuration: dict[str, Any]
    settings_snapshot: dict[str, Any]
    requirement: str
    requirement_reference: str | None
    requirement_analysis: dict[str, Any]
    test_request_path: str
    case_file_path: str
    test_cases: list[dict[str, Any]]
    approval_required: bool
    approval_request: dict[str, Any]
    approval_decision: str
    approved_test_case_ids: list[str]
    execution_results: dict[str, Any]
    failure_analysis: list[dict[str, Any]]
    report_path: str
    report_paths: dict[str, Any]
    email_sent: bool
    notification_status: str
    history_path: str
