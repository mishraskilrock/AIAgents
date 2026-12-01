"""Validated API request and response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_qa_agent.test_requests import ApprovalStatus

_IDENTIFIER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"


class ApiModel(BaseModel):
    """Reject undeclared fields at the HTTP boundary."""

    model_config = ConfigDict(extra="forbid")


class TestCaseInput(ApiModel):
    """One bounded UI/API test request accepted for execution."""

    name: str = Field(min_length=1, max_length=200)
    test_type: Literal["ui", "api"]
    steps: list[dict[str, Any]] = Field(min_length=1, max_length=100)
    expected_results: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    test_data: dict[str, Any] = Field(default_factory=dict)
    test_case_id: str | None = Field(default=None, max_length=128)
    title: str | None = Field(default=None, max_length=200)
    requirement_reference: str | None = Field(default=None, max_length=200)
    preconditions: list[str] = Field(default_factory=list, max_length=50)
    scenario_type: str | None = Field(default=None, max_length=50)
    priority: str | None = Field(default=None, max_length=30)
    automation_feasibility: str | None = Field(default=None, max_length=30)
    approval_status: ApprovalStatus = ApprovalStatus.PENDING


class StartRunRequest(ApiModel):
    """Allowlisted project/environment plus test cases; never accepts a URL."""

    project_id: str = Field(pattern=_IDENTIFIER_PATTERN)
    environment_id: str = Field(pattern=_IDENTIFIER_PATTERN)
    test_cases: list[TestCaseInput] = Field(min_length=1, max_length=100)


class StartRunResponse(ApiModel):
    execution_id: str
    status: Literal["queued"]
    status_url: str


class RunStatusResponse(ApiModel):
    execution_id: str
    project_id: str
    environment_id: str
    status: Literal["queued", "running", "completed", "failed"]
    submitted_at: str
    started_at: str | None = None
    finished_at: str | None = None
    summary: dict[str, int] = Field(default_factory=dict)
    notification_status: str | None = None
    error: str | None = None


class RunResultsResponse(ApiModel):
    execution_id: str
    status: str
    summary: dict[str, int]
    tests: list[dict[str, Any]]
    failure_details: list[dict[str, Any]]


class ReportLocationResponse(ApiModel):
    execution_id: str
    html_url: str | None = None
    json_url: str | None = None
    junit_url: str | None = None


class ProjectSummary(ApiModel):
    project_id: str
    name: str
    environments: list[str]


class ProjectConfigResponse(ApiModel):
    project_id: str
    project_name: str
    environment_id: str
    application_name: str
    environment: str
    base_url: str
    browser_type: str
    headless: bool
    timeout_seconds: int
    retry_count: int
    approval_required: bool


class HealthResponse(ApiModel):
    status: Literal["ok"] = "ok"
