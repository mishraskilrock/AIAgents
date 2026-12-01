"""Queue, execute, persist, and retrieve API-triggered test runs."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_qa_agent.api.models import TestCaseInput
from ai_qa_agent.api.project_registry import (
    ProjectRegistry,
    ProjectRegistryError,
)
from ai_qa_agent.execution_service import ExecutionService
from ai_qa_agent.services.report_service import ReportArtifacts, ReportService
from ai_qa_agent.test_requests import TestCase, TestRequestError, parse_test_cases

logger = logging.getLogger(__name__)


class RunNotFoundError(LookupError):
    """Raised when an execution ID or report artifact cannot be found."""


class RunNotReadyError(RuntimeError):
    """Raised when results or reports are requested before execution completes."""


class RunRecord(BaseModel):
    """Credential-free persisted representation of an execution lifecycle."""

    model_config = ConfigDict(extra="forbid")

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
    report_paths: dict[str, str | list[str]] = Field(default_factory=dict)
    report_directory: str


class RunManager:
    """Coordinate background execution and persisted, secret-safe run history."""

    def __init__(
        self,
        registry: ProjectRegistry,
        *,
        max_workers: int = 2,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be greater than zero.")
        self.registry = registry
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="ai-qa-run",
        )
        self._lock = threading.RLock()
        self._records: dict[str, RunRecord] = {}

    def submit(
        self,
        project_id: str,
        environment_id: str,
        test_cases: list[TestCaseInput],
    ) -> RunRecord:
        """Validate selected configuration and queue an asynchronous run."""
        settings = self.registry.load_settings(project_id, environment_id)
        request = {"tests": [case.model_dump(mode="json") for case in test_cases]}
        cases = parse_test_cases(request)
        _validate_test_targets(cases, settings.base_url)
        execution_id = uuid.uuid4().hex
        record = RunRecord(
            execution_id=execution_id,
            project_id=project_id,
            environment_id=environment_id,
            status="queued",
            submitted_at=_now(),
            report_directory=str(settings.report_directory / execution_id),
        )
        with self._lock:
            self._records[execution_id] = record
            self._persist(record)
        self._executor.submit(self._execute, execution_id, settings, cases)
        return record

    def get(self, execution_id: str) -> RunRecord:
        """Return a run from memory or persisted report history."""
        if not execution_id.isalnum() or len(execution_id) > 100:
            raise RunNotFoundError("Execution was not found.")
        with self._lock:
            record = self._records.get(execution_id)
        if record is not None:
            return record
        for record in self.list_runs():
            if record.execution_id == execution_id:
                with self._lock:
                    self._records[execution_id] = record
                return record
        raise RunNotFoundError("Execution was not found.")

    def list_runs(
        self,
        project_id: str | None = None,
        environment_id: str | None = None,
    ) -> list[RunRecord]:
        """Return newest runs, including records saved before an API restart."""
        with self._lock:
            records = dict(self._records)
        for selected_project, selected_environment in self.registry.environments():
            if project_id and selected_project != project_id:
                continue
            if environment_id and selected_environment != environment_id:
                continue
            settings = self.registry.load_settings(
                selected_project,
                selected_environment,
            )
            root = settings.report_directory
            if not root.is_dir():
                continue
            for record_path in root.glob("*/api-run.json"):
                try:
                    record = RunRecord.model_validate_json(
                        record_path.read_text(encoding="utf-8")
                    )
                except (OSError, ValidationError, ValueError):
                    logger.warning(
                        "Ignoring invalid persisted run record: %s",
                        record_path.name,
                    )
                    continue
                records.setdefault(record.execution_id, record)
        selected = [
            record
            for record in records.values()
            if (not project_id or record.project_id == project_id)
            and (not environment_id or record.environment_id == environment_id)
        ]
        return sorted(selected, key=lambda record: record.submitted_at, reverse=True)

    def report_path(self, execution_id: str, report_format: str) -> Path:
        """Return a generated report file using an allowlisted format name."""
        record = self.get(execution_id)
        if record.status not in {"completed", "failed"}:
            raise RunNotReadyError("Reports are not available until the run finishes.")
        path_value = record.report_paths.get(report_format)
        if not isinstance(path_value, str):
            raise RunNotFoundError(f"The {report_format} report is not available.")
        path = Path(path_value).resolve()
        root = Path(record.report_directory).resolve()
        if root not in path.parents or not path.is_file():
            raise RunNotFoundError(f"The {report_format} report is not available.")
        return path

    def results(self, execution_id: str) -> dict[str, Any]:
        """Read the sanitized JSON report, never the raw engine results file."""
        report_path = self.report_path(execution_id, "json")
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunNotFoundError("The execution report cannot be read.") from exc
        return {
            "execution_id": execution_id,
            "status": report.get("status", "failed"),
            "summary": report.get("summary", {}),
            "tests": report.get("tests", []),
            "failure_details": report.get("failure_details", []),
        }

    def close(self) -> None:
        """Wait for active jobs and release the worker pool."""
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _execute(
        self,
        execution_id: str,
        settings: Any,
        cases: list[TestCase],
    ) -> None:
        started_at = _now()
        self._update(
            execution_id,
            status="running",
            started_at=started_at,
        )
        try:
            run_directory = settings.report_directory / execution_id
            execution_results = ExecutionService(settings).execute(
                cases,
                output_path=run_directory / "execution-results.json",
                run_id=execution_id,
                persist_results=False,
            )
            finished_at = _now()
            serialized_cases = [_serialize_case(case) for case in cases]
            artifacts = ReportService(settings).generate(
                execution_results,
                serialized_cases,
                execution_id=execution_id,
                project=settings.application_name,
                environment=settings.environment,
                status="completed",
                started_at=execution_results.get("started_at", started_at),
                ended_at=finished_at,
            )
            paths = {
                name: (
                    [str(path) for path in value]
                    if isinstance(value, list)
                    else str(value)
                )
                for name, value in artifacts.paths.items()
            }
            notification = ReportService(settings).send_email(artifacts)
            self._update(
                execution_id,
                status="completed",
                finished_at=finished_at,
                summary=artifacts.report["summary"],
                notification_status=notification.get("status"),
                report_paths=paths,
            )
        except (ProjectRegistryError, TestRequestError, OSError, ValueError) as exc:
            self._fail(execution_id, exc, cases)
        except Exception as exc:
            logger.error(
                "API run failed (%s)",
                type(exc).__name__,
                extra={"execution_id": execution_id},
            )
            self._fail(execution_id, exc, cases)

    def _fail(
        self,
        execution_id: str,
        error: Exception,
        cases: list[TestCase],
    ) -> None:
        record = self.get(execution_id)
        self._update(
            execution_id,
            status="failed",
            started_at=record.started_at,
            finished_at=_now(),
            error=_safe_error(
                str(error),
                {"tests": [_serialize_case(case) for case in cases]},
            ),
        )

    def _update(self, execution_id: str, **updates: Any) -> None:
        with self._lock:
            record = self._records[execution_id].model_copy(update=updates)
            self._records[execution_id] = record
            self._persist(record)

    @staticmethod
    def _persist(record: RunRecord) -> None:
        directory = Path(record.report_directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "api-run.json"
        temporary_path = directory / "api-run.json.tmp"
        temporary_path.write_text(
            record.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)


def _serialize_case(test_case: TestCase) -> dict[str, Any]:
    result = asdict(test_case)
    result["approval_status"] = test_case.approval_status.value
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_error(message: str, request: dict[str, Any]) -> str:
    secrets = sorted(
        (
            value
            for name, value in os.environ.items()
            if value
            and any(
                marker in name.upper()
                for marker in (
                    "PASSWORD",
                    "TOKEN",
                    "SECRET",
                    "API_KEY",
                    "USERNAME",
                )
            )
        ),
        key=len,
        reverse=True,
    )
    for secret in secrets:
        message = message.replace(secret, "[REDACTED]")
    for secret in sorted(_sensitive_values(request), key=len, reverse=True):
        message = message.replace(secret, "[REDACTED]")
    return message[:1000]


def _sensitive_values(request: Any) -> set[str]:
    sensitive_markers = (
        "PASSWORD",
        "SECRET",
        "TOKEN",
        "API_KEY",
        "AUTH",
        "CREDENTIAL",
        "COOKIE",
    )
    values: set[str] = set()

    def collect(value: Any, sensitive: bool = False) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                selected = sensitive or any(
                    marker in str(key).upper() for marker in sensitive_markers
                )
                collect(item, selected)
        elif isinstance(value, list):
            for item in value:
                collect(item, sensitive)
        elif sensitive and isinstance(value, str) and value:
            values.add(str(value))
            values.update(
                part
                for part in value.split()
                if part.lower() not in {"bearer", "basic"}
            )

    collect(request)
    return values


def _validate_test_targets(cases: list[TestCase], base_url: str) -> None:
    """Keep submitted navigation and API requests inside the configured origin."""
    configured = urlsplit(base_url)
    configured_origin = (
        configured.scheme.lower(),
        (configured.hostname or "").lower(),
        configured.port,
    )
    for case in cases:
        for step in case.steps:
            target_value = (
                step.get("path")
                if case.test_type == "api"
                else step.get("url")
                if step.get("action") == "navigate"
                else None
            )
            if target_value is None:
                continue
            if not isinstance(target_value, str) or not target_value.strip():
                raise ValueError(
                    f"Test case '{case.name}' contains an invalid request target."
                )
            target = urlsplit(target_value)
            if case.test_type == "api":
                if target.scheme or target.netloc or target_value.startswith("//"):
                    raise ValueError(
                        f"API test '{case.name}' must use a relative path on the "
                        "configured application URL."
                    )
                continue
            if target.scheme or target.netloc:
                if target.scheme.lower() not in {"http", "https"} or (
                    target.scheme.lower(),
                    (target.hostname or "").lower(),
                    target.port,
                ) != configured_origin:
                    raise ValueError(
                        f"UI test '{case.name}' navigation must stay on the "
                        "configured application origin."
                    )
