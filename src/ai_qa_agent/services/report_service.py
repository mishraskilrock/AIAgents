"""Build execution report documents and persist HTML, JSON, and JUnit files."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ai_qa_agent.config import Settings
from ai_qa_agent.reporting.html_report import HtmlReportGenerator
from ai_qa_agent.reporting.json_report import JsonReportGenerator
from ai_qa_agent.reporting.junit_report import JUnitReportGenerator

logger = logging.getLogger(__name__)
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_SENSITIVE_KEY = re.compile(
    r"(?:password|secret|token|api[_-]?key|auth|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ReportArtifacts:
    """Report document and generated files for one execution."""

    report: dict[str, Any]
    paths: dict[str, Path | list[Path]]


class ReportService:
    """Coordinate report data assembly and format-specific generators."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._json = JsonReportGenerator()
        self._html = HtmlReportGenerator()
        self._junit = JUnitReportGenerator()

    def generate(
        self,
        execution_results: dict[str, Any],
        test_cases: list[dict[str, Any]],
        *,
        execution_id: str,
        project: str,
        environment: str,
        status: str,
        started_at: str | None,
        ended_at: str | None,
        failure_analysis: list[Any] | None = None,
        requirement_analysis: dict[str, Any] | None = None,
        approval_decision: str | None = None,
        errors: list[dict[str, Any]] | None = None,
    ) -> ReportArtifacts:
        """Assemble sanitized report content and write all supported formats."""
        if not _SAFE_IDENTIFIER.fullmatch(execution_id) or execution_id in {".", ".."}:
            raise ValueError("execution_id contains unsupported path characters.")

        results = execution_results.get("results", [])
        if not isinstance(results, list):
            raise ValueError("Execution results must contain a 'results' list.")
        cases = [_as_mapping(case, "test case") for case in test_cases]
        results = [_as_mapping(result, "test result") for result in results]
        report_tests = self._join_test_results(cases, results, status)
        summary = self._summarize(report_tests)
        directory = self.settings.report_directory / execution_id
        run_logs_path = directory / "execution.log"
        logs_path = (
            run_logs_path
            if run_logs_path.is_file()
            else self.settings.report_directory / "execution.log"
        )
        log_entries = _read_log_entries(logs_path)

        report: dict[str, Any] = {
            "project": project,
            "environment": environment,
            "execution_id": execution_id,
            "run_id": execution_id,
            "status": status,
            "started_at": started_at,
            "ended_at": ended_at,
            "finished_at": ended_at,
            "total_duration_seconds": _total_duration(
                started_at,
                ended_at,
                report_tests,
            ),
            "summary": summary,
            "tests": report_tests,
            "failure_details": [
                test for test in report_tests if test["status"] == "failed"
            ],
            "ai_failure_analysis": failure_analysis or [],
            "logs": {
                "path": str(logs_path) if logs_path.is_file() else None,
                "entries": log_entries,
            },
            "requirement_analysis": requirement_analysis,
            "approval_decision": approval_decision,
            "execution_results": execution_results,
            "failure_analysis": failure_analysis or [],
            "errors": errors or [],
        }
        report = _sanitize(report, _sensitive_values(test_cases))

        paths: dict[str, Path | list[Path]] = {
            "json": self._json.generate(report, directory / "workflow-report.json"),
            "html": self._html.generate(report, directory / "execution-report.html"),
            "junit": self._junit.generate(report, directory / "junit-results.xml"),
            "logs": logs_path if logs_path.is_file() else [],
            "screenshots": _screenshot_paths(report_tests),
        }
        logger.info(
            "Execution reports generated",
            extra={"execution_id": execution_id, "report_directory": str(directory)},
        )
        return ReportArtifacts(report=report, paths=paths)

    def send_email(self, artifacts: ReportArtifacts) -> dict[str, Any]:
        """Send a report notification without masking execution/report results."""
        from ai_qa_agent.notifications.email_sender import EmailSender

        sender = EmailSender()
        email = self.settings.email
        if not sender.should_send(email, artifacts.report):
            return {"status": "skipped", "reason": "notification condition not met"}
        try:
            return sender.send(self.settings, artifacts.report, artifacts.paths)
        except Exception as exc:
            logger.error(
                "Execution report email failed (%s)",
                type(exc).__name__,
                extra={"execution_id": artifacts.report.get("execution_id")},
            )
            return {
                "status": "failed",
                "error": f"Email delivery failed ({type(exc).__name__}).",
            }

    def _join_test_results(
        self,
        cases: list[dict[str, Any]],
        results: list[dict[str, Any]],
        workflow_status: str,
    ) -> list[dict[str, Any]]:
        remaining = list(results)
        tests: list[dict[str, Any]] = []
        for case in cases:
            test_id = case.get("test_case_id")
            matched_index = next(
                (
                    index
                    for index, result in enumerate(remaining)
                    if test_id
                    and result.get("test_case_id") == test_id
                ),
                None,
            )
            if matched_index is None:
                matched_index = next(
                    (
                        index
                        for index, result in enumerate(remaining)
                        if result.get("name") == case.get("name")
                    ),
                    None,
                )
            result = (
                remaining.pop(matched_index)
                if matched_index is not None
                else {}
            )
            tests.append(
                {
                    "test_case_id": test_id or result.get("test_case_id"),
                    "name": result.get("name")
                    or case.get("title")
                    or case.get("name")
                    or "unnamed test",
                    "test_type": result.get("test_type") or case.get("test_type", ""),
                    "scenario_type": case.get("scenario_type"),
                    "priority": case.get("priority"),
                    "automation_feasibility": case.get("automation_feasibility"),
                    "approval_status": case.get("approval_status"),
                    "preconditions": case.get("preconditions", []),
                    "steps": case.get("steps", []),
                    "expected_results": case.get("expected_results", []),
                    "status": result.get(
                        "status",
                        "skipped"
                        if workflow_status in {"failed", "rejected"}
                        else "unknown",
                    ),
                    "duration_seconds": result.get("duration_seconds", 0),
                    "error": result.get("error"),
                    "failure_category": result.get("failure_category"),
                    "screenshot": result.get("screenshot"),
                    "original_status": result.get("original_status"),
                    "healing_status": result.get("healing_status"),
                    "original_failure_screenshot": result.get(
                        "original_failure_screenshot"
                    ),
                    "healing_attempts": result.get("healing_attempts", []),
                }
            )
        for result in remaining:
            tests.append(
                {
                    "test_case_id": result.get("test_case_id"),
                    "name": result.get("name", "unnamed test"),
                    "test_type": result.get("test_type", ""),
                    "scenario_type": None,
                    "priority": None,
                    "automation_feasibility": None,
                    "approval_status": None,
                    "preconditions": [],
                    "steps": [],
                    "expected_results": [],
                    "status": result.get("status", "unknown"),
                    "duration_seconds": result.get("duration_seconds", 0),
                    "error": result.get("error"),
                    "failure_category": result.get("failure_category"),
                    "screenshot": result.get("screenshot"),
                    "original_status": result.get("original_status"),
                    "healing_status": result.get("healing_status"),
                    "original_failure_screenshot": result.get(
                        "original_failure_screenshot"
                    ),
                    "healing_attempts": result.get("healing_attempts", []),
                }
            )
        return tests

    @staticmethod
    def _summarize(tests: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "total": len(tests),
            "passed": sum(test["status"] == "passed" for test in tests),
            "failed": sum(test["status"] == "failed" for test in tests),
            "skipped": sum(test["status"] == "skipped" for test in tests),
            "flaky": sum(
                test["status"] == "flaky"
                or test["failure_category"] == "flaky_test"
                for test in tests
            ),
            "healed": sum(
                test["healing_status"] == "recovered"
                for test in tests
            ),
        }


def _as_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Each {label} must be a mapping.")
    return value


def _total_duration(
    started_at: str | None,
    ended_at: str | None,
    tests: list[dict[str, Any]],
) -> float:
    if started_at and ended_at:
        try:
            start = datetime.fromisoformat(started_at)
            end = datetime.fromisoformat(ended_at)
            return round(max(0.0, (end - start).total_seconds()), 6)
        except ValueError:
            pass
    return round(
        sum(float(test["duration_seconds"] or 0) for test in tests),
        6,
    )


def _read_log_entries(path: Path) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise OSError(f"Unable to read execution log '{path}'.") from exc
    return lines[-200:]


def _screenshot_paths(tests: list[dict[str, Any]]) -> list[Path]:
    paths: list[Path] = []
    for test in tests:
        for key in ("screenshot", "original_failure_screenshot"):
            value = test.get(key)
            if isinstance(value, str) and value:
                path = Path(value)
                if path.is_file():
                    paths.append(path)
    return list(dict.fromkeys(paths))


def _sanitize(
    value: Any,
    secret_values: set[str] | None = None,
    key: str = "",
) -> Any:
    if secret_values is None:
        secret_values = set()
    if _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            name: _sanitize(item, secret_values, str(name))
            for name, item in value.items()
            if name != "test_data"
        }
    if isinstance(value, list):
        return [_sanitize(item, secret_values, key) for item in value]
    if isinstance(value, str):
        sanitized = value
        secrets = _environment_secrets() | secret_values
        for secret in secrets:
            sanitized = sanitized.replace(secret, "[REDACTED]")
        return sanitized
    return value


def _sensitive_values(test_cases: list[dict[str, Any]]) -> set[str]:
    secrets: set[str] = set()

    def collect(value: Any, sensitive: bool = False) -> None:
        if isinstance(value, dict):
            for name, item in value.items():
                collect(item, sensitive or bool(_SENSITIVE_KEY.search(str(name))))
        elif isinstance(value, list):
            for item in value:
                collect(item, sensitive)
        elif sensitive and isinstance(value, (str, int, float)) and str(value):
            secrets.add(str(value))

    for test_case in test_cases:
        collect(test_case)
    secrets.discard("[REDACTED]")
    return secrets


def _environment_secrets() -> set[str]:
    return {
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
    }
