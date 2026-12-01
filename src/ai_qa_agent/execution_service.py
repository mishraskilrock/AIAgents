"""Run predefined test cases and persist structured execution results."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ai_qa_agent.agents.failure_analysis_agent import FailureAnalysisAgent
from ai_qa_agent.config import Settings
from ai_qa_agent.engines.api.api_executor import ApiExecutor
from ai_qa_agent.engines.playwright.playwright_executor import PlaywrightExecutor
from ai_qa_agent.llm.model_factory import JsonLanguageModel
from ai_qa_agent.self_healing.locator_recovery import LocatorRecovery
from ai_qa_agent.test_requests import ApprovalStatus, TestCase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TestResult:
    """Structured outcome of one test case."""

    name: str
    test_type: str
    status: str
    duration_seconds: float
    error: str | None = None
    screenshot: str | None = None
    test_case_id: str | None = None
    original_status: str | None = None
    healing_status: str | None = None
    original_failure_screenshot: str | None = None
    healing_attempts: list[dict[str, Any]] = field(default_factory=list)
    failure_category: str | None = None


class ExecutionService:
    """Dispatch test cases to deterministic engines and save results."""

    def __init__(
        self,
        settings: Settings,
        recovery_model_factory: Callable[[Settings], JsonLanguageModel] | None = None,
    ) -> None:
        self.settings = settings
        locator_recovery = (
            LocatorRecovery(
                settings,
                model_factory=recovery_model_factory,
            )
            if settings.self_healing_enabled
            else None
        )
        self._engines = {
            "ui": PlaywrightExecutor(
                base_url=settings.base_url,
                headless=settings.headless,
                timeout_seconds=settings.timeout_seconds,
                browser_type=settings.browser_type,
                locator_recovery=locator_recovery,
            ),
            "api": ApiExecutor(
                base_url=settings.base_url,
                timeout_seconds=settings.timeout_seconds,
            ),
        }

    def execute(
        self,
        test_cases: list[TestCase],
        output_path: str | Path | None = None,
        approval_required: bool | None = None,
        *,
        run_id: str | None = None,
        persist_results: bool = True,
    ) -> dict[str, object]:
        """Execute eligible tests and persist results; skip cases awaiting approval."""
        require_approval = (
            self.settings.require_test_approval
            if approval_required is None
            else approval_required
        )
        started_at = datetime.now(timezone.utc).isoformat()
        artifact_directory = (
            self.settings.report_directory / run_id
            if run_id
            else self.settings.report_directory
        )
        results: list[TestResult] = []
        log_events: list[dict[str, object]] = []
        for index, test_case in enumerate(test_cases, start=1):
            started = time.perf_counter()
            approval_status = getattr(
                test_case.approval_status,
                "value",
                test_case.approval_status,
            )
            screenshot_path = (
                artifact_directory
                / "screenshots"
                / f"{index:03d}_{_safe_filename(test_case.name)}.png"
                if test_case.test_type == "ui"
                else None
            )
            if test_case.automation_feasibility == "manual":
                result = TestResult(
                    name=test_case.name,
                    test_type=test_case.test_type,
                    status="skipped",
                    duration_seconds=round(time.perf_counter() - started, 6),
                    error="Test case is marked as manual and cannot be auto-executed.",
                    test_case_id=test_case.test_case_id,
                )
                logger.info("Manual test case not executed: %s", test_case.name)
            elif (
                require_approval
                and approval_status != ApprovalStatus.APPROVED.value
            ):
                result = TestResult(
                    name=test_case.name,
                    test_type=test_case.test_type,
                    status="skipped",
                    duration_seconds=round(time.perf_counter() - started, 6),
                    error=(
                        f"Execution requires approval; current status is "
                        f"'{approval_status}'."
                    ),
                    test_case_id=test_case.test_case_id,
                )
                logger.info("Test not executed pending approval: %s", test_case.name)
            else:
                try:
                    screenshot = (
                        str(screenshot_path)
                        if screenshot_path is not None
                        else None
                    )
                    if test_case.test_type == "ui":
                        execution_metadata = self._engines["ui"].execute(
                            test_case,
                            screenshot,
                            run_id=run_id,
                        )
                    else:
                        execution_metadata = self._engines["api"].execute(
                            test_case,
                            screenshot,
                        )
                except Exception as exc:
                    error = str(exc)
                    metadata = _execution_metadata(exc)
                    screenshot = (
                        str(screenshot_path)
                        if screenshot_path is not None and screenshot_path.is_file()
                        else None
                    )
                    result = TestResult(
                        name=test_case.name,
                        test_type=test_case.test_type,
                        status="failed",
                        duration_seconds=round(time.perf_counter() - started, 6),
                        error=error,
                        screenshot=screenshot,
                        test_case_id=test_case.test_case_id,
                        original_status=metadata.get("original_status"),
                        healing_status=metadata.get("healing_status"),
                        original_failure_screenshot=metadata.get(
                            "original_failure_screenshot"
                        ),
                        healing_attempts=metadata.get("healing_attempts", []),
                        failure_category=FailureAnalysisAgent().classify(exc).value,
                    )
                    logger.error(
                        "Test failed: %s (%s)", test_case.name, test_case.test_type
                    )
                else:
                    result = TestResult(
                        name=test_case.name,
                        test_type=test_case.test_type,
                        status="passed",
                        duration_seconds=round(time.perf_counter() - started, 6),
                        test_case_id=test_case.test_case_id,
                        original_status=(
                            execution_metadata.get("original_status")
                            if isinstance(execution_metadata, dict)
                            else None
                        ),
                        healing_status=(
                            execution_metadata.get("healing_status")
                            if isinstance(execution_metadata, dict)
                            else None
                        ),
                        original_failure_screenshot=(
                            execution_metadata.get("original_failure_screenshot")
                            if isinstance(execution_metadata, dict)
                            else None
                        ),
                        healing_attempts=(
                            execution_metadata.get("healing_attempts", [])
                            if isinstance(execution_metadata, dict)
                            else []
                        ),
                        failure_category=(
                            execution_metadata.get("failure_category")
                            if isinstance(execution_metadata, dict)
                            else None
                        ),
                    )
                    logger.info("Test passed: %s (%s)", test_case.name, test_case.test_type)
            results.append(result)
            log_events.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": "test_completed",
                    "test_name": result.name,
                    "test_type": result.test_type,
                    "status": result.status,
                    "duration_seconds": result.duration_seconds,
                    "test_case_id": result.test_case_id,
                    "failure_category": result.failure_category,
                }
            )

        summary = {
            "total": len(results),
            "passed": sum(result.status == "passed" for result in results),
            "failed": sum(result.status == "failed" for result in results),
        }
        if require_approval or any(result.status == "skipped" for result in results):
            summary["skipped"] = sum(
                result.status == "skipped" for result in results
            )
        report: dict[str, object] = {
            "started_at": started_at,
            "summary": summary,
            "results": [asdict(result) for result in results],
        }
        destination = Path(output_path) if output_path is not None else self.settings.report_directory / "results.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.settings.report_directory.mkdir(parents=True, exist_ok=True)
        try:
            if persist_results:
                destination.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            log_path = artifact_directory / "execution.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in log_events),
                encoding="utf-8",
            )
        except OSError as exc:
            raise OSError(
                f"Unable to write execution results or logs under "
                f"'{destination.parent}'."
            ) from exc
        return report


def _safe_filename(name: str) -> str:
    normalized = "".join(
        character.lower() if character.isalnum() else "_"
        for character in name
    ).strip("_")
    return normalized or "ui_test"


def _execution_metadata(error: BaseException) -> dict[str, Any]:
    metadata = getattr(error, "metadata", {})
    return metadata if isinstance(metadata, dict) else {}
