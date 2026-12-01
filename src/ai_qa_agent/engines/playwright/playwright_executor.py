"""Execute UI test cases with Playwright and capture failures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_qa_agent.agents.failure_analysis_agent import (
    FailureAnalysisAgent,
    FailureCategory,
)
from ai_qa_agent.engines.base_engine import BaseEngine, TestExecutionError
from ai_qa_agent.engines.playwright.action_executor import ActionExecutor
from ai_qa_agent.engines.playwright.assertion_engine import AssertionEngine
from ai_qa_agent.engines.playwright.browser_manager import BrowserManager
from ai_qa_agent.self_healing.locator_recovery import LocatorRecovery
from ai_qa_agent.test_requests import TestCase


class PlaywrightExecutor(BaseEngine):
    """Execute UI test steps in an isolated Chromium browser."""

    def __init__(
        self,
        base_url: str,
        headless: bool,
        timeout_seconds: int,
        browser_type: str = "chromium",
        locator_recovery: LocatorRecovery | None = None,
    ) -> None:
        self.base_url = base_url
        self.headless = headless
        self.timeout_seconds = timeout_seconds
        self.browser_type = browser_type
        self.locator_recovery = locator_recovery
        self.failure_analyzer = FailureAnalysisAgent()

    def execute(
        self,
        test_case: TestCase,
        screenshot_path: str | None = None,
        *,
        run_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Execute a UI case, screenshot failures, and always close Chromium."""
        if self.browser_type != "chromium":
            raise TestExecutionError(
                f"UI execution supports Chromium in this phase, not "
                f"'{self.browser_type}'."
            )
        healing_attempts: list[dict[str, Any]] = []
        try:
            with BrowserManager(
                headless=self.headless,
                timeout_ms=self.timeout_seconds * 1000,
            ) as browser:
                assert browser.page is not None
                actions = ActionExecutor(browser.page, self.base_url)
                try:
                    for index, step in enumerate(test_case.steps, start=1):
                        try:
                            actions.execute(step)
                        except Exception as exc:
                            recovery_metadata: dict[str, Any] = {}
                            if (
                                self.locator_recovery is not None
                                and self.failure_analyzer.classify(
                                    exc,
                                    step=step,
                                )
                                is FailureCategory.LOCATOR
                            ):
                                try:
                                    outcome = self.locator_recovery.recover(
                                        browser.page,
                                        step,
                                        exc,
                                        actions.execute,
                                        run_id=run_id,
                                        test_case_id=test_case.test_case_id,
                                        step_index=index,
                                        screenshot_path=screenshot_path,
                                    )
                                except Exception as recovery_error:
                                    recovery_metadata = {
                                        "original_status": "failed",
                                        "failure_category": FailureCategory.LOCATOR.value,
                                        "healing_status": "failed",
                                        "healing_error": (
                                            f"{type(recovery_error).__name__}: "
                                            f"{recovery_error}"
                                        ),
                                    }
                                else:
                                    healing_attempts.extend(outcome.attempts)
                                    recovery_metadata = {
                                        "original_status": "failed",
                                        "failure_category": FailureCategory.LOCATOR.value,
                                        "healing_status": (
                                            "recovered"
                                            if outcome.recovered
                                            else "not_recovered"
                                        ),
                                        "healing_attempts": healing_attempts,
                                        "original_failure_screenshot": (
                                            outcome.original_screenshot
                                        ),
                                    }
                                    if outcome.recovered:
                                        continue
                            raise TestExecutionError(
                                f"UI step {index} ({step.get('action')}) failed: {exc}",
                                metadata=recovery_metadata,
                            ) from exc
                    AssertionEngine(browser.page).assert_results(
                        test_case.expected_results
                    )
                except Exception as execution_error:
                    if screenshot_path is not None:
                        destination = Path(screenshot_path)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            browser.page.screenshot(path=str(destination), full_page=True)
                        except Exception as screenshot_error:
                            raise TestExecutionError(
                                f"{test_case.name} failed: {execution_error}; "
                                f"screenshot capture also failed: {screenshot_error}",
                                metadata=_combined_metadata(
                                    execution_error,
                                    healing_attempts,
                                ),
                            ) from execution_error
                    if isinstance(execution_error, TestExecutionError):
                        raise TestExecutionError(
                            str(execution_error),
                            metadata=_combined_metadata(
                                execution_error,
                                healing_attempts,
                            ),
                        ) from execution_error
                    raise TestExecutionError(
                        f"UI test '{test_case.name}' failed: {execution_error}",
                        metadata=_combined_metadata(
                            execution_error,
                            healing_attempts,
                        ),
                    ) from execution_error
                return {
                    "original_status": "failed" if healing_attempts else None,
                    "failure_category": (
                        FailureCategory.LOCATOR.value if healing_attempts else None
                    ),
                    "healing_status": "recovered" if healing_attempts else None,
                    "original_failure_screenshot": (
                        healing_attempts[0].get("original_screenshot")
                        if healing_attempts
                        else None
                    ),
                    "healing_attempts": healing_attempts,
                }
        except TestExecutionError:
            raise
        except Exception as exc:
            raise TestExecutionError(f"UI test '{test_case.name}' failed: {exc}") from exc


def _execution_metadata(error: BaseException) -> dict[str, Any]:
    metadata = getattr(error, "metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def _combined_metadata(
    error: BaseException,
    healing_attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    metadata = _execution_metadata(error)
    if healing_attempts:
        metadata.setdefault("original_status", "failed")
        metadata.setdefault("failure_category", FailureCategory.LOCATOR.value)
        metadata.setdefault(
            "healing_status",
            "recovered"
            if any(attempt.get("recovered") for attempt in healing_attempts)
            else "not_recovered",
        )
        metadata.setdefault(
            "original_failure_screenshot",
            healing_attempts[0].get("original_screenshot"),
        )
        metadata.setdefault("healing_attempts", healing_attempts)
    return metadata
