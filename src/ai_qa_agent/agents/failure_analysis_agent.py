"""Deterministically classify automation failures without additional LLM calls."""

from __future__ import annotations

from enum import StrEnum
import re

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from ai_qa_agent.engines.base_engine import TestExecutionError


class FailureCategory(StrEnum):
    """Supported high-level test failure classifications."""

    LOCATOR = "locator_failure"
    ASSERTION = "assertion_failure"
    APPLICATION_DEFECT = "application_defect"
    ENVIRONMENT = "environment_issue"
    TIMEOUT = "timeout"
    TEST_DATA = "test_data_issue"
    NETWORK = "network_issue"
    FLAKY = "flaky_test"


class FailureAnalysisAgent:
    """Classify exceptions from their type, step, and actionable error text."""

    def classify(
        self,
        error: BaseException,
        *,
        step: dict[str, object] | None = None,
    ) -> FailureCategory:
        """Return a deterministic category; unknown failures are app defects."""
        message = str(error).lower()
        action = (step or {}).get("action")
        has_locator = isinstance((step or {}).get("locator"), str) or bool(
            re.search(r"locator(?:\.|\(|\[)", message)
        )

        if isinstance(error, PlaywrightTimeoutError) or "timeout" in message:
            if has_locator and action != "navigate" and any(
                marker in message
                for marker in ("locator", "waiting for", "strict mode", "resolved to")
            ):
                return FailureCategory.LOCATOR
            return FailureCategory.TIMEOUT
        if any(
            marker in message
            for marker in ("strict mode violation", "locator resolved")
        ):
            return FailureCategory.LOCATOR
        if any(
            marker in message
            for marker in ("missing test_data", "environment variable", "test data")
        ):
            return FailureCategory.TEST_DATA
        if any(
            marker in message
            for marker in ("browser executable", "browser launch", "chromium")
        ):
            return FailureCategory.ENVIRONMENT
        if any(
            marker in message
            for marker in (
                "connection refused",
                "connection reset",
                "connection failed",
                "all connection attempts failed",
                "connecterror",
                "dns",
                "network",
            )
        ):
            return FailureCategory.NETWORK
        if "expectation" in message or "assertion" in message:
            return FailureCategory.ASSERTION
        if isinstance(error, TestExecutionError) and has_locator:
            if any(marker in message for marker in ("locator", "element", "selector")):
                return FailureCategory.LOCATOR
        if any(
            marker in message
            for marker in ("connection", "temporarily unavailable", "try again")
        ):
            return FailureCategory.FLAKY
        return FailureCategory.APPLICATION_DEFECT
