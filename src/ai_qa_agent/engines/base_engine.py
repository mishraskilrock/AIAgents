"""Shared execution engine contract and execution errors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ai_qa_agent.test_requests import TestCase


class TestExecutionError(RuntimeError):
    """Raised when a predefined test cannot be executed or validated."""

    def __init__(
        self,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.metadata = metadata or {}


class BaseEngine(ABC):
    """Contract implemented by deterministic test execution engines."""

    @abstractmethod
    def execute(
        self,
        test_case: TestCase,
        screenshot_path: str | None = None,
        *,
        run_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Execute one test case and raise a useful error when it fails."""
        raise NotImplementedError
