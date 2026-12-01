"""Validate predefined UI expectations against the active page."""

from __future__ import annotations

from typing import Any

from playwright.sync_api import Page

from ai_qa_agent.engines.base_engine import TestExecutionError
from ai_qa_agent.engines.playwright.locator_manager import LocatorManager


class AssertionEngine:
    """Evaluate URL, title, text, and element-state assertions."""

    def __init__(self, page: Page) -> None:
        self.page = page

    def assert_results(self, expected_results: list[dict[str, Any]]) -> None:
        """Raise an actionable error for the first unmet expectation."""
        for index, expected in enumerate(expected_results, start=1):
            assertion = expected.get("type")
            locator_value = expected.get("locator")
            try:
                if assertion == "url_contains":
                    expected_value = expected.get("value")
                    if not isinstance(expected_value, str) or expected_value not in self.page.url:
                        raise AssertionError(
                            f"expected URL to contain {expected_value!r}, got {self.page.url!r}"
                        )
                elif assertion == "title":
                    self._assert_equal(self.page.title(), expected.get("value"), "page title")
                elif assertion in {"visible", "hidden", "enabled", "checked", "text"}:
                    if not isinstance(locator_value, str):
                        raise TestExecutionError(
                            f"Assertion '{assertion}' requires a string 'locator'."
                        )
                    locator = LocatorManager.resolve(self.page, locator_value)
                    if assertion == "visible" and not locator.is_visible():
                        raise AssertionError(f"element {locator_value!r} is not visible")
                    if assertion == "hidden" and locator.is_visible():
                        raise AssertionError(f"element {locator_value!r} is visible")
                    if assertion == "enabled" and not locator.is_enabled():
                        raise AssertionError(f"element {locator_value!r} is not enabled")
                    if assertion == "checked" and not locator.is_checked():
                        raise AssertionError(f"element {locator_value!r} is not checked")
                    if assertion == "text":
                        self._assert_equal(
                            locator.inner_text(),
                            expected.get("value"),
                            f"text for {locator_value!r}",
                        )
                else:
                    raise TestExecutionError(
                        f"Unsupported UI assertion '{assertion}'."
                    )
            except AssertionError as exc:
                raise TestExecutionError(
                    f"UI expectation {index} ({assertion}) failed: {exc}."
                ) from exc

    @staticmethod
    def _assert_equal(actual: str, expected: Any, description: str) -> None:
        if not isinstance(expected, str) or actual != expected:
            raise AssertionError(f"expected {description} {expected!r}, got {actual!r}")
