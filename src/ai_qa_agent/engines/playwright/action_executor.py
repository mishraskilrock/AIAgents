"""Execute predefined UI actions using Playwright."""

from __future__ import annotations

from typing import Any
from urllib.parse import urljoin

from playwright.sync_api import Page

from ai_qa_agent.engines.base_engine import TestExecutionError
from ai_qa_agent.engines.playwright.locator_manager import LocatorManager


class ActionExecutor:
    """Perform the supported deterministic browser actions."""

    def __init__(self, page: Page, base_url: str) -> None:
        self.page = page
        self.base_url = base_url.rstrip("/") + "/"

    def execute(self, step: dict[str, Any]) -> None:
        """Execute one action step, reporting the unsupported action clearly."""
        action = step.get("action")
        selector = step.get("locator")
        locator = (
            LocatorManager.resolve(self.page, selector)
            if isinstance(selector, str)
            else None
        )
        if action == "navigate":
            target = step.get("url")
            if not isinstance(target, str) or not target.strip():
                raise TestExecutionError("Navigate action requires a non-empty 'url'.")
            self.page.goto(urljoin(self.base_url, target))
        elif action == "click":
            self._require_locator(locator, action).click()
        elif action == "fill":
            value = step.get("value")
            if not isinstance(value, str):
                raise TestExecutionError("Fill action requires a string 'value'.")
            self._require_locator(locator, action).fill(value)
        elif action == "select":
            value = step.get("value")
            if not isinstance(value, str):
                raise TestExecutionError("Select action requires a string 'value'.")
            self._require_locator(locator, action).select_option(value)
        elif action in {"check", "check_checkbox", "check_radio"}:
            if action == "check_checkbox":
                self._require_input_type(locator, action, "checkbox")
            elif action == "check_radio":
                self._require_input_type(locator, action, "radio")
            self._require_locator(locator, action).check()
        elif action in {"uncheck", "uncheck_checkbox"}:
            if action == "uncheck_checkbox":
                self._require_input_type(locator, action, "checkbox")
            self._require_locator(locator, action).uncheck()
        elif action == "wait":
            state = step.get("state", "visible")
            if state not in {"attached", "detached", "visible", "hidden"}:
                raise TestExecutionError(
                    "Wait action state must be attached, detached, visible, or hidden."
                )
            self._require_locator(locator, action).wait_for(state=state)
        else:
            raise TestExecutionError(f"Unsupported UI action '{action}'.")

    @staticmethod
    def _require_locator(locator: Any, action: str) -> Any:
        if locator is None:
            raise TestExecutionError(f"UI action '{action}' requires a 'locator'.")
        return locator

    @classmethod
    def _require_input_type(cls, locator: Any, action: str, expected_type: str) -> None:
        element = cls._require_locator(locator, action)
        if element.get_attribute("type") != expected_type:
            raise TestExecutionError(
                f"UI action '{action}' requires an input of type '{expected_type}'."
            )
