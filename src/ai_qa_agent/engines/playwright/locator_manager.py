"""Resolve concise locator expressions to Playwright locators."""

from __future__ import annotations

from playwright.sync_api import Locator, Page

from ai_qa_agent.engines.base_engine import TestExecutionError


class LocatorManager:
    """Resolve CSS and common Playwright locator expressions."""

    @staticmethod
    def resolve(page: Page, selector: str) -> Locator:
        """Resolve CSS, role, label, placeholder, text, or test-id selectors."""
        if not selector.strip():
            raise TestExecutionError("A non-empty locator is required.")
        if "=" not in selector:
            return page.locator(selector)

        strategy, value = selector.split("=", maxsplit=1)
        value = value.strip()
        if not value:
            raise TestExecutionError(f"Locator '{selector}' has an empty value.")
        if strategy == "role":
            role, separator, name = value.partition("[name=")
            if separator:
                accessible_name = name.rstrip("]").strip("\"'")
                return page.get_by_role(role.strip(), name=accessible_name)
            return page.get_by_role(value)
        if strategy == "label":
            return page.get_by_label(value)
        if strategy == "placeholder":
            return page.get_by_placeholder(value)
        if strategy == "text":
            return page.get_by_text(value)
        if strategy == "testid":
            return page.get_by_test_id(value)
        if strategy == "css":
            return page.locator(value)
        raise TestExecutionError(
            f"Unsupported locator strategy '{strategy}' in '{selector}'."
        )
