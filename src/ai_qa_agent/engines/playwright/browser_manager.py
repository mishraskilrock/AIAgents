"""Manage the lifecycle of a Playwright Chromium browser and page."""

from __future__ import annotations

from types import TracebackType

from playwright.sync_api import Browser, Page, Playwright, sync_playwright

from ai_qa_agent.engines.base_engine import TestExecutionError


class BrowserManager:
    """Start and reliably close a Chromium browser session."""

    def __init__(self, headless: bool = True, timeout_ms: int = 30_000) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self.page: Page | None = None

    def __enter__(self) -> BrowserManager:
        try:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            self.page = self._browser.new_page()
            self.page.set_default_timeout(self.timeout_ms)
        except Exception as exc:
            self.close()
            raise TestExecutionError(
                "Unable to start Chromium. Install the Playwright browser with "
                "'python -m playwright install chromium'."
            ) from exc
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the page, browser, and Playwright driver if they were started."""
        try:
            if self.page is not None:
                self.page.close()
        finally:
            self.page = None
            try:
                if self._browser is not None:
                    self._browser.close()
            finally:
                self._browser = None
                try:
                    if self._playwright is not None:
                        self._playwright.stop()
                finally:
                    self._playwright = None
