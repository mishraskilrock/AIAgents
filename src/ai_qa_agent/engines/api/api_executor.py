"""Execute API test cases and validate response expectations."""

from __future__ import annotations

import json
from typing import Any

import httpx

from ai_qa_agent.engines.api.api_client import ApiClient
from ai_qa_agent.engines.base_engine import BaseEngine, TestExecutionError
from ai_qa_agent.test_requests import TestCase


class ApiExecutor(BaseEngine):
    """Send HTTP requests described by an API test case."""

    def __init__(self, base_url: str, timeout_seconds: int) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    def execute(
        self,
        test_case: TestCase,
        screenshot_path: str | None = None,
        *,
        run_id: str | None = None,
    ) -> None:
        """Execute requests in order and validate the final response."""
        del screenshot_path, run_id
        with ApiClient(self.base_url, self.timeout_seconds) as client:
            response: httpx.Response | None = None
            for index, step in enumerate(test_case.steps, start=1):
                try:
                    response = client.request(
                        method=step["method"],
                        path=step["path"],
                        headers=step.get("headers"),
                        json_body=step.get("json"),
                        auth=step.get("auth"),
                    )
                except (KeyError, TestExecutionError) as exc:
                    raise TestExecutionError(
                        f"API step {index} failed: {exc}"
                    ) from exc
            if response is None:
                raise TestExecutionError(
                    f"API test '{test_case.name}' has no request steps."
                )
            self._validate_response(response, test_case.expected_results)

    @staticmethod
    def _validate_response(
        response: httpx.Response, expectations: list[dict[str, Any]]
    ) -> None:
        for index, expected in enumerate(expectations, start=1):
            assertion = expected.get("type")
            if assertion == "status_code":
                expected_status = expected.get("value")
                if not isinstance(expected_status, int) or response.status_code != expected_status:
                    raise TestExecutionError(
                        f"API expectation {index} failed: expected status "
                        f"{expected_status!r}, got {response.status_code}."
                    )
            elif assertion == "body_contains":
                expected_text = expected.get("value")
                if not isinstance(expected_text, str) or expected_text not in response.text:
                    raise TestExecutionError(
                        f"API expectation {index} failed: response body does not "
                        f"contain {expected_text!r}."
                    )
            elif assertion == "json":
                path = expected.get("path")
                if not isinstance(path, str) or not path:
                    raise TestExecutionError(
                        f"API JSON expectation {index} requires a dotted 'path'."
                    )
                try:
                    actual: Any = response.json()
                    for component in path.split("."):
                        if isinstance(actual, list):
                            actual = actual[int(component)]
                        else:
                            actual = actual[component]
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    raise TestExecutionError(
                        f"API JSON expectation {index} could not read '{path}'."
                    ) from exc
                if actual != expected.get("value"):
                    raise TestExecutionError(
                        f"API JSON expectation {index} failed at '{path}': "
                        f"expected {expected.get('value')!r}, got {actual!r}."
                    )
            else:
                raise TestExecutionError(
                    f"Unsupported API assertion '{assertion}'."
                )
