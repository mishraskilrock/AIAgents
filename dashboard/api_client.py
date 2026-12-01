"""Small authenticated HTTP client used by the Streamlit dashboard."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

import httpx


class DashboardApiError(RuntimeError):
    """Raised when an API request fails without exposing response secrets."""


class DashboardApiClient:
    """Call the API with a configured URL and optional bearer key."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 15,
    ) -> None:
        normalized = base_url.strip().rstrip("/")
        parsed = urlsplit(normalized)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise DashboardApiError(
                "AI_QA_AGENT_DASHBOARD_API_URL must be an HTTP(S) URL "
                "without embedded credentials."
            )
        self.base_url = normalized
        self.timeout_seconds = timeout_seconds
        self._headers = (
            {"Authorization": f"Bearer {api_key}"}
            if api_key
            else {}
        )

    def list_projects(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/projects")

    def read_project_config(
        self,
        project_id: str,
        environment_id: str,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/projects/{project_id}/config",
            params={"environment_id": environment_id},
        )

    def list_runs(
        self,
        project_id: str,
        environment_id: str,
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/api/runs",
            params={
                "project_id": project_id,
                "environment_id": environment_id,
            },
        )

    def start_run(
        self,
        project_id: str,
        environment_id: str,
        test_cases: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/runs",
            json={
                "project_id": project_id,
                "environment_id": environment_id,
                "test_cases": test_cases,
            },
        )

    def get_run_status(self, execution_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/runs/{execution_id}")

    def get_run_results(self, execution_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/runs/{execution_id}/results")

    def get_report(self, execution_id: str, report_format: str) -> bytes:
        if report_format not in {"html", "json", "junit"}:
            raise DashboardApiError("Unsupported report format.")
        return self._request(
            "GET",
            f"/api/runs/{execution_id}/reports/{report_format}",
            response_as_bytes=True,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        response_as_bytes: bool = False,
    ) -> Any:
        try:
            response = httpx.request(
                method,
                f"{self.base_url}{path}",
                headers=self._headers,
                params=params,
                json=json,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            return response.content if response_as_bytes else response.json()
        except httpx.TimeoutException as exc:
            raise DashboardApiError("The QA Agent API request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise DashboardApiError(
                f"The QA Agent API returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise DashboardApiError(
                "The QA Agent API could not be reached."
            ) from exc
        except ValueError as exc:
            raise DashboardApiError(
                "The QA Agent API returned an invalid response."
            ) from exc
