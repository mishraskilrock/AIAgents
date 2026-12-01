"""HTTPX client wrapper for deterministic API requests."""

from __future__ import annotations

from typing import Any

import httpx

from ai_qa_agent.engines.base_engine import TestExecutionError


class ApiClient:
    """Own an HTTPX client configured with base URL and timeout."""

    def __init__(self, base_url: str, timeout_seconds: int) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout_seconds,
            follow_redirects=True,
        )

    def __enter__(self) -> ApiClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def request(
        self,
        method: str,
        path: str,
        headers: dict[str, str] | None = None,
        json_body: Any = None,
        auth: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Send a supported HTTP request and redact request details on errors."""
        normalized_method = method.upper()
        if normalized_method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise TestExecutionError(
                f"Unsupported API method '{method}'. "
                "Use GET, POST, PUT, PATCH, or DELETE."
            )
        if not path:
            raise TestExecutionError("API request requires a non-empty path.")
        request_headers = dict(headers or {})
        resolved_auth = self._resolve_auth(auth, request_headers)
        try:
            return self._client.request(
                normalized_method,
                path,
                headers=request_headers,
                json=json_body,
                auth=resolved_auth,
            )
        except httpx.HTTPError as exc:
            raise TestExecutionError(
                f"{normalized_method} {path} request failed: {exc}"
            ) from exc

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._client.close()

    @staticmethod
    def _resolve_auth(
        auth: dict[str, str] | None, headers: dict[str, str]
    ) -> tuple[str, str] | None:
        if auth is None:
            return None
        auth_type = auth.get("type")
        if auth_type == "basic":
            username = auth.get("username")
            password = auth.get("password")
            if username is None or password is None:
                raise TestExecutionError(
                    "Basic API authentication requires username and password."
                )
            return username, password
        if auth_type == "bearer":
            token = auth.get("token")
            if not token:
                raise TestExecutionError(
                    "Bearer API authentication requires a non-empty token."
                )
            headers["Authorization"] = f"Bearer {token}"
            return None
        raise TestExecutionError(
            "API authentication type must be 'basic' or 'bearer'."
        )
