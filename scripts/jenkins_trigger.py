"""Trigger an API run, download its reports, and set a CI-friendly exit code."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

_MAX_REQUEST_BYTES = 2 * 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trigger and collect an AI QA Agent API run."
    )
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--test-request-file", required=True, type=Path)
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--output-directory", type=Path, default=Path("reports/jenkins"))
    arguments = parser.parse_args()

    try:
        api_url = _validate_api_url(arguments.api_url)
        test_cases = _load_test_request(arguments.test_request_file)
        headers = {}
        api_key = os.getenv("AI_QA_AGENT_API_KEY", "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        with httpx.Client(
            base_url=api_url,
            headers=headers,
            timeout=30,
        ) as client:
            submission = _request(
                client,
                "POST",
                "/api/runs",
                json={
                    "project_id": arguments.project_id,
                    "environment_id": arguments.environment_id,
                    "test_cases": test_cases,
                },
            )
            execution_id = submission["execution_id"]
            print(f"Queued AI QA execution: {execution_id}")
            deadline = time.monotonic() + arguments.timeout
            while True:
                status_response = _request(
                    client,
                    "GET",
                    f"/api/runs/{execution_id}",
                )
                status = status_response["status"]
                if status in {"completed", "failed"}:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Execution {execution_id} did not finish before timeout."
                    )
                time.sleep(arguments.poll_interval)

            results = _request(
                client,
                "GET",
                f"/api/runs/{execution_id}/results",
            )
            output_directory = arguments.output_directory / execution_id
            output_directory.mkdir(parents=True, exist_ok=True)
            for report_format, extension in (
                ("html", "html"),
                ("json", "json"),
                ("junit", "xml"),
            ):
                response = _request(
                    client,
                    "GET",
                    f"/api/runs/{execution_id}/reports/{report_format}",
                    response_as_bytes=True,
                )
                (output_directory / f"report.{extension}").write_bytes(response)

        print(
            "Execution summary: "
            f"{results['summary'].get('passed', 0)} passed, "
            f"{results['summary'].get('failed', 0)} failed, "
            f"{results['summary'].get('skipped', 0)} skipped."
        )
        print(f"JUnit report: {output_directory / 'report.xml'}")
        return 1 if results["summary"].get("failed", 0) else 0
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        print(f"AI QA execution failed: {exc}", file=sys.stderr)
        return 2


def _validate_api_url(value: str) -> str:
    url = value.strip().rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("API URL must be a valid HTTP(S) base URL.")
    return url


def _load_test_request(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Test request file does not exist: '{path}'.")
    if path.stat().st_size > _MAX_REQUEST_BYTES:
        raise ValueError("Test request file exceeds the 2 MiB limit.")
    try:
        text = path.read_text(encoding="utf-8")
        payload = (
            json.loads(text)
            if path.suffix.lower() == ".json"
            else yaml.safe_load(text)
        )
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError("Test request file must contain valid JSON or YAML.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("tests"), list):
        raise ValueError("Test request must contain a 'tests' list.")
    return payload["tests"]


def _request(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    json: dict[str, Any] | None = None,
    response_as_bytes: bool = False,
) -> Any:
    try:
        response = client.request(method, path, json=json)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"API request returned HTTP {exc.response.status_code}."
        ) from exc
    return response.content if response_as_bytes else response.json()


if __name__ == "__main__":
    raise SystemExit(main())
