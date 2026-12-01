"""API lifecycle, validation, configuration exposure, and auth tests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ai_qa_agent.api.project_registry import ProjectRegistry
from ai_qa_agent.api.routes import create_app
from ai_qa_agent.api.run_manager import RunManager


@pytest.fixture
def api_dependencies(
    tmp_path: Path,
    local_server: str,
) -> Iterator[tuple[ProjectRegistry, RunManager]]:
    config_directory = tmp_path / "config"
    config_directory.mkdir()
    (config_directory / "config.yaml").write_text(
        f"""\
application:
  name: API Integration
  environment: test
  base_url: "{local_server}"
browser:
  type: chromium
  headless: true
execution:
  timeout_seconds: 5
  retry_count: 0
llm:
  provider: ""
  model: ""
  endpoint: ""
  timeout_seconds: 10
test_generation:
  require_approval: false
reports:
  directory: "{(tmp_path / 'reports').as_posix()}"
email:
  enabled: false
  smtp_host: ""
  smtp_port: 587
  use_tls: true
  sender: ""
  recipients: []
""",
        encoding="utf-8",
    )
    registry_path = config_directory / "projects.yaml"
    registry_path.write_text(
        """\
projects:
  sample:
    name: Sample Project
    environments:
      test: config.yaml
""",
        encoding="utf-8",
    )
    registry = ProjectRegistry(
        registry_path=registry_path,
        dotenv_path=tmp_path / "missing.env",
    )
    manager = RunManager(registry, max_workers=1)
    try:
        yield registry, manager
    finally:
        manager.close()


def _client(manager: RunManager, host: str = "127.0.0.1") -> TestClient:
    return TestClient(
        create_app(manager.registry, manager),
        client=(host, 54321),
    )


def _valid_payload() -> dict[str, object]:
    return {
        "project_id": "sample",
        "environment_id": "test",
        "test_cases": [
            {
                "test_case_id": "TC-API-1",
                "name": "Health check",
                "test_type": "api",
                "steps": [{"method": "GET", "path": "/api/health"}],
                "expected_results": [{"type": "status_code", "value": 200}],
            }
        ],
    }


def test_api_starts_run_returns_status_results_and_reports(
    api_dependencies: tuple[ProjectRegistry, RunManager],
) -> None:
    registry, manager = api_dependencies
    with _client(manager) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        projects = client.get("/api/projects")
        assert projects.status_code == 200
        assert projects.json() == [
            {
                "project_id": "sample",
                "name": "Sample Project",
                "environments": ["test"],
            }
        ]

        config = client.get(
            "/api/projects/sample/config",
            params={"environment_id": "test"},
        )
        assert config.status_code == 200
        assert config.json()["base_url"].startswith("http://")
        assert "email" not in config.text.lower()
        assert "password" not in config.text.lower()

        started = client.post("/api/runs", json=_valid_payload())
        assert started.status_code == 202
        execution_id = started.json()["execution_id"]

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status_response = client.get(f"/api/runs/{execution_id}")
            assert status_response.status_code == 200
            if status_response.json()["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert status_response.json()["status"] == "completed"
        assert "report_directory" not in status_response.text

        results = client.get(f"/api/runs/{execution_id}/results")
        assert results.status_code == 200
        assert results.json()["summary"]["passed"] == 1
        assert results.json()["tests"][0]["name"] == "Health check"

        locations = client.get(f"/api/runs/{execution_id}/report")
        assert locations.status_code == 200
        assert locations.json()["junit_url"].endswith("/reports/junit")
        junit = client.get(locations.json()["junit_url"])
        assert junit.status_code == 200
        assert b"<testsuite" in junit.content
        assert client.get("/api/runs").json()[0]["execution_id"] == execution_id

    restarted_manager = RunManager(registry, max_workers=1)
    try:
        assert restarted_manager.get(execution_id).status == "completed"
    finally:
        restarted_manager.close()


def test_api_redacts_test_data_secrets_from_results(
    api_dependencies: tuple[ProjectRegistry, RunManager],
) -> None:
    _, manager = api_dependencies
    payload = _valid_payload()
    test_case = payload["test_cases"][0]
    test_case["test_data"] = {"api_token": "local-secret-token"}
    test_case["steps"][0]["headers"] = {
        "Authorization": "Bearer ${api_token}",
    }

    with _client(manager) as client:
        started = client.post("/api/runs", json=payload)
        assert started.status_code == 202
        execution_id = started.json()["execution_id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status_response = client.get(f"/api/runs/{execution_id}")
            if status_response.json()["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        results = client.get(f"/api/runs/{execution_id}/results")

    assert results.status_code == 200
    assert "local-secret-token" not in results.text
    assert "test_data" not in results.text


def test_api_rejects_external_request_targets_and_invalid_models(
    api_dependencies: tuple[ProjectRegistry, RunManager],
) -> None:
    _, manager = api_dependencies
    payload = _valid_payload()
    payload["test_cases"][0]["steps"][0]["path"] = "https://example.invalid/"

    with _client(manager) as client:
        rejected_target = client.post("/api/runs", json=payload)
        assert rejected_target.status_code == 422
        assert "relative path" in rejected_target.json()["detail"]

        invalid_case = _valid_payload()
        invalid_case["test_cases"][0]["test_type"] = "shell"
        response = client.post("/api/runs", json=invalid_case)
        assert response.status_code == 422


def test_api_requires_bearer_key_for_remote_clients(
    api_dependencies: tuple[ProjectRegistry, RunManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, manager = api_dependencies
    with _client(manager, host="203.0.113.8") as client:
        assert client.get("/health").status_code == 401
        monkeypatch.setenv("AI_QA_AGENT_API_KEY", "api-secret")
        assert client.get("/health").status_code == 401
        response = client.get(
            "/health",
            headers={"Authorization": "Bearer api-secret"},
        )
        assert response.status_code == 200
        assert "api-secret" not in response.text
