"""Integration tests for the predefined UI and API execution engines."""

from pathlib import Path

import pytest

from ai_qa_agent.config import load_config
from ai_qa_agent.engines.playwright.browser_manager import BrowserManager
from ai_qa_agent.execution_service import ExecutionService
from ai_qa_agent.test_requests import TestCase as RequestCase
from ai_qa_agent.test_requests import load_test_cases


@pytest.fixture
def configured_service(
    tmp_path: Path, local_server: str, monkeypatch: pytest.MonkeyPatch
) -> ExecutionService:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""\
application:
  name: Execution Test
  environment: test
  base_url: {local_server}
browser:
  type: chromium
  headless: true
execution:
  timeout_seconds: 10
  retry_count: 0
llm:
  provider: ""
  model: ""
  endpoint: ""
  timeout_seconds: 120
test_generation:
  require_approval: false
reports:
  directory: {tmp_path.as_posix()}/reports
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
    monkeypatch.setenv("TEST_API_TOKEN", "test-token")
    monkeypatch.setenv("TEST_BASIC_USERNAME", "test-user")
    monkeypatch.setenv("TEST_BASIC_PASSWORD", "test-password")
    monkeypatch.setenv("DEMO_UI_PASSWORD", "sample-only")
    settings = load_config(config_path, tmp_path / "missing.env")
    return ExecutionService(settings)


def test_sample_ui_and_api_requests_are_executed_and_saved(
    configured_service: ExecutionService,
    tmp_path: Path,
) -> None:
    request_path = Path(__file__).parent / "data" / "execution_requests.json"
    test_cases = load_test_cases(request_path)
    assert test_cases[1].steps[2]["value"] == "sample-only"
    output_path = tmp_path / "results.json"

    report = configured_service.execute(test_cases, output_path)

    assert report["summary"] == {"total": 10, "passed": 10, "failed": 0}
    assert output_path.is_file()
    assert [result["status"] for result in report["results"]] == ["passed"] * 10
    assert all(result["duration_seconds"] >= 0 for result in report["results"])
    report_text = output_path.read_text(encoding="utf-8")
    log_text = (configured_service.settings.report_directory / "execution.log").read_text(
        encoding="utf-8"
    )
    assert "test-token" not in report_text
    assert "test-password" not in report_text
    assert '"event": "test_completed"' in log_text
    assert "test-token" not in log_text


def test_ui_failure_has_error_and_screenshot(
    configured_service: ExecutionService,
    tmp_path: Path,
) -> None:
    failing_case = RequestCase(
        name="deliberate failure",
        test_type="ui",
        steps=[{"action": "navigate", "url": "/"}],
        expected_results=[{"type": "text", "locator": "#page-title", "value": "wrong"}],
        test_data={},
    )

    report = configured_service.execute([failing_case], tmp_path / "failure.json")

    result = report["results"][0]
    assert result["status"] == "failed"
    assert result["failure_category"] == "assertion_failure"
    assert "UI expectation 1" in result["error"]
    assert result["screenshot"] is not None
    assert Path(result["screenshot"]).is_file()


def test_browser_manager_closes_browser_after_context(
    local_server: str,
) -> None:
    with BrowserManager(headless=True, timeout_ms=5_000) as manager:
        assert manager.page is not None
        manager.page.goto(local_server)
        browser = manager._browser
        assert browser is not None
        assert browser.is_connected()

    assert not browser.is_connected()


def test_missing_environment_placeholder_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MISSING_TEST_SECRET", raising=False)
    request_path = tmp_path / "requests.json"
    request_path.write_text(
        """{"tests":[{"name":"secret","test_type":"api",
        "steps":[{"method":"GET","path":"/","headers":{"Authorization":"${env:MISSING_TEST_SECRET}"}}],
        "expected_results":[],"test_data":{}}]}""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="MISSING_TEST_SECRET"):
        load_test_cases(request_path)


def test_yaml_test_requests_are_supported(tmp_path: Path) -> None:
    request_path = tmp_path / "requests.yaml"
    request_path.write_text(
        """\
tests:
  - name: yaml API case
    test_type: api
    steps:
      - method: GET
        path: /health
    expected_results:
      - type: status_code
        value: 200
    test_data: {}
""",
        encoding="utf-8",
    )

    test_cases = load_test_cases(request_path)

    assert test_cases[0].name == "yaml API case"
    assert test_cases[0].steps[0]["method"] == "GET"


def test_nested_environment_value_in_test_data_is_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NESTED_TEST_SECRET", "resolved")
    request_path = tmp_path / "nested.json"
    request_path.write_text(
        """{"tests":[{"name":"nested","test_type":"ui",
        "steps":[{"action":"fill","locator":"#secret","value":"${secret}"}],
        "expected_results":[],"test_data":{"secret":"${env:NESTED_TEST_SECRET}"}}]}""",
        encoding="utf-8",
    )

    test_case = load_test_cases(request_path)[0]

    assert test_case.steps[0]["value"] == "resolved"
    assert "resolved" not in repr(test_case)
