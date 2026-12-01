"""Focused tests for safe, bounded locator failure recovery."""

from __future__ import annotations

import json
from pathlib import Path

from ai_qa_agent.agents.failure_analysis_agent import (
    FailureAnalysisAgent,
    FailureCategory,
)
from ai_qa_agent.config import load_config
from ai_qa_agent.execution_service import ExecutionService
from ai_qa_agent.engines.base_engine import TestExecutionError as ExecutionError
from ai_qa_agent.engines.playwright.browser_manager import BrowserManager
from ai_qa_agent.self_healing.confidence import locator_confidence
from ai_qa_agent.self_healing.locator_analyzer import LocatorAnalyzer
from ai_qa_agent.test_requests import TestCase as ExecutionCase


class QueuedRecoveryModel:
    """Provide one constrained JSON response without external model traffic."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


def _service(
    tmp_path: Path,
    local_server: str,
    model: QueuedRecoveryModel,
    *,
    max_attempts: int = 1,
    confidence_threshold: float = 0.6,
) -> ExecutionService:
    config_path = tmp_path / "healing-config.yaml"
    config_path.write_text(
        f"""\
application:
  name: Healing Test
  environment: test
  base_url: {local_server}
browser:
  type: chromium
  headless: true
execution:
  timeout_seconds: 1
  retry_count: 0
llm:
  provider: ollama
  model: configured-test-model
  endpoint: http://ollama.example.invalid
  timeout_seconds: 5
test_generation:
  require_approval: false
self_healing:
  enabled: true
  max_attempts: {max_attempts}
  confidence_threshold: {confidence_threshold}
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
    settings = load_config(config_path, tmp_path / "missing.env")
    return ExecutionService(
        settings,
        recovery_model_factory=lambda _settings: model,
    )


def _healable_case(expected_text: str = "Welcome, Mayank") -> ExecutionCase:
    return ExecutionCase(
        name="recover changed login locator",
        test_type="ui",
        steps=[
            {"action": "navigate", "url": "/"},
            {"action": "fill", "locator": "#username", "value": "Mayank"},
            {
                "action": "click",
                "locator": "#removed-login",
                "healing_authorized": True,
            },
        ],
        expected_results=[
            {"type": "visible", "locator": "#welcome"},
            {"type": "text", "locator": "#welcome", "value": expected_text},
        ],
        test_data={},
        test_case_id="TC-HEAL-1",
    )


def _suggestion(locator: str) -> str:
    return json.dumps(
        {
            "alternatives": [
                {"locator": locator, "rationale": "Matches the login button."}
            ]
        }
    )


def test_failure_agent_classifies_locator_and_assertion_failures() -> None:
    agent = FailureAnalysisAgent()

    locator_failure = agent.classify(
        ExecutionError("Locator.click: timeout waiting for locator('#submit')"),
        step={"action": "click", "locator": "#submit"},
    )
    assertion_failure = agent.classify(
        ExecutionError("UI expectation 1 failed"),
        step={"action": "click", "locator": "#submit"},
    )

    assert locator_failure is FailureCategory.LOCATOR
    assert assertion_failure is FailureCategory.ASSERTION


def test_failure_agent_covers_environment_data_network_timeout_and_app() -> None:
    agent = FailureAnalysisAgent()
    cases = (
        ("Browser executable is missing", FailureCategory.ENVIRONMENT),
        ("Missing environment variable QA_TOKEN", FailureCategory.TEST_DATA),
        ("All connection attempts failed", FailureCategory.NETWORK),
        ("Operation timeout", FailureCategory.TIMEOUT),
        ("Unexpected application response", FailureCategory.APPLICATION_DEFECT),
        ("Connection temporarily unavailable", FailureCategory.FLAKY),
    )

    for message, expected in cases:
        assert agent.classify(ExecutionError(message)) is expected


def test_confidence_rejects_non_unique_candidates() -> None:
    score = locator_confidence(
        "#submit",
        {"tag": "button", "text": "Submit"},
        unique=False,
        visible=True,
        action_compatible=True,
    )

    assert score == 0


def test_candidate_must_match_exactly_one_element(local_server: str) -> None:
    with BrowserManager(headless=True, timeout_ms=5_000) as browser:
        assert browser.page is not None
        browser.page.goto(local_server)
        candidate = LocatorAnalyzer().validate_candidate(
            browser.page,
            "#username",
            "input",
            "fill",
        )

    assert candidate.unique is False
    assert candidate.confidence == 0
    assert candidate.rejection_reason == "locator matched 4 elements, not one"


def test_authorized_locator_recovery_preserves_evidence_and_verifies_assertions(
    tmp_path: Path,
    local_server: str,
) -> None:
    model = QueuedRecoveryModel(_suggestion("role=button[name=Log in]"))
    service = _service(tmp_path, local_server, model)

    report = service.execute(
        [_healable_case()],
        tmp_path / "healed-results.json",
        run_id="healing-success-run",
    )

    result = report["results"][0]
    assert result["status"] == "passed"
    assert result["original_status"] == "failed"
    assert result["healing_status"] == "recovered"
    assert result["failure_category"] == "locator_failure"
    assert result["healing_attempts"][0]["decision"] == "recovered"
    evidence_path = Path(result["original_failure_screenshot"])
    assert evidence_path.is_file()
    dom_path = evidence_path.with_suffix(".dom.json")
    assert dom_path.is_file()
    assert "Mayank" not in dom_path.read_text(encoding="utf-8")
    assert (service.settings.report_directory / "healing_history.jsonl").is_file()
    history = (
        service.settings.report_directory / "healing_history.jsonl"
    ).read_text(encoding="utf-8")
    assert '"run_id": "healing-success-run"' in history
    assert len(model.prompts) == 1


def test_click_recovery_requires_explicit_step_authorization(
    tmp_path: Path,
    local_server: str,
) -> None:
    model = QueuedRecoveryModel(_suggestion("role=button[name=Log in]"))
    service = _service(tmp_path, local_server, model)
    test_case = _healable_case()
    unauthorized_steps = [dict(step) for step in test_case.steps]
    unauthorized_steps[-1].pop("healing_authorized")
    unauthorized_case = ExecutionCase(
        name=test_case.name,
        test_type=test_case.test_type,
        steps=unauthorized_steps,
        expected_results=test_case.expected_results,
        test_data=test_case.test_data,
        test_case_id=test_case.test_case_id,
    )

    report = service.execute(
        [unauthorized_case],
        tmp_path / "unauthorized-results.json",
    )

    result = report["results"][0]
    assert result["status"] == "failed"
    assert result["healing_status"] == "not_recovered"
    assert result["healing_attempts"][0]["decision"] == "authorization_required"
    assert Path(result["original_failure_screenshot"]).with_suffix(
        ".dom.json"
    ).is_file()
    assert model.prompts == []


def test_failed_recovery_returns_original_failure(
    tmp_path: Path,
    local_server: str,
) -> None:
    model = QueuedRecoveryModel(_suggestion("text=No such button"))
    service = _service(tmp_path, local_server, model)

    report = service.execute(
        [_healable_case()],
        tmp_path / "failed-healing-results.json",
    )

    result = report["results"][0]
    assert result["status"] == "failed"
    assert result["healing_status"] == "not_recovered"
    assert "#removed-login" in result["error"]
    assert result["original_failure_screenshot"]
    assert result["healing_attempts"][0]["rejection_reason"] == (
        "locator matched 0 elements, not one"
    )


def test_candidate_attempt_limit_allows_next_valid_suggestion(
    tmp_path: Path,
    local_server: str,
) -> None:
    model = QueuedRecoveryModel(
        json.dumps(
            {
                "alternatives": [
                    {
                        "locator": "text=No such button",
                        "rationale": "First suggestion does not exist.",
                    },
                    {
                        "locator": "role=button[name=Log in]",
                        "rationale": "Second suggestion matches the login button.",
                    },
                ]
            }
        )
    )
    service = _service(
        tmp_path,
        local_server,
        model,
        max_attempts=2,
    )

    report = service.execute(
        [_healable_case()],
        tmp_path / "multiple-candidate-results.json",
    )

    result = report["results"][0]
    assert result["status"] == "passed"
    assert len(result["healing_attempts"]) == 2
    assert result["healing_attempts"][0]["decision"] == "rejected"
    assert result["healing_attempts"][1]["decision"] == "recovered"


def test_candidate_below_confidence_threshold_is_not_retried(
    tmp_path: Path,
    local_server: str,
) -> None:
    model = QueuedRecoveryModel(_suggestion("role=button[name=Log in]"))
    service = _service(
        tmp_path,
        local_server,
        model,
        confidence_threshold=0.9,
    )

    report = service.execute(
        [_healable_case()],
        tmp_path / "low-confidence-results.json",
    )

    result = report["results"][0]
    assert result["status"] == "failed"
    assert result["healing_status"] == "not_recovered"
    assert result["healing_attempts"][0]["rejection_reason"] == (
        "confidence below threshold"
    )


def test_recovered_action_does_not_override_a_failed_assertion(
    tmp_path: Path,
    local_server: str,
) -> None:
    model = QueuedRecoveryModel(_suggestion("role=button[name=Log in]"))
    service = _service(tmp_path, local_server, model)

    report = service.execute(
        [_healable_case(expected_text="Expected text that is not present")],
        tmp_path / "assertion-after-recovery.json",
    )

    result = report["results"][0]
    assert result["status"] == "failed"
    assert result["original_status"] == "failed"
    assert result["healing_status"] == "recovered"
    assert "UI expectation 2" in result["error"]
