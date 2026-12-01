"""Unit tests for local-model configuration and test generation services."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ai_qa_agent.agents.requirement_agent import RequirementAgent
from ai_qa_agent.agents.test_planning_agent import TestPlanningAgent as PlanningAgent
from ai_qa_agent.config import load_config
from ai_qa_agent.execution_service import ExecutionService
from ai_qa_agent.llm.model_factory import ModelFactory
from ai_qa_agent.llm.output_validator import (
    OutputValidationError,
    OutputValidator,
)
from ai_qa_agent.services.requirement_service import RequirementService
from ai_qa_agent.services.test_case_service import TestCaseService as CaseService
from ai_qa_agent.test_requests import ApprovalStatus, TestCase as ExecutionCase


SCENARIO_TYPES = (
    "positive",
    "negative",
    "boundary",
    "validation",
    "regression",
)


class QueuedModel:
    """Return predetermined responses without making an external model call."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("Unexpected additional model request.")
        return self.responses.pop(0)


class PassingEngine:
    """Test double for verifying approval-based dispatch."""

    def __init__(self) -> None:
        self.executed_ids: list[str | None] = []

    def execute(
        self, test_case: ExecutionCase, screenshot_path: str | None = None
    ) -> None:
        del screenshot_path
        self.executed_ids.append(test_case.test_case_id)


def requirement_response(reference: str) -> str:
    return json.dumps(
        {
            "requirement_reference": reference,
            "title": "Account registration",
            "summary": "A user can register an account with valid information.",
            "acceptance_criteria": ["Valid registration creates an account."],
        }
    )


def build_test_case_response(reference: str) -> str:
    test_cases: list[dict[str, Any]] = []
    for index, scenario_type in enumerate(SCENARIO_TYPES, start=1):
        test_cases.append(
            {
                "test_case_id": f"TC-{index:03d}",
                "title": f"{scenario_type.title()} registration scenario",
                "requirement_reference": reference,
                "scenario_type": scenario_type,
                "preconditions": ["The registration API is available."],
                "test_type": "api",
                "steps": [
                    {
                        "method": "POST",
                        "path": "/api/register",
                        "json": {"email": "${email}"},
                    }
                ],
                "test_data": {
                    "api_token": "${env:TEST_CASE_API_TOKEN}",
                    "email": "${env:TEST_CASE_EMAIL}",
                },
                "expected_results": [
                    {"type": "status_code", "value": 201}
                ],
                "priority": "high",
                "automation_feasibility": "automatable",
            }
        )
    return json.dumps({"test_cases": test_cases})


def write_settings(
    directory: Path,
    *,
    provider: str = "",
    model: str = "",
    endpoint: str = "",
    require_approval: bool = True,
    base_url: str = "https://app.example.invalid",
) -> Path:
    path = directory / "config.yaml"
    path.write_text(
        f"""\
application:
  name: Generation Test
  environment: test
  base_url: {base_url}
browser:
  type: chromium
  headless: true
execution:
  timeout_seconds: 10
  retry_count: 0
llm:
  provider: "{provider}"
  model: "{model}"
  endpoint: "{endpoint}"
  timeout_seconds: 8
test_generation:
  require_approval: {str(require_approval).lower()}
reports:
  directory: {directory.as_posix()}/reports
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
    return path


def create_case_service(model: QueuedModel) -> CaseService:
    requirement_agent = RequirementAgent(model)
    planning_agent = PlanningAgent(model)
    return CaseService(
        RequirementService(requirement_agent),
        planning_agent,
    )


def test_requirement_generates_valid_cases_and_persists_approval(
    tmp_path: Path,
) -> None:
    reference = "REQ-REG-1"
    model = QueuedModel(
        [requirement_response(reference), build_test_case_response(reference)]
    )
    service = create_case_service(model)
    cases_path = tmp_path / "generated" / "cases.json"

    generated = service.generate_and_save(
        "Users can create an account.",
        cases_path,
        requirement_reference=reference,
    )

    assert len(generated) == 5
    assert {case.scenario_type for case in generated} == set(SCENARIO_TYPES)
    assert all(case.approval_status is ApprovalStatus.PENDING for case in generated)
    assert all(case.requirement_reference == reference for case in generated)
    assert "test_case_id" in cases_path.read_text(encoding="utf-8")

    approved = service.set_approval_status(
        cases_path,
        "TC-001",
        ApprovalStatus.APPROVED,
    )
    loaded = service.load(cases_path, resolve_placeholders=False)

    assert approved.approval_status is ApprovalStatus.APPROVED
    assert loaded[0].approval_status is ApprovalStatus.APPROVED
    assert loaded[0].test_data["api_token"] == "${env:TEST_CASE_API_TOKEN}"
    assert len(model.prompts) == 2


def test_invalid_model_output_gets_one_correction_attempt() -> None:
    corrected = build_test_case_response("REQ-1")
    validator = OutputValidator()
    correction_calls: list[tuple[str, str]] = []

    bundle = validator.validate_test_cases(
        "not json",
        correction_callback=lambda raw, error: (
            correction_calls.append((raw, error)) or corrected
        ),
    )

    assert len(bundle.test_cases) == 5
    assert len(correction_calls) == 1


def test_invalid_model_output_after_correction_has_clear_error() -> None:
    validator = OutputValidator()

    with pytest.raises(OutputValidationError, match="after 2 validation attempt"):
        validator.validate_test_cases(
            "invalid",
            correction_callback=lambda _raw, _error: "still invalid",
        )


def test_generated_cases_must_have_unique_ids_and_all_categories() -> None:
    duplicate_ids = json.loads(build_test_case_response("REQ-1"))
    duplicate_ids["test_cases"][1]["test_case_id"] = "TC-001"

    with pytest.raises(OutputValidationError, match="unique"):
        OutputValidator().validate_test_cases(json.dumps(duplicate_ids))

    missing_category = json.loads(build_test_case_response("REQ-1"))
    missing_category["test_cases"].pop()
    with pytest.raises(OutputValidationError, match="missing: regression"):
        OutputValidator().validate_test_cases(json.dumps(missing_category))


def test_ollama_factory_uses_configured_endpoint_and_model(
    tmp_path: Path,
) -> None:
    config_path = write_settings(
        tmp_path,
        provider="ollama",
        model="runtime-selected-model",
        endpoint="http://ollama.example.invalid",
    )
    settings = load_config(config_path, tmp_path / "missing.env")
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"response": '{"ok": true}'})

    model = ModelFactory.create_model(
        settings,
        transport=httpx.MockTransport(respond),
    )

    assert model.generate("return JSON") == '{"ok": true}'
    assert requests[0].url.path == "/api/generate"
    assert json.loads(requests[0].content)["model"] == "runtime-selected-model"
    model.close()


def test_approval_gate_skips_unapproved_cases_and_runs_approved_cases(
    tmp_path: Path,
) -> None:
    settings = load_config(
        write_settings(tmp_path, require_approval=True),
        tmp_path / "missing.env",
    )
    execution = ExecutionService(settings)
    passing_engine = PassingEngine()
    execution._engines["api"] = passing_engine
    service = create_case_service(QueuedModel([]))
    cases_path = tmp_path / "cases.json"
    cases = [
        ExecutionCase(
            name=f"case {index}",
            test_case_id=f"TC-{index}",
            test_type="api",
            steps=[{"method": "GET", "path": "/health"}],
            expected_results=[{"type": "status_code", "value": 200}],
            test_data={},
        )
        for index in range(2)
    ]
    service.save(cases, cases_path)
    service.set_approval_status(cases_path, "TC-1", ApprovalStatus.APPROVED)

    report = service.execute_file(cases_path, execution, tmp_path / "results.json")

    assert report["summary"] == {"total": 2, "passed": 1, "failed": 0, "skipped": 1}
    assert passing_engine.executed_ids == ["TC-1"]


def test_approved_generated_case_runs_in_existing_api_engine(
    tmp_path: Path,
    local_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = "REQ-API-1"
    model = QueuedModel(
        [requirement_response(reference), build_test_case_response(reference)]
    )
    service = create_case_service(model)
    cases_path = tmp_path / "generated_cases.json"
    service.generate_and_save(
        "Users can register an account.",
        cases_path,
        requirement_reference=reference,
    )
    service.set_approval_status(cases_path, "TC-001", ApprovalStatus.APPROVED)
    monkeypatch.setenv("TEST_CASE_API_TOKEN", "test-token")
    monkeypatch.setenv("TEST_CASE_EMAIL", "qa@example.invalid")
    settings = load_config(
        write_settings(tmp_path, base_url=local_server, require_approval=True),
        tmp_path / "missing.env",
    )

    report = service.execute_file(
        cases_path,
        ExecutionService(settings),
        tmp_path / "generated_results.json",
    )

    assert report["summary"] == {"total": 5, "passed": 1, "failed": 0, "skipped": 4}
    assert report["results"][0]["test_case_id"] == "TC-001"
