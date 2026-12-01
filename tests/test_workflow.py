"""Integration tests for the resumable LangGraph QA workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_qa_agent.orchestrator.graph import QAWorkflow
from ai_qa_agent.orchestrator.nodes import WorkflowDependencies


SCENARIO_TYPES = (
    "positive",
    "negative",
    "boundary",
    "validation",
    "regression",
)


class QueuedModel:
    """Provide deterministic model output without an external Ollama service."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("Unexpected additional model request.")
        return self.responses.pop(0)


def write_config(
    directory: Path,
    base_url: str,
    *,
    require_approval: bool,
    email_enabled: bool = False,
) -> Path:
    config_path = directory / "config.yaml"
    report_directory = (directory / "reports").as_posix()
    config_path.write_text(
        f"""\
application:
  name: Workflow Integration
  environment: test
  base_url: "{base_url}"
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
  timeout_seconds: 10
test_generation:
  require_approval: {str(require_approval).lower()}
reports:
  directory: "{report_directory}"
email:
  enabled: {str(email_enabled).lower()}
  smtp_host: {"smtp.example.invalid" if email_enabled else ""}
  smtp_port: 587
  use_tls: true
  sender: {"qa@example.invalid" if email_enabled else ""}
  recipients: {"[qa@example.invalid]" if email_enabled else "[]"}
""",
        encoding="utf-8",
    )
    return config_path


def write_api_request(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "tests": [
                    {
                        "test_case_id": "TC-HEALTH",
                        "name": "Health endpoint responds",
                        "test_type": "api",
                        "steps": [
                            {"method": "GET", "path": "/api/health"}
                        ],
                        "expected_results": [
                            {"type": "status_code", "value": 200}
                        ],
                        "test_data": {},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def generated_cases(reference: str) -> str:
    cases: list[dict[str, Any]] = []
    for index, scenario_type in enumerate(SCENARIO_TYPES, start=1):
        cases.append(
            {
                "test_case_id": f"TC-WF-{index}",
                "title": f"{scenario_type.title()} workflow scenario",
                "requirement_reference": reference,
                "scenario_type": scenario_type,
                "preconditions": ["The local API is available."],
                "test_type": "api",
                "steps": [{"method": "GET", "path": "/api/health"}],
                "test_data": {},
                "expected_results": [{"type": "status_code", "value": 200}],
                "priority": "high",
                "automation_feasibility": "automatable",
            }
        )
    return json.dumps({"test_cases": cases})


def test_requirement_runs_end_to_end_and_stores_artifacts(
    tmp_path: Path,
    local_server: str,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=False,
        email_enabled=True,
    )
    reference = "REQ-WORKFLOW-1"
    model = QueuedModel(
        [
            json.dumps(
                {
                    "requirement_reference": reference,
                    "title": "Health service",
                    "summary": "The health endpoint is available.",
                    "acceptance_criteria": ["Health returns HTTP 200."],
                }
            ),
            generated_cases(reference),
        ]
    )
    sent: list[tuple[str, str, str]] = []
    dependencies = WorkflowDependencies(
        model_factory=lambda _settings: model,
        email_sender=lambda settings, subject, body: sent.append(
            (settings.email.sender, subject, body)
        ),
    )

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        dependencies=dependencies,
    ) as workflow:
        result = workflow.invoke(
            {
                "requirement": "The health endpoint is available.",
                "requirement_reference": reference,
                "run_id": "generation-run",
            }
        )

    assert result["status"] == "completed"
    assert result["execution_results"]["summary"] == {
        "total": 5,
        "passed": 5,
        "failed": 0,
    }
    assert len(model.prompts) == 2
    assert len(sent) == 1
    assert "workflow generation-run finished" in sent[0][2]
    assert len(result["failure_analysis"]) == 0
    report_path = Path(result["report_path"])
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "completed"
    report_directory = report_path.parent
    assert (report_directory / "execution-report.html").is_file()
    assert (report_directory / "junit-results.xml").is_file()
    structured_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert structured_report["summary"]["total"] == 5
    assert structured_report["summary"]["passed"] == 5
    history = Path(result["history_path"]).read_text(encoding="utf-8").splitlines()
    assert json.loads(history[-1])["run_id"] == "generation-run"


@pytest.mark.parametrize(
    ("decision", "expected_status", "expected_passed"),
    [
        ({"decision": "approve"}, "completed", 1),
        ({"decision": "reject"}, "rejected", 0),
    ],
)
def test_approval_workflow_can_resume_from_sqlite_checkpoint(
    tmp_path: Path,
    local_server: str,
    decision: dict[str, str],
    expected_status: str,
    expected_passed: int,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=True,
    )
    request_path = tmp_path / "test-request.json"
    write_api_request(request_path)
    checkpoint_path = tmp_path / "durable-checkpoints.sqlite"

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=checkpoint_path,
    ) as workflow:
        paused = workflow.invoke(
            {
                "test_request_path": str(request_path),
                "run_id": "approval-run",
            },
            thread_id="approval-thread",
        )

    assert paused["status"] == "awaiting_approval"
    assert paused["__interrupt__"]

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=checkpoint_path,
    ) as resumed_workflow:
        result = resumed_workflow.resume("approval-thread", decision)

    assert result["status"] == expected_status
    assert result.get("execution_results", {}).get("summary", {}).get(
        "passed", 0
    ) == expected_passed
    assert Path(result["report_path"]).is_file()
    if expected_status == "rejected":
        assert "execution_results" not in result


def test_approval_assigns_ids_to_legacy_test_requests(
    tmp_path: Path,
    local_server: str,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=True,
    )
    request_path = tmp_path / "legacy-request.json"
    write_api_request(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["tests"][0].pop("test_case_id")
    request_path.write_text(json.dumps(request), encoding="utf-8")

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "legacy-checkpoints.sqlite",
    ) as workflow:
        paused = workflow.invoke(
            {
                "test_request_path": str(request_path),
                "run_id": "legacy-approval-run",
            }
        )
        assert paused["test_cases"][0]["test_case_id"] == "CASE-0001"
        result = workflow.resume(
            "legacy-approval-run",
            {"decision": "approve"},
        )

    assert result["status"] == "completed"
    assert result["execution_results"]["summary"]["passed"] == 1


def test_partial_approval_executes_only_selected_cases(
    tmp_path: Path,
    local_server: str,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=True,
    )
    request_path = tmp_path / "partial-request.json"
    write_api_request(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    second_case = dict(request["tests"][0])
    second_case["test_case_id"] = "TC-SECOND"
    second_case["name"] = "Second health check"
    request["tests"].append(second_case)
    request_path.write_text(json.dumps(request), encoding="utf-8")

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "partial-checkpoints.sqlite",
    ) as workflow:
        workflow.invoke(
            {
                "test_request_path": str(request_path),
                "run_id": "partial-approval-run",
            }
        )
        result = workflow.resume(
            "partial-approval-run",
            {"approved_test_case_ids": ["TC-HEALTH"]},
        )

    assert result["approval_decision"] == "partial"
    assert result["execution_results"]["summary"] == {
        "total": 2,
        "passed": 1,
        "failed": 0,
        "skipped": 1,
    }


def test_failed_node_keeps_error_and_still_writes_history(
    tmp_path: Path,
    local_server: str,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=False,
    )
    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "failure-checkpoints.sqlite",
    ) as workflow:
        result = workflow.invoke({"run_id": "invalid-input-run"})

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "read_input"
    assert "exactly one" in result["errors"][0]["message"]
    assert Path(result["report_path"]).is_file()
    assert Path(result["history_path"]).is_file()


def test_invalid_test_request_fails_validation_before_execution(
    tmp_path: Path,
    local_server: str,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=False,
    )
    request_path = tmp_path / "invalid-request.json"
    write_api_request(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["tests"][0]["steps"][0]["method"] = "TRACE"
    request_path.write_text(json.dumps(request), encoding="utf-8")

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "invalid-request-checkpoints.sqlite",
    ) as workflow:
        result = workflow.invoke(
            {
                "test_request_path": str(request_path),
                "run_id": "invalid-test-run",
            }
        )

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "validate_test_cases"
    assert "supported method" in result["errors"][0]["message"]
    assert "execution_results" not in result


def test_execution_failures_are_collected_in_workflow_report(
    tmp_path: Path,
    local_server: str,
) -> None:
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=False,
    )
    request_path = tmp_path / "failing-request.json"
    write_api_request(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["tests"][0]["steps"][0]["path"] = "/api/missing"
    request_path.write_text(json.dumps(request), encoding="utf-8")

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "failure-analysis-checkpoints.sqlite",
    ) as workflow:
        result = workflow.invoke(
            {
                "test_request_path": str(request_path),
                "run_id": "failed-test-run",
            }
        )

    assert result["status"] == "completed"
    assert result["execution_results"]["summary"]["failed"] == 1
    assert result["failure_analysis"][0]["test_case_id"] == "TC-HEALTH"
    assert result["failure_analysis"][0]["error"]


def test_email_failure_keeps_completed_execution_state(
    tmp_path: Path,
    local_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_QA_AGENT_EMAIL_USERNAME", "qa@example.invalid")
    monkeypatch.setenv("AI_QA_AGENT_EMAIL_PASSWORD", "email-secret-for-test")
    config_path = write_config(
        tmp_path,
        local_server,
        require_approval=False,
        email_enabled=True,
    )
    request_path = tmp_path / "email-request.json"
    write_api_request(request_path)

    def fail_email(settings: Any, subject: str, body: str) -> None:
        raise RuntimeError(
            f"{subject} for {settings.email.sender}: SMTP unavailable "
            f"({len(body)} message characters)."
        )

    with QAWorkflow(
        config_path=config_path,
        dotenv_path=tmp_path / "missing.env",
        checkpoint_path=tmp_path / "email-failure-checkpoints.sqlite",
        dependencies=WorkflowDependencies(email_sender=fail_email),
    ) as workflow:
        result = workflow.invoke(
            {
                "test_request_path": str(request_path),
                "run_id": "email-failure-run",
            }
        )

    assert result["status"] == "completed"
    assert result["execution_results"]["summary"]["passed"] == 1
    assert result["errors"][-1]["stage"] == "send_email"
    assert "password" not in result["settings_snapshot"]["email"]
    assert "email-secret-for-test" not in json.dumps(result)
    assert json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))[
        "status"
    ] == "completed"
