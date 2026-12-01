"""Small, independently testable LangGraph workflow nodes."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langgraph.types import interrupt

from ai_qa_agent.agents.failure_analysis_agent import FailureAnalysisAgent
from ai_qa_agent.agents.requirement_agent import RequirementAgent
from ai_qa_agent.agents.test_planning_agent import TestPlanningAgent
from ai_qa_agent.config import AttachmentConfig, EmailConfig, Settings, load_config
from ai_qa_agent.execution_service import ExecutionService
from ai_qa_agent.engines.base_engine import TestExecutionError
from ai_qa_agent.llm.model_factory import JsonLanguageModel, ModelFactory
from ai_qa_agent.llm.output_validator import RequirementAnalysis
from ai_qa_agent.notifications.email_sender import EmailSender
from ai_qa_agent.services.requirement_service import RequirementService
from ai_qa_agent.services.report_service import ReportArtifacts, ReportService
from ai_qa_agent.services.test_case_service import TestCaseService
from ai_qa_agent.test_requests import ApprovalStatus, TestCase

from ai_qa_agent.orchestrator.state import QAAgentState, WorkflowError

logger = logging.getLogger(__name__)
_ENV_PLACEHOLDER = re.compile(r"\$\{env:([^{}]+)\}")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_UI_ACTIONS = {
    "navigate",
    "click",
    "fill",
    "select",
    "check",
    "check_checkbox",
    "check_radio",
    "uncheck",
    "uncheck_checkbox",
    "wait",
}
_UI_ASSERTIONS = {
    "url_contains",
    "title",
    "visible",
    "hidden",
    "enabled",
    "checked",
    "text",
}
_API_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
_API_ASSERTIONS = {"status_code", "body_contains", "json"}


@dataclass(frozen=True)
class WorkflowDependencies:
    """Replaceable I/O boundaries used by workflow nodes and integration tests."""

    settings_loader: Callable[..., Settings] = load_config
    model_factory: Callable[[Settings], JsonLanguageModel] = ModelFactory.create_model
    execution_service_factory: Callable[[Settings], ExecutionService] = ExecutionService
    email_sender: Callable[[Settings, str, str], None] | None = None
    report_service_factory: Callable[[Settings], ReportService] = ReportService


WorkflowNode = Callable[[QAAgentState], dict[str, Any]]


def build_nodes(
    dependencies: WorkflowDependencies | None = None,
) -> dict[str, WorkflowNode]:
    """Create workflow node callables with explicit, testable dependencies."""
    deps = dependencies or WorkflowDependencies()

    def load_configuration(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            settings = _load_settings(state, deps)
            return {
                "configuration": {
                    "application_name": settings.application_name,
                    "environment": settings.environment,
                    "report_directory": str(settings.report_directory),
                    "require_test_approval": settings.require_test_approval,
                    "email_enabled": settings.email.enabled,
                },
                "settings_snapshot": _settings_snapshot(settings),
                "approval_required": settings.require_test_approval,
                "started_at": state.get("started_at")
                or datetime.now(timezone.utc).isoformat(),
                "run_id": state.get("run_id") or str(uuid.uuid4()),
                "status": "running",
            }

        return _guard(state, "load_configuration", action)

    def read_input(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            requirement = state.get("requirement", "").strip()
            test_request_path = state.get("test_request_path", "").strip()
            if bool(requirement) == bool(test_request_path):
                raise ValueError(
                    "Provide exactly one of 'requirement' or 'test_request_path'."
                )
            run_id = state.get("run_id") or str(uuid.uuid4())
            if (
                not isinstance(run_id, str)
                or not _RUN_ID.fullmatch(run_id)
                or run_id in {".", ".."}
            ):
                raise ValueError(
                    "run_id must contain only letters, numbers, dots, dashes, "
                    "or underscores."
                )
            if requirement:
                return {"run_id": run_id, "requirement": requirement}

            settings = _settings_for_run(state)
            cases = TestCaseService.load(
                test_request_path,
                resolve_placeholders=False,
            )
            case_file_path = (
                settings.report_directory / run_id / "test-cases.json"
            )
            TestCaseService.save(cases, case_file_path)
            return {
                "run_id": run_id,
                "test_request_path": test_request_path,
                "case_file_path": str(case_file_path),
                "test_cases": [_case_to_data(case) for case in cases],
            }

        return _guard(state, "read_input", action)

    def analyze_requirement(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            settings = _settings_for_run(state)
            model = deps.model_factory(settings)
            try:
                analysis = RequirementService(RequirementAgent(model)).analyze(
                    state["requirement"],
                    state.get("requirement_reference"),
                )
            finally:
                _close_model(model)
            return {"requirement_analysis": analysis.model_dump()}

        return _guard(state, "analyze_requirement", action)

    def generate_test_cases(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            analysis = RequirementAnalysis.model_validate(
                state["requirement_analysis"]
            )
            settings = _settings_for_run(state)
            model = deps.model_factory(settings)
            try:
                cases = TestPlanningAgent(model).plan(analysis)
            finally:
                _close_model(model)
            case_file_path = (
                Path(settings.report_directory)
                / state["run_id"]
                / "test-cases.json"
            )
            TestCaseService.save(cases, case_file_path)
            return {
                "case_file_path": str(case_file_path),
                "test_cases": [_case_to_data(case) for case in cases],
            }

        return _guard(state, "generate_test_cases", action)

    def validate_test_cases(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            case_file_path = state.get("case_file_path")
            if not case_file_path:
                raise ValueError("No test-case file is available for validation.")
            cases = TestCaseService.load(
                case_file_path,
                resolve_placeholders=False,
            )
            if not cases:
                raise ValueError("The workflow has no test cases to validate.")
            identified_cases = [
                case
                if case.test_case_id
                else replace(case, test_case_id=f"CASE-{index:04d}")
                for index, case in enumerate(cases, start=1)
            ]
            case_ids = [
                case.test_case_id
                for case in identified_cases
                if case.test_case_id is not None
            ]
            if len(case_ids) != len(set(case_ids)):
                raise ValueError("Test case IDs must be unique within a workflow run.")
            for case in identified_cases:
                _validate_case(case)
            TestCaseService.save(identified_cases, case_file_path)
            return {
                "test_cases": [_case_to_data(case) for case in identified_cases]
            }

        return _guard(state, "validate_test_cases", action)

    def prepare_approval(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            cases = state.get("test_cases", [])
            if not cases:
                raise ValueError("Approval cannot be requested without test cases.")
            return {
                "status": "awaiting_approval",
                "approval_request": {
                    "run_id": state["run_id"],
                    "message": (
                        "Approve all cases with {'decision': 'approve'}, reject "
                        "all with {'decision': 'reject'}, or pass "
                        "{'approved_test_case_ids': [...]} for partial approval."
                    ),
                    "test_cases": [
                        {
                            "test_case_id": case.get("test_case_id"),
                            "title": case.get("title") or case.get("name"),
                            "test_type": case.get("test_type"),
                            "scenario_type": case.get("scenario_type"),
                        }
                        for case in cases
                    ],
                },
            }

        return _guard(state, "prepare_approval", action)

    def await_approval(state: QAAgentState) -> dict[str, Any]:
        # Keep interrupt outside _guard: LangGraph uses its control-flow exception
        # to pause and later resume this node from the checkpoint.
        decision = interrupt(state["approval_request"])

        def action() -> dict[str, Any]:
            ids = {
                str(case.get("test_case_id"))
                for case in state.get("test_cases", [])
                if case.get("test_case_id")
            }
            approved_ids = _approved_ids(decision, ids)
            status_by_id = {
                case_id: (
                    ApprovalStatus.APPROVED
                    if case_id in approved_ids
                    else ApprovalStatus.REJECTED
                )
                for case_id in ids
            }
            cases = [
                _case_with_approval(case, status_by_id)
                for case in state.get("test_cases", [])
            ]
            TestCaseService.save(
                [_case_from_data(case) for case in cases],
                state["case_file_path"],
            )
            decision_name = (
                "rejected"
                if not approved_ids
                else "approved"
                if approved_ids == ids
                else "partial"
            )
            return {
                "approval_decision": decision_name,
                "approved_test_case_ids": sorted(approved_ids),
                "test_cases": cases,
                "status": "running" if approved_ids else "rejected",
            }

        return _guard(state, "await_approval", action)

    def execute_tests(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            settings = _settings_for_run(state)
            cases = TestCaseService.load(state["case_file_path"])
            results_path = (
                Path(settings.report_directory)
                / state["run_id"]
                / "execution-results.json"
            )
            results = deps.execution_service_factory(settings).execute(
                cases,
                output_path=results_path,
                approval_required=settings.require_test_approval,
                run_id=state["run_id"],
            )
            safe_results = _redact_value(results, state)
            results_path.write_text(
                json.dumps(safe_results, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return {
                "execution_results": safe_results,
                "status": "completed",
            }

        return _guard(state, "execute_tests", action)

    def analyze_failures(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            results = state.get("execution_results", {}).get("results", [])
            failures = [
                {
                    "test_case_id": result.get("test_case_id"),
                    "name": result.get("name"),
                    "error": result.get("error") or "Test failed without an error message.",
                    "screenshot": result.get("screenshot"),
                    "category": FailureAnalysisAgent().classify(
                        TestExecutionError(
                            result.get("error")
                            or "Test failed without an error message."
                        )
                    ).value,
                }
                for result in results
                if result.get("status") == "failed"
            ]
            final_status = (
                "failed"
                if state.get("errors")
                else "rejected"
                if state.get("status") == "rejected"
                else "completed"
                if state.get("execution_results")
                else "failed"
            )
            return {
                "failure_analysis": failures,
                "status": final_status,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }

        return _guard(state, "analyze_failures", action)

    def generate_report(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            settings = _settings_for_run(state)
            artifacts = deps.report_service_factory(settings).generate(
                state.get("execution_results", {}),
                state.get("test_cases", []),
                execution_id=state.get("run_id", "unknown"),
                project=settings.application_name,
                environment=settings.environment,
                status=state.get("status", "failed"),
                started_at=state.get("started_at"),
                ended_at=state.get("finished_at"),
                failure_analysis=state.get("failure_analysis", []),
                requirement_analysis=state.get("requirement_analysis"),
                approval_decision=state.get("approval_decision"),
                errors=state.get("errors", []),
            )
            serialized_paths = {
                name: (
                    [str(path) for path in value]
                    if isinstance(value, list)
                    else str(value)
                )
                for name, value in artifacts.paths.items()
            }
            return {
                "report_path": str(artifacts.paths["json"]),
                "report_paths": serialized_paths,
            }

        return _guard(state, "generate_report", action)

    def send_email(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            settings = _load_settings(state, deps)
            if not settings.email.enabled:
                return {"email_sent": False}
            report_path = Path(state["report_path"])
            report = json.loads(report_path.read_text(encoding="utf-8"))
            email_sender = EmailSender()
            if not email_sender.should_send(settings.email, report):
                return {"email_sent": False, "notification_status": "skipped"}

            paths: dict[str, Path | list[Path]] = {}
            for name, value in state.get("report_paths", {}).items():
                paths[name] = (
                    [Path(item) for item in value]
                    if isinstance(value, list)
                    else Path(value)
                )
            summary = report.get("summary", {})
            subject = email_sender.format_subject(settings.email, report)
            message = (
                f"AI QA workflow {state.get('run_id')} finished with status "
                f"{report.get('status')}.\n"
                f"Passed: {summary.get('passed', 0)}; "
                f"failed: {summary.get('failed', 0)}; "
                f"skipped: {summary.get('skipped', 0)}; "
                f"flaky: {summary.get('flaky', 0)}; "
                f"healed: {summary.get('healed', 0)}.\n"
                f"Report: {state.get('report_path', 'unavailable')}."
            )
            if deps.email_sender is not None:
                deps.email_sender(settings, subject, message)
                return {"email_sent": True, "notification_status": "sent"}

            outcome = deps.report_service_factory(settings).send_email(
                ReportArtifacts(report=report, paths=paths)
            )
            if outcome.get("status") == "failed":
                raise RuntimeError(outcome.get("error", "Email delivery failed."))
            return {
                "email_sent": outcome.get("status") == "sent",
                "notification_status": outcome.get("status"),
            }

        return _guard(state, "send_email", action, preserve_status=True)

    def store_history(state: QAAgentState) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            report_directory = Path(
                state.get("configuration", {}).get(
                    "report_directory",
                    "reports",
                )
            )
            history_path = report_directory / "workflow-history.jsonl"
            summary = state.get("execution_results", {}).get("summary", {})
            entry = {
                "run_id": state.get("run_id"),
                "started_at": state.get("started_at"),
                "finished_at": state.get("finished_at"),
                "status": state.get("status", "failed"),
                "report_path": state.get("report_path"),
                "summary": summary,
                "failure_count": len(state.get("failure_analysis", [])),
                "error_count": len(state.get("errors", [])),
                "email_sent": state.get("email_sent", False),
            }
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("a", encoding="utf-8") as history_file:
                history_file.write(
                    json.dumps(entry, ensure_ascii=False) + "\n"
                )
            return {"history_path": str(history_path)}

        return _guard(state, "store_history", action)

    return {
        "load_configuration": load_configuration,
        "read_input": read_input,
        "analyze_requirement": analyze_requirement,
        "generate_test_cases": generate_test_cases,
        "validate_test_cases": validate_test_cases,
        "prepare_approval": prepare_approval,
        "await_approval": await_approval,
        "execute_tests": execute_tests,
        "analyze_failures": analyze_failures,
        "generate_report": generate_report,
        "send_email": send_email,
        "store_history": store_history,
    }


def _load_settings(state: QAAgentState, dependencies: WorkflowDependencies) -> Settings:
    return dependencies.settings_loader(
        config_path=state.get("config_path", Path("config") / "config.yaml"),
        dotenv_path=state.get("dotenv_path"),
    )


def _settings_snapshot(settings: Settings) -> dict[str, Any]:
    """Keep checkpointed config serializable and exclude SMTP credentials."""
    return {
        "application_name": settings.application_name,
        "environment": settings.environment,
        "base_url": settings.base_url,
        "browser_type": settings.browser_type,
        "headless": settings.headless,
        "timeout_seconds": settings.timeout_seconds,
        "retry_count": settings.retry_count,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_endpoint": settings.llm_endpoint,
        "llm_timeout_seconds": settings.llm_timeout_seconds,
        "require_test_approval": settings.require_test_approval,
        "report_directory": str(settings.report_directory),
        "self_healing_enabled": settings.self_healing_enabled,
        "locator_healing_attempts": settings.locator_healing_attempts,
        "locator_healing_confidence": settings.locator_healing_confidence,
        "email": {
            "enabled": settings.email.enabled,
            "smtp_host": settings.email.smtp_host,
            "smtp_port": settings.email.smtp_port,
            "use_tls": settings.email.use_tls,
            "sender": settings.email.sender,
            "recipients": list(settings.email.recipients),
            "cc": list(settings.email.cc),
            "bcc": list(settings.email.bcc),
            "subject_template": settings.email.subject_template,
            "send_conditions": list(settings.email.send_conditions),
            "attachments": {
                "html": settings.email.attachments.html,
                "json": settings.email.attachments.json,
                "junit": settings.email.attachments.junit,
                "screenshots": settings.email.attachments.screenshots,
                "logs": settings.email.attachments.logs,
                "max_file_size_mb": settings.email.attachments.max_file_size_mb,
            },
        },
    }


def _settings_for_run(state: QAAgentState) -> Settings:
    snapshot = state.get("settings_snapshot")
    if not snapshot:
        raise ValueError("The workflow has no validated settings snapshot.")
    email_data = snapshot["email"]
    attachment_data = email_data.get("attachments", {})
    email = EmailConfig(
        enabled=email_data["enabled"],
        smtp_host=email_data["smtp_host"],
        smtp_port=email_data["smtp_port"],
        use_tls=email_data["use_tls"],
        sender=email_data["sender"],
        recipients=tuple(email_data["recipients"]),
        username="",
        password="",
        cc=tuple(email_data.get("cc", [])),
        bcc=tuple(email_data.get("bcc", [])),
        subject_template=email_data.get(
            "subject_template",
            "{project} - {status} ({execution_id})",
        ),
        send_conditions=tuple(
            email_data.get("send_conditions", ["after_every_execution"])
        ),
        attachments=AttachmentConfig(
            **{
                key: value
                for key, value in attachment_data.items()
                if key in {
                    "html",
                    "json",
                    "junit",
                    "screenshots",
                    "logs",
                    "max_file_size_mb",
                }
            }
        ),
    )
    return Settings(
        application_name=snapshot["application_name"],
        environment=snapshot["environment"],
        base_url=snapshot["base_url"],
        browser_type=snapshot["browser_type"],
        headless=snapshot["headless"],
        timeout_seconds=snapshot["timeout_seconds"],
        retry_count=snapshot["retry_count"],
        llm_provider=snapshot["llm_provider"],
        llm_model=snapshot["llm_model"],
        llm_endpoint=snapshot["llm_endpoint"],
        llm_timeout_seconds=snapshot["llm_timeout_seconds"],
        require_test_approval=snapshot["require_test_approval"],
        report_directory=Path(snapshot["report_directory"]),
        email=email,
        self_healing_enabled=snapshot["self_healing_enabled"],
        locator_healing_attempts=snapshot["locator_healing_attempts"],
        locator_healing_confidence=snapshot["locator_healing_confidence"],
    )


def _guard(
    state: QAAgentState,
    stage: str,
    action: Callable[[], dict[str, Any]],
    preserve_status: bool = False,
) -> dict[str, Any]:
    try:
        return action()
    except Exception as exc:
        logger.error(
            "Workflow node failed: %s (%s)",
            stage,
            type(exc).__name__,
        )
        errors: list[WorkflowError] = list(state.get("errors", []))
        errors.append(
            {
                "stage": stage,
                "message": _redact_message(
                    f"{type(exc).__name__}: {exc}",
                    state,
                ),
            }
        )
        update: dict[str, Any] = {"errors": errors}
        if not preserve_status:
            update["status"] = "failed"
        return update


def _case_to_data(test_case: TestCase) -> dict[str, Any]:
    data = asdict(test_case)
    data["approval_status"] = test_case.approval_status.value
    return data


def _case_from_data(data: dict[str, Any]) -> TestCase:
    values = dict(data)
    values["approval_status"] = ApprovalStatus(values.get("approval_status", "pending"))
    return TestCase(**values)


def _validate_case(test_case: TestCase) -> None:
    if not test_case.expected_results:
        raise ValueError(
            f"Test case '{test_case.name}' requires at least one expected result."
        )
    if test_case.test_type == "ui":
        for index, step in enumerate(test_case.steps, start=1):
            action = step.get("action")
            if action not in _UI_ACTIONS:
                raise ValueError(
                    f"UI test '{test_case.name}' step {index} uses unsupported "
                    f"action '{action}'."
                )
            if action == "navigate":
                if not isinstance(step.get("url"), str) or not step["url"].strip():
                    raise ValueError(
                        f"UI test '{test_case.name}' step {index} requires a URL."
                    )
            elif not isinstance(step.get("locator"), str) or not step["locator"].strip():
                raise ValueError(
                    f"UI test '{test_case.name}' step {index} requires a locator."
                )
            if action in {"fill", "select"} and not isinstance(step.get("value"), str):
                raise ValueError(
                    f"UI test '{test_case.name}' step {index} requires a string value."
                )
            if action == "wait" and step.get(
                "state",
                "visible",
            ) not in {"attached", "detached", "visible", "hidden"}:
                raise ValueError(
                    f"UI test '{test_case.name}' step {index} has an invalid wait state."
                )
        for index, expected in enumerate(test_case.expected_results, start=1):
            assertion = expected.get("type")
            if assertion not in _UI_ASSERTIONS:
                raise ValueError(
                    f"UI test '{test_case.name}' expectation {index} uses "
                    f"unsupported assertion '{assertion}'."
                )
            if assertion in {"url_contains", "title"} and not isinstance(
                expected.get("value"),
                str,
            ):
                raise ValueError(
                    f"UI test '{test_case.name}' expectation {index} requires a string value."
                )
            if assertion in {"visible", "hidden", "enabled", "checked", "text"} and (
                not isinstance(expected.get("locator"), str)
                or not expected["locator"].strip()
            ):
                raise ValueError(
                    f"UI test '{test_case.name}' expectation {index} requires a locator."
                )
            if assertion == "text" and not isinstance(expected.get("value"), str):
                raise ValueError(
                    f"UI test '{test_case.name}' text expectation {index} requires a string value."
                )
        return

    for index, step in enumerate(test_case.steps, start=1):
        method = step.get("method")
        if (
            not isinstance(method, str)
            or method.upper() not in _API_METHODS
            or not isinstance(step.get("path"), str)
            or not step["path"].strip()
        ):
            raise ValueError(
                f"API test '{test_case.name}' step {index} requires a supported "
                "method and non-empty path."
            )
    for index, expected in enumerate(test_case.expected_results, start=1):
        assertion = expected.get("type")
        if assertion not in _API_ASSERTIONS:
            raise ValueError(
                f"API test '{test_case.name}' expectation {index} uses "
                f"unsupported assertion '{assertion}'."
            )
        if assertion == "status_code" and not isinstance(expected.get("value"), int):
            raise ValueError(
                f"API test '{test_case.name}' status expectation {index} "
                "requires an integer value."
            )
        if assertion == "body_contains" and not isinstance(expected.get("value"), str):
            raise ValueError(
                f"API test '{test_case.name}' body expectation {index} "
                "requires a string value."
            )
        if assertion == "json" and (
            not isinstance(expected.get("path"), str)
            or not expected["path"].strip()
            or "value" not in expected
        ):
            raise ValueError(
                f"API test '{test_case.name}' JSON expectation {index} "
                "requires a dotted path and value."
            )


def _case_with_approval(
    case: dict[str, Any],
    status_by_id: dict[str, ApprovalStatus],
) -> dict[str, Any]:
    updated = dict(case)
    test_case_id = updated.get("test_case_id")
    if test_case_id in status_by_id:
        updated["approval_status"] = status_by_id[test_case_id].value
    return updated


def _approved_ids(decision: Any, case_ids: set[str]) -> set[str]:
    if isinstance(decision, dict):
        choice = decision.get("decision")
        if choice == "approve" or decision.get("approved") is True:
            return set(case_ids)
        if choice == "reject" or decision.get("approved") is False:
            return set()
        requested = decision.get("approved_test_case_ids")
        if isinstance(requested, list) and all(
            isinstance(test_case_id, str) for test_case_id in requested
        ):
            unknown_ids = set(requested) - case_ids
            if unknown_ids:
                raise ValueError(
                    "Approval referenced unknown test case IDs: "
                    + ", ".join(sorted(unknown_ids))
                    + "."
                )
            return set(requested)
    raise ValueError(
        "Approval must use decision='approve'/'reject', approved=true/false, "
        "or an approved_test_case_ids list."
    )


def _close_model(model: JsonLanguageModel) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()


def _redact_secrets(value: Any, state: QAAgentState) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _redact_value(item, state)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _redact_value(item, state)


def _redact_value(value: Any, state: QAAgentState) -> Any:
    if isinstance(value, dict):
        return {key: _redact_value(item, state) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, state) for item in value]
    if isinstance(value, str):
        return _redact_message(value, state)
    return value


def _redact_message(message: str, state: QAAgentState) -> str:
    secret_values = {
        value
        for key, value in os.environ.items()
        if value
        and any(
            marker in key.upper()
            for marker in ("PASSWORD", "TOKEN", "SECRET", "API_KEY", "USERNAME")
        )
    }
    for case in state.get("test_cases", []):
        for value in _walk_strings(case):
            for variable in _ENV_PLACEHOLDER.findall(value):
                secret = os.getenv(variable)
                if secret:
                    secret_values.add(secret)
    for secret in sorted(secret_values, key=len, reverse=True):
        message = message.replace(secret, "[REDACTED]")
    return message


def _walk_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [
            item
            for nested in value.values()
            for item in _walk_strings(nested)
        ]
    if isinstance(value, list):
        return [
            item
            for nested in value
            for item in _walk_strings(nested)
        ]
    return []
