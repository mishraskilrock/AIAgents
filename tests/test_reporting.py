"""Focused tests for report formats and notification delivery."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import replace
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from ai_qa_agent.config import load_config
from ai_qa_agent.notifications.email_sender import EmailSender
from ai_qa_agent.services.report_service import ReportArtifacts, ReportService


def _write_configuration(directory: Path, *, email_enabled: bool = False) -> Path:
    config_path = directory / "config.yaml"
    config_path.write_text(
        """\
application:
  name: Reporting Test
  environment: test
  base_url: http://example.invalid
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
  require_approval: false
reports:
  directory: reports
""",
        encoding="utf-8",
    )
    if email_enabled:
        (directory / "notifications.yaml").write_text(
            """\
email:
  enabled: true
  recipients: [to@example.invalid]
  cc: [cc@example.invalid]
  bcc: [hidden@example.invalid]
  sender: qa@example.invalid
  subject_template: "{project} {status} {execution_id} {failed}"
  send_conditions: [after_every_execution]
  smtp:
    host: smtp.example.invalid
    port: 587
    use_tls: true
  attachments:
    html: true
    json: true
    junit: true
    logs: false
    screenshots: false
    max_file_size_mb: 1
""",
            encoding="utf-8",
        )
    return config_path


def test_generates_sanitized_html_json_and_junit_reports(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("TEST_API_TOKEN", "report-secret")
    settings = load_config(
        _write_configuration(tmp_path),
        tmp_path / "missing.env",
    )
    screenshot = tmp_path / "failure.png"
    screenshot.write_bytes(b"png")
    cases = [
        {
            "test_case_id": "TC-PASS",
            "name": "passed case",
            "test_type": "ui",
            "steps": [{"action": "fill", "value": "report-secret"}],
            "expected_results": [{"type": "text", "value": "Welcome"}],
            "test_data": {"password": "report-secret"},
        },
        {
            "test_case_id": "TC-FAIL",
            "name": "<script>alert(1)</script>",
            "test_type": "api",
            "steps": [{"method": "GET", "path": "/health"}],
            "expected_results": [],
        },
    ]
    results = {
        "results": [
            {
                "test_case_id": "TC-PASS",
                "name": "passed case",
                "test_type": "ui",
                "status": "passed",
                "duration_seconds": 1.25,
                "healing_status": "recovered",
            },
            {
                "test_case_id": "TC-FAIL",
                "name": "<script>alert(1)</script>",
                "test_type": "api",
                "status": "failed",
                "duration_seconds": 0.75,
                "error": "request failed with report-secret",
                "failure_category": "flaky_test",
                "screenshot": str(screenshot),
            },
        ]
    }

    artifacts = ReportService(settings).generate(
        results,
        cases,
        execution_id="report-run",
        project=settings.application_name,
        environment=settings.environment,
        status="completed",
        started_at="2025-01-01T00:00:00+00:00",
        ended_at="2025-01-01T00:00:02+00:00",
        failure_analysis=[{"name": "failed case", "analysis": "retry network"}],
    )

    assert artifacts.report["summary"] == {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "skipped": 0,
        "flaky": 1,
        "healed": 1,
    }
    assert set(("html", "json", "junit", "screenshots")).issubset(artifacts.paths)
    assert all(
        isinstance(artifacts.paths[key], Path) and artifacts.paths[key].is_file()
        for key in ("html", "json", "junit")
    )
    json_text = Path(artifacts.paths["json"]).read_text(encoding="utf-8")
    html_text = Path(artifacts.paths["html"]).read_text(encoding="utf-8")
    assert "report-secret" not in json_text
    assert "report-secret" not in html_text
    assert "test_data" not in json_text
    assert "&lt;script&gt;" in html_text
    assert "<failure" in Path(artifacts.paths["junit"]).read_text(encoding="utf-8")
    xml_root = ET.parse(Path(artifacts.paths["junit"])).getroot()
    assert xml_root.attrib["tests"] == "2"
    assert xml_root.attrib["failures"] == "1"


def test_email_uses_configured_conditions_and_keeps_bcc_private(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("AI_QA_AGENT_EMAIL_USERNAME", "smtp-user")
    monkeypatch.setenv("AI_QA_AGENT_EMAIL_PASSWORD", "smtp-secret")
    settings = load_config(
        _write_configuration(tmp_path, email_enabled=True),
        tmp_path / "missing.env",
    )
    captured: dict[str, Any] = {}

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int) -> None:
            captured["connection"] = (host, port, timeout)

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def starttls(self, **_: Any) -> None:
            captured["tls"] = True

        def login(self, username: str, password: str) -> None:
            captured["login"] = (username, password)

        def send_message(
            self,
            message: EmailMessage,
            *,
            from_addr: str,
            to_addrs: tuple[str, ...],
        ) -> None:
            captured["message"] = message
            captured["from"] = from_addr
            captured["envelope_recipients"] = to_addrs

    monkeypatch.setattr("smtplib.SMTP", FakeSMTP)
    report_path = tmp_path / "report.json"
    report_path.write_text("{}", encoding="utf-8")
    artifacts = ReportArtifacts(
        report={
            "project": "Reporting Test",
            "environment": "test",
            "execution_id": "run-1",
            "status": "completed",
            "summary": {
                "total": 1,
                "passed": 1,
                "failed": 0,
                "skipped": 0,
                "flaky": 0,
                "healed": 0,
            },
            "tests": [],
        },
        paths={"json": report_path},
    )

    result = ReportService(settings).send_email(artifacts)

    assert result["status"] == "sent"
    message = captured["message"]
    assert message["Subject"] == "Reporting Test completed run-1 0"
    assert message["To"] == "to@example.invalid"
    assert message["Cc"] == "cc@example.invalid"
    assert message["Bcc"] is None
    assert captured["envelope_recipients"] == (
        "to@example.invalid",
        "cc@example.invalid",
        "hidden@example.invalid",
    )
    assert captured["login"] == ("smtp-user", "smtp-secret")
    assert "smtp-secret" not in repr(settings)


def test_email_conditions_select_only_matching_executions(
    tmp_path: Path,
) -> None:
    settings = load_config(
        _write_configuration(tmp_path, email_enabled=True),
        tmp_path / "missing.env",
        notifications_path=tmp_path / "notifications.yaml",
    )
    email = settings.email
    sender = EmailSender()
    failure_only = replace(email, send_conditions=("failure_only",))
    success = {
        "status": "completed",
        "summary": {"failed": 0},
        "tests": [],
    }
    failure = {
        "status": "completed",
        "summary": {"failed": 1},
        "tests": [],
    }

    assert sender.should_send(failure_only, success) is False
    assert sender.should_send(failure_only, failure) is True
