"""Send configured execution reports via authenticated SMTP."""

from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ai_qa_agent.config import EmailConfig, Settings
from ai_qa_agent.notifications.recipients import resolve_recipients

logger = logging.getLogger(__name__)
_TEMPLATE_DIRECTORY = Path(__file__).parent / "templates"


class EmailSender:
    """Build and send report email with configured conditions and attachments."""

    def __init__(self) -> None:
        self._templates = Environment(
            loader=FileSystemLoader(_TEMPLATE_DIRECTORY),
            autoescape=select_autoescape(("html", "xml")),
        )

    def should_send(self, config: EmailConfig, report: dict[str, Any]) -> bool:
        """Apply the configured union of notification conditions."""
        if not config.enabled:
            return False
        summary = report.get("summary", {})
        failed = int(summary.get("failed", 0))
        status = report.get("status", "completed")
        recovery_failed = any(
            result.get("healing_status") in {"failed", "not_recovered"}
            for result in report.get("tests", [])
        )
        for condition in config.send_conditions:
            if condition == "after_every_execution":
                return True
            if condition == "failure_only" and (failed > 0 or status == "failed"):
                return True
            if (
                condition == "completion_only"
                and status == "completed"
                and failed == 0
            ):
                return True
            if (
                condition == "failure_or_recovery_failure"
                and (failed > 0 or recovery_failed or status == "failed")
            ):
                return True
        return False

    def send(
        self,
        settings: Settings,
        report: dict[str, Any],
        artifact_paths: dict[str, Path | list[Path]],
    ) -> dict[str, Any]:
        """Send a report email; exceptions are handled by ReportService."""
        email = settings.email
        if not self.should_send(email, report):
            return {"status": "skipped", "reason": "notification condition not met"}
        recipients = resolve_recipients(email)
        if not recipients.all:
            return {"status": "skipped", "reason": "no recipients configured"}

        message = self._build_message(email, report, artifact_paths, recipients)
        with smtplib.SMTP(email.smtp_host, email.smtp_port, timeout=30) as client:
            if email.use_tls:
                client.starttls(context=ssl.create_default_context())
            if email.username:
                client.login(email.username, email.password)
            client.send_message(
                message,
                from_addr=email.sender,
                to_addrs=recipients.all,
            )
        logger.info(
            "Execution report email sent",
            extra={
                "execution_id": report.get("execution_id"),
                "recipient_count": len(recipients.all),
            },
        )
        return {"status": "sent", "recipient_count": len(recipients.all)}

    def format_subject(self, config: EmailConfig, report: dict[str, Any]) -> str:
        """Render the validated subject template from non-sensitive report data."""
        summary = report.get("summary", {})
        return config.subject_template.format(
            project=report.get("project", ""),
            environment=report.get("environment", ""),
            execution_id=report.get("execution_id", ""),
            status=report.get("status", ""),
            passed=summary.get("passed", 0),
            failed=summary.get("failed", 0),
            skipped=summary.get("skipped", 0),
        )

    def _build_message(
        self,
        config: EmailConfig,
        report: dict[str, Any],
        artifact_paths: dict[str, Path | list[Path]],
        recipients: Any,
    ) -> EmailMessage:
        summary = report.get("summary", {})
        message = EmailMessage()
        message["Subject"] = self.format_subject(config, report)
        message["From"] = config.sender
        message["To"] = ", ".join(recipients.to)
        if recipients.cc:
            message["Cc"] = ", ".join(recipients.cc)
        report_link = str(artifact_paths.get("html", artifact_paths.get("json", "")))
        plain_body = (
            f"Execution {report.get('execution_id')} for "
            f"{report.get('project')} ({report.get('environment')}) finished "
            f"with status {report.get('status')}.\n"
            f"Passed: {summary.get('passed', 0)}; "
            f"failed: {summary.get('failed', 0)}; "
            f"skipped: {summary.get('skipped', 0)}; "
            f"flaky: {summary.get('flaky', 0)}; "
            f"healed: {summary.get('healed', 0)}.\n"
            f"Report: {report_link}"
        )
        message.set_content(plain_body)
        html_body = self._templates.get_template("email_report.html").render(
            report=report,
            report_link=report_link,
        )
        message.add_alternative(html_body, subtype="html")

        attachments = config.attachments
        selected: list[Path] = []
        for key, enabled in (
            ("html", attachments.html),
            ("json", attachments.json),
            ("junit", attachments.junit),
            ("logs", attachments.logs),
            ("screenshots", attachments.screenshots),
        ):
            if enabled:
                value = artifact_paths.get(key)
                if isinstance(value, Path):
                    selected.append(value)
                elif isinstance(value, list):
                    selected.extend(value)
        max_bytes = attachments.max_file_size_mb * 1024 * 1024
        for path in dict.fromkeys(selected):
            if not path.is_file():
                raise FileNotFoundError(f"Configured email attachment not found: '{path}'.")
            if path.stat().st_size > max_bytes:
                raise ValueError(
                    f"Email attachment '{path.name}' exceeds the configured "
                    f"limit of {attachments.max_file_size_mb} MB."
                )
            content_type = _content_type(path)
            maintype, subtype = content_type.split("/", maxsplit=1)
            message.add_attachment(
                path.read_bytes(),
                maintype=maintype,
                subtype=subtype,
                filename=path.name,
            )
        return message


def _content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".html":
        return "text/html"
    if suffix == ".json":
        return "application/json"
    if suffix == ".xml":
        return "application/xml"
    if suffix == ".png":
        return "image/png"
    if suffix in {".log", ".txt"}:
        return "text/plain"
    return "application/octet-stream"
