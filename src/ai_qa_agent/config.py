"""Load and validate application settings from YAML and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from string import Formatter
from typing import Any
from urllib.parse import urlparse

import yaml
from dotenv import load_dotenv
from ai_qa_agent.notifications.recipients import parse_recipients


class ConfigurationError(ValueError):
    """Raised when application configuration is missing or invalid."""


@dataclass(frozen=True)
class AttachmentConfig:
    """Controls which execution artifacts are attached to notifications."""

    html: bool = True
    json: bool = True
    junit: bool = True
    screenshots: bool = False
    logs: bool = False
    max_file_size_mb: int = 10


@dataclass(frozen=True)
class EmailConfig:
    """SMTP settings, with credentials supplied only through the environment."""

    enabled: bool
    smtp_host: str
    smtp_port: int
    use_tls: bool
    sender: str
    recipients: tuple[str, ...]
    username: str = field(repr=False)
    password: str = field(repr=False)
    cc: tuple[str, ...] = ()
    bcc: tuple[str, ...] = ()
    subject_template: str = "{project} - {status} ({execution_id})"
    send_conditions: tuple[str, ...] = ("after_every_execution",)
    attachments: AttachmentConfig = field(default_factory=AttachmentConfig)


@dataclass(frozen=True)
class Settings:
    """Validated application settings used by the startup layer."""

    application_name: str
    environment: str
    base_url: str
    browser_type: str
    headless: bool
    timeout_seconds: int
    retry_count: int
    llm_provider: str
    llm_model: str
    llm_endpoint: str
    llm_timeout_seconds: int
    require_test_approval: bool
    report_directory: Path
    email: EmailConfig = field(repr=False)
    self_healing_enabled: bool = False
    locator_healing_attempts: int = 1
    locator_healing_confidence: float = 0.85


def load_config(
    config_path: str | Path = Path("config") / "config.yaml",
    dotenv_path: str | Path | None = None,
    notifications_path: str | Path | None = None,
) -> Settings:
    """Load YAML settings, apply environment overrides, then validate them.

    Non-empty environment values override YAML values. The dotenv file is
    optional; values already present in the process environment take precedence.
    """
    selected_dotenv = Path(dotenv_path) if dotenv_path is not None else Path(".env")
    load_dotenv(dotenv_path=selected_dotenv, override=False)

    selected_config = Path(config_path)
    if not selected_config.is_file():
        raise ConfigurationError(
            f"Configuration file not found: '{selected_config}'."
        )

    try:
        with selected_config.open("r", encoding="utf-8") as config_file:
            data = yaml.safe_load(config_file)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark is not None else ""
        problem = getattr(exc, "problem", None) or "invalid YAML syntax"
        raise ConfigurationError(
            f"Invalid YAML in '{selected_config}'{location}: {problem}."
        ) from exc
    except OSError as exc:
        raise ConfigurationError(
            f"Unable to read configuration file '{selected_config}'."
        ) from exc

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigurationError("The YAML configuration root must be a mapping.")

    application = _section(data, "application")
    browser = _section(data, "browser")
    execution = _section(data, "execution")
    llm = _section(data, "llm")
    test_generation = _section(data, "test_generation")
    reports = _section(data, "reports")
    email = _section(data, "email")
    forbidden_email_keys = {"username", "password", "smtp_username", "smtp_password"}
    if forbidden_email_keys.intersection(email):
        raise ConfigurationError(
            "Email credentials must be provided through environment variables, "
            "not YAML."
        )

    application_name = _required_string(
        _value(application, "name", "AI_QA_AGENT_APPLICATION_NAME"),
        "application.name",
    )
    environment = _required_string(
        _value(application, "environment", "AI_QA_AGENT_ENVIRONMENT"),
        "application.environment",
    )
    base_url = _required_string(
        _value(application, "base_url", "AI_QA_AGENT_BASE_URL"),
        "application.base_url",
    )
    _validate_base_url(base_url, "application.base_url")

    browser_type = _required_string(
        _value(browser, "type", "AI_QA_AGENT_BROWSER_TYPE", "chromium"),
        "browser.type",
    ).lower()
    if browser_type not in {"chromium", "firefox", "webkit"}:
        raise ConfigurationError(
            "browser.type must be one of: chromium, firefox, webkit."
        )

    headless = _as_bool(
        _value(browser, "headless", "AI_QA_AGENT_HEADLESS", True),
        "browser.headless",
    )
    timeout_seconds = _as_int(
        _value(execution, "timeout_seconds", "AI_QA_AGENT_TIMEOUT_SECONDS", 30),
        "execution.timeout_seconds",
    )
    retry_count = _as_int(
        _value(execution, "retry_count", "AI_QA_AGENT_RETRY_COUNT", 1),
        "execution.retry_count",
    )
    if timeout_seconds <= 0:
        raise ConfigurationError("execution.timeout_seconds must be greater than 0.")
    if retry_count < 0:
        raise ConfigurationError("execution.retry_count cannot be negative.")

    llm_provider = _optional_string(
        _value(llm, "provider", "AI_QA_AGENT_LLM_PROVIDER", ""),
        "llm.provider",
    )
    llm_model = _optional_string(
        _value(llm, "model", "AI_QA_AGENT_LLM_MODEL", ""),
        "llm.model",
    )
    llm_endpoint = _optional_string(
        _value(llm, "endpoint", "AI_QA_AGENT_LLM_ENDPOINT", ""),
        "llm.endpoint",
    )
    llm_timeout_seconds = _as_int(
        _value(llm, "timeout_seconds", "AI_QA_AGENT_LLM_TIMEOUT_SECONDS", 120),
        "llm.timeout_seconds",
    )
    if bool(llm_provider) != bool(llm_model):
        raise ConfigurationError(
            "llm.provider and llm.model must either both be configured or both "
            "be empty."
        )
    if llm_provider and not llm_endpoint:
        raise ConfigurationError(
            "Configuration 'llm.endpoint' is required when an LLM provider is set."
        )
    if llm_endpoint:
        _validate_base_url(llm_endpoint, "llm.endpoint")
    if llm_timeout_seconds <= 0:
        raise ConfigurationError("llm.timeout_seconds must be greater than 0.")

    self_healing_enabled = _as_bool(
        _value(
            _section(data, "self_healing"),
            "enabled",
            "AI_QA_AGENT_SELF_HEALING_ENABLED",
            False,
        ),
        "self_healing.enabled",
    )
    locator_healing_attempts = _as_int(
        _value(
            _section(data, "self_healing"),
            "max_attempts",
            "AI_QA_AGENT_LOCATOR_HEALING_ATTEMPTS",
            1,
        ),
        "self_healing.max_attempts",
    )
    locator_healing_confidence = _as_float(
        _value(
            _section(data, "self_healing"),
            "confidence_threshold",
            "AI_QA_AGENT_LOCATOR_HEALING_CONFIDENCE",
            0.85,
        ),
        "self_healing.confidence_threshold",
    )
    if locator_healing_attempts < 0:
        raise ConfigurationError(
            "self_healing.max_attempts cannot be negative."
        )
    if not 0 <= locator_healing_confidence <= 1:
        raise ConfigurationError(
            "self_healing.confidence_threshold must be between 0 and 1."
        )
    if self_healing_enabled and (
        not llm_provider or not llm_model or not llm_endpoint
    ):
        raise ConfigurationError(
            "self_healing.enabled requires llm.provider, llm.model, and "
            "llm.endpoint to be configured."
        )

    require_test_approval = _as_bool(
        _value(
            test_generation,
            "require_approval",
            "AI_QA_AGENT_REQUIRE_APPROVAL",
            True,
        ),
        "test_generation.require_approval",
    )

    report_directory = Path(
        _required_string(
            _value(reports, "directory", "AI_QA_AGENT_REPORT_DIRECTORY", "reports"),
            "reports.directory",
        )
    )

    selected_notifications_path = (
        Path(notifications_path)
        if notifications_path is not None
        else selected_config.parent / "notifications.yaml"
    )
    if notifications_path is not None and not selected_notifications_path.is_file():
        raise ConfigurationError(
            f"Notifications configuration file not found: "
            f"'{selected_notifications_path}'."
        )
    notification_email = (
        _load_notification_email(selected_notifications_path)
        if selected_notifications_path.is_file()
        else _legacy_notification_email(email)
    )
    email_config = _notification_email_config(notification_email)
    _validate_email(email_config)

    return Settings(
        application_name=application_name,
        environment=environment,
        base_url=base_url,
        browser_type=browser_type,
        headless=headless,
        timeout_seconds=timeout_seconds,
        retry_count=retry_count,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_endpoint=llm_endpoint,
        llm_timeout_seconds=llm_timeout_seconds,
        require_test_approval=require_test_approval,
        report_directory=report_directory,
        email=email_config,
        self_healing_enabled=self_healing_enabled,
        locator_healing_attempts=locator_healing_attempts,
        locator_healing_confidence=locator_healing_confidence,
    )


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ConfigurationError(f"Configuration section '{name}' must be a mapping.")
    return value


def _value(
    section: dict[str, Any],
    key: str,
    environment_variable: str,
    default: Any = None,
) -> Any:
    environment_value = _environment_value(environment_variable)
    if environment_value:
        return environment_value
    return section.get(key, default)


def _environment_value(name: str) -> str:
    value = os.getenv(name, "")
    return value.strip()


def _required_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"Required configuration '{field_name}' is missing.")
    return value.strip()


def _optional_string(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ConfigurationError(f"Configuration '{field_name}' must be a string.")
    return value.strip()


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ConfigurationError(
        f"Configuration '{field_name}' must be a boolean "
        "(true/false, yes/no, 1/0, or on/off)."
    )


def _as_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ConfigurationError(f"Configuration '{field_name}' must be an integer.")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise ConfigurationError(
                f"Configuration '{field_name}' must be an integer."
            ) from exc
    raise ConfigurationError(f"Configuration '{field_name}' must be an integer.")


def _as_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(f"Configuration '{field_name}' must be a number.")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise ConfigurationError(
                f"Configuration '{field_name}' must be a number."
            ) from exc
    raise ConfigurationError(f"Configuration '{field_name}' must be a number.")


def _load_notification_email(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Invalid YAML in '{path}': "
            f"{getattr(exc, 'problem', None) or 'invalid YAML syntax'}."
        ) from exc
    except OSError as exc:
        raise ConfigurationError(f"Unable to read notifications config '{path}'.") from exc
    if not isinstance(data, dict):
        raise ConfigurationError("Notifications YAML root must be a mapping.")
    email = data.get("email", {})
    if not isinstance(email, dict):
        raise ConfigurationError("Notifications section 'email' must be a mapping.")
    if _contains_credential_key(data):
        raise ConfigurationError(
            "SMTP credentials must be provided through environment variables, "
            "not YAML."
        )
    return email


def _legacy_notification_email(email: dict[str, Any]) -> dict[str, Any]:
    return {
        **email,
        "smtp": {
            "host": email.get("smtp_host", ""),
            "port": email.get("smtp_port", 587),
            "use_tls": email.get("use_tls", True),
        },
    }


def _notification_email_config(email: dict[str, Any]) -> EmailConfig:
    smtp = email.get("smtp", {})
    if not isinstance(smtp, dict):
        raise ConfigurationError("Notifications 'email.smtp' must be a mapping.")
    attachments_data = email.get("attachments", {})
    if not isinstance(attachments_data, dict):
        raise ConfigurationError(
            "Notifications 'email.attachments' must be a mapping."
        )

    def parse_list(
        key: str,
        environment_variable: str,
    ) -> tuple[str, ...]:
        value = _value(email, key, environment_variable, [])
        try:
            return parse_recipients(value, f"email.{key}")
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    enabled_value = _first_environment_value(
        ("AI_QA_AGENT_NOTIFICATIONS_ENABLED", "AI_QA_AGENT_EMAIL_ENABLED")
    )
    enabled = _as_bool(
        enabled_value if enabled_value is not None else email.get("enabled", False),
        "email.enabled",
    )
    subject_template = _optional_string(
        _value(
            email,
            "subject_template",
            "AI_QA_AGENT_EMAIL_SUBJECT_TEMPLATE",
            "{project} - {status} ({execution_id})",
        ),
        "email.subject_template",
    )
    if not subject_template:
        raise ConfigurationError("Notifications 'email.subject_template' cannot be empty.")
    _validate_subject_template(subject_template)

    conditions = _string_values(
        _value(
            email,
            "send_conditions",
            "AI_QA_AGENT_EMAIL_SEND_CONDITIONS",
            ["after_every_execution"],
        ),
        "email.send_conditions",
    )
    supported_conditions = {
        "after_every_execution",
        "failure_only",
        "completion_only",
        "failure_or_recovery_failure",
    }
    if not conditions or not set(conditions).issubset(supported_conditions):
        raise ConfigurationError(
            "Notifications 'email.send_conditions' must contain one or more of: "
            + ", ".join(sorted(supported_conditions))
            + "."
        )

    attachment_config = AttachmentConfig(
        html=_as_bool(
            attachments_data.get("html", True),
            "email.attachments.html",
        ),
        json=_as_bool(
            attachments_data.get("json", True),
            "email.attachments.json",
        ),
        junit=_as_bool(
            attachments_data.get("junit", True),
            "email.attachments.junit",
        ),
        screenshots=_as_bool(
            attachments_data.get("screenshots", False),
            "email.attachments.screenshots",
        ),
        logs=_as_bool(
            attachments_data.get("logs", False),
            "email.attachments.logs",
        ),
        max_file_size_mb=_as_int(
            attachments_data.get("max_file_size_mb", 10),
            "email.attachments.max_file_size_mb",
        ),
    )
    if attachment_config.max_file_size_mb <= 0:
        raise ConfigurationError(
            "Notifications 'email.attachments.max_file_size_mb' must be greater than 0."
        )

    return EmailConfig(
        enabled=enabled,
        smtp_host=_optional_string(
            _value(smtp, "host", "AI_QA_AGENT_EMAIL_SMTP_HOST", ""),
            "email.smtp.host",
        ),
        smtp_port=_as_int(
            _value(smtp, "port", "AI_QA_AGENT_EMAIL_SMTP_PORT", 587),
            "email.smtp.port",
        ),
        use_tls=_as_bool(
            _value(smtp, "use_tls", "AI_QA_AGENT_EMAIL_USE_TLS", True),
            "email.smtp.use_tls",
        ),
        sender=_optional_string(
            _value(email, "sender", "AI_QA_AGENT_EMAIL_SENDER", ""),
            "email.sender",
        ),
        recipients=parse_list("recipients", "AI_QA_AGENT_EMAIL_RECIPIENTS"),
        cc=parse_list("cc", "AI_QA_AGENT_EMAIL_CC"),
        bcc=parse_list("bcc", "AI_QA_AGENT_EMAIL_BCC"),
        subject_template=subject_template,
        send_conditions=conditions,
        attachments=attachment_config,
        username=_environment_value("AI_QA_AGENT_EMAIL_USERNAME"),
        password=_environment_value("AI_QA_AGENT_EMAIL_PASSWORD"),
    )


def _contains_credential_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            key.lower() in {"username", "password", "smtp_username", "smtp_password"}
            or _contains_credential_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_credential_key(item) for item in value)
    return False


def _string_values(value: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        items = value.split(",") if value.strip() else []
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        items = value
    else:
        raise ConfigurationError(
            f"Configuration '{field_name}' must be a list of strings."
        )
    return tuple(item.strip() for item in items if item.strip())


def _first_environment_value(names: tuple[str, ...]) -> str | None:
    for name in names:
        value = _environment_value(name)
        if value:
            return value
    return None


def _validate_subject_template(template: str) -> None:
    allowed = {
        "project",
        "environment",
        "execution_id",
        "status",
        "passed",
        "failed",
        "skipped",
    }
    try:
        fields = {
            field_name
            for _, field_name, _, _ in Formatter().parse(template)
            if field_name is not None
        }
    except ValueError as exc:
        raise ConfigurationError("Invalid placeholder in email subject template.") from exc
    unknown = fields - allowed
    if unknown:
        raise ConfigurationError(
            "Unsupported email subject placeholders: "
            + ", ".join(sorted(unknown))
            + "."
        )


def _validate_base_url(base_url: str, field_name: str) -> None:
    parsed = urlparse(base_url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ConfigurationError(
            f"Configuration '{field_name}' must include a valid port."
        ) from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ConfigurationError(
            f"Configuration '{field_name}' must be an absolute HTTP or HTTPS URL "
            "without embedded credentials."
        )


def _validate_email(email: EmailConfig) -> None:
    if not 1 <= email.smtp_port <= 65535:
        raise ConfigurationError("Configuration 'email.smtp_port' must be 1-65535.")
    if email.username and not email.password:
        raise ConfigurationError(
            "AI_QA_AGENT_EMAIL_PASSWORD is required when an SMTP username is set."
        )
    if email.password and not email.username:
        raise ConfigurationError(
            "AI_QA_AGENT_EMAIL_USERNAME is required when an SMTP password is set."
        )
    if email.enabled:
        missing = [
            field_name
            for field_name, value in (
                ("email.smtp_host", email.smtp_host),
                ("email.sender", email.sender),
                (
                    "email.recipients/cc/bcc",
                    email.recipients or email.cc or email.bcc,
                ),
            )
            if not value
        ]
        if missing:
            raise ConfigurationError(
                "Email is enabled but required settings are missing: "
                + ", ".join(missing)
                + "."
            )
        try:
            sender_addresses = parse_recipients(email.sender, "email.sender")
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        if len(sender_addresses) != 1:
            raise ConfigurationError(
                "Configuration 'email.sender' must contain one email address."
            )
