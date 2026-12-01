"""Tests for YAML, dotenv, and environment configuration loading."""

from pathlib import Path

import pytest

from ai_qa_agent.config import ConfigurationError, load_config
from ai_qa_agent.main import start_app


VALID_CONFIG = """\
application:
  name: Test Application
  environment: test
  base_url: https://qa.example.invalid
browser:
  type: chromium
  headless: true
execution:
  timeout_seconds: 20
  retry_count: 2
llm:
  provider: ""
  model: ""
  endpoint: ""
  timeout_seconds: 120
test_generation:
  require_approval: true
reports:
  directory: test-reports
email:
  enabled: false
  smtp_host: ""
  smtp_port: 587
  use_tls: true
  sender: ""
  recipients: []
"""

CONFIG_ENVIRONMENT_VARIABLES = (
    "AI_QA_AGENT_APPLICATION_NAME",
    "AI_QA_AGENT_ENVIRONMENT",
    "AI_QA_AGENT_BASE_URL",
    "AI_QA_AGENT_BROWSER_TYPE",
    "AI_QA_AGENT_HEADLESS",
    "AI_QA_AGENT_TIMEOUT_SECONDS",
    "AI_QA_AGENT_RETRY_COUNT",
    "AI_QA_AGENT_LLM_PROVIDER",
    "AI_QA_AGENT_LLM_MODEL",
    "AI_QA_AGENT_LLM_ENDPOINT",
    "AI_QA_AGENT_LLM_TIMEOUT_SECONDS",
    "AI_QA_AGENT_REQUIRE_APPROVAL",
    "AI_QA_AGENT_SELF_HEALING_ENABLED",
    "AI_QA_AGENT_LOCATOR_HEALING_ATTEMPTS",
    "AI_QA_AGENT_LOCATOR_HEALING_CONFIDENCE",
    "AI_QA_AGENT_REPORT_DIRECTORY",
    "AI_QA_AGENT_EMAIL_ENABLED",
    "AI_QA_AGENT_EMAIL_SMTP_HOST",
    "AI_QA_AGENT_EMAIL_SMTP_PORT",
    "AI_QA_AGENT_EMAIL_USE_TLS",
    "AI_QA_AGENT_EMAIL_SENDER",
    "AI_QA_AGENT_EMAIL_RECIPIENTS",
    "AI_QA_AGENT_EMAIL_CC",
    "AI_QA_AGENT_EMAIL_BCC",
    "AI_QA_AGENT_EMAIL_SUBJECT_TEMPLATE",
    "AI_QA_AGENT_EMAIL_SEND_CONDITIONS",
    "AI_QA_AGENT_NOTIFICATIONS_ENABLED",
    "AI_QA_AGENT_EMAIL_USERNAME",
    "AI_QA_AGENT_EMAIL_PASSWORD",
)


def write_config(directory: Path, content: str = VALID_CONFIG) -> Path:
    path = directory / "config.yaml"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def isolate_configuration_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for variable in CONFIG_ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


def test_loads_yaml_and_dotenv_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_config(tmp_path)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "AI_QA_AGENT_ENVIRONMENT=staging\n"
        "AI_QA_AGENT_BASE_URL=https://staging.example.invalid\n"
        "AI_QA_AGENT_EMAIL_PASSWORD=secret-value\n"
        "AI_QA_AGENT_EMAIL_USERNAME=qa-user\n",
        encoding="utf-8",
    )
    settings = load_config(config_path, dotenv_path)

    assert settings.application_name == "Test Application"
    assert settings.environment == "staging"
    assert settings.base_url == "https://staging.example.invalid"
    assert settings.timeout_seconds == 20
    assert settings.retry_count == 2
    assert settings.email.password == "secret-value"
    assert "secret-value" not in repr(settings)


def test_process_environment_takes_precedence_over_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_config(tmp_path)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("AI_QA_AGENT_ENVIRONMENT=dotenv\n", encoding="utf-8")
    monkeypatch.setenv("AI_QA_AGENT_ENVIRONMENT", "process")

    settings = load_config(config_path, dotenv_path)

    assert settings.environment == "process"


def test_missing_required_base_url_has_clear_error(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path, VALID_CONFIG.replace("  base_url: https://qa.example.invalid\n", "")
    )

    with pytest.raises(ConfigurationError, match="application.base_url"):
        load_config(config_path, tmp_path / "missing.env")


def test_invalid_browser_is_rejected(tmp_path: Path) -> None:
    config_path = write_config(tmp_path, VALID_CONFIG.replace("type: chromium", "type: edge"))

    with pytest.raises(ConfigurationError, match="browser.type"):
        load_config(config_path, tmp_path / "missing.env")


def test_email_credentials_are_rejected_in_yaml(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        VALID_CONFIG.replace(
            '  smtp_host: ""',
            '  password: "do-not-store-here"\n  smtp_host: ""',
        ),
    )

    with pytest.raises(ConfigurationError, match="environment variables"):
        load_config(config_path, tmp_path / "missing.env")


def test_notifications_yaml_and_environment_recipient_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = write_config(tmp_path)
    notifications_path = tmp_path / "notifications.yaml"
    notifications_path.write_text(
        """\
email:
  enabled: false
  recipients: [default@example.invalid]
  cc: [default-cc@example.invalid]
  bcc: []
  sender: qa@example.invalid
  subject_template: "{project} {failed}"
  send_conditions: [failure_only]
  smtp:
    host: smtp.example.invalid
    port: 465
    use_tls: true
  attachments:
    html: false
    json: true
    junit: false
    screenshots: false
    logs: false
    max_file_size_mb: 2
""",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "AI_QA_AGENT_EMAIL_CC",
        "override-1@example.invalid, override-2@example.invalid",
    )

    settings = load_config(
        config_path,
        tmp_path / "missing.env",
        notifications_path,
    )

    assert settings.email.recipients == ("default@example.invalid",)
    assert settings.email.cc == (
        "override-1@example.invalid",
        "override-2@example.invalid",
    )
    assert settings.email.send_conditions == ("failure_only",)
    assert settings.email.attachments.html is False
    assert settings.email.attachments.max_file_size_mb == 2


def test_notifications_yaml_rejects_embedded_smtp_credentials(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)
    notifications_path = tmp_path / "notifications.yaml"
    notifications_path.write_text(
        "email:\n  enabled: false\n  smtp:\n    password: unsafe\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="environment variables"):
        load_config(
            config_path,
            tmp_path / "missing.env",
            notifications_path,
        )


def test_explicit_missing_notifications_file_is_reported(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)

    with pytest.raises(
        ConfigurationError,
        match="Notifications configuration file not found",
    ):
        load_config(
            config_path,
            tmp_path / "missing.env",
            tmp_path / "missing-notifications.yaml",
        )


def test_notifications_yaml_rejects_invalid_recipient(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)
    notifications_path = tmp_path / "notifications.yaml"
    notifications_path.write_text(
        "email:\n  enabled: false\n  recipients: [not-an-email]\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="valid email address"):
        load_config(
            config_path,
            tmp_path / "missing.env",
            notifications_path,
        )


def test_startup_returns_validated_settings(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)

    settings = start_app(config_path, tmp_path / "missing.env")

    assert settings.application_name == "Test Application"


def test_llm_provider_requires_endpoint(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        VALID_CONFIG.replace('  provider: ""', "  provider: ollama").replace(
            '  model: ""', "  model: configured-model"
        ),
    )

    with pytest.raises(ConfigurationError, match="llm.endpoint"):
        load_config(config_path, tmp_path / "missing.env")


def test_llm_endpoint_and_approval_can_be_overridden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_config(
        tmp_path,
        VALID_CONFIG.replace('  provider: ""', "  provider: ollama").replace(
            '  model: ""', "  model: configured-model"
        ).replace('  endpoint: ""', "  endpoint: http://ollama.example.invalid"),
    )
    monkeypatch.setenv(
        "AI_QA_AGENT_LLM_ENDPOINT",
        "http://ollama-override.example.invalid",
    )
    monkeypatch.setenv("AI_QA_AGENT_REQUIRE_APPROVAL", "false")

    settings = load_config(config_path, tmp_path / "missing.env")

    assert settings.llm_model == "configured-model"
    assert settings.llm_endpoint == "http://ollama-override.example.invalid"
    assert settings.require_test_approval is False


def test_locator_healing_configuration_is_validated_and_overridable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = write_config(
        tmp_path,
        VALID_CONFIG.replace('  provider: ""', "  provider: ollama")
        .replace('  model: ""', "  model: configured-model")
        .replace('  endpoint: ""', "  endpoint: http://ollama.example.invalid")
        + "\nself_healing:\n  enabled: true\n  max_attempts: 2\n  confidence_threshold: 0.9\n",
    )
    monkeypatch.setenv("AI_QA_AGENT_LOCATOR_HEALING_ATTEMPTS", "1")

    settings = load_config(config_path, tmp_path / "missing.env")

    assert settings.self_healing_enabled is True
    assert settings.locator_healing_attempts == 1
    assert settings.locator_healing_confidence == 0.9


def test_enabling_locator_healing_requires_configured_llm(
    tmp_path: Path,
) -> None:
    config_path = write_config(
        tmp_path,
        VALID_CONFIG + "\nself_healing:\n  enabled: true\n",
    )

    with pytest.raises(ConfigurationError, match="requires llm.provider"):
        load_config(config_path, tmp_path / "missing.env")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("max_attempts", "-1", "cannot be negative"),
        ("confidence_threshold", "1.1", "between 0 and 1"),
    ],
)
def test_invalid_locator_healing_configuration_has_clear_error(
    tmp_path: Path,
    field: str,
    value: str,
    message: str,
) -> None:
    config_path = write_config(
        tmp_path,
        VALID_CONFIG
        + f"\nself_healing:\n  enabled: false\n  {field}: {value}\n",
    )

    with pytest.raises(ConfigurationError, match=message):
        load_config(config_path, tmp_path / "missing.env")
