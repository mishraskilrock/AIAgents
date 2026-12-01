"""Streamlit dashboard smoke tests and API URL validation."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.api_client import DashboardApiClient, DashboardApiError


def test_dashboard_shows_setup_guidance_without_api_url(
    monkeypatch,
) -> None:
    monkeypatch.delenv("AI_QA_AGENT_DASHBOARD_API_URL", raising=False)
    app_path = Path(__file__).parents[1] / "dashboard" / "app.py"

    result = AppTest.from_file(str(app_path)).run()

    assert not result.exception
    assert any(
        "AI_QA_AGENT_DASHBOARD_API_URL" in element.value
        for element in result.error
    )


def test_dashboard_loads_api_settings_from_dotenv(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("AI_QA_AGENT_DASHBOARD_API_URL", raising=False)
    (tmp_path / ".env").write_text(
        "AI_QA_AGENT_DASHBOARD_API_URL=http://127.0.0.1:1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    app_path = Path(__file__).parents[1] / "dashboard" / "app.py"

    result = AppTest.from_file(str(app_path)).run()

    assert not any(
        "AI_QA_AGENT_DASHBOARD_API_URL" in element.value
        for element in result.error
    )


def test_dashboard_api_client_rejects_embedded_credentials() -> None:
    try:
        DashboardApiClient("https://user:password@example.invalid")
    except DashboardApiError as exc:
        assert "without embedded credentials" in str(exc)
    else:
        raise AssertionError("Expected an unsafe API URL to be rejected.")
