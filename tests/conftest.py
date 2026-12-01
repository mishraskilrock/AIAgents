"""Local deterministic HTTP fixture for execution integration tests."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

import pytest


@pytest.fixture(autouse=True)
def isolate_project_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep local test outcomes independent of the host environment."""
    for variable in (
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
        "AI_QA_AGENT_API_HOST",
        "AI_QA_AGENT_API_PORT",
        "AI_QA_AGENT_API_KEY",
        "AI_QA_AGENT_PROJECTS_CONFIG",
        "AI_QA_AGENT_DASHBOARD_API_URL",
    ):
        monkeypatch.delenv(variable, raising=False)


HTML_PAGE = """<!doctype html>
<html>
<head><title>QA Demo</title></head>
<body>
  <h1 id="page-title">Welcome to QA Demo</h1>
  <label for="username">Username</label><input id="username">
  <label for="password">Password</label><input id="password" type="password">
  <button id="login" onclick="document.querySelector('#welcome').textContent =
    'Welcome, ' + document.querySelector('#username').value;
    document.querySelector('#welcome').hidden = false;">Log in</button>
  <p id="welcome" hidden></p>
  <label><input id="terms" type="checkbox"> Accept terms</label>
  <label><input id="standard" type="radio" name="plan-type"> Standard</label>
  <select id="plan"><option value="basic">Basic</option>
    <option value="premium">Premium</option></select>
</body>
</html>"""


class FixtureHandler(BaseHTTPRequestHandler):
    """Serve predictable HTML and API resources without external dependencies."""

    def do_GET(self) -> None:
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif self.path == "/api/health":
            self._json_response(200, {"status": "ok"})
        elif self.path == "/api/secure":
            authenticated = self.headers.get("Authorization") == "Bearer test-token"
            self._json_response(
                200 if authenticated else 401,
                {"authenticated": authenticated},
            )
        elif self.path == "/api/basic":
            expected = "Basic " + base64.b64encode(b"test-user:test-password").decode()
            authenticated = self.headers.get("Authorization") == expected
            self._json_response(
                200 if authenticated else 401,
                {"authenticated": authenticated},
            )
        else:
            self._json_response(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in {"/api/echo", "/api/register"}:
            self._json_response(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self._json_response(201, body)

    def do_PUT(self) -> None:
        self._write_json_request()

    def do_PATCH(self) -> None:
        self._write_json_request()

    def do_DELETE(self) -> None:
        if self.path != "/api/resource/1":
            self._json_response(404, {"error": "not found"})
            return
        self.send_response(204)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return

    def _json_response(self, status_code: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _write_json_request(self) -> None:
        if self.path != "/api/resource/1":
            self._json_response(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self._json_response(200, body)


@pytest.fixture
def local_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
