# AI QA Agent

The project provides centralized YAML and environment configuration,
structured logging, deterministic UI/API test execution, and configurable
AI-assisted test-case generation. LangGraph connects these components with
checkpointed approval, execution, reporting, and notification workflows.

## Setup on Windows

From the `AIAgents` project directory, create and activate a virtual environment,
then install the project and its test dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
python -m playwright install chromium
```

Set `AI_QA_AGENT_BASE_URL` in `.env` to the application environment you want to
configure. Optional LLM and email settings can also be supplied there. Secrets,
including SMTP credentials, belong only in `.env` or the process environment.
Non-sensitive defaults are in [config/config.yaml](./config/config.yaml).

## API, dashboard, and Jenkins

Install the optional dashboard dependency when using Streamlit:

```powershell
python -m pip install -e ".[dev,dashboard]"
```

Configure projects and environments in [config/projects.yaml](./config/projects.yaml).
Each environment maps to a YAML application configuration path relative to the
registry file. The API binds to `127.0.0.1:8000` by default and loads
`AI_QA_AGENT_API_HOST`, `AI_QA_AGENT_API_PORT`, and `AI_QA_AGENT_API_KEY` from
the process environment or `.env`.

```powershell
ai-qa-agent-api
```

Loopback access works without an API key unless `AI_QA_AGENT_API_KEY` is set.
Configure a key to require bearer authentication for all clients; binding to a
non-loopback address also requires a key. Do not expose the API publicly without
additional deployment controls and authentication policy.

The dashboard reads `AI_QA_AGENT_DASHBOARD_API_URL` and, when configured,
`AI_QA_AGENT_API_KEY` from `.env` or the process environment:

```powershell
streamlit run dashboard/app.py
```

Upload a JSON or YAML request containing a `tests` list. The API validates
bounded test-case payloads and permits only project/environment pairs in the
registry; targets must remain on the configured application origin. The
interactive API docs are available at `http://127.0.0.1:8000/docs`. Key routes:

- `GET /api/projects` and `GET /api/projects/{project_id}/config`
- `POST /api/runs`, then `GET /api/runs/{execution_id}` for status
- `GET /api/runs/{execution_id}/results` for sanitized results
- `GET /api/runs/{execution_id}/reports/{html|json|junit}` for report downloads

The [Jenkinsfile](./Jenkinsfile) triggers the configured API, publishes JUnit,
and archives downloaded reports. Configure `QA_API_URL`, project/environment
IDs, the request file, and a Jenkins Secret Text credential ID for the API key.
The Jenkins agent must have Python and the project dependencies installed.

To enable test generation, configure `AI_QA_AGENT_LLM_PROVIDER=ollama`,
`AI_QA_AGENT_LLM_MODEL`, and `AI_QA_AGENT_LLM_ENDPOINT` in `.env`. The endpoint
must point to your Ollama server; the model identifier is supplied by your
configuration. Set `AI_QA_AGENT_REQUIRE_APPROVAL` to control execution gating.

Generate and persist cases from requirement text:

```powershell
@'
from pathlib import Path
from ai_qa_agent.config import load_config
from ai_qa_agent.llm.model_factory import ModelFactory
from ai_qa_agent.agents.requirement_agent import RequirementAgent
from ai_qa_agent.agents.test_planning_agent import TestPlanningAgent
from ai_qa_agent.services.requirement_service import RequirementService
from ai_qa_agent.services.test_case_service import TestCaseService

settings = load_config()
model = ModelFactory.create_model(settings)
try:
    requirements = RequirementService(RequirementAgent(model))
    cases = TestCaseService(requirements, TestPlanningAgent(model))
    cases.generate_and_save(
        "Users can register with a valid email address.",
        Path("generated_test_cases.json"),
    )
finally:
    model.close()
'@ | python -
```

Generated cases start in `pending` approval. Use `TestCaseService.set_approval_status`
to mark a case `approved` or `rejected`; when approval is required, the execution
service skips cases that are not approved.

Run the unit and local integration tests:

```powershell
python -m ai_qa_agent
python -m pytest
```

The test suite includes three UI cases and seven API cases in
[execution_requests.json](./tests/data/execution_requests.json). Its local
HTTP fixture provides deterministic HTML and API responses; no external test
service is required. UI failure screenshots and JSON results are written under
the configured report directory. Per-case structured execution logs are written
to `reports/execution.log` as JSON Lines, and result records are written to
`reports/results.json`.

API test requests may provide `headers`, `json`, and `auth` (`basic` or
`bearer`). Secret values can use `${env:VARIABLE_NAME}` placeholders; regular
`${key}` placeholders refer to a case's `test_data`. The runner supports
Chromium UI actions for navigation, click, fill, select, checkbox/radio, and
waiting, and assertions for URL, title, visibility, text, checked, and enabled
state.

## LangGraph workflow

The workflow accepts either requirement text or a JSON/YAML test-request path.
It stores state in SQLite checkpoints under `reports/workflow-checkpoints.sqlite`
by default, while workflow reports and run history use the configured report
directory. Supply a stable `run_id` to make the workflow thread easy to resume.

```powershell
@'
from ai_qa_agent.orchestrator.graph import QAWorkflow

with QAWorkflow() as workflow:
    result = workflow.invoke(
        {
            "requirement": "Users can register with a valid email address.",
            "run_id": "registration-check",
        }
    )
    if result.get("__interrupt__"):
        print(result["__interrupt__"])
    # Resume only after a human has reviewed the request:
    # result = workflow.resume("registration-check", {"decision": "approve"})
    print(result["status"], result.get("report_path"))
'@ | python -
```

When approval is required, the first invocation pauses with an approval request
and persists its checkpoint. Resume it with `workflow.resume(thread_id, decision)`,
using `{"decision": "approve"}`, `{"decision": "reject"}`, or
`{"approved_test_case_ids": ["TC-001"]}`. Reopening `QAWorkflow` with the same
checkpoint path allows resuming after a process restart. The workflow writes a
JSON, HTML, and JUnit XML report plus JSON Lines history. Report files are
written under `<reports directory>\<run id>\`. The report includes test steps,
execution timing, failure evidence, healing metadata, logs, and workflow
failure analysis; test data and detected environment secrets are excluded.
Failure analysis is deterministic and does not make extra LLM calls.

## Reports and email notifications

Configure notification behavior in [config/notifications.yaml](./config/notifications.yaml).
Email is disabled by default. Configure SMTP host, port, sender, To/CC/BCC
recipients, subject template, send conditions, and attachment limits there.
SMTP credentials are read from `.env` using
`AI_QA_AGENT_EMAIL_USERNAME` and `AI_QA_AGENT_EMAIL_PASSWORD`; do not store them
in YAML. Environment overrides are available for email enabled state,
recipients, CC/BCC, subject template, and send conditions.

Supported `send_conditions` are `after_every_execution`, `failure_only`,
`completion_only`, and `failure_or_recovery_failure`. Set attachment toggles
for HTML, JSON, JUnit, logs, and screenshots; report attachments are enabled
by default, while logs and screenshots are opt-in. Email delivery errors are
recorded as workflow errors and do not discard execution results or reports.

## Controlled locator recovery

Locator recovery is disabled by default. To enable it, configure the existing
LLM provider, model, and endpoint, then set `self_healing.enabled: true` in
`config/config.yaml` or `AI_QA_AGENT_SELF_HEALING_ENABLED=true` in `.env`.
`self_healing.max_attempts` bounds candidate evaluations; at most one action
retry is performed per failed step. `self_healing.confidence_threshold` must
be between `0` and `1`.

Only locator-related UI action failures are considered. The workflow saves the
original screenshot and a bounded DOM metadata snapshot without input values,
asks the configured model for locator strings, and requires a unique, visible,
action-compatible candidate above the confidence threshold. The generated
response is parsed as data; model-produced code or actions are never executed.
Potentially state-changing steps (`click`, `select`, checkbox/radio changes)
must explicitly set `healing_authorized: true` in that test step. Assertions
are never changed, and a recovered test is reported passed only if the
unchanged assertions pass. Original failure screenshots, candidate decisions,
and healed execution metadata are retained in the execution result and
`reports/healing_history.jsonl`.

The failure classifier uses deterministic error and step evidence and does not
make additional LLM calls. Categories include locator, assertion, application,
environment, timeout, test-data, network, and flaky failures. These features
do not modify locators in saved test definitions.
