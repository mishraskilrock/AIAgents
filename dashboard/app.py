"""Streamlit dashboard for projects, run history, results, and report downloads."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st
import yaml
from dotenv import load_dotenv

from dashboard.api_client import DashboardApiClient, DashboardApiError

_MAX_UPLOAD_BYTES = 2 * 1024 * 1024


def main() -> None:
    """Render the QA Agent dashboard."""
    load_dotenv(Path(".env"), override=False)
    st.set_page_config(
        page_title="AI QA Agent",
        page_icon=":material/bug_report:",
        layout="wide",
    )
    st.title("AI QA Agent")
    api_url = os.getenv("AI_QA_AGENT_DASHBOARD_API_URL", "").strip()
    if not api_url:
        st.error("Set AI_QA_AGENT_DASHBOARD_API_URL before starting the dashboard.")
        return
    try:
        client = DashboardApiClient(
            api_url,
            os.getenv("AI_QA_AGENT_API_KEY", ""),
        )
        projects = client.list_projects()
    except DashboardApiError as exc:
        st.error(str(exc))
        st.info(
            "Check that the API is running and that the dashboard API key "
            "matches the API configuration."
        )
        return
    if not projects:
        st.info("No projects are configured in the project registry.")
        return

    with st.sidebar:
        st.header("Project")
        project_ids = [project["project_id"] for project in projects]
        selected_project = st.selectbox(
            "Select project",
            project_ids,
            format_func=lambda value: _project_label(projects, value),
            key="selected_project",
        )
        project = next(
            item for item in projects if item["project_id"] == selected_project
        )
        selected_environment = st.selectbox(
            "Select environment",
            project["environments"],
            key="selected_environment",
        )
        st.button("Refresh dashboard", key="refresh_dashboard")

    try:
        project_config = client.read_project_config(
            selected_project,
            selected_environment,
        )
        runs = client.list_runs(selected_project, selected_environment)
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    with st.expander("Selected environment configuration"):
        st.json(project_config)

    st.subheader("Submit test request")
    uploaded_request = st.file_uploader(
        "Upload a JSON or YAML test request",
        type=["json", "yaml", "yml"],
        key="test_request_upload",
    )
    if project_config["approval_required"]:
        st.warning(
            "This environment requires approved test cases. Cases not marked "
            "`approved` will be skipped by the execution service."
        )
    submitted = st.button(
        "Trigger execution",
        type="primary",
        disabled=uploaded_request is None,
        key="trigger_execution",
    )
    if submitted and uploaded_request is not None:
        try:
            if uploaded_request.size > _MAX_UPLOAD_BYTES:
                raise ValueError("The uploaded test request exceeds the 2 MiB limit.")
            request_data = _parse_request(uploaded_request.getvalue())
            response = client.start_run(
                selected_project,
                selected_environment,
                request_data["tests"],
            )
        except (DashboardApiError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state["selected_execution_id"] = response["execution_id"]
            st.success(
                f"Execution {response['execution_id']} was queued."
            )

    st.subheader("Execution history")
    if not runs:
        st.info("No executions have been recorded for this environment.")
        return
    st.dataframe(
        [
            {
                "Execution ID": run["execution_id"],
                "Status": run["status"],
                "Submitted": run["submitted_at"],
                "Passed": run["summary"].get("passed", 0),
                "Failed": run["summary"].get("failed", 0),
                "Skipped": run["summary"].get("skipped", 0),
            }
            for run in runs
        ],
        hide_index=True,
        use_container_width=True,
    )

    run_ids = [run["execution_id"] for run in runs]
    current_run_id = st.session_state.get("selected_execution_id")
    default_index = run_ids.index(current_run_id) if current_run_id in run_ids else 0
    selected_run_id = st.selectbox(
        "View execution",
        run_ids,
        index=default_index,
        key="view_execution",
    )
    st.session_state["selected_execution_id"] = selected_run_id
    try:
        run_status = client.get_run_status(selected_run_id)
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    st.subheader("Execution status")
    st.write(f"**{run_status['status'].title()}** — `{selected_run_id}`")
    if run_status.get("error"):
        st.error(run_status["error"])
    if run_status["status"] not in {"completed", "failed"}:
        st.info("The run is still in progress. Refresh the dashboard to update it.")
        return

    try:
        results = client.get_run_results(selected_run_id)
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    summary = results["summary"]
    metric_columns = st.columns(5)
    for column, label, key in zip(
        metric_columns,
        ("Total", "Passed", "Failed", "Skipped", "Healed"),
        ("total", "passed", "failed", "skipped", "healed"),
    ):
        column.metric(label, summary.get(key, 0))

    st.subheader("Test results")
    st.dataframe(
        [
            {
                "Test": test["name"],
                "Type": test["test_type"],
                "Status": test["status"],
                "Duration (s)": test["duration_seconds"],
                "Failure category": test.get("failure_category"),
                "Healing": test.get("healing_status"),
            }
            for test in results["tests"]
        ],
        hide_index=True,
        use_container_width=True,
    )
    for failure in results["failure_details"]:
        with st.expander(f"Failure: {failure['name']}"):
            st.write(failure.get("failure_category") or "Unclassified")
            st.code(failure.get("error") or "No error details were recorded.")
            if failure.get("screenshot"):
                st.caption(f"Screenshot: {failure['screenshot']}")

    st.subheader("Reports")
    download_columns = st.columns(3)
    for column, report_format, label, mime_type in (
        (download_columns[0], "html", "Download HTML", "text/html"),
        (download_columns[1], "json", "Download JSON", "application/json"),
        (download_columns[2], "junit", "Download JUnit XML", "application/xml"),
    ):
        try:
            data = client.get_report(selected_run_id, report_format)
        except DashboardApiError as exc:
            column.warning(f"{label}: {exc}")
        else:
            column.download_button(
                label,
                data=data,
                file_name=f"{selected_run_id}.{_extension(report_format)}",
                mime=mime_type,
                key=f"download_{selected_run_id}_{report_format}",
            )


def _project_label(projects: list[dict[str, Any]], project_id: str) -> str:
    project = next(item for item in projects if item["project_id"] == project_id)
    return project["name"]


def _parse_request(payload: bytes) -> dict[str, Any]:
    try:
        text = payload.decode("utf-8")
        if not text.strip():
            raise ValueError("The uploaded test request is empty.")
        request = json.loads(text) if text.lstrip().startswith(("{", "[")) else yaml.safe_load(text)
    except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError("The uploaded file must contain valid JSON or YAML.") from exc
    if not isinstance(request, dict) or not isinstance(request.get("tests"), list):
        raise ValueError("The test request must contain a 'tests' list.")
    if not request["tests"]:
        raise ValueError("The test request must contain at least one test.")
    return request


def _extension(report_format: str) -> str:
    return "xml" if report_format == "junit" else report_format


if __name__ == "__main__":
    main()
