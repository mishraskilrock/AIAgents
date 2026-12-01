"""Build and run the resumable LangGraph QA workflow."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from ai_qa_agent.orchestrator.checkpoints import WorkflowCheckpointStore
from ai_qa_agent.orchestrator.nodes import WorkflowDependencies, build_nodes
from ai_qa_agent.orchestrator.routing import (
    route_after_approval,
    route_after_approval_request,
    route_after_configuration,
    route_after_generation,
    route_after_input,
    route_after_requirement_analysis,
    route_after_validation,
)
from ai_qa_agent.orchestrator.state import QAAgentState


def build_workflow(
    checkpointer: BaseCheckpointSaver | None = None,
    dependencies: WorkflowDependencies | None = None,
) -> CompiledStateGraph:
    """Compile the workflow graph; use an in-memory saver if none is supplied."""
    nodes = build_nodes(dependencies)
    graph = StateGraph(QAAgentState)
    for name, node in nodes.items():
        graph.add_node(name, node)

    graph.add_edge(START, "load_configuration")
    graph.add_conditional_edges(
        "load_configuration",
        route_after_configuration,
        {"read_input": "read_input", "analyze_failures": "analyze_failures"},
    )
    graph.add_conditional_edges(
        "read_input",
        route_after_input,
        {
            "analyze_requirement": "analyze_requirement",
            "validate_test_cases": "validate_test_cases",
            "analyze_failures": "analyze_failures",
        },
    )
    graph.add_conditional_edges(
        "analyze_requirement",
        route_after_requirement_analysis,
        {
            "generate_test_cases": "generate_test_cases",
            "analyze_failures": "analyze_failures",
        },
    )
    graph.add_conditional_edges(
        "generate_test_cases",
        route_after_generation,
        {
            "validate_test_cases": "validate_test_cases",
            "analyze_failures": "analyze_failures",
        },
    )
    graph.add_conditional_edges(
        "validate_test_cases",
        route_after_validation,
        {
            "prepare_approval": "prepare_approval",
            "execute_tests": "execute_tests",
            "analyze_failures": "analyze_failures",
        },
    )
    graph.add_conditional_edges(
        "prepare_approval",
        route_after_approval_request,
        {
            "await_approval": "await_approval",
            "analyze_failures": "analyze_failures",
        },
    )
    graph.add_conditional_edges(
        "await_approval",
        route_after_approval,
        {
            "execute_tests": "execute_tests",
            "analyze_failures": "analyze_failures",
        },
    )
    graph.add_edge("execute_tests", "analyze_failures")
    graph.add_edge("analyze_failures", "generate_report")
    graph.add_edge("generate_report", "send_email")
    graph.add_edge("send_email", "store_history")
    graph.add_edge("store_history", END)
    return graph.compile(
        checkpointer=(
            checkpointer if checkpointer is not None else MemorySaver()
        )
    )


class QAWorkflow:
    """Persistent workflow facade with invoke, resume, and state inspection."""

    def __init__(
        self,
        config_path: str | Path = Path("config") / "config.yaml",
        dotenv_path: str | Path | None = None,
        checkpoint_path: str | Path = Path("reports") / "workflow-checkpoints.sqlite",
        dependencies: WorkflowDependencies | None = None,
    ) -> None:
        self.config_path = str(config_path)
        self.dotenv_path = str(dotenv_path) if dotenv_path is not None else None
        self.checkpoint_store = WorkflowCheckpointStore(checkpoint_path)
        try:
            self.graph = build_workflow(
                checkpointer=self.checkpoint_store.checkpointer,
                dependencies=dependencies,
            )
        except Exception:
            self.checkpoint_store.close()
            raise

    def invoke(
        self,
        workflow_input: dict[str, Any],
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a workflow and persist all checkpoints under its thread ID."""
        initial = dict(workflow_input)
        initial.setdefault("run_id", str(uuid.uuid4()))
        initial.setdefault("config_path", self.config_path)
        initial.setdefault("dotenv_path", self.dotenv_path)
        selected_thread = thread_id or str(initial["run_id"])
        return self.graph.invoke(
            initial,
            config={"configurable": {"thread_id": selected_thread}},
        )

    def resume(
        self,
        thread_id: str,
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        """Resume a paused approval node with the human decision."""
        return self.graph.invoke(
            Command(resume=decision),
            config={"configurable": {"thread_id": thread_id}},
        )

    def get_state(self, thread_id: str):
        """Return the persisted LangGraph snapshot for a workflow thread."""
        return self.graph.get_state(
            config={"configurable": {"thread_id": thread_id}}
        )

    def close(self) -> None:
        """Close the SQLite checkpoint store."""
        self.checkpoint_store.close()

    def __enter__(self) -> QAWorkflow:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
