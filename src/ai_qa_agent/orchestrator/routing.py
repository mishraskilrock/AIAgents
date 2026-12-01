"""Conditional routes for the QA workflow graph."""

from __future__ import annotations

from ai_qa_agent.orchestrator.state import QAAgentState


def route_after_configuration(state: QAAgentState) -> str:
    """Route configuration errors to finalization; otherwise read the input."""
    return "analyze_failures" if state.get("errors") else "read_input"


def route_after_input(state: QAAgentState) -> str:
    """Choose requirement generation or loading an existing test request."""
    if state.get("errors"):
        return "analyze_failures"
    if state.get("requirement"):
        return "analyze_requirement"
    return "validate_test_cases"


def route_after_requirement_analysis(state: QAAgentState) -> str:
    """Continue generation only when requirement analysis succeeded."""
    return "analyze_failures" if state.get("errors") else "generate_test_cases"


def route_after_generation(state: QAAgentState) -> str:
    """Continue validation only when test generation succeeded."""
    return "analyze_failures" if state.get("errors") else "validate_test_cases"


def route_after_validation(state: QAAgentState) -> str:
    """Ask for approval when configured, otherwise execute the test cases."""
    if state.get("errors"):
        return "analyze_failures"
    return "prepare_approval" if state.get("approval_required") else "execute_tests"


def route_after_approval_request(state: QAAgentState) -> str:
    """Skip the interrupt if constructing the approval request failed."""
    return "analyze_failures" if state.get("errors") else "await_approval"


def route_after_approval(state: QAAgentState) -> str:
    """Execute only if at least one test case was approved."""
    approved_ids = set(state.get("approved_test_case_ids", []))
    return "execute_tests" if approved_ids and not state.get("errors") else "analyze_failures"
