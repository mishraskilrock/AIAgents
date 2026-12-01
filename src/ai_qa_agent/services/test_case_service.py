"""Generate, persist, review, and execute test cases."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ai_qa_agent.agents.test_planning_agent import TestPlanningAgent
from ai_qa_agent.execution_service import ExecutionService
from ai_qa_agent.services.requirement_service import RequirementService
from ai_qa_agent.test_requests import (
    ApprovalStatus,
    TestCase,
    load_test_cases,
)


class TestCaseServiceError(ValueError):
    """Raised when generated test cases cannot be reviewed or persisted."""


class TestCaseService:
    """Coordinate generated test-case lifecycle without duplicating execution."""

    def __init__(
        self,
        requirement_service: RequirementService,
        test_planning_agent: TestPlanningAgent,
    ) -> None:
        self.requirement_service = requirement_service
        self.test_planning_agent = test_planning_agent

    def generate(
        self,
        requirement: str,
        requirement_reference: str | None = None,
    ) -> list[TestCase]:
        """Analyze requirement text and generate executable pending test cases."""
        analysis = self.requirement_service.analyze(
            requirement,
            requirement_reference,
        )
        return self.test_planning_agent.plan(analysis)

    def generate_and_save(
        self,
        requirement: str,
        output_path: str | Path,
        requirement_reference: str | None = None,
    ) -> list[TestCase]:
        """Generate cases, persist their metadata, and return the cases."""
        test_cases = self.generate(requirement, requirement_reference)
        self.save(test_cases, output_path)
        return test_cases

    @staticmethod
    def save(test_cases: list[TestCase], output_path: str | Path) -> None:
        """Save executable steps and review metadata as structured JSON."""
        path = Path(output_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            serialized = [
                _serialize_test_case(test_case)
                for test_case in test_cases
            ]
            path.write_text(
                json.dumps({"tests": serialized}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise TestCaseServiceError(
                f"Unable to save generated test cases to '{path}'."
            ) from exc

    @staticmethod
    def load(
        input_path: str | Path,
        resolve_placeholders: bool = True,
    ) -> list[TestCase]:
        """Load saved cases, optionally preserving unresolved secret placeholders."""
        return load_test_cases(input_path, resolve_placeholders=resolve_placeholders)

    def set_approval_status(
        self,
        input_path: str | Path,
        test_case_id: str,
        status: ApprovalStatus | str,
    ) -> TestCase:
        """Update one case's approval state and persist it without resolving secrets."""
        try:
            approval_status = ApprovalStatus(status)
        except ValueError as exc:
            raise TestCaseServiceError(
                "Approval status must be pending, approved, or rejected."
            ) from exc

        path = Path(input_path)
        test_cases = self.load(path, resolve_placeholders=False)
        for index, test_case in enumerate(test_cases):
            if test_case.test_case_id == test_case_id:
                updated_case = replace(test_case, approval_status=approval_status)
                test_cases[index] = updated_case
                self.save(test_cases, path)
                return updated_case
        raise TestCaseServiceError(
            f"Test case ID '{test_case_id}' was not found in '{path}'."
        )

    def execute_file(
        self,
        input_path: str | Path,
        execution_service: ExecutionService,
        output_path: str | Path | None = None,
    ) -> dict[str, object]:
        """Load saved cases and delegate execution and approval gating."""
        test_cases = self.load(input_path)
        return execution_service.execute(test_cases, output_path)


def _serialize_test_case(test_case: TestCase) -> dict[str, Any]:
    serialized = asdict(test_case)
    serialized["approval_status"] = getattr(
        test_case.approval_status,
        "value",
        test_case.approval_status,
    )
    serialized["name"] = test_case.name
    serialized["title"] = test_case.title or test_case.name
    serialized["expected_results"] = test_case.expected_results
    serialized["steps"] = test_case.steps
    serialized["test_data"] = test_case.test_data
    return serialized
