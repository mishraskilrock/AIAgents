"""Generate validated, executable test cases from analyzed requirements."""

from __future__ import annotations

from ai_qa_agent.llm.model_factory import JsonLanguageModel
from ai_qa_agent.llm.output_validator import (
    GeneratedTestCaseBundle,
    OutputValidator,
    RequirementAnalysis,
)
from ai_qa_agent.llm.prompt_manager import PromptManager
from ai_qa_agent.test_requests import ApprovalStatus, TestCase


class TestPlanningAgent:
    """Generate a complete set of executable test scenarios."""

    def __init__(
        self,
        model: JsonLanguageModel,
        prompt_manager: PromptManager | None = None,
        output_validator: OutputValidator | None = None,
    ) -> None:
        self.model = model
        self.prompt_manager = prompt_manager or PromptManager()
        self.output_validator = output_validator or OutputValidator()

    def plan(self, requirement: RequirementAnalysis) -> list[TestCase]:
        """Generate all required scenario categories and map them to engine cases."""
        schema = GeneratedTestCaseBundle.model_json_schema()
        prompt = self.prompt_manager.test_plan_prompt(
            requirement.model_dump(),
            schema,
        )
        raw_output = self.model.generate(prompt)
        bundle = self.output_validator.validate_test_cases(
            raw_output,
            correction_callback=lambda invalid, error: self.model.generate(
                self.prompt_manager.correction_prompt(invalid, error, schema)
            ),
            expected_reference=requirement.requirement_reference,
        )

        return [
            TestCase(
                name=test_case.title,
                title=test_case.title,
                test_case_id=test_case.test_case_id,
                requirement_reference=test_case.requirement_reference,
                scenario_type=test_case.scenario_type,
                preconditions=test_case.preconditions,
                test_type=test_case.test_type,
                steps=test_case.steps,
                test_data=test_case.test_data,
                expected_results=test_case.expected_results,
                priority=test_case.priority,
                automation_feasibility=test_case.automation_feasibility,
                approval_status=ApprovalStatus.PENDING,
            )
            for test_case in bundle.test_cases
        ]
