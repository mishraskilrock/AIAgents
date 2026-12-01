"""Analyze user-provided requirements into a validated summary."""

from __future__ import annotations

from ai_qa_agent.llm.model_factory import JsonLanguageModel
from ai_qa_agent.llm.output_validator import (
    OutputValidator,
    RequirementAnalysis,
)
from ai_qa_agent.llm.prompt_manager import PromptManager


class RequirementAgent:
    """Use a configured model to extract a requirement summary and criteria."""

    def __init__(
        self,
        model: JsonLanguageModel,
        prompt_manager: PromptManager | None = None,
        output_validator: OutputValidator | None = None,
    ) -> None:
        self.model = model
        self.prompt_manager = prompt_manager or PromptManager()
        self.output_validator = output_validator or OutputValidator()

    def analyze(
        self, requirement: str, requirement_reference: str
    ) -> RequirementAnalysis:
        """Analyze requirement text; allow one model-assisted JSON correction."""
        if not requirement.strip():
            raise ValueError("Requirement text cannot be empty.")
        if not requirement_reference.strip():
            raise ValueError("Requirement reference cannot be empty.")

        schema = RequirementAnalysis.model_json_schema()
        prompt = self.prompt_manager.requirement_analysis_prompt(
            requirement,
            requirement_reference,
            schema,
        )
        raw_output = self.model.generate(prompt)
        analysis = self.output_validator.validate_requirement(
            raw_output,
            correction_callback=lambda invalid, error: self.model.generate(
                self.prompt_manager.correction_prompt(invalid, error, schema)
            ),
            expected_reference=requirement_reference,
        )
        return analysis
