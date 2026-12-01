"""Accept requirement text and coordinate requirement analysis."""

from __future__ import annotations

import hashlib

from ai_qa_agent.agents.requirement_agent import RequirementAgent
from ai_qa_agent.llm.output_validator import RequirementAnalysis


class RequirementService:
    """Validate requirement input and request a normalized analysis."""

    def __init__(self, requirement_agent: RequirementAgent) -> None:
        self.requirement_agent = requirement_agent

    def analyze(
        self,
        requirement: str,
        requirement_reference: str | None = None,
    ) -> RequirementAnalysis:
        """Analyze requirement text, deriving a stable reference when omitted."""
        normalized_requirement = requirement.strip()
        if not normalized_requirement:
            raise ValueError("Requirement text cannot be empty.")
        reference = requirement_reference.strip() if requirement_reference else ""
        if not reference:
            digest = hashlib.sha256(
                normalized_requirement.encode("utf-8")
            ).hexdigest()[:12].upper()
            reference = f"REQ-{digest}"
        return self.requirement_agent.analyze(normalized_requirement, reference)
