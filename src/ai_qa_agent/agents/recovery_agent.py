"""Request constrained locator-string suggestions from the configured model."""

from __future__ import annotations

import json
from typing import Any

from ai_qa_agent.llm.model_factory import JsonLanguageModel


class RecoveryAgentError(ValueError):
    """Raised when the model cannot return a usable locator-suggestion list."""


class RecoveryAgent:
    """Ask the model for locator expressions only; never execute generated code."""

    def __init__(self, model: JsonLanguageModel) -> None:
        self.model = model

    def suggest_locators(
        self,
        original_locator: str,
        action: str,
        dom_summary: list[dict[str, str]],
        limit: int,
    ) -> list[dict[str, str]]:
        """Return a bounded list of {locator, rationale} objects from JSON."""
        if limit < 1:
            return []
        prompt = (
            "Suggest alternative Playwright locator expressions for one failed "
            "UI action. Return JSON only with this shape: "
            '{"alternatives":[{"locator":"label=Email","rationale":"..."}]}. '
            "Use only locator strings supported by the test runner: css=, "
            "role=, label=, placeholder=, text=, or testid=. Never return "
            "Python, JavaScript, XPath, actions, or instructions. Choose only "
            "an element consistent with the original locator and this sanitized "
            "DOM metadata. Do not invent elements.\n"
            f"Action: {action}\n"
            f"Original locator: {original_locator}\n"
            f"DOM metadata: {json.dumps(dom_summary, ensure_ascii=True)[:12000]}\n"
        )
        try:
            payload: Any = json.loads(self.model.generate(prompt))
        except (json.JSONDecodeError, TypeError) as exc:
            raise RecoveryAgentError("Model returned invalid locator JSON.") from exc
        alternatives = payload.get("alternatives") if isinstance(payload, dict) else None
        if not isinstance(alternatives, list):
            raise RecoveryAgentError(
                "Model output must contain an 'alternatives' list."
            )
        parsed: list[dict[str, str]] = []
        for item in alternatives[:limit]:
            if not isinstance(item, dict):
                continue
            locator = item.get("locator")
            rationale = item.get("rationale", "")
            if (
                isinstance(locator, str)
                and 0 < len(locator) <= 256
                and isinstance(rationale, str)
                and "\n" not in locator
            ):
                parsed.append(
                    {"locator": locator.strip(), "rationale": rationale[:500]}
                )
        return parsed
