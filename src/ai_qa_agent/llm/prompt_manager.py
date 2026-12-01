"""Build structured prompts for requirement and test scenario generation."""

from __future__ import annotations

import json
from typing import Any


class PromptManager:
    """Render task prompts and bounded JSON-repair prompts."""

    def requirement_analysis_prompt(
        self,
        requirement: str,
        requirement_reference: str,
        output_schema: dict[str, Any],
    ) -> str:
        """Ask for a normalized requirement summary as JSON."""
        return (
            "Analyze the user requirement and return exactly one JSON object. "
            "Do not include Markdown or text outside the JSON. Do not invent "
            "acceptance criteria that are not supported by the requirement. "
            f"The requirement reference must be {requirement_reference!r}.\n"
            f"JSON schema:\n{_json(output_schema)}\n"
            f"User requirement:\n{_json(requirement)}"
        )

    def test_plan_prompt(
        self,
        requirement_summary: dict[str, Any],
        output_schema: dict[str, Any],
    ) -> str:
        """Ask for executable cases covering all required scenario categories."""
        return (
            "Create executable QA test cases for the supplied requirement. "
            "Return exactly one JSON object with a test_cases array. Do not "
            "include Markdown or text outside the JSON. Include at least one "
            "case for each scenario_type: positive, negative, boundary, "
            "validation, and regression. Use only supported deterministic "
            "test actions and assertions. Do not invent application URLs, "
            "credentials, or endpoints; use relative paths and placeholders "
            "where the requirement does not specify values. Every case must "
            "include all fields in the schema. Use pending approval status only "
            "in the application model; do not generate approval status. "
            "UI actions: navigate (url), click, fill (locator/value), select "
            "(locator/value), check, check_checkbox, check_radio, uncheck, "
            "uncheck_checkbox, and wait (locator/state). UI assertions: "
            "url_contains, title, visible, hidden, enabled, checked, text. "
            "API steps use method, relative path, optional headers, json, and "
            "optional basic or bearer auth. API assertions: status_code, "
            "body_contains, json.\n"
            f"JSON schema:\n{_json(output_schema)}\n"
            f"Analyzed requirement:\n{_json(requirement_summary)}"
        )

    def correction_prompt(
        self,
        invalid_output: str,
        validation_error: str,
        output_schema: dict[str, Any],
    ) -> str:
        """Request one correction of invalid model JSON."""
        return (
            "Correct the following response so it satisfies the supplied JSON "
            "schema. Return only one valid JSON object; do not add Markdown or "
            "explanations. Preserve the intended test content and do not invent "
            "credentials, URLs, or expected behavior.\n"
            f"JSON schema:\n{_json(output_schema)}\n"
            f"Validation error:\n{_json(validation_error)}\n"
            f"Invalid response:\n{_json(invalid_output)}"
        )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
