"""Validate structured model output with Pydantic and one optional repair."""

from __future__ import annotations

import json
from typing import Callable, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class OutputValidationError(ValueError):
    """Raised when model output remains invalid after the allowed correction."""


class RequirementAnalysis(BaseModel):
    """Validated requirement summary used to plan test scenarios."""

    model_config = ConfigDict(extra="forbid")

    requirement_reference: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    acceptance_criteria: list[str] = Field(min_length=1)


class GeneratedTestCase(BaseModel):
    """Schema for a generated case, using the existing engine step format."""

    model_config = ConfigDict(extra="forbid")

    test_case_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    requirement_reference: str = Field(min_length=1)
    scenario_type: Literal[
        "positive",
        "negative",
        "boundary",
        "validation",
        "regression",
    ]
    preconditions: list[str]
    test_type: Literal["ui", "api"]
    steps: list[dict[str, object]] = Field(min_length=1)
    test_data: dict[str, object]
    expected_results: list[dict[str, object]] = Field(min_length=1)
    priority: Literal["low", "medium", "high", "critical"]
    automation_feasibility: Literal[
        "automatable",
        "partially_automatable",
        "manual",
    ]

    @model_validator(mode="after")
    def validate_supported_values(self) -> GeneratedTestCase:
        if not self.test_case_id.strip():
            raise ValueError("test_case_id cannot be blank")
        if not self.title.strip():
            raise ValueError("title cannot be blank")
        if not self.requirement_reference.strip():
            raise ValueError("requirement_reference cannot be blank")
        if self.test_type == "ui":
            supported_actions = {
                "navigate",
                "click",
                "fill",
                "select",
                "check",
                "check_checkbox",
                "check_radio",
                "uncheck",
                "uncheck_checkbox",
                "wait",
            }
            if any(step.get("action") not in supported_actions for step in self.steps):
                raise ValueError("UI steps must use supported deterministic actions.")
            supported_assertions = {
                "url_contains",
                "title",
                "visible",
                "hidden",
                "enabled",
                "checked",
                "text",
            }
        else:
            supported_methods = {"GET", "POST", "PUT", "PATCH", "DELETE"}
            if any(
                not isinstance(step.get("method"), str)
                or step["method"].upper() not in supported_methods
                or not isinstance(step.get("path"), str)
                for step in self.steps
            ):
                raise ValueError(
                    "API steps must include a supported method and string path."
                )
            supported_assertions = {"status_code", "body_contains", "json"}
        if any(
            result.get("type") not in supported_assertions
            for result in self.expected_results
        ):
            raise ValueError(
                "expected_results must use assertions supported by the selected test_type."
            )
        return self


class GeneratedTestCaseBundle(BaseModel):
    """Validated generated cases with unique IDs and complete scenario coverage."""

    model_config = ConfigDict(extra="forbid")

    test_cases: list[GeneratedTestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids_and_coverage(self) -> GeneratedTestCaseBundle:
        ids = [test_case.test_case_id for test_case in self.test_cases]
        if len(ids) != len(set(ids)):
            raise ValueError("test_case_id values must be unique.")
        required_categories = {
            "positive",
            "negative",
            "boundary",
            "validation",
            "regression",
        }
        actual_categories = {
            test_case.scenario_type for test_case in self.test_cases
        }
        missing_categories = required_categories - actual_categories
        if missing_categories:
            missing = ", ".join(sorted(missing_categories))
            raise ValueError(
                f"test_cases must include all required scenario types; missing: {missing}."
            )
        references = {
            test_case.requirement_reference for test_case in self.test_cases
        }
        if len(references) != 1:
            raise ValueError(
                "All generated cases in a bundle must reference the same requirement."
            )
        return self


_ModelT = TypeVar("_ModelT", bound=BaseModel)
CorrectionCallback = Callable[[str, str], str]


class OutputValidator:
    """Parse JSON and validate it, allowing at most one explicit correction."""

    def __init__(self, max_corrections: int = 1) -> None:
        if max_corrections < 0 or max_corrections > 1:
            raise ValueError("max_corrections must be 0 or 1.")
        self.max_corrections = max_corrections

    def validate_requirement(
        self,
        raw_output: str,
        correction_callback: CorrectionCallback | None = None,
        expected_reference: str | None = None,
    ) -> RequirementAnalysis:
        """Validate one requirement analysis response."""
        def verify_reference(analysis: RequirementAnalysis) -> None:
            if (
                expected_reference is not None
                and analysis.requirement_reference != expected_reference
            ):
                raise ValueError(
                    "requirement_reference does not match the submitted reference."
                )

        return self._validate(
            raw_output,
            RequirementAnalysis,
            correction_callback,
            verify_reference,
        )

    def validate_test_cases(
        self,
        raw_output: str,
        correction_callback: CorrectionCallback | None = None,
        expected_reference: str | None = None,
    ) -> GeneratedTestCaseBundle:
        """Validate the generated test-case bundle."""
        def verify_reference(bundle: GeneratedTestCaseBundle) -> None:
            if expected_reference is not None and any(
                test_case.requirement_reference != expected_reference
                for test_case in bundle.test_cases
            ):
                raise ValueError(
                    "Generated test cases must reference the submitted requirement."
                )

        return self._validate(
            raw_output,
            GeneratedTestCaseBundle,
            correction_callback,
            verify_reference,
        )

    def _validate(
        self,
        raw_output: str,
        model_type: type[_ModelT],
        correction_callback: CorrectionCallback | None,
        result_validator: Callable[[_ModelT], None],
    ) -> _ModelT:
        current_output = raw_output
        for attempt in range(self.max_corrections + 1):
            try:
                parsed = json.loads(current_output)
                validated = model_type.model_validate(parsed)
                result_validator(validated)
                return validated
            except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
                if attempt >= self.max_corrections or correction_callback is None:
                    raise OutputValidationError(
                        f"LLM output is not valid {model_type.__name__} JSON after "
                        f"{attempt + 1} validation attempt(s): {exc}"
                    ) from exc
                try:
                    current_output = correction_callback(current_output, str(exc))
                except Exception as correction_error:
                    raise OutputValidationError(
                        "LLM output correction attempt failed."
                    ) from correction_error
        raise OutputValidationError("LLM output validation did not complete.")
