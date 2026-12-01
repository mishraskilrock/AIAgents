"""Typed test request models, file loading, and test-data interpolation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class TestRequestError(ValueError):
    """Raised when a test request file is malformed or incomplete."""


class ApprovalStatus(str, Enum):
    """Human review state for a generated test case."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True)
class TestCase:
    """One predefined UI or API test request."""

    name: str
    test_type: str
    steps: list[dict[str, Any]] = field(repr=False)
    expected_results: list[dict[str, Any]]
    test_data: dict[str, Any] = field(repr=False)
    test_case_id: str | None = None
    title: str | None = None
    requirement_reference: str | None = None
    preconditions: list[str] = field(default_factory=list)
    scenario_type: str | None = None
    priority: str | None = None
    automation_feasibility: str | None = None
    approval_status: ApprovalStatus = ApprovalStatus.PENDING


_PLACEHOLDER = re.compile(r"\$\{([^{}]+)\}")


def load_test_cases(
    path: str | Path,
    resolve_placeholders: bool = True,
) -> list[TestCase]:
    """Load and validate tests from JSON or YAML, optionally resolving variables."""
    request_path = Path(path)
    if not request_path.is_file():
        raise TestRequestError(f"Test request file not found: '{request_path}'.")
    try:
        text = request_path.read_text(encoding="utf-8")
        if request_path.suffix.lower() == ".json":
            data = json.loads(text)
        elif request_path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            raise TestRequestError(
                "Test request file must have a .json, .yaml, or .yml extension."
            )
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise TestRequestError(f"Unable to read test requests from '{request_path}': {exc}") from exc

    return parse_test_cases(data, resolve_placeholders=resolve_placeholders)


def parse_test_cases(
    data: Any,
    resolve_placeholders: bool = True,
) -> list[TestCase]:
    """Validate test request data already parsed from JSON or YAML."""
    if not isinstance(data, dict) or not isinstance(data.get("tests"), list):
        raise TestRequestError("Test request root must contain a 'tests' list.")
    if not data["tests"]:
        raise TestRequestError("Test request 'tests' list cannot be empty.")

    cases = [
        _parse_test_case(value, index)
        for index, value in enumerate(data["tests"], 1)
    ]
    if not resolve_placeholders:
        return cases
    return [_interpolate_case(case) for case in cases]


def _parse_test_case(value: Any, index: int) -> TestCase:
    if not isinstance(value, dict):
        raise TestRequestError(f"Test case {index} must be a mapping.")
    name = value.get("name", value.get("title"))
    test_type = value.get("test_type")
    steps = value.get("steps")
    expected = value.get("expected_results", [])
    test_data = value.get("test_data", {})
    if not isinstance(name, str) or not name.strip():
        raise TestRequestError(f"Test case {index} requires a non-empty 'name'.")
    if test_type not in {"ui", "api"}:
        raise TestRequestError(
            f"Test case '{name}' has invalid test_type; use 'ui' or 'api'."
        )
    if not isinstance(steps, list) or not steps or not all(isinstance(step, dict) for step in steps):
        raise TestRequestError(f"Test case '{name}' requires a non-empty 'steps' list.")
    if not isinstance(expected, list) or not all(isinstance(item, dict) for item in expected):
        raise TestRequestError(
            f"Test case '{name}' expected_results must be a list of mappings."
        )
    if not isinstance(test_data, dict):
        raise TestRequestError(f"Test case '{name}' test_data must be a mapping.")
    preconditions = value.get("preconditions", [])
    if not isinstance(preconditions, list) or not all(
        isinstance(condition, str) for condition in preconditions
    ):
        raise TestRequestError(
            f"Test case '{name}' preconditions must be a list of strings."
        )
    try:
        approval_status = ApprovalStatus(value.get("approval_status", "pending"))
    except ValueError as exc:
        raise TestRequestError(
            f"Test case '{name}' approval_status must be pending, approved, or rejected."
        ) from exc
    if test_type == "api":
        for step_index, step in enumerate(steps, 1):
            if not isinstance(step.get("method"), str) or not isinstance(step.get("path"), str):
                raise TestRequestError(
                    f"API test '{name}' step {step_index} requires 'method' and 'path'."
                )
    metadata: dict[str, Any] = {}
    for field_name in (
        "test_case_id",
        "title",
        "requirement_reference",
        "scenario_type",
        "priority",
        "automation_feasibility",
    ):
        field_value = value.get(field_name)
        if field_value is not None and not isinstance(field_value, str):
            raise TestRequestError(
                f"Test case '{name}' field '{field_name}' must be a string."
            )
        metadata[field_name] = field_value
    return TestCase(
        name=name.strip(),
        test_type=test_type,
        steps=steps,
        expected_results=expected,
        test_data=test_data,
        preconditions=preconditions,
        approval_status=approval_status,
        **metadata,
    )


def _interpolate_case(test_case: TestCase) -> TestCase:
    def resolve(value: Any, resolving_keys: tuple[str, ...] = ()) -> Any:
        if isinstance(value, str):
            def replace(match: re.Match[str]) -> str:
                key = match.group(1)
                if key.startswith("env:"):
                    environment_name = key[4:]
                    environment_value = os.getenv(environment_name)
                    if environment_value is None:
                        raise TestRequestError(
                            f"Test '{test_case.name}' requires environment variable "
                            f"'{environment_name}', but it is not set."
                        )
                    return environment_value
                if key not in test_case.test_data:
                    raise TestRequestError(
                        f"Test '{test_case.name}' references missing test_data key '{key}'."
                    )
                if key in resolving_keys:
                    cycle = " -> ".join((*resolving_keys, key))
                    raise TestRequestError(
                        f"Test '{test_case.name}' has cyclic test_data references: {cycle}."
                    )
                replacement = resolve(
                    test_case.test_data[key],
                    (*resolving_keys, key),
                )
                if not isinstance(replacement, (str, int, float, bool)):
                    raise TestRequestError(
                        f"Test data value '{key}' must be a string or scalar."
                    )
                return str(replacement)

            return _PLACEHOLDER.sub(replace, value)
        if isinstance(value, list):
            return [resolve(item, resolving_keys) for item in value]
        if isinstance(value, dict):
            return {
                key: resolve(item, resolving_keys)
                for key, item in value.items()
            }
        return value

    resolved_test_data = resolve(test_case.test_data)
    return TestCase(
        name=test_case.name,
        test_type=test_case.test_type,
        steps=resolve(test_case.steps),
        expected_results=resolve(test_case.expected_results),
        test_data=resolved_test_data,
        test_case_id=test_case.test_case_id,
        title=test_case.title,
        requirement_reference=test_case.requirement_reference,
        preconditions=test_case.preconditions,
        scenario_type=test_case.scenario_type,
        priority=test_case.priority,
        automation_feasibility=test_case.automation_feasibility,
        approval_status=test_case.approval_status,
    )
