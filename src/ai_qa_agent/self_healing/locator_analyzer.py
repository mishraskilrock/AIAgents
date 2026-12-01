"""Capture bounded DOM metadata and validate suggested locator candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from playwright.sync_api import Page

from ai_qa_agent.engines.playwright.locator_manager import LocatorManager
from ai_qa_agent.self_healing.confidence import locator_confidence


@dataclass(frozen=True)
class LocatorCandidate:
    """Validation facts for one proposed locator expression."""

    locator: str
    unique: bool
    visible: bool
    action_compatible: bool
    confidence: float
    metadata: dict[str, str]
    rejection_reason: str | None = None


class LocatorAnalyzer:
    """Inspect only locator-relevant elements; never include input values."""

    def capture_dom_summary(self, page: Page) -> list[dict[str, str]]:
        """Return at most 60 interactive element descriptors without values."""
        raw_elements: Any = page.locator(
            "button, a, input, select, textarea, [role], [data-testid], label"
        ).evaluate_all(
            """elements => elements.slice(0, 60).map(element => ({
                tag: element.tagName.toLowerCase(),
                id: element.id || "",
                role: element.getAttribute("role") || "",
                name: element.getAttribute("name") || "",
                type: element.getAttribute("type") || "",
                aria_label: element.getAttribute("aria-label") || "",
                placeholder: element.getAttribute("placeholder") || "",
                title: element.getAttribute("title") || "",
                testid: element.getAttribute("data-testid") || "",
                contenteditable: element.getAttribute("contenteditable") || "",
                text: (element.innerText || element.textContent || "")
                    .trim().replace(/\\s+/g, " ").slice(0, 120)
            }))"""
        )
        if not isinstance(raw_elements, list):
            return []
        return [
            {
                key: str(value)
                for key, value in element.items()
                if isinstance(element, dict) and value is not None
            }
            for element in raw_elements
            if isinstance(element, dict)
        ]

    def validate_candidate(
        self,
        page: Page,
        original_locator: str,
        candidate_locator: str,
        action: str,
    ) -> LocatorCandidate:
        """Require one visible, action-compatible element before scoring it."""
        if (
            not isinstance(candidate_locator, str)
            or not candidate_locator
            or len(candidate_locator) > 256
            or candidate_locator != candidate_locator.strip()
            or "\n" in candidate_locator
            or "\r" in candidate_locator
        ):
            return self._rejected(candidate_locator, "invalid locator expression")
        if "=" in candidate_locator and candidate_locator.split("=", 1)[0] not in {
            "css",
            "role",
            "label",
            "placeholder",
            "text",
            "testid",
        }:
            return self._rejected(candidate_locator, "unsupported locator strategy")
        try:
            locator = LocatorManager.resolve(page, candidate_locator)
            count = locator.count()
            if count != 1:
                return LocatorCandidate(
                    locator=candidate_locator,
                    unique=False,
                    visible=False,
                    action_compatible=False,
                    confidence=0.0,
                    metadata={},
                    rejection_reason=f"locator matched {count} elements, not one",
                )
            visible = locator.is_visible()
            metadata = locator.evaluate(
                """element => ({
                    tag: element.tagName.toLowerCase(),
                    id: element.id || "",
                    role: element.getAttribute("role") || "",
                    name: element.getAttribute("name") || "",
                    type: element.getAttribute("type") || "",
                    aria_label: element.getAttribute("aria-label") || "",
                    placeholder: element.getAttribute("placeholder") || "",
                    title: element.getAttribute("title") || "",
                    testid: element.getAttribute("data-testid") || "",
                    contenteditable: element.getAttribute("contenteditable") || "",
                    text: (element.innerText || element.textContent || "")
                        .trim().replace(/\\s+/g, " ").slice(0, 120)
                })"""
            )
        except Exception as exc:
            return self._rejected(
                candidate_locator,
                f"locator could not be resolved ({type(exc).__name__})",
            )

        if not isinstance(metadata, dict):
            metadata = {}
        normalized_metadata = {
            key: str(value)
            for key, value in metadata.items()
            if isinstance(value, (str, int, float))
        }
        compatible = _is_action_compatible(action, normalized_metadata)
        confidence = locator_confidence(
            original_locator,
            normalized_metadata,
            unique=True,
            visible=visible,
            action_compatible=compatible,
        )
        rejection_reason = None
        if not visible:
            rejection_reason = "candidate is not visible"
        elif not compatible:
            rejection_reason = "candidate is incompatible with the failed action"
        return LocatorCandidate(
            locator=candidate_locator,
            unique=True,
            visible=visible,
            action_compatible=compatible,
            confidence=confidence,
            metadata=normalized_metadata,
            rejection_reason=rejection_reason,
        )

    @staticmethod
    def _rejected(locator: str, reason: str) -> LocatorCandidate:
        return LocatorCandidate(
            locator=str(locator),
            unique=False,
            visible=False,
            action_compatible=False,
            confidence=0.0,
            metadata={},
            rejection_reason=reason,
        )


def _is_action_compatible(action: str, metadata: dict[str, str]) -> bool:
    tag = metadata.get("tag", "").lower()
    role = metadata.get("role", "").lower()
    input_type = metadata.get("type", "").lower()
    if action == "fill":
        return tag in {"input", "textarea"} or metadata.get("contenteditable") == "true"
    if action == "select":
        return tag == "select"
    if action == "check":
        return tag == "input" and input_type in {"checkbox", "radio"}
    if action == "check_checkbox":
        return tag == "input" and input_type == "checkbox"
    if action == "check_radio":
        return tag == "input" and input_type == "radio"
    if action in {"uncheck", "uncheck_checkbox"}:
        return tag == "input" and input_type == "checkbox"
    if action == "click":
        return tag in {"button", "a"} or (
            tag == "input" and input_type in {"button", "submit", "reset"}
        ) or role in {"button", "link"}
    if action == "wait":
        return bool(tag)
    return False
