"""Bounded locator-only recovery with evidence, confidence, and audit history."""

from __future__ import annotations

import logging
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from playwright.sync_api import Page

from ai_qa_agent.agents.recovery_agent import RecoveryAgent
from ai_qa_agent.config import Settings
from ai_qa_agent.llm.model_factory import JsonLanguageModel, ModelFactory
from ai_qa_agent.self_healing.healing_history import HealingHistory
from ai_qa_agent.self_healing.locator_analyzer import (
    LocatorAnalyzer,
)

logger = logging.getLogger(__name__)
_AUTHORIZED_ACTIONS = {
    "click",
    "select",
    "check",
    "check_checkbox",
    "check_radio",
    "uncheck",
    "uncheck_checkbox",
}


@dataclass(frozen=True)
class RecoveryOutcome:
    """Outcome and audit details for one original failed locator action."""

    recovered: bool
    original_error: str
    original_screenshot: str | None
    healed_locator: str | None = None
    confidence: float | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


class LocatorRecovery:
    """Use a configured LLM to suggest selectors, never executable actions."""

    def __init__(
        self,
        settings: Settings,
        *,
        analyzer: LocatorAnalyzer | None = None,
        history: HealingHistory | None = None,
        model_factory: Callable[[Settings], JsonLanguageModel] | None = None,
    ) -> None:
        self.settings = settings
        self.analyzer = analyzer or LocatorAnalyzer()
        self.history = history or HealingHistory(
            settings.report_directory / "healing_history.jsonl"
        )
        self.model_factory = model_factory or ModelFactory.create_model

    def recover(
        self,
        page: Page,
        step: dict[str, Any],
        original_error: BaseException,
        retry_action: Callable[[dict[str, Any]], None],
        *,
        run_id: str | None,
        test_case_id: str | None,
        step_index: int,
        screenshot_path: str | Path | None,
    ) -> RecoveryOutcome:
        """Capture failure evidence and attempt no more than one action retry."""
        original_locator = step.get("locator")
        action = step.get("action")
        if not isinstance(original_locator, str) or not isinstance(action, str):
            return RecoveryOutcome(
                False,
                str(original_error),
                None,
            )

        evidence_path = _evidence_path(
            screenshot_path,
            step_index,
            self.settings.report_directory,
            run_id,
            test_case_id,
        )
        try:
            if evidence_path is None:
                raise OSError("No evidence destination could be resolved.")
            page.screenshot(path=str(evidence_path), full_page=True)
            screenshot = str(evidence_path)
        except Exception as exc:
            logger.warning(
                "Unable to capture original locator failure screenshot (%s)",
                type(exc).__name__,
            )
            record = {
                "run_id": run_id,
                "test_case_id": test_case_id,
                "step_index": step_index,
                "action": action,
                "original_locator": original_locator,
                "original_error": str(original_error),
                "decision": "evidence_capture_failed",
                "recovered": False,
                "recovery_error": f"{type(exc).__name__}: {exc}",
            }
            self._record(record)
            return RecoveryOutcome(False, str(original_error), None, attempts=[record])

        base_record = {
            "run_id": run_id,
            "test_case_id": test_case_id,
            "step_index": step_index,
            "action": action,
            "original_locator": original_locator,
            "original_error": str(original_error),
            "original_screenshot": screenshot,
        }
        attempts: list[dict[str, Any]] = []

        try:
            dom_summary = _redact_dom_summary(
                self.analyzer.capture_dom_summary(page)
            )
            self._write_dom_evidence(evidence_path, dom_summary)
        except Exception as exc:
            record = {
                **base_record,
                "decision": "dom_capture_failed",
                "recovered": False,
                "recovery_error": f"{type(exc).__name__}: {exc}",
            }
            self._record(record)
            return RecoveryOutcome(
                False,
                str(original_error),
                screenshot,
                attempts=[record],
            )

        if (
            not self.settings.self_healing_enabled
            or self.settings.locator_healing_attempts == 0
        ):
            record = {**base_record, "decision": "disabled", "recovered": False}
            self._record(record)
            return RecoveryOutcome(
                False,
                str(original_error),
                screenshot,
                attempts=[record],
            )
        if action in _AUTHORIZED_ACTIONS and step.get("healing_authorized") is not True:
            record = {
                **base_record,
                "decision": "authorization_required",
                "recovered": False,
            }
            self._record(record)
            return RecoveryOutcome(
                False,
                str(original_error),
                screenshot,
                attempts=[record],
            )

        try:
            model = self.model_factory(self.settings)
            try:
                alternatives = RecoveryAgent(model).suggest_locators(
                    original_locator,
                    action,
                    dom_summary,
                    self.settings.locator_healing_attempts,
                )
            finally:
                _close_model(model)
        except Exception as exc:
            record = {
                **base_record,
                "decision": "suggestion_failed",
                "recovered": False,
                "recovery_error": f"{type(exc).__name__}: {exc}",
            }
            attempts.append(record)
            self._record(record)
            return RecoveryOutcome(
                False,
                str(original_error),
                screenshot,
                attempts=attempts,
            )

        for index, alternative in enumerate(alternatives, start=1):
            candidate = alternative["locator"]
            validated = self.analyzer.validate_candidate(
                page,
                original_locator,
                candidate,
                action,
            )
            attempt_record = {
                **base_record,
                "attempt": index,
                "candidate_locator": candidate,
                "confidence": validated.confidence,
                "unique": validated.unique,
                "visible": validated.visible,
                "action_compatible": validated.action_compatible,
                "rationale": alternative.get("rationale", ""),
                "decision": "rejected",
                "rejection_reason": validated.rejection_reason,
                "recovered": False,
            }
            if (
                validated.rejection_reason is not None
                or validated.confidence < self.settings.locator_healing_confidence
            ):
                if (
                    validated.rejection_reason is None
                    and validated.confidence < self.settings.locator_healing_confidence
                ):
                    attempt_record["rejection_reason"] = "confidence below threshold"
                attempts.append(attempt_record)
                self._record(attempt_record)
                continue

            changed_step = dict(step)
            changed_step["locator"] = candidate
            try:
                retry_action(changed_step)
            except Exception as retry_error:
                attempt_record.update(
                    {
                        "decision": "retry_failed",
                        "retry_error": f"{type(retry_error).__name__}: {retry_error}",
                        "rejection_reason": "the single authorized retry failed",
                    }
                )
                attempts.append(attempt_record)
                self._record(attempt_record)
                return RecoveryOutcome(
                    False,
                    str(original_error),
                    screenshot,
                    attempts=attempts,
                )

            attempt_record.update({"decision": "recovered", "recovered": True})
            attempts.append(attempt_record)
            self._record(attempt_record)
            return RecoveryOutcome(
                True,
                str(original_error),
                screenshot,
                healed_locator=candidate,
                confidence=validated.confidence,
                attempts=attempts,
            )

        if not attempts:
            record = {
                **base_record,
                "decision": "no_suggestions",
                "recovered": False,
            }
            attempts.append(record)
            self._record(record)
        return RecoveryOutcome(
            False,
            str(original_error),
            screenshot,
            attempts=attempts,
        )

    def _record(self, entry: dict[str, Any]) -> None:
        self.history.record(entry)

    @staticmethod
    def _write_dom_evidence(
        screenshot_path: Path | None,
        dom_summary: list[dict[str, str]],
    ) -> None:
        if screenshot_path is None:
            return
        dom_path = screenshot_path.with_suffix(".dom.json")
        dom_path.write_text(
            json.dumps(dom_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _evidence_path(
    screenshot_path: str | Path | None,
    step_index: int,
    report_directory: Path,
    run_id: str | None,
    test_case_id: str | None,
) -> Path | None:
    if screenshot_path is None:
        safe_run_id = _safe_component(run_id or "run")
        safe_case_id = _safe_component(test_case_id or "case")
        destination = (
            report_directory
            / "healing_evidence"
            / safe_run_id
            / f"{safe_case_id}.png"
        )
    else:
        destination = Path(screenshot_path)
    evidence_path = destination.with_name(
        f"{destination.stem}_step{step_index:03d}_original{destination.suffix or '.png'}"
    )
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    return evidence_path


def _safe_component(value: str) -> str:
    normalized = "".join(
        character.lower() if character.isalnum() else "_"
        for character in value
    ).strip("_")
    return normalized or "case"


def _redact_dom_summary(
    dom_summary: list[dict[str, str]],
) -> list[dict[str, str]]:
    secrets = [
        value
        for key, value in os.environ.items()
        if value
        and any(
            marker in key.upper()
            for marker in ("PASSWORD", "TOKEN", "SECRET", "API_KEY")
        )
    ]
    return [
        {
            key: _redact_text(value, secrets)
            for key, value in element.items()
        }
        for element in dom_summary
    ]


def _redact_text(value: str, secrets: list[str]) -> str:
    for secret in sorted(secrets, key=len, reverse=True):
        value = value.replace(secret, "[REDACTED]")
    return value


def _close_model(model: JsonLanguageModel) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()
