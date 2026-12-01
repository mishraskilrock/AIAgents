"""Deterministic confidence scoring for validated locator candidates."""

from __future__ import annotations

import re
from difflib import SequenceMatcher


_TOKEN = re.compile(r"[a-z0-9]+")
_SYNONYMS = {"btn": "button", "field": "input", "textbox": "input"}


def locator_confidence(
    original_locator: str,
    candidate_metadata: dict[str, str],
    *,
    unique: bool,
    visible: bool,
    action_compatible: bool,
) -> float:
    """Score only structurally verified candidates; uniqueness is mandatory."""
    if not unique:
        return 0.0
    original_tokens = _tokens(original_locator)
    observed_tokens = _tokens(" ".join(candidate_metadata.values()))
    semantic = (
        len(original_tokens & observed_tokens) / len(original_tokens)
        if original_tokens
        else 0.0
    )
    if not semantic and original_tokens:
        original_text = " ".join(sorted(original_tokens))
        observed_text = " ".join(sorted(observed_tokens))
        semantic = SequenceMatcher(None, original_text, observed_text).ratio()

    return round(
        0.25
        + (0.15 if visible else 0.0)
        + (0.20 if action_compatible else 0.0)
        + 0.40 * semantic,
        4,
    )


def _tokens(value: str) -> set[str]:
    tokens = {_SYNONYMS.get(token, token) for token in _TOKEN.findall(value.lower())}
    return tokens - {
        "css",
        "role",
        "label",
        "placeholder",
        "text",
        "testid",
        "name",
        "id",
    }
