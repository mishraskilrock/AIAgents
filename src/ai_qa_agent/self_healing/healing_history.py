"""Append-only JSON Lines history of individual locator-healing decisions."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HealingHistory:
    """Persist auditable recovery attempts without retaining DOM snapshots."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(self, entry: dict[str, Any]) -> None:
        """Append one redacted decision record; surface storage failures."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **entry,
        }
        serialized = json.dumps(_redact(record), ensure_ascii=False)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as history_file:
                history_file.write(serialized + "\n")
        except OSError as exc:
            raise OSError(
                f"Unable to persist locator-healing history at '{self.path}'."
            ) from exc


def _redact(value: Any) -> Any:
    secrets = [
        secret
        for key, secret in os.environ.items()
        if secret
        and any(
            marker in key.upper()
            for marker in ("PASSWORD", "TOKEN", "SECRET", "API_KEY")
        )
    ]
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        for secret in sorted(secrets, key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
    return value
