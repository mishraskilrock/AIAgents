"""Write structured JSON execution reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JsonReportGenerator:
    """Persist the complete, serializable report document as UTF-8 JSON."""

    def generate(self, report: dict[str, Any], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path
