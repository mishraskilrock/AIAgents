"""Render autoescaped HTML execution reports from a package template."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

_TEMPLATE_DIRECTORY = Path(__file__).parent / "templates"


class HtmlReportGenerator:
    """Render a human-readable report without interpolating raw HTML."""

    def __init__(self) -> None:
        self._templates = Environment(
            loader=FileSystemLoader(_TEMPLATE_DIRECTORY),
            autoescape=select_autoescape(("html", "xml")),
        )

    def generate(self, report: dict[str, Any], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rendered = self._templates.get_template("execution_report.html").render(
            report=report
        )
        path.write_text(rendered, encoding="utf-8")
        return path
