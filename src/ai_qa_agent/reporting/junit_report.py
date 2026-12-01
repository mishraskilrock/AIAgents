"""Generate JUnit XML for CI systems and test result consumers."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


class JUnitReportGenerator:
    """Serialize per-test status and failure details into JUnit XML."""

    def generate(self, report: dict[str, Any], output_path: str | Path) -> Path:
        tests = report.get("tests", [])
        summary = report.get("summary", {})
        suite = ET.Element(
            "testsuite",
            {
                "name": str(report.get("project", "AI QA Agent")),
                "tests": str(summary.get("total", len(tests))),
                "failures": str(summary.get("failed", 0)),
                "skipped": str(summary.get("skipped", 0)),
                "time": str(report.get("total_duration_seconds", 0)),
                "timestamp": str(report.get("started_at", "")),
            },
        )
        suite.set("id", str(report.get("execution_id", "")))
        for test in tests:
            case = ET.SubElement(
                suite,
                "testcase",
                {
                    "classname": str(report.get("project", "")),
                    "name": str(test.get("name", "unnamed test")),
                    "time": str(test.get("duration_seconds", 0)),
                },
            )
            if test.get("status") == "failed":
                failure = ET.SubElement(
                    case,
                    "failure",
                    {
                        "message": str(test.get("error") or "Test failed"),
                        "type": str(test.get("failure_category") or "failure"),
                    },
                )
                failure.text = str(test.get("error") or "Test failed")
            elif test.get("status") == "skipped":
                ET.SubElement(
                    case,
                    "skipped",
                    {"message": str(test.get("error") or "Test skipped")},
                )
            if test.get("healing_status") == "recovered":
                output = ET.SubElement(case, "system-out")
                output.text = (
                    "Original locator failure was recovered; original "
                    "assertions passed."
                )

        tree = ET.ElementTree(suite)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tree.write(path, encoding="utf-8", xml_declaration=True)
        return path
