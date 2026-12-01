"""Run the API with a loopback-only default and authenticated remote binding."""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    """Start Uvicorn, requiring an API key for non-loopback hosts."""
    load_dotenv(Path(".env"), override=False)
    host = os.getenv("AI_QA_AGENT_API_HOST", "127.0.0.1").strip()
    try:
        port = int(os.getenv("AI_QA_AGENT_API_PORT", "8000"))
    except ValueError as exc:
        raise SystemExit("AI_QA_AGENT_API_PORT must be an integer.") from exc
    if not 1 <= port <= 65535:
        raise SystemExit("AI_QA_AGENT_API_PORT must be between 1 and 65535.")

    loopback_hosts = {"localhost"}
    try:
        if ipaddress.ip_address(host).is_loopback:
            loopback_hosts.add(host)
    except ValueError:
        pass
    if host not in loopback_hosts and not os.getenv("AI_QA_AGENT_API_KEY", ""):
        raise SystemExit(
            "Set AI_QA_AGENT_API_KEY before binding the API outside localhost."
        )

    import uvicorn

    uvicorn.run(
        "ai_qa_agent.api.routes:app",
        host=host,
        port=port,
        reload=False,
    )
