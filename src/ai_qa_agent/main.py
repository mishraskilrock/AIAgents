"""Application startup and command-line entry point."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ai_qa_agent.config import ConfigurationError, Settings, load_config
from ai_qa_agent.logging_config import configure_logging

logger = logging.getLogger(__name__)


def start_app(
    config_path: str | Path = Path("config") / "config.yaml",
    dotenv_path: str | Path | None = None,
) -> Settings:
    """Load validated settings and initialize the application foundation."""
    configure_logging()
    settings = load_config(config_path=config_path, dotenv_path=dotenv_path)
    logger.info(
        "Application initialized",
        extra={
            "application": settings.application_name,
            "environment": settings.environment,
        },
    )
    return settings


def main() -> int:
    """Parse startup options and return a process exit code."""
    parser = argparse.ArgumentParser(description="Start the AI QA Agent foundation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config") / "config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to the dotenv file.",
    )
    arguments = parser.parse_args()

    try:
        start_app(config_path=arguments.config, dotenv_path=arguments.env_file)
    except ConfigurationError as exc:
        logger.error("Application startup failed: %s", exc)
        return 1
    return 0
