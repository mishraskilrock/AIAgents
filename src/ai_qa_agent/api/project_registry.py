"""Resolve project and environment identifiers from a trusted YAML allowlist."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_qa_agent.config import Settings, load_config
from ai_qa_agent.api.models import ProjectConfigResponse, ProjectSummary

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class ProjectRegistryError(ValueError):
    """Raised when project registry data or requested identifiers are invalid."""


class ProjectDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    environments: dict[str, str] = Field(min_length=1)


class RegistryDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    projects: dict[str, ProjectDefinition] = Field(min_length=1)


class ProjectRegistry:
    """Load allowlisted config paths and expose credential-safe project details."""

    def __init__(
        self,
        registry_path: str | Path = Path("config") / "projects.yaml",
        dotenv_path: str | Path | None = None,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.dotenv_path = Path(dotenv_path) if dotenv_path is not None else None
        self._document = self._load_document()

    def list_projects(self) -> list[ProjectSummary]:
        """Return known projects and their configured environment identifiers."""
        return [
            ProjectSummary(
                project_id=project_id,
                name=project.name,
                environments=sorted(project.environments),
            )
            for project_id, project in sorted(self._document.projects.items())
        ]

    def environments(self) -> list[tuple[str, str]]:
        """Return all configured project/environment identifier pairs."""
        return [
            (project_id, environment_id)
            for project_id, project in self._document.projects.items()
            for environment_id in project.environments
        ]

    def config_path(self, project_id: str, environment_id: str) -> Path:
        """Resolve only a path declared in the trusted registry."""
        project = self._project(project_id)
        if not _IDENTIFIER.fullmatch(environment_id):
            raise ProjectRegistryError("Invalid environment identifier.")
        configured_path = project.environments.get(environment_id)
        if configured_path is None:
            raise ProjectRegistryError(
                f"Environment '{environment_id}' is not configured for "
                f"project '{project_id}'."
            )
        path = Path(configured_path)
        if not path.is_absolute():
            path = self.registry_path.parent / path
        return path.resolve()

    def load_settings(self, project_id: str, environment_id: str) -> Settings:
        """Load validated application settings for one allowlisted environment."""
        try:
            return load_config(
                config_path=self.config_path(project_id, environment_id),
                dotenv_path=self.dotenv_path,
            )
        except (OSError, ValueError) as exc:
            raise ProjectRegistryError(
                f"Unable to load configuration for project '{project_id}' "
                f"environment '{environment_id}': {exc}"
            ) from exc

    def read_config(
        self,
        project_id: str,
        environment_id: str,
    ) -> ProjectConfigResponse:
        """Return selected non-secret settings, excluding SMTP/model credentials."""
        settings = self.load_settings(project_id, environment_id)
        project = self._project(project_id)
        return ProjectConfigResponse(
            project_id=project_id,
            project_name=project.name,
            environment_id=environment_id,
            application_name=settings.application_name,
            environment=settings.environment,
            base_url=_without_url_credentials(settings.base_url),
            browser_type=settings.browser_type,
            headless=settings.headless,
            timeout_seconds=settings.timeout_seconds,
            retry_count=settings.retry_count,
            approval_required=settings.require_test_approval,
        )

    def _project(self, project_id: str) -> ProjectDefinition:
        if not _IDENTIFIER.fullmatch(project_id):
            raise ProjectRegistryError("Invalid project identifier.")
        project = self._document.projects.get(project_id)
        if project is None:
            raise ProjectRegistryError(f"Project '{project_id}' is not configured.")
        return project

    def _load_document(self) -> RegistryDocument:
        try:
            with self.registry_path.open("r", encoding="utf-8") as file:
                data: Any = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise ProjectRegistryError(
                f"Invalid project registry YAML in '{self.registry_path}'."
            ) from exc
        except OSError as exc:
            raise ProjectRegistryError(
                f"Unable to read project registry '{self.registry_path}'."
            ) from exc
        try:
            document = RegistryDocument.model_validate(data)
        except ValidationError as exc:
            raise ProjectRegistryError(
                f"Invalid project registry '{self.registry_path}': {exc.errors()[0]['msg']}."
            ) from exc
        for project_id, project in document.projects.items():
            if not _IDENTIFIER.fullmatch(project_id):
                raise ProjectRegistryError(
                    f"Invalid project identifier '{project_id}' in project registry."
                )
            for environment_id, config_path in project.environments.items():
                if not _IDENTIFIER.fullmatch(environment_id):
                    raise ProjectRegistryError(
                        f"Invalid environment identifier '{environment_id}' in "
                        f"project '{project_id}'."
                    )
                if not config_path.strip():
                    raise ProjectRegistryError(
                        f"Project '{project_id}' environment '{environment_id}' "
                        "requires a config path."
                    )
        return document


def _without_url_credentials(url: str) -> str:
    parsed = urlsplit(url)
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    if parsed.port is not None:
        hostname = f"{hostname}:{parsed.port}"
    return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))
