"""Create a configured JSON-capable language-model client."""

from __future__ import annotations

from typing import Protocol

import httpx

from ai_qa_agent.config import Settings


class ModelConfigurationError(ValueError):
    """Raised when the selected model provider is not configured or supported."""


class ModelInvocationError(RuntimeError):
    """Raised when a configured model cannot return a response."""


class JsonLanguageModel(Protocol):
    """Minimal interface consumed by the requirement and planning agents."""

    def generate(self, prompt: str) -> str:
        """Return a model response as text."""


class OllamaModel:
    """Generate JSON-mode responses through the configured Ollama endpoint."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        timeout_seconds: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._client = httpx.Client(
            base_url=endpoint.rstrip("/") + "/",
            timeout=timeout_seconds,
            transport=transport,
        )

    def generate(self, prompt: str) -> str:
        """Request a non-streaming JSON response without logging prompt content."""
        try:
            response = self._client.post(
                "api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                },
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise ModelInvocationError("The configured LLM request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ModelInvocationError(
                f"The configured LLM endpoint returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelInvocationError(
                f"Unable to reach the configured LLM endpoint ({type(exc).__name__})."
            ) from exc
        except ValueError as exc:
            raise ModelInvocationError(
                "The configured LLM endpoint returned an invalid JSON envelope."
            ) from exc

        generated_text = payload.get("response") if isinstance(payload, dict) else None
        if not isinstance(generated_text, str) or not generated_text.strip():
            raise ModelInvocationError(
                "The configured LLM endpoint returned no generated response."
            )
        return generated_text

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()


class ModelFactory:
    """Construct model clients from validated application settings."""

    @staticmethod
    def create_model(
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
    ) -> OllamaModel:
        """Create a model client for the configured provider."""
        provider = settings.llm_provider.strip().lower()
        if not provider:
            raise ModelConfigurationError(
                "Configure llm.provider, llm.model, and llm.endpoint before "
                "requesting test generation."
            )
        if provider != "ollama":
            raise ModelConfigurationError(
                f"LLM provider '{settings.llm_provider}' is not supported yet; "
                "Ollama is currently supported."
            )
        if not settings.llm_model:
            raise ModelConfigurationError("Configuration 'llm.model' is required.")
        if not settings.llm_endpoint:
            raise ModelConfigurationError("Configuration 'llm.endpoint' is required.")
        return OllamaModel(
            endpoint=settings.llm_endpoint,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            transport=transport,
        )
