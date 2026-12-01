"""Durable SQLite checkpoint storage for resumable LangGraph runs."""

from __future__ import annotations

from pathlib import Path
from sys import exc_info
from types import TracebackType
from typing import Self

from langgraph.checkpoint.sqlite import SqliteSaver


class WorkflowCheckpointStore:
    """Own a SQLite checkpointer for the lifetime of a compiled workflow."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._context = SqliteSaver.from_conn_string(str(self.path))
        self.checkpointer = self._context.__enter__()
        self._closed = False
        try:
            self.checkpointer.setup()
        except Exception:
            self._context.__exit__(*exc_info())
            self._closed = True
            raise

    def close(self) -> None:
        """Close the SQLite connection and release its resources."""
        if not self._closed:
            self._context.__exit__(None, None, None)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if not self._closed:
            self._context.__exit__(exception_type, exception, traceback)
            self._closed = True
