"""Parse and resolve To, CC, and BCC recipient lists."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_EMAIL_ADDRESS = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)


@dataclass(frozen=True)
class RecipientLists:
    """SMTP recipients while keeping BCC addresses out of message headers."""

    to: tuple[str, ...]
    cc: tuple[str, ...]
    bcc: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        """Return deduplicated envelope recipients in To/CC/BCC order."""
        return tuple(dict.fromkeys((*self.to, *self.cc, *self.bcc)))


def parse_recipients(value: Any, field_name: str = "recipients") -> tuple[str, ...]:
    """Parse YAML lists or comma-delimited environment values."""
    if isinstance(value, str):
        addresses = value.split(",") if value.strip() else []
    elif isinstance(value, (list, tuple)) and all(
        isinstance(item, str) for item in value
    ):
        addresses = list(value)
    else:
        raise ValueError(
            f"Configuration '{field_name}' must be a list or "
            "comma-separated string."
        )
    recipients = tuple(item.strip() for item in addresses if item.strip())
    if any(not _EMAIL_ADDRESS.fullmatch(item) for item in recipients):
        raise ValueError(f"Each address in '{field_name}' must be a valid email address.")
    return recipients


def resolve_recipients(config: Any) -> RecipientLists:
    """Read immutable recipient lists from validated email configuration."""
    return RecipientLists(
        to=tuple(config.recipients),
        cc=tuple(config.cc),
        bcc=tuple(config.bcc),
    )
