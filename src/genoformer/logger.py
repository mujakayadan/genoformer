"""Structured stderr diagnostics logger for Genoformer."""

import json
import sys
from datetime import UTC, datetime
from typing import Literal, TextIO

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LogFormat = Literal["json", "text"]

_LEVEL_RANK: dict[LogLevel, int] = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
}

_SENSITIVE_KEY_FRAGMENTS = ("token", "secret", "password", "key", "credential")


def _sanitize_fields(fields: dict[str, object]) -> dict[str, object]:
    """Redact field values whose keys indicate secrets or credentials."""
    sanitized: dict[str, object] = {}
    for field_key, field_value in fields.items():
        lowered = field_key.lower()
        if any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS):
            sanitized[field_key] = "[REDACTED]"
        else:
            sanitized[field_key] = field_value
    return sanitized


class StructuredLogger:
    """Emit structured JSON or text diagnostics to stderr."""

    def __init__(
        self,
        component: str,
        *,
        level: LogLevel = "INFO",
        log_format: LogFormat = "json",
        stream: TextIO | None = None,
    ) -> None:
        self.component = component
        self.level = level
        self.log_format = log_format
        self._stream = stream

    def log(self, level: LogLevel, message: str, **fields: object) -> None:
        """Write one diagnostic record to stderr when above the configured level."""
        if _LEVEL_RANK[level] < _LEVEL_RANK[self.level]:
            return

        target = sys.stderr if self._stream is None else self._stream
        timestamp = datetime.now(UTC).isoformat()
        safe_fields = _sanitize_fields(fields)

        if self.log_format == "json":
            payload: dict[str, object] = {
                "timestamp": timestamp,
                "level": level,
                "component": self.component,
                "message": message,
            }
            if safe_fields:
                payload["fields"] = safe_fields
            target.write(f"{json.dumps(payload, default=str)}\n")
        else:
            suffix = (
                ""
                if not safe_fields
                else " " + " ".join(f"{k}={v}" for k, v in safe_fields.items())
            )
            target.write(f"{timestamp} [{level}] {self.component}: {message}{suffix}\n")
        target.flush()

    def debug(self, message: str, **fields: object) -> None:
        """Emit a DEBUG diagnostic record."""
        self.log("DEBUG", message, **fields)

    def info(self, message: str, **fields: object) -> None:
        """Emit an INFO diagnostic record."""
        self.log("INFO", message, **fields)

    def warning(self, message: str, **fields: object) -> None:
        """Emit a WARNING diagnostic record."""
        self.log("WARNING", message, **fields)

    def error(self, message: str, **fields: object) -> None:
        """Emit an ERROR diagnostic record."""
        self.log("ERROR", message, **fields)
