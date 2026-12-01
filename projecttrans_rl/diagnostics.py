"""Structured diagnostics shared by all pipeline components.

Components report problems as :class:`Diagnostic` values instead of raising,
so that one bad file never aborts a whole repository operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """How serious a diagnostic is."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, order=True)
class Diagnostic:
    """A single structured finding.

    Attributes:
        path: Repository-relative POSIX path the diagnostic refers to
            (``"."`` for the repository root, ``""`` if not path-specific).
        code: Stable machine-readable code, e.g. ``"decode_error"``.
        severity: :class:`Severity` of the finding.
        message: Human-readable explanation.
    """

    path: str
    code: str
    severity: Severity
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
        }
