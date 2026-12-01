"""Secret redaction applied to every text fragment before it enters a
model context (docs/SECURITY_AND_REPRODUCIBILITY.md §5).

Name-based exclusion of secret *files* happens in the scanner; this module
catches credentials embedded in ordinary source text. It is a best-effort
pattern filter, not a guarantee.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["DEFAULT_PATTERNS", "Redactor"]

DEFAULT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("private_key", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    ("huggingface_token", r"\bhf_[A-Za-z0-9]{30,}\b"),
    ("slack_token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    ("api_key_sk", r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    # NAME = "value" / NAME: "value" where NAME mentions a credential.
    # NAME = "v", NAME: T = "v", name="v" (kwarg), "name": "v" (dict key).
    ("credential_assignment",
     r"(?i)(\b[A-Za-z0-9_-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)"
     r"[A-Za-z0-9_-]*['\"]?\s*(?::\s*[A-Za-z_][\w\[\].,| ]*?\s*(?==))?[:=]\s*)([rbuRBU]{0,2})(['\"])(?!\[REDACTED:)([^'\"\n]{4,})\3"),
)


@dataclass
class Redactor:
    extra_patterns: tuple[str, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._rules = [(name, re.compile(p)) for name, p in DEFAULT_PATTERNS]
        self._rules += [(f"custom_{i}", re.compile(p)) for i, p in enumerate(self.extra_patterns)]

    @staticmethod
    def _replacement(name: str, m: re.Match[str]) -> str:
        if name == "credential_assignment":
            # Keep the variable name and quotes; replace only the value.
            return f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED:{name}]{m.group(3)}"
        return f"[REDACTED:{name}]"

    def redact(self, text: str) -> str:
        for name, rx in self._rules:
            text, n = rx.subn(lambda m, _n=name: self._replacement(_n, m), text)
            if n:
                self.counts[name] = self.counts.get(name, 0) + n
        return text
