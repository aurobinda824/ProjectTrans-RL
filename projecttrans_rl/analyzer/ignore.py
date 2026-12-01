"""Gitignore-like pattern matching for the scanner.

Rules (see :class:`projecttrans_rl.config.ScannerConfig`):

* pattern without ``/`` -> matched against the base name;
* pattern containing ``/`` -> matched against the full relative POSIX path
  (a leading ``/`` anchors nothing extra and is stripped);
* trailing ``/`` -> directories only.

Matching is case-sensitive on every platform so results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Iterable


@dataclass(frozen=True)
class _Pattern:
    raw: str
    glob: str
    dir_only: bool
    full_path: bool


def _compile(raw: str) -> _Pattern | None:
    pat = raw.strip()
    if not pat or pat.startswith("#"):
        return None
    dir_only = pat.endswith("/")
    pat = pat.rstrip("/").lstrip("/")
    if not pat:
        return None
    return _Pattern(raw=raw, glob=pat, dir_only=dir_only, full_path="/" in pat)


class PatternSet:
    """A compiled, ordered set of ignore patterns."""

    def __init__(self, patterns: Iterable[str]) -> None:
        self._patterns = tuple(p for p in (_compile(r) for r in patterns) if p is not None)

    def match(self, rel_path: str, is_dir: bool) -> str | None:
        """Return the first matching raw pattern, or ``None``."""
        name = rel_path.rsplit("/", 1)[-1]
        for p in self._patterns:
            if p.dir_only and not is_dir:
                continue
            target = rel_path if p.full_path else name
            if fnmatchcase(target, p.glob):
                return p.raw
        return None
