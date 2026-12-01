"""Safe, symlink-refusing file reading shared by the scanner and AST extraction.

Nothing here executes or imports repository content.
"""

from __future__ import annotations

import errno
import io
import os
import stat
import tokenize

__all__ = [
    "UnsafePathError",
    "decode_python_source",
    "read_file_in_repository",
    "read_regular_file_no_follow",
    "validate_relative_path",
]

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_HAS_DIR_FD = os.open in os.supports_dir_fd and bool(_O_NOFOLLOW) and bool(_O_DIRECTORY)


class UnsafePathError(OSError):
    """A path is malformed, escapes the repository, or traverses a symlink."""


def validate_relative_path(rel: str) -> list[str]:
    """Return the components of a repository-relative POSIX path.

    Rejects empty paths, absolute paths, drive letters, backslashes, NUL,
    and ``.``/``..`` components.
    """
    if not rel or "\x00" in rel or "\\" in rel:
        raise UnsafePathError(errno.EINVAL, f"invalid relative path {rel!r}")
    if rel.startswith("/") or (len(rel) >= 2 and rel[1] == ":"):
        raise UnsafePathError(errno.EINVAL, f"absolute path not allowed: {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise UnsafePathError(errno.EINVAL, f"path traversal or empty component in {rel!r}")
    return parts


def _read_fd(fd: int, limit: int) -> bytes:
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            return fh.read(limit + 1)
    finally:
        os.close(fd)


def read_regular_file_no_follow(abs_path: str, limit: int) -> bytes:
    """Read at most ``limit + 1`` bytes from a regular file, refusing a
    symlink in the final component (where ``O_NOFOLLOW`` exists)."""
    fd = os.open(abs_path, os.O_RDONLY | _O_NOFOLLOW | _O_BINARY)
    return _read_fd(fd, limit)


def read_file_in_repository(root_real: str, rel: str, limit: int) -> bytes:
    """Read ``rel`` under ``root_real`` without following any symlink.

    On POSIX every component is opened relative to its parent directory
    descriptor with ``O_NOFOLLOW``, so a directory replaced by a symlink after
    scanning is refused. Elsewhere each component is checked with ``lstat``
    (best effort; subject to a race).

    Returns at most ``limit + 1`` bytes so callers can detect growth.

    Raises:
        UnsafePathError: malformed path or a symlink on the path.
        OSError: any other I/O failure.
    """
    parts = validate_relative_path(rel)
    if _HAS_DIR_FD:
        dir_fd = os.open(root_real, os.O_RDONLY | _O_DIRECTORY)
        try:
            for comp in parts[:-1]:
                try:
                    nfd = os.open(comp, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise UnsafePathError(errno.ELOOP, f"symlink or non-directory component in {rel!r}") from exc
                    raise
                os.close(dir_fd)
                dir_fd = nfd
            try:
                fd = os.open(parts[-1], os.O_RDONLY | _O_NOFOLLOW | _O_BINARY, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise UnsafePathError(errno.ELOOP, f"symlink at {rel!r}") from exc
                raise
        finally:
            os.close(dir_fd)
        return _read_fd(fd, limit)

    current = root_real
    for comp in parts:
        current = os.path.join(current, comp)
        if stat.S_ISLNK(os.lstat(current).st_mode):
            raise UnsafePathError(errno.ELOOP, f"symlink on path {rel!r}")
    return read_regular_file_no_follow(current, limit)


def decode_python_source(data: bytes) -> tuple[str | None, str | None, str | None]:
    """Return ``(encoding, text, error)`` using PEP 263 / BOM detection."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    except SyntaxError as exc:
        return (
            None,
            None,
            f"not valid UTF-8 and no usable PEP 263 encoding declaration (tokenize: {exc.msg})",
        )
    try:
        return encoding, data.decode(encoding), None
    except (UnicodeDecodeError, LookupError) as exc:
        return encoding, None, f"{type(exc).__name__}: {exc}"
