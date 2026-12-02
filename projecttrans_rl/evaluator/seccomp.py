"""Seccomp syscall filter for the bubblewrap sandbox (Stage 8.1).

The filter is built with **libseccomp** (loaded with ``ctypes``; no Python
bindings needed). libseccomp resolves syscall names to numbers for the
native architecture, so no syscall numbers are hard-coded here. The result
is a classic BPF program that bubblewrap installs (``--seccomp FD``) right
before executing the sandboxed command; it is inherited by every child
(``gcc`` -> ``cc1plus`` -> ``as`` -> ``ld``, the Python reference, test
drivers) and cannot be removed.

Policy (:data:`POLICY_VERSION`):

* **Architecture:** native x86_64 only. Any other ABI (i386 via
  ``int 0x80``, x32) kills the process (libseccomp's bad-arch action).
* **Default:** every syscall not in :data:`ALLOWED` fails with ``EPERM``.
* **Allowed:** the categories in :data:`ALLOWED`. The list was derived by
  running the real evaluator workloads (GCC compile/link, ``nm``, ``ar``,
  the Python reference runner, test drivers, the verification probe) under
  a log-only development filter and reading the kernel audit log
  (``scripts/seccomp_profile.py``), then reviewed by hand.
* **Argument checks:** ``clone`` is allowed only when its flags contain no
  ``CLONE_NEW*`` namespace bit; ``clone3`` (whose flags live in user memory
  and cannot be inspected) returns ``ENOSYS`` so glibc falls back to
  ``clone``.
* **Explicitly denied** (documented in :data:`DENIED`; also covered by the
  default): mount and namespace operations, ``ptrace``, kernel
  modules/kexec, BPF, perf, keyrings, ``io_uring``, ``userfaultfd``, all
  socket operations, privileged clock/system changes.

A log-only development mode exists for profiling only; sandboxes refuse to
*verify* with it, so it can never be used for an evaluation.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import hashlib
import os
import platform
import tempfile
from typing import Any

__all__ = ["ALLOWED", "DENIED", "POLICY_VERSION", "SeccompUnavailable", "build_filter", "policy_description"]

POLICY_VERSION = "pt-seccomp-1"

ALLOWED: dict[str, tuple[str, ...]] = {
    "memory": ("brk", "mmap", "munmap", "mprotect", "mremap", "madvise", "msync", "mincore"),
    "process_runtime": ("arch_prctl", "set_tid_address", "set_robust_list", "get_robust_list", "rseq", "prctl",
                        "exit", "exit_group", "getpid", "getppid", "gettid", "getpgrp", "getpgid", "setpgid",
                        "getsid", "getuid", "geteuid", "getgid", "getegid", "getgroups", "getresuid", "getresgid",
                        "umask", "uname", "sysinfo", "getrusage", "times", "getrandom",
                        "sched_getaffinity", "sched_getscheduler", "sched_yield", "getpriority", "capget"),
    "resource_limits": ("prlimit64", "getrlimit", "setrlimit"),
    "process_creation": ("clone", "fork", "vfork", "execve", "wait4", "waitid"),
    "signals": ("rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "rt_sigsuspend", "sigaltstack", "kill", "tgkill",
                "tkill", "alarm", "setitimer", "getitimer", "pause"),
    "time_and_sync": ("futex", "nanosleep", "clock_nanosleep", "clock_gettime", "clock_getres", "gettimeofday",
                      "time"),
    "file_io": ("read", "write", "pread64", "pwrite64", "readv", "writev", "lseek", "close", "close_range",
                "dup", "dup2", "dup3", "pipe", "pipe2", "fcntl", "flock", "ioctl", "fsync", "fdatasync",
                "ftruncate", "fadvise64", "sendfile", "copy_file_range", "poll", "ppoll", "select", "pselect6"),
    "filesystem": ("open", "openat", "stat", "fstat", "lstat", "newfstatat", "statx", "statfs", "fstatfs",
                   "access", "faccessat", "faccessat2", "readlink", "readlinkat", "getcwd", "chdir", "fchdir",
                   "getdents64", "mkdir", "mkdirat", "rmdir", "unlink", "unlinkat", "rename", "renameat",
                   "renameat2", "chmod", "fchmod", "fchmodat", "utimensat"),
}
"""Allowed syscalls by category (see module docstring for how this was derived)."""

DENIED: dict[str, tuple[str, ...]] = {
    "mount_and_namespaces": ("mount", "umount2", "pivot_root", "chroot", "unshare", "setns", "open_tree",
                             "move_mount", "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr", "clone3"),
    "debugging_and_introspection": ("ptrace", "process_vm_readv", "process_vm_writev", "kcmp", "pidfd_getfd",
                                    "perf_event_open", "bpf", "lookup_dcookie"),
    "kernel_and_system": ("init_module", "finit_module", "delete_module", "kexec_load", "kexec_file_load", "reboot",
                          "swapon", "swapoff", "acct", "syslog", "iopl", "ioperm", "quotactl",
                          "settimeofday", "clock_settime", "adjtimex", "clock_adjtime", "sethostname",
                          "setdomainname", "personality", "seccomp", "userfaultfd", "vhangup"),
    "keyrings": ("add_key", "request_key", "keyctl"),
    "async_io": ("io_uring_setup", "io_uring_enter", "io_uring_register", "io_setup", "io_submit"),
    "network": ("socket", "socketpair", "connect", "bind", "listen", "accept", "accept4", "sendto", "recvfrom",
                "sendmsg", "recvmsg", "sendmmsg", "recvmmsg", "getsockopt", "setsockopt", "shutdown"),
    "privileged_identity": ("setuid", "setgid", "setreuid", "setregid", "setresuid", "setresgid", "setgroups",
                            "setfsuid", "setfsgid", "capset"),
    "file_handles_and_links": ("open_by_handle_at", "name_to_handle_at", "mknod", "mknodat", "link", "linkat",
                               "symlink", "symlinkat", "chown", "fchown", "lchown", "fchownat"),
}
"""Documented denials (all also denied by the default action)."""

_CLONE_NS_FLAGS = (0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000 | 0x40000000
                   | 0x00000080)
"""CLONE_NEWNS | NEWCGROUP | NEWUTS | NEWIPC | NEWUSER | NEWPID | NEWNET | NEWTIME."""

_ACT_ALLOW = 0x7FFF0000
_ACT_LOG = 0x7FFC0000
_CMP_MASKED_EQ = 7


def _act_errno(code: int) -> int:
    return 0x00050000 | (code & 0xFFFF)


class SeccompUnavailable(RuntimeError):
    """The filter cannot be built safely on this host."""


class _ArgCmp(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("datum_a", ctypes.c_uint64),
                ("datum_b", ctypes.c_uint64)]


def _lib() -> Any:
    if platform.machine() != "x86_64":
        raise SeccompUnavailable(f"seccomp policy is defined for x86_64 only (this host: {platform.machine()})")
    name = ctypes.util.find_library("seccomp") or "libseccomp.so.2"
    try:
        lib = ctypes.CDLL(name, use_errno=True)
    except OSError as exc:
        raise SeccompUnavailable(f"libseccomp not found ({exc}); install libseccomp (libseccomp2)") from exc
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                                           ctypes.POINTER(_ArgCmp)]
    lib.seccomp_export_bpf.restype = ctypes.c_int
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_syscall_resolve_num_arch.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_num_arch.argtypes = [ctypes.c_uint32, ctypes.c_int]
    return lib


def resolve_numbers(numbers: list[int]) -> dict[int, str]:
    """Syscall numbers (native arch) -> names, via libseccomp."""
    lib = _lib()
    out = {}
    for n in numbers:
        ptr = lib.seccomp_syscall_resolve_num_arch(0, n)
        out[n] = ctypes.string_at(ptr).decode() if ptr else f"nr{n}"
    return out


def build_filter(*, mode: str = "enforce") -> tuple[bytes, dict[str, Any]]:
    """Return ``(bpf_program_bytes, description)``.

    ``mode="enforce"`` (default) denies non-allowed syscalls with ``EPERM``.
    ``mode="log"`` allows and audit-logs them instead (profiling only; never
    accepted by sandbox verification).
    """
    if mode not in ("enforce", "log"):
        raise ValueError("mode must be enforce or log")
    lib = _lib()
    default = _act_errno(errno.EPERM) if mode == "enforce" else _ACT_LOG
    ctx = lib.seccomp_init(default)
    if not ctx:
        raise SeccompUnavailable("seccomp_init failed")
    unknown: list[str] = []
    try:
        def add(action: int, name: str, cmps: list[_ArgCmp] | None = None) -> None:
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr < 0:
                unknown.append(name)
                return
            arr = (_ArgCmp * len(cmps))(*cmps) if cmps else None
            rc = lib.seccomp_rule_add_array(ctx, action, nr, len(cmps or []), arr)
            if rc != 0:
                raise SeccompUnavailable(f"seccomp_rule_add({name}) failed: {rc}")

        for names in ALLOWED.values():
            for name in names:
                if name == "clone":
                    add(_ACT_ALLOW, name, [_ArgCmp(0, _CMP_MASKED_EQ, _CLONE_NS_FLAGS, 0)])
                else:
                    add(_ACT_ALLOW, name)
        add(_act_errno(errno.ENOSYS), "clone3")  # force glibc's fallback to the inspectable clone()
        with tempfile.TemporaryFile() as fh:
            rc = lib.seccomp_export_bpf(ctx, fh.fileno())
            if rc != 0:
                raise SeccompUnavailable(f"seccomp_export_bpf failed: {rc}")
            fh.seek(0)
            prog = fh.read()
    finally:
        lib.seccomp_release(ctx)
    if not prog or len(prog) % 8:
        raise SeccompUnavailable("exported BPF program is empty or malformed")
    desc = policy_description(prog, mode=mode, unknown=unknown)
    return prog, desc


def policy_description(prog: bytes, *, mode: str = "enforce", unknown: list[str] | None = None) -> dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION,
        "mode": mode,
        "architecture": "x86_64 (native only; other ABIs incl. i386/x32 are killed)",
        "default_action": "errno EPERM" if mode == "enforce" else "log (profiling only; not accepted for evaluation)",
        "allowed_categories": {k: list(v) for k, v in ALLOWED.items()},
        "argument_rules": {"clone": "allowed only without CLONE_NEW* namespace flags",
                           "clone3": "errno ENOSYS (flags are in user memory; glibc falls back to clone)"},
        "denied_categories": {k: list(v) for k, v in DENIED.items()},
        "unknown_on_this_arch": unknown or [],
        "bpf_instructions": len(prog) // 8,
        "bpf_sha256": hashlib.sha256(prog).hexdigest(),
        "libseccomp": ctypes.util.find_library("seccomp"),
        "kernel": os.uname().release,
    }
