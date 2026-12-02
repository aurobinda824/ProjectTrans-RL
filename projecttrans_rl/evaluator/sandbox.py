"""Sandboxed command execution for the evaluator (Stage 8).

Generated C++ is untrusted native code, and the original Python project is
untrusted too. Every compile, link, ``nm`` and program run goes through a
:class:`Sandbox`. There is deliberately no "plain subprocess" backend: a
timeout is not isolation.

Backends
--------
* :class:`ContainerSandbox` (``docker`` or rootless ``podman``):
  ``--network none``, non-root user ``65534``, read-only root filesystem,
  all capabilities dropped, ``no-new-privileges``, pids/memory/CPU limits,
  ulimits, a size-limited ``/tmp`` tmpfs, explicit bind mounts only.
* :class:`BubblewrapSandbox` (``bwrap``): new user/pid/net/ipc/uts/cgroup
  namespaces (only loopback networking), uid/gid 65534, cleared
  environment, read-only ``/usr`` (+ the ``/lib*``/``/bin`` links), private
  ``/proc``, minimal ``/dev``, size-limited ``/tmp`` tmpfs, explicit bind
  mounts only (no home directory, no ``/run``, no Docker socket),
  ``--die-with-parent``. Limits: rlimits applied inside the namespaces with
  ``prlimit`` (address space, processes, CPU time, file size, open files,
  no core dumps); when a systemd user manager is available the command also
  runs in a transient cgroup scope (``MemoryMax``, ``MemorySwapMax=0``,
  ``TasksMax``, ``CPUQuota``). No seccomp filter is installed.

A backend is usable only after :meth:`Sandbox.verify` ran a live probe
inside it (non-root uid, no network interfaces besides ``lo``, host home /
working directory / Docker socket invisible, no host environment variables,
read-only system and input mounts, limits visible in ``/proc/self/limits``).
:func:`select_sandbox` raises :class:`SandboxUnavailable` otherwise, and the
evaluator reports ``sandbox_unavailable`` without building or running
anything.

All commands run with a wall-clock timeout; the whole process group (and,
for containers, the container) is killed on timeout or when stdout/stderr
exceed ``max_output_bytes``.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

__all__ = [
    "BubblewrapSandbox",
    "ContainerSandbox",
    "DisabledSandbox",
    "Limits",
    "Mount",
    "Sandbox",
    "SandboxResult",
    "SandboxUnavailable",
    "select_sandbox",
    "SANDBOX_STATUSES",
]

SANDBOX_STATUSES = ("ok", "nonzero_exit", "signaled", "timeout", "output_limit_exceeded", "sandbox_error")
SANDBOX_UID = 65534
INNER_PATH = "/usr/local/bin:/usr/bin:/bin"
_TARGET_RE = re.compile(r"^/work(/[A-Za-z0-9_.-]+)+$")


class SandboxUnavailable(RuntimeError):
    """No verified sandbox: the evaluator must not build or run anything."""


@dataclass(frozen=True)
class Mount:
    """Host directory ``host`` visible at ``target`` (``/work/...``) inside."""

    host: Path
    target: str
    writable: bool = False

    def __post_init__(self) -> None:
        if not _TARGET_RE.match(self.target) or "/../" in self.target + "/" or "/./" in self.target + "/":
            raise ValueError(f"sandbox mount target must be a plain path under /work: {self.target!r}")
        host = Path(self.host)
        if host.is_symlink() or not host.is_dir():
            raise ValueError(f"sandbox mount source must be a real directory: {host}")


@dataclass(frozen=True)
class Limits:
    wall_seconds: float
    memory_bytes: int
    max_processes: int
    max_output_bytes: int
    max_file_bytes: int
    tmpfs_bytes: int
    max_open_files: int = 256

    @property
    def cpu_seconds(self) -> int:
        return max(1, int(self.wall_seconds) + 1)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "cpu_seconds": self.cpu_seconds}


@dataclass
class SandboxResult:
    status: str
    exit_code: int | None
    signal: int | None
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    wall_seconds: float
    argv: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self, *, include_output: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_output:
            d.pop("stdout")
            d.pop("stderr")
        return d


class Sandbox(Protocol):
    name: str

    def available(self) -> tuple[bool, str]:
        """Cheap prerequisite check (binary present, daemon reachable...)."""
        ...

    def verify(self) -> dict[str, Any]:
        """Live isolation probe; raises :class:`SandboxUnavailable` on failure."""
        ...

    def describe(self) -> dict[str, Any]:
        """Backend, version and isolation properties (for reports)."""
        ...

    def run(self, argv: Sequence[str], *, mounts: Sequence[Mount], workdir: str, limits: Limits,
            env: dict[str, str] | None = None) -> SandboxResult:
        """Run ``argv`` inside the sandbox."""
        ...


# ---------------------------------------------------------------------------
# process execution with output caps and timeouts (host side of the wrapper)
# ---------------------------------------------------------------------------


def _execute(host_argv: list[str], host_env: dict[str, str], limits: Limits, inner_argv: Sequence[str],
             kill_hook: Any = None, pass_fds: Sequence[int] = ()) -> SandboxResult:
    start = time.monotonic()
    try:
        proc = subprocess.Popen(host_argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=host_env, start_new_session=True, close_fds=True, pass_fds=tuple(pass_fds))
    except OSError as exc:
        return SandboxResult("sandbox_error", None, None, "", f"could not start sandbox: {exc}", False, False, 0.0,
                             list(inner_argv))
    cap = limits.max_output_bytes
    bufs = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = {"stdout": False, "stderr": False}
    over = threading.Event()
    killed = threading.Event()

    def kill() -> None:
        if killed.is_set():
            return
        killed.set()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        if kill_hook is not None:
            try:
                kill_hook()
            except Exception:
                pass

    def pump(stream: Any, key: str) -> None:
        while True:
            chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
            if not chunk:
                break
            buf = bufs[key]
            room = cap - len(buf)
            if room > 0:
                buf += chunk[:room]
            if len(chunk) > room:
                truncated[key] = True
                over.set()
                kill()
                # keep draining so the child cannot block on a full pipe
        stream.close()

    threads = [threading.Thread(target=pump, args=(proc.stdout, "stdout"), daemon=True),
               threading.Thread(target=pump, args=(proc.stderr, "stderr"), daemon=True)]
    for t in threads:
        t.start()
    timed_out = False
    deadline = start + limits.wall_seconds
    while True:
        try:
            proc.wait(timeout=0.05)
            break
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                timed_out = True
                kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                break
    for t in threads:
        t.join(timeout=10)
    # never leave stragglers in the process group
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    wall = time.monotonic() - start
    rc = proc.returncode
    sig: int | None = None
    if rc is not None and rc < 0:
        sig, rc = -rc, None
    elif rc is not None and 128 < rc <= 128 + 64:
        sig = rc - 128  # bwrap/docker report a signalled child as 128 + signal (heuristic)
    if timed_out:
        status = "timeout"
    elif over.is_set():
        status = "output_limit_exceeded"
    elif sig is not None:
        status = "signaled"
    elif rc == 0:
        status = "ok"
    else:
        status = "nonzero_exit"
    dec = lambda b: bytes(b).decode("utf-8", errors="replace")  # noqa: E731
    return SandboxResult(status, rc, sig, dec(bufs["stdout"]), dec(bufs["stderr"]), truncated["stdout"],
                         truncated["stderr"], round(wall, 3), list(inner_argv))


# ---------------------------------------------------------------------------
# live verification probe (identical for every backend)
# ---------------------------------------------------------------------------

_PROBE = r"""
echo "uid=$(id -u)"
echo "gid=$(id -g)"
printf 'net='; tail -n +3 /proc/net/dev 2>/dev/null | cut -d: -f1 | tr -d ' ' | tr '\n' ','; echo
for p in "$@"; do
  if [ -S "$p" ] || [ -f "$p" ]; then echo "visible=$p";
  elif [ -d "$p" ] && ls -A "$p" 2>/dev/null | grep -q .; then echo "visible=$p"; fi
done
touch /usr/.pt_probe 2>/dev/null && echo "writable=/usr"
touch /work/probe_ro/.pt_probe 2>/dev/null && echo "writable=/work/probe_ro"
touch /work/probe_rw/.pt_probe 2>/dev/null || echo "not_writable=/work/probe_rw"
printf 'env='; env | cut -d= -f1 | sort | tr '\n' ','; echo
cat /proc/self/limits 2>/dev/null | sed -n 's/^Max processes *\([^ ]*\).*/nproc=\1/p; s/^Max address space *\([^ ]*\).*/as=\1/p; s/^Max file size *\([^ ]*\).*/fsize=\1/p; s/^Max cpu time *\([^ ]*\).*/cpu=\1/p'
sed -n 's/^Seccomp:[[:space:]]*/seccomp=/p; s/^NoNewPrivs:[[:space:]]*/no_new_privs=/p' /proc/self/status
command -v unshare >/dev/null 2>&1 && { unshare -U /bin/true 2>/dev/null && echo "escape=unshare_user"; unshare -m /bin/true 2>/dev/null && echo "escape=unshare_mount"; }
cat /sys/fs/cgroup/pids.max 2>/dev/null | sed 's/^/pids_max=/'
cat /sys/fs/cgroup/memory.max 2>/dev/null | sed 's/^/memory_max=/'
echo probe_done
"""

_ALLOWED_ENV = {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PWD", "SHLVL", "_", "OLDPWD", "HOSTNAME", "TERM",
                "container"}


def _probe_paths() -> list[str]:
    paths = {str(Path.home()), "/root", "/var/run/docker.sock", "/run/docker.sock", "/run/user", "/kaggle",
             "/etc/shadow", "/etc/ssh"}
    cwd = Path.cwd()
    if not any(cwd == Path(p) or Path(p) in cwd.parents for p in ("/usr", "/tmp", "/proc", "/dev")) and cwd != Path("/"):
        paths.add(str(cwd))  # the caller's working directory (e.g. this repository)
    for var in ("XDG_RUNTIME_DIR", "SSH_AUTH_SOCK"):
        if os.environ.get(var):
            paths.add(os.environ[var])
    return sorted(p for p in paths if p not in ("/", ""))


def run_verification_probe(sb: Any) -> dict[str, Any]:
    """Run :data:`_PROBE` inside ``sb`` and check isolation. Raises
    :class:`SandboxUnavailable` with every failed check."""
    limits = Limits(wall_seconds=30, memory_bytes=256 << 20, max_processes=16, max_output_bytes=65536,
                    max_file_bytes=1 << 20, tmpfs_bytes=16 << 20)
    secret = f"PT_PROBE_SECRET_{uuid.uuid4().hex[:8]}"
    os.environ[secret] = "1"  # must NOT be visible inside
    try:
        with tempfile.TemporaryDirectory(prefix="pt-probe-") as tmp:
            ro, rw = Path(tmp, "ro"), Path(tmp, "rw")
            ro.mkdir()
            rw.mkdir()
            os.chmod(rw, 0o777)
            res = sb.run(["/bin/sh", "-c", _PROBE, "probe", *_probe_paths()],
                         mounts=[Mount(ro, "/work/probe_ro"), Mount(rw, "/work/probe_rw", writable=True)],
                         workdir="/work/probe_rw", limits=limits)
    finally:
        os.environ.pop(secret, None)
    out = res.stdout
    facts: dict[str, Any] = {"probe_status": res.status}
    problems: list[str] = []
    if res.status != "ok" or "probe_done" not in out:
        raise SandboxUnavailable(f"{sb.name}: verification probe failed ({res.status}): {res.stderr.strip()[:500]}")
    kv: dict[str, list[str]] = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv.setdefault(k, []).append(v)
    uid = (kv.get("uid") or ["?"])[0]
    facts["uid"] = uid
    if uid in ("0", "?"):
        problems.append(f"runs as uid {uid} (must be non-root)")
    ifaces = [i for i in (kv.get("net") or [""])[0].split(",") if i]
    facts["network_interfaces"] = ifaces
    if any(i != "lo" for i in ifaces):
        problems.append(f"network interfaces visible: {ifaces}")
    visible = kv.get("visible", [])
    facts["visible_host_paths"] = visible
    if visible:
        problems.append(f"host paths visible inside the sandbox: {visible}")
    for w in kv.get("writable", []):
        problems.append(f"{w} is writable (must be read-only)")
    if kv.get("not_writable"):
        problems.append("the writable output mount is not writable")
    env_names = [e for e in (kv.get("env") or [""])[0].split(",") if e]
    facts["environment_variables"] = env_names
    leaked = [e for e in env_names if e not in _ALLOWED_ENV]
    if leaked:
        problems.append(f"unexpected environment variables inside: {leaked}")
    nproc = (kv.get("nproc") or [None])[0]
    pids_max = (kv.get("pids_max") or [None])[0]
    facts.update(nproc_rlimit=nproc, pids_max=pids_max, as_rlimit=(kv.get("as") or [None])[0],
                 cpu_rlimit=(kv.get("cpu") or [None])[0], fsize_rlimit=(kv.get("fsize") or [None])[0],
                 memory_max=(kv.get("memory_max") or [None])[0])
    if (nproc in (None, "unlimited")) and (pids_max in (None, "max")):
        problems.append("no process-count limit visible (rlimit or pids cgroup)")
    if (facts["as_rlimit"] in (None, "unlimited")) and (facts["memory_max"] in (None, "max")):
        problems.append("no memory limit visible (rlimit or memory cgroup)")
    facts["seccomp"] = (kv.get("seccomp") or [None])[0]
    facts["no_new_privs"] = (kv.get("no_new_privs") or [None])[0]
    if facts["seccomp"] != "2":
        problems.append(f"no seccomp filter active (Seccomp: {facts['seccomp']})")
    if facts["no_new_privs"] != "1":
        problems.append("no_new_privs is not set")
    for e in kv.get("escape", []):
        problems.append(f"restriction escape possible: {e}")
    if problems:
        raise SandboxUnavailable(f"{sb.name}: isolation verification failed: " + "; ".join(problems))
    facts["verified"] = True
    return facts


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


class DisabledSandbox:
    """Refuses everything (``evaluator.sandbox = "disabled"``)."""

    name = "disabled"

    def available(self) -> tuple[bool, str]:
        return False, "sandbox disabled by configuration (evaluator.sandbox = \"disabled\")"

    def verify(self) -> dict[str, Any]:
        raise SandboxUnavailable(self.available()[1])

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "available": False}

    def run(self, argv: Sequence[str], **_: Any) -> SandboxResult:  # pragma: no cover - never reached
        raise SandboxUnavailable(self.available()[1])


def _host_link_args() -> list[str]:
    """Bind/symlink /lib, /lib64, /bin, /sbin as on the host (merged-/usr or not)."""
    args: list[str] = []
    for top in ("/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32"):
        p = Path(top)
        if p.is_symlink():
            args += ["--symlink", os.readlink(p), top]
        elif p.is_dir():
            args += ["--ro-bind", top, top]
    return args


class BubblewrapSandbox:
    """Unprivileged namespace sandbox (see module docstring)."""

    name = "bubblewrap"

    def __init__(self, bwrap: str = "bwrap", *, use_cgroups: str = "auto", seccomp_mode: str = "enforce") -> None:
        self.bwrap = shutil.which(bwrap) or bwrap
        self.use_cgroups = use_cgroups
        self.seccomp_mode = seccomp_mode
        self._cgroups: bool | None = None
        self._verified: dict[str, Any] | None = None
        self._seccomp: tuple[bytes, dict[str, Any]] | None = None

    def _filter(self) -> tuple[bytes, dict[str, Any]]:
        if self._seccomp is None:
            from .seccomp import SeccompUnavailable, build_filter

            try:
                self._seccomp = build_filter(mode=self.seccomp_mode)
            except SeccompUnavailable as exc:
                raise SandboxUnavailable(f"bubblewrap: syscall filter unavailable: {exc}") from exc
        return self._seccomp

    def available(self) -> tuple[bool, str]:
        if not Path(self.bwrap).is_file():
            return False, f"bubblewrap not found ({self.bwrap!r}); install the 'bubblewrap' package"
        if not Path("/usr/bin/prlimit").is_file():
            return False, "/usr/bin/prlimit (util-linux) is required to apply resource limits inside bubblewrap"
        try:
            self._filter()
        except SandboxUnavailable as exc:
            return False, str(exc)
        try:
            r = subprocess.run([self.bwrap, "--unshare-all", "--ro-bind", "/usr", "/usr", *_host_link_args(),
                                "/usr/bin/true"], capture_output=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"bubblewrap failed to start: {exc}"
        if r.returncode != 0:
            return False, ("bubblewrap cannot create namespaces (unprivileged user namespaces disabled?): "
                           + r.stderr.decode(errors="replace").strip()[:300])
        return True, "ok"

    def _cgroups_ok(self) -> bool:
        if self._cgroups is None:
            self._cgroups = False
            if self.use_cgroups != "never" and shutil.which("systemd-run"):
                try:
                    r = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", "TasksMax=8",
                                        "-p", "MemoryMax=64M", "/usr/bin/true"], capture_output=True, timeout=20,
                                       env=self._host_env())
                    self._cgroups = r.returncode == 0
                except (OSError, subprocess.TimeoutExpired):
                    self._cgroups = False
            if self.use_cgroups == "require" and not self._cgroups:
                raise SandboxUnavailable("cgroup scopes required (use_cgroups='require') but systemd-run --user failed")
        return self._cgroups

    @staticmethod
    def _host_env() -> dict[str, str]:
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
        for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
            if os.environ.get(k):
                env[k] = os.environ[k]
        return env

    def version(self) -> str | None:
        try:
            return subprocess.run([self.bwrap, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None

    def verify(self) -> dict[str, Any]:
        if self.seccomp_mode != "enforce":
            raise SandboxUnavailable("bubblewrap: seccomp profiling mode (log) is never accepted for evaluation")
        if self._verified is None:
            ok, why = self.available()
            if not ok:
                raise SandboxUnavailable(why)
            self._verified = run_verification_probe(self)
        return self._verified

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "seccomp": self._filter()[1],
            "version": self.version(),
            "cgroup_scope": self._cgroups_ok(),
            "isolation": ["user/pid/net/ipc/uts/cgroup namespaces", f"uid/gid {SANDBOX_UID}", "cleared environment",
                          "read-only /usr", "private /proc, minimal /dev", "size-limited /tmp tmpfs",
                          "explicit /work bind mounts only", "die-with-parent", "prlimit rlimits",
                          "seccomp-bpf syscall allowlist (default EPERM)", "no nested user namespaces (--disable-userns)",
                          "no_new_privs"]
                         + (["systemd user cgroup scope (MemoryMax, MemorySwapMax=0, TasksMax, CPUQuota)"]
                            if self._cgroups_ok() else []),
            "not_provided": ["LSM confinement (AppArmor/SELinux profile)"],
            "verification": self._verified,
        }

    def build_argv(self, argv: Sequence[str], *, mounts: Sequence[Mount], workdir: str, limits: Limits,
                   env: dict[str, str] | None = None, seccomp_fd: int | None = None) -> list[str]:
        cmd: list[str] = []
        if self._cgroups_ok():
            cmd += ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                    "-p", f"MemoryMax={limits.memory_bytes}", "-p", "MemorySwapMax=0",
                    "-p", f"TasksMax={limits.max_processes}", "-p", "CPUQuota=200%"]
        cmd += [self.bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
                "--new-session", "--clearenv",
                "--uid", str(SANDBOX_UID), "--gid", str(SANDBOX_UID), "--hostname", "sandbox", "--cap-drop", "ALL",
                "--ro-bind", "/usr", "/usr", *_host_link_args(),
                "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
                "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                "--proc", "/proc", "--dev", "/dev",
                "--size", str(limits.tmpfs_bytes), "--tmpfs", "/tmp",
                "--dir", "/work"]
        for m in mounts:
            cmd += ["--bind" if m.writable else "--ro-bind", str(Path(m.host).resolve()), m.target]
        if seccomp_fd is not None:
            cmd += ["--seccomp", str(seccomp_fd)]
        cmd += ["--chdir", workdir, "--setenv", "PATH", INNER_PATH, "--setenv", "HOME", "/tmp",
                "--setenv", "TMPDIR", "/tmp", "--setenv", "LANG", "C.UTF-8", "--setenv", "LC_ALL", "C.UTF-8"]
        for k, v in (env or {}).items():
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", k) or k in ("PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"):
                raise ValueError(f"environment variable {k!r} not allowed inside the sandbox")
            cmd += ["--setenv", k, v]
        cmd += ["--", "/usr/bin/prlimit", f"--as={limits.memory_bytes}", f"--nproc={limits.max_processes}",
                f"--cpu={limits.cpu_seconds}", f"--fsize={limits.max_file_bytes}", "--core=0",
                f"--nofile={limits.max_open_files}", "--", *argv]
        return cmd

    def run(self, argv: Sequence[str], *, mounts: Sequence[Mount], workdir: str, limits: Limits,
            env: dict[str, str] | None = None) -> SandboxResult:
        prog, _ = self._filter()
        with tempfile.TemporaryFile() as fh:
            fh.write(prog)
            fh.flush()
            fh.seek(0)
            fd = fh.fileno()
            host_argv = self.build_argv(argv, mounts=mounts, workdir=workdir, limits=limits, env=env, seccomp_fd=fd)
            return _execute(host_argv, self._host_env(), limits, argv, pass_fds=(fd,))


class ContainerSandbox:
    """Docker or rootless Podman with a pinned image (see module docstring)."""

    def __init__(self, runtime: str = "docker", image: str = "gcc:13") -> None:
        if runtime not in ("docker", "podman"):
            raise ValueError("runtime must be docker or podman")
        self.name = runtime
        self.runtime = shutil.which(runtime) or runtime
        self.image = image
        self._verified: dict[str, Any] | None = None
        self._info: dict[str, Any] = {}

    def available(self) -> tuple[bool, str]:
        if not Path(self.runtime).is_file():
            return False, f"{self.name} not found"
        try:
            r = subprocess.run([self.runtime, "info", "--format", "{{json .}}"], capture_output=True, text=True,
                               timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{self.name} info failed: {exc}"
        if r.returncode != 0:
            return False, f"{self.name} daemon not usable: {r.stderr.strip()[:300]}"
        self._info["rootless"] = "rootless" in r.stdout.lower()
        try:
            img = subprocess.run([self.runtime, "image", "inspect", self.image, "--format", "{{.Id}}"],
                                 capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{self.name} image inspect failed: {exc}"
        if img.returncode != 0:
            return False, (f"image {self.image!r} is not present; pull it explicitly "
                           f"({self.name} pull {self.image}); the evaluator never pulls images itself")
        self._info["image_id"] = img.stdout.strip()
        return True, "ok"

    def verify(self) -> dict[str, Any]:
        if self._verified is None:
            ok, why = self.available()
            if not ok:
                raise SandboxUnavailable(why)
            self._verified = run_verification_probe(self)
        return self._verified

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "image": self.image, **self._info,
                "seccomp": "runtime default profile (not replaced; verified active by the probe, not inspected)",
                "isolation": ["--network none", f"--user {SANDBOX_UID}", "--read-only", "--cap-drop ALL",
                              "no-new-privileges", "--pids-limit", "--memory (= --memory-swap)", "--cpus 2",
                              "ulimits (fsize, core=0, nofile, cpu)", "size-limited /tmp tmpfs",
                              "explicit /work bind mounts only"],
                "verification": self._verified}

    def build_argv(self, argv: Sequence[str], *, mounts: Sequence[Mount], workdir: str, limits: Limits,
                   name: str, env: dict[str, str] | None = None) -> list[str]:
        cmd = [self.runtime, "run", "--rm", "--name", name, "--network", "none",
               "--user", f"{SANDBOX_UID}:{SANDBOX_UID}", "--read-only", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--pids-limit", str(limits.max_processes),
               "--memory", str(limits.memory_bytes), "--memory-swap", str(limits.memory_bytes), "--cpus", "2",
               "--ulimit", f"fsize={limits.max_file_bytes}", "--ulimit", "core=0",
               "--ulimit", f"nofile={limits.max_open_files}", "--ulimit", f"cpu={limits.cpu_seconds}",
               "--tmpfs", f"/tmp:rw,nosuid,nodev,size={limits.tmpfs_bytes}",
               "--env", "HOME=/tmp", "--env", "TMPDIR=/tmp", "--env", "LANG=C.UTF-8", "--env", f"PATH={INNER_PATH}",
               "--workdir", workdir, "--entrypoint", ""]
        for k, v in (env or {}).items():
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", k) or k in ("PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"):
                raise ValueError(f"environment variable {k!r} not allowed inside the sandbox")
            cmd += ["--env", f"{k}={v}"]
        for m in mounts:
            spec = f"type=bind,src={Path(m.host).resolve()},dst={m.target}"
            cmd += ["--mount", spec + ("" if m.writable else ",readonly")]
        return cmd + [self.image, *argv]

    def run(self, argv: Sequence[str], *, mounts: Sequence[Mount], workdir: str, limits: Limits,
            env: dict[str, str] | None = None) -> SandboxResult:
        name = f"projecttrans-{uuid.uuid4().hex[:12]}"
        for m in mounts:
            if m.writable:
                os.chmod(m.host, 0o777)  # the container user (65534) must be able to write its output
        host_argv = self.build_argv(argv, mounts=mounts, workdir=workdir, limits=limits, name=name, env=env)
        host_env = {k: v for k, v in os.environ.items()
                    if k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "XDG_RUNTIME_DIR",
                             "CONTAINER_HOST")}

        def kill_container() -> None:
            subprocess.run([self.runtime, "kill", name], capture_output=True, timeout=30)

        return _execute(host_argv, host_env, limits, argv, kill_hook=kill_container)


def select_sandbox(kind: str = "auto", *, image: str = "gcc:13") -> Any:
    """Return a *verified* sandbox, or raise :class:`SandboxUnavailable`
    listing why every candidate was rejected."""
    if kind == "disabled":
        raise SandboxUnavailable(DisabledSandbox().available()[1])
    candidates: list[Any]
    if kind == "auto":
        candidates = [ContainerSandbox("docker", image), ContainerSandbox("podman", image), BubblewrapSandbox()]
    elif kind in ("docker", "podman"):
        candidates = [ContainerSandbox(kind, image)]
    elif kind == "bubblewrap":
        candidates = [BubblewrapSandbox()]
    else:
        raise ValueError(f"unknown sandbox kind {kind!r}")
    reasons = []
    for sb in candidates:
        try:
            sb.verify()
            return sb
        except SandboxUnavailable as exc:
            reasons.append(f"{sb.name}: {exc}")
    raise SandboxUnavailable("no verified sandbox available. " + " | ".join(reasons) + " | Setup: see "
                             "docs/SECURITY_AND_REPRODUCIBILITY.md (Stage 8 sandbox).")
