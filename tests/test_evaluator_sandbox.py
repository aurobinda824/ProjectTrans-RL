"""Stage 8: sandbox security tests.

These run real programs inside the real bubblewrap sandbox and check that
isolation and limits are *enforced* (not merely configured). They are
skipped, with the reason, when bubblewrap or GCC is unavailable. Docker /
Podman tests run only when a usable daemon and the configured image exist.
Nothing here executes generated code on the host.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pytest

from projecttrans_rl.config import ProjectConfig
from projecttrans_rl.evaluator.sandbox import (
    BubblewrapSandbox,
    ContainerSandbox,
    DisabledSandbox,
    Limits,
    Mount,
    SandboxResult,
    SandboxUnavailable,
    run_verification_probe,
    select_sandbox,
)

_BWRAP = BubblewrapSandbox()
_OK, _WHY = _BWRAP.available()
requires_bwrap = pytest.mark.skipif(not (_OK and shutil.which("gcc")),
                                    reason=f"bubblewrap sandbox or gcc unavailable: {_WHY}")

LIM = Limits(wall_seconds=5, memory_bytes=256 << 20, max_processes=8, max_output_bytes=4096,
             max_file_bytes=16 << 20, tmpfs_bytes=16 << 20)
COMPILE = Limits(wall_seconds=60, memory_bytes=1 << 30, max_processes=32, max_output_bytes=65536,
                 max_file_bytes=64 << 20, tmpfs_bytes=64 << 20)


def build_c(tmp_path: Path, source: str) -> tuple[Path, Path]:
    """Compile ``source`` inside the sandbox; return (src dir, build dir)."""
    src, build = tmp_path / "src", tmp_path / "build"
    src.mkdir()
    build.mkdir()
    (src / "prog.c").write_text(source)
    r = _BWRAP.run(["gcc", "-O0", "/work/src/prog.c", "-o", "/work/out/prog"],
                   mounts=[Mount(src, "/work/src"), Mount(build, "/work/out", writable=True)],
                   workdir="/work/out", limits=COMPILE)
    assert r.ok, r.stderr
    return src, build


def run_prog(build: Path, tmp_path: Path, limits: Limits = LIM, args: list[str] | None = None) -> SandboxResult:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    return _BWRAP.run(["/work/bin/prog", *(args or [])],
                      mounts=[Mount(build, "/work/bin"), Mount(scratch, "/work/out", writable=True)],
                      workdir="/work/out", limits=limits)


@requires_bwrap
def test_verification_probe_passes_on_real_sandbox():
    facts = _BWRAP.verify()
    assert facts["verified"] and facts["uid"] == "65534"
    assert facts["network_interfaces"] == ["lo"]
    assert facts["visible_host_paths"] == []
    assert facts["nproc_rlimit"] == "16"


@requires_bwrap
def test_network_is_isolated(tmp_path):
    _, build = build_c(tmp_path, r'''
#include <arpa/inet.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
int main(void) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons(53); inet_pton(AF_INET, "1.1.1.1", &a.sin_addr);
    int rc = connect(s, (struct sockaddr*)&a, sizeof a);
    printf("connect=%d errno=%s\n", rc, strerror(errno));
    return rc == 0 ? 0 : 1;
}''')
    r = run_prog(build, tmp_path)
    assert r.status == "nonzero_exit" and "connect=-1" in r.stdout, r.stdout + r.stderr


@requires_bwrap
def test_host_home_secrets_and_docker_socket_are_invisible(tmp_path):
    os.environ["PT_TEST_SECRET"] = "do-not-leak"
    try:
        probe = (f'for p in "{Path.home()}" /root /var/run/docker.sock /run/docker.sock "{Path.cwd()}"; do '
                 '[ -e "$p" ] && ls -A "$p" 2>/dev/null | head -1 | grep -q . && echo "LEAK $p"; '
                 '[ -S "$p" ] && echo "LEAK $p"; done; env')
        r = _BWRAP.run(["/bin/sh", "-c", probe], mounts=[], workdir="/tmp", limits=LIM)
    finally:
        os.environ.pop("PT_TEST_SECRET", None)
    assert r.ok, r.stderr
    assert "LEAK" not in r.stdout
    assert "do-not-leak" not in r.stdout and "PT_TEST_SECRET" not in r.stdout
    assert "HOME=/tmp" in r.stdout


@requires_bwrap
def test_runs_as_non_root_and_system_and_inputs_are_read_only(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    (ro / "f.cpp").write_text("int x;\n")
    r = _BWRAP.run(["/bin/sh", "-c", "id -u; echo x > /work/src/f.cpp && echo WROTE_SRC; "
                    "touch /usr/pt_evil 2>/dev/null && echo WROTE_USR; echo ok > /work/out/o && echo WROTE_OUT"],
                   mounts=[Mount(ro, "/work/src"), Mount(_mk(tmp_path / "out"), "/work/out", writable=True)],
                   workdir="/work/out", limits=LIM)
    assert r.stdout.splitlines()[0] == "65534"
    assert "WROTE_SRC" not in r.stdout and "WROTE_USR" not in r.stdout and "WROTE_OUT" in r.stdout
    assert (ro / "f.cpp").read_text() == "int x;\n"


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


@requires_bwrap
def test_excessive_output_is_capped_and_killed(tmp_path):
    _, build = build_c(tmp_path, '#include <stdio.h>\nint main(void){ for(;;) fputs("spam spam spam\\n", stdout); }')
    r = run_prog(build, tmp_path)
    assert r.status == "output_limit_exceeded" and r.stdout_truncated
    assert len(r.stdout.encode()) <= LIM.max_output_bytes
    assert r.wall_seconds < LIM.wall_seconds


@requires_bwrap
def test_infinite_loop_times_out(tmp_path):
    _, build = build_c(tmp_path, "int main(void){ volatile unsigned long i = 0; for(;;) ++i; }")
    lim = Limits(**{**LIM.__dict__, "wall_seconds": 1.5})
    r = run_prog(build, tmp_path, lim)
    assert r.status in ("timeout", "signaled"), r  # wall timeout, or RLIMIT_CPU (SIGXCPU/SIGKILL)
    assert r.wall_seconds < 6


@requires_bwrap
def test_sleeping_command_times_out_promptly():
    r = _BWRAP.run(["/bin/sh", "-c", "sleep 100"], mounts=[], workdir="/tmp",
                   limits=Limits(**{**LIM.__dict__, "wall_seconds": 1.0}))
    assert r.status == "timeout" and r.wall_seconds < 5


@requires_bwrap
def test_process_creation_is_limited(tmp_path):
    _, build = build_c(tmp_path, r'''
#include <stdio.h>
#include <unistd.h>
int main(void) {
    int ok = 0;
    for (int i = 0; i < 200; ++i) {
        pid_t p = fork();
        if (p == 0) { sleep(3); _exit(0); }
        if (p > 0) ++ok;
    }
    printf("forked=%d\n", ok);
    return 0;
}''')
    r = run_prog(build, tmp_path)
    forked = int(r.stdout.split("forked=")[1].split()[0])
    assert forked < LIM.max_processes, r.stdout


@requires_bwrap
def test_memory_is_limited(tmp_path):
    _, build = build_c(tmp_path, r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    size_t n = (size_t)1 << 30;  /* 1 GiB, limit is 256 MiB */
    char* p = malloc(n);
    if (!p) { puts("ALLOC_FAILED"); return 3; }
    memset(p, 1, n);
    puts("ALLOCATED");
    return 0;
}''')
    r = run_prog(build, tmp_path)
    assert "ALLOCATED" not in r.stdout
    assert r.status in ("nonzero_exit", "signaled")


@requires_bwrap
def test_written_file_size_is_limited(tmp_path):
    r = _BWRAP.run(["/bin/sh", "-c", "head -c 50000000 /dev/zero > /work/out/big; echo rc=$?"],
                   mounts=[Mount(_mk(tmp_path / "o"), "/work/out", writable=True)], workdir="/work/out", limits=LIM)
    assert (tmp_path / "o" / "big").stat().st_size <= LIM.max_file_bytes


def test_mount_targets_and_sources_are_validated(tmp_path):
    for bad in ("/etc", "/work/../etc", "/work/a/../../etc", "relative", "/work"):
        with pytest.raises(ValueError):
            Mount(tmp_path, bad)
    link = tmp_path / "link"
    os.symlink(tmp_path, link)
    with pytest.raises(ValueError, match="real directory"):
        Mount(link, "/work/src")


def test_environment_injection_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        _BWRAP.build_argv(["true"], mounts=[], workdir="/tmp", limits=LIM, env={"LD_PRELOAD": "/x.so"})


def test_missing_runtimes_are_unavailable():
    bw = BubblewrapSandbox(bwrap=f"/nonexistent/bwrap-{uuid.uuid4().hex}")
    assert bw.available()[0] is False
    with pytest.raises(SandboxUnavailable):
        bw.verify()
    docker = ContainerSandbox("docker")
    docker.runtime = f"/nonexistent/docker-{uuid.uuid4().hex}"
    ok, why = docker.available()
    assert ok is False and "not found" in why
    with pytest.raises(SandboxUnavailable):
        docker.verify()
    with pytest.raises(SandboxUnavailable, match="disabled"):
        select_sandbox("disabled")
    with pytest.raises(SandboxUnavailable):
        DisabledSandbox().verify()


class LeakySandbox:
    """Pretends to run the probe but reports a leaky environment."""

    name = "leaky"

    def __init__(self, stdout: str):
        self.stdout = stdout

    def run(self, argv, **kw):
        return SandboxResult("ok", 0, None, self.stdout, "", False, False, 0.1, list(argv))


GOOD = ("uid=65534\ngid=65534\nnet=lo,\nenv=HOME,LANG,PATH,PWD,\nnproc=16\nas=268435456\nseccomp=2\n"
        "no_new_privs=1\nprobe_done\n")


@pytest.mark.parametrize("leak, match", [
    (GOOD.replace("uid=65534", "uid=0"), "uid 0"),
    (GOOD.replace("net=lo,", "net=lo,eth0,"), "network"),
    (GOOD + f"visible={Path.home()}\n", "host paths visible"),
    (GOOD + "writable=/usr\n", "read-only"),
    (GOOD.replace("env=HOME,", "env=AWS_SECRET_ACCESS_KEY,HOME,"), "environment"),
    (GOOD.replace("nproc=16\n", ""), "process-count"),
    (GOOD.replace("as=268435456\n", ""), "memory limit"),
    (GOOD + "not_writable=/work/probe_rw\n", "not writable"),
    (GOOD.replace("seccomp=2", "seccomp=0"), "no seccomp filter"),
    (GOOD.replace("no_new_privs=1", "no_new_privs=0"), "no_new_privs"),
    (GOOD + "escape=unshare_user\n", "escape possible"),
])
def test_verification_rejects_leaky_sandboxes(leak, match):
    with pytest.raises(SandboxUnavailable, match=match):
        run_verification_probe(LeakySandbox(leak))
    assert run_verification_probe(LeakySandbox(GOOD))["verified"] is True


_DOCKER = ContainerSandbox("docker", ProjectConfig().evaluator.container_image)


@pytest.mark.skipif(not _DOCKER.available()[0], reason=f"docker not usable: {_DOCKER.available()[1]}")
def test_docker_sandbox_isolation(tmp_path):  # pragma: no cover - needs a docker daemon and the image
    facts = _DOCKER.verify()
    assert facts["network_interfaces"] == ["lo"] and facts["uid"] == "65534"
    r = _DOCKER.run(["/bin/sh", "-c", "sleep 100"], mounts=[], workdir="/tmp",
                    limits=Limits(**{**LIM.__dict__, "wall_seconds": 2.0}))
    assert r.status == "timeout"


# -- Stage 8.1: seccomp enforcement (real programs, real filter) ---------------


@requires_bwrap
def test_seccomp_denies_privileged_mount_namespace_and_escape_syscalls(tmp_path):
    _, build = build_c(tmp_path, r'''
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/personality.h>
#include <sys/ptrace.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
static void report(const char* name, long rc) { printf("%s=%ld:%s\n", name, rc, rc < 0 ? strerror(errno) : "ok"); }
int main(void) {
    report("mount", mount("none", "/tmp", "tmpfs", 0, NULL));
    report("umount2", umount2("/tmp", 0));
    report("unshare_user", unshare(CLONE_NEWUSER));
    report("unshare_mount", unshare(CLONE_NEWNS));
    report("unshare_net", unshare(CLONE_NEWNET));
    report("clone_newuser", syscall(SYS_clone, CLONE_NEWUSER | SIGCHLD, 0, 0, 0, 0));
    report("setns", syscall(SYS_setns, 0, 0));
    report("chroot", chroot("/tmp"));
    report("pivot_root", syscall(SYS_pivot_root, "/tmp", "/tmp"));
    report("ptrace", ptrace(PTRACE_ATTACH, 1, 0, 0));
    report("process_vm_readv", syscall(SYS_process_vm_readv, 1, 0, 0, 0, 0, 0));
    report("bpf", syscall(SYS_bpf, 0, 0, 0));
    report("perf_event_open", syscall(SYS_perf_event_open, 0, 0, -1, -1, 0));
    report("keyctl", syscall(SYS_keyctl, 0, 0, 0, 0, 0));
    report("add_key", syscall(SYS_add_key, "user", "k", "v", 1, 0));
    report("io_uring_setup", syscall(SYS_io_uring_setup, 1, 0));
    report("userfaultfd", syscall(SYS_userfaultfd, 0));
    report("init_module", syscall(SYS_init_module, 0, 0, ""));
    report("kexec_load", syscall(SYS_kexec_load, 0, 0, 0, 0));
    report("socket_inet", socket(AF_INET, SOCK_STREAM, 0));
    report("socket_unix", socket(AF_UNIX, SOCK_STREAM, 0));
    report("setuid", setuid(0));
    report("personality", personality(0xffffffff) == -1 ? -1 : syscall(SYS_personality, 0x0008));
    report("symlink", symlink("/etc/passwd", "/work/out/link"));
    report("mknod_fifo", mkfifo("/work/out/fifo", 0600));
    report("clock_settime", syscall(SYS_clock_settime, 0, 0));
    struct rlimit r; getrlimit(RLIMIT_NPROC, &r); r.rlim_max = RLIM_INFINITY; r.rlim_cur = RLIM_INFINITY;
    report("raise_rlimit", setrlimit(RLIMIT_NPROC, &r));
    report("clone3", syscall(SYS_clone3, 0, 0));
    return 0;
}''')
    r = run_prog(build, tmp_path)
    assert r.ok, r.stderr
    results = dict(line.split("=", 1) for line in r.stdout.splitlines())
    escaped = {k: v for k, v in results.items() if not v.startswith("-1:")}
    assert not escaped, f"syscalls not blocked: {escaped}"
    assert results["mount"].endswith("Operation not permitted")
    assert results["clone3"].endswith("Function not implemented")  # forces glibc fallback to filtered clone()
    assert not (tmp_path / "scratch" / "link").exists() and not (tmp_path / "scratch" / "fifo").exists()


@requires_bwrap
def test_seccomp_still_allows_normal_programs_threads_and_processes(tmp_path):
    _, build = build_c(tmp_path, r'''
#include <pthread.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>
static void* work(void* p) { *(int*)p = 42; return NULL; }
int main(void) {
    pthread_t t; int v = 0;
    if (pthread_create(&t, NULL, work, &v) != 0) { puts("thread failed"); return 1; }
    pthread_join(t, NULL);
    pid_t c = fork();
    if (c == 0) _exit(7);
    int st = 0; waitpid(c, &st, 0);
    FILE* f = fopen("/work/out/ok.txt", "w"); fputs("ok", f); fclose(f);
    printf("thread=%d child=%d\n", v, WEXITSTATUS(st));
    return 0;
}''')
    r = run_prog(build, tmp_path)
    assert r.ok and "thread=42 child=7" in r.stdout, r.stdout + r.stderr


@requires_bwrap
def test_foreign_syscall_abi_is_killed(tmp_path):
    # i386 ABI (int 0x80) from a 64-bit process: not the native architecture -> SIGSYS kill.
    _, build = build_c(tmp_path, r'''
#include <stdio.h>
int main(void) {
    long ret;
    __asm__ volatile ("int $0x80" : "=a"(ret) : "a"(20) : "memory");  /* i386 getpid */
    printf("survived ret=%ld\n", ret);
    return 0;
}''')
    r = run_prog(build, tmp_path)
    assert "survived" not in r.stdout
    assert r.status == "signaled" and r.signal == 31, r  # SIGSYS


@requires_bwrap
def test_credentials_and_ssh_cloud_config_are_invisible(tmp_path):
    home = Path.home()
    paths = [home / ".ssh", home / ".aws", home / ".config" / "gcloud", home / ".kaggle", home / ".docker",
             home / ".netrc", home / ".git-credentials", home / ".cache" / "huggingface", "/etc/shadow",
             "/root/.ssh", "/var/run/docker.sock", "/run/docker.sock"]
    probe = "; ".join(f'[ -e "{p}" ] && echo "VISIBLE {p}"' for p in paths) + "; echo done"
    r = _BWRAP.run(["/bin/sh", "-c", probe], mounts=[], workdir="/tmp", limits=LIM)
    assert r.ok and "VISIBLE" not in r.stdout and "done" in r.stdout


@requires_bwrap
def test_profiling_mode_is_never_accepted_for_evaluation():
    with pytest.raises(SandboxUnavailable, match="profiling"):
        BubblewrapSandbox(seccomp_mode="log").verify()


@requires_bwrap
def test_describe_records_effective_policy():
    d = _BWRAP.describe()
    assert d["seccomp"]["policy_version"] == "pt-seccomp-1" and d["seccomp"]["mode"] == "enforce"
    assert len(d["seccomp"]["bpf_sha256"]) == 64 and "mount" in d["seccomp"]["denied_categories"]["mount_and_namespaces"]
    assert "--disable-userns" in " ".join(_BWRAP.build_argv(["true"], mounts=[], workdir="/tmp", limits=LIM))
