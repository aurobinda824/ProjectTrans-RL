# Security, Sandbox, and Reproducibility

## 1. Treat generated code as hostile

Generated C++ is native code. It can read/write files, spawn processes,
consume resources, access the network, or exploit the host environment.

Never execute generated binaries directly on the developer machine or
Kaggle host without isolation.

## 2. Sandbox interface

Design the evaluator around a `SandboxRunner` interface. The evaluator
should not care whether the backend is Docker, rootless Podman, or
another verified isolation system.

Required controls: - Non-root user. - Network disabled by default. -
Read-only source mount where possible. - Separate writable build/output
directory. - CPU quota. - Memory limit. - Process-count limit. -
Wall-clock timeout. - File-size/output limit. - No host credentials or
home directory mounted. - No Docker socket mounted inside the sandbox. -
No automatic dependency installation. - Cleanup after each run.

If sandbox prerequisites are missing, refuse to execute generated code
and return `sandbox_unavailable`.

A plain subprocess timeout is not a security sandbox.

## 3. Path safety

-   Resolve repository root and every candidate path.
-   Reject absolute output paths from model output.
-   Reject `..` traversal.
-   Prevent symlink escape.
-   Restrict writes to the designated translation workspace.
-   Avoid following symlinks outside source root during scanning.

## 4. Resource limits

Set configurable limits for: - Maximum repository file count. - Maximum
file size. - Maximum AST nesting/processing time. - Maximum context
tokens. - Maximum generated output bytes. - Compile timeout. - Test
timeout. - Maximum stdout/stderr bytes. - Maximum number of model/tool
actions per episode.

## 5. Secrets and privacy

-   Do not send private repositories to external APIs by default.
-   Do not log environment variables, tokens, or credentials.
-   Exclude `.env`, keys, certificates, and common secret files from
    model context.
-   Provide a user-configurable redaction mechanism.
-   Never store Hugging Face/Kaggle tokens in source code or notebooks.

## 6. Reproducibility manifest

Each experiment should record: - Experiment ID and timestamp. - Git
commit. - Python version. - OS/runtime details. - PyTorch/CUDA
versions. - GPU names and memory. -
Transformers/Accelerate/BitsAndBytes/PEFT/TRL/Datasets versions. - Model
and tokenizer revision. - Adapter hash and config. - Dataset
version/hash and split. - Prompt version. - Analyzer schema version. -
Evaluator and sandbox version. - Compiler version and flags. -
Generation settings. - Training arguments and seed. - Reward
config/version. - Checkpoint paths and global step.

## 7. Artifact integrity

Use checksums for exported adapters, manifests, datasets, and translated
outputs. Keep model weights outside Git. Verify exported Kaggle
artifacts before local evaluation.

## 8. Stage 8 sandbox: implementation and setup

Code: `projecttrans_rl/evaluator/sandbox.py`. Generated C++ and the original Python project are **only** compiled
and executed inside a verified sandbox. There is no plain-subprocess fallback.

### Backends

| backend | isolation | status in this repository |
|---|---|---|
| `docker` / `podman` (`ContainerSandbox`) | `--network none`, `--user 65534:65534`, `--read-only`, `--cap-drop ALL`, `no-new-privileges`, `--pids-limit`, `--memory` = `--memory-swap`, `--cpus 2`, ulimits (fsize, core=0, nofile, cpu), size-limited `/tmp` tmpfs, explicit `/work/...` bind mounts only (inputs read-only) | implemented; **not exercised here** (the local Docker daemon is not accessible to the user). Its integration test is skipped with the reason. |
| `bubblewrap` (`BubblewrapSandbox`) | new user/pid/net/ipc/uts/cgroup namespaces (only `lo`), uid/gid 65534, `--clearenv`, read-only `/usr`, private `/proc`, minimal `/dev`, size-limited `/tmp`, explicit `/work/...` binds only (no home, no `/run`, no Docker socket), `--die-with-parent`, all capabilities dropped. Limits: `prlimit` inside the namespaces (address space, processes, CPU seconds, file size, open files, no core dumps). When `systemd-run --user` works, also a transient cgroup scope (`MemoryMax`, `MemorySwapMax=0`, `TasksMax`, `CPUQuota=200%`). | implemented and tested with the seccomp filter (bubblewrap 0.13.1, libseccomp 2.6.2, Linux 6.18 WSL2, x86_64) |

`evaluator.sandbox = "auto"` tries docker, podman, then bubblewrap, and uses the first that **verifies**.
`"disabled"` refuses everything.

### Verification before use

`Sandbox.verify()` runs a probe inside the sandbox and rejects the backend unless all of these hold:
- the uid is non-root and only the `lo` network interface exists;
- the host home, `/root`, the caller's working directory, the Docker sockets, `/run/user`, `/etc/shadow` and
  `/etc/ssh` are not visible;
- no host environment variables leak (a random variable set on the host must be absent);
- `/usr` and the read-only input mount are not writable, and the output mount is writable;
- process and memory limits are visible (rlimits or cgroup).

A failed check gives `sandbox_unavailable`, and the evaluator builds and runs nothing.

### Enforcement tests (`tests/test_evaluator_sandbox.py`)

These run real programs in the real sandbox:
- a TCP connect fails (network isolation);
- the host home, a planted host environment variable and the Docker socket are invisible;
- the uid is 65534, and source and `/usr` are read-only;
- an output flood is cut off at `max_output_bytes` and the process is killed;
- an infinite loop and `sleep 100` time out promptly;
- a fork loop stays under the process limit;
- a 1 GiB allocation fails under a 256 MiB limit;
- a large file write is capped by the file-size limit.

They also cover:
- mount targets outside `/work` and symlinked mount sources are rejected;
- `LD_PRELOAD`/`PATH` injection is rejected;
- missing runtimes are reported unavailable;
- the verification rejects eight kinds of leaky sandbox (uid 0, extra interface, visible home, writable `/usr`,
  leaked variable, no process limit, no memory limit, unwritable output).

### Inputs and path safety

- Inputs are discovered without following symlinks; symlinks, special files, unsafe names and oversized files
  are rejected and recorded.
- The accepted files are copied into a read-only staging directory, and only that copy is mounted, read-only.
  A file that changes between discovery and staging is refused.
- Stage 7 outputs and the original Python project are never modified; a test checks hashes before and after.

### Setup

- **Linux (recommended locally):** install `bubblewrap` and `libseccomp` (Debian/Ubuntu: `libseccomp2`), and make sure unprivileged user namespaces are enabled
  (`/proc/sys/user/max_user_namespaces` > 0; on Ubuntu 24.04+ an AppArmor profile for `bwrap` may be needed).
  Check it with `projecttrans evaluate ... --sandbox bubblewrap`: an unverified sandbox exits with code 3 and
  states the failed check.
- **Docker / rootless Podman:** pull the image explicitly (`docker pull gcc:13`; the evaluator never pulls). The
  image must also contain `python3` for differential tests. Prefer rootless mode; membership in the `docker`
  group is root-equivalent on the host.
- **Kaggle:** not set up or tested. The evaluator runs locally on CPU (CLAUDE.md); on Kaggle it reports
  `sandbox_unavailable` unless a backend verifies.

### Stage 8.1: seccomp syscall filter (`evaluator/seccomp.py`, policy `pt-seccomp-1`)

The bubblewrap backend installs a seccomp-BPF filter (`bwrap --seccomp FD`) on every sandboxed command. It is
inherited by all children (gcc → cc1plus → as → ld, the Python reference, case drivers) and cannot be removed.
bubblewrap also runs with `--disable-userns` and sets `no_new_privs`.

- **Construction:** built with libseccomp through `ctypes`. libseccomp resolves syscall names for the native
  architecture, so no numbers are hard-coded. The BPF program has about 140 instructions; its SHA-256 is recorded
  in every report.
- **Architecture:** x86_64 only. Another architecture, or no libseccomp, gives `sandbox_unavailable`.
  Foreign ABIs (i386 `int 0x80`, x32) are killed with SIGSYS (tested).
- **Default action:** `EPERM` for every syscall not allowed.
- **Allowed categories:** memory, process runtime (ids, `prctl`, `rseq`, `getrandom`, ...), resource limits,
  process creation (`clone`, `fork`, `vfork`, `execve`, `wait4`, `waitid`), signals, time/sync, file I/O, and
  filesystem operations inside the visible tree. The exact list is `ALLOWED`.
- **Argument rules:** `clone` is allowed only without any `CLONE_NEW*` flag. `clone3` returns `ENOSYS`, because
  its flags live in user memory and can't be inspected; glibc then falls back to `clone`.
- **Denied categories** (all fall under the default; documented in `DENIED`):
  - mount and namespace operations (`mount`, `umount2`, `pivot_root`, `chroot`, `unshare`, `setns`, the new
    mount API);
  - `ptrace` and process memory access, `bpf`, `perf_event_open`;
  - kernel modules, `kexec`, `reboot`, `swap`, `syslog`, clock changes, `personality`, `seccomp`, `userfaultfd`;
  - keyrings, `io_uring`/AIO, **all socket calls**, uid/gid/capability changes, `link`/`symlink`/`mknod`/`chown`,
    and `open_by_handle_at`.
- **How the allowlist was derived** (not guessed): `scripts/seccomp_profile.py` runs the real workloads under a
  log-only development filter and reads the kernel audit log (`type=1326`):
  - workloads: the verification probe, toolchain detection, the full evaluation of the reference translation
    and of a broken Stage 7 output (compile, header checks, `nm`, `ar`, link, completeness probes via
    `sh`/`xargs`, the Python reference, case drivers);
  - first run: two syscalls outside the candidate list. `sched_getscheduler` (coreutils `sort`) was added.
    `unshare` (the probe's deliberate escape attempt) stays denied;
  - final run: only `unshare` is logged, with no audit rate-limit suppression;
  - the log-only mode can't pass `verify()`, so it can never be used for an evaluation.
- **Kernel requirements:** seccomp-BPF filters (Linux ≥ 3.5; `SECCOMP_RET_KILL_PROCESS` needs ≥ 4.14) and
  unprivileged user namespaces for bubblewrap.
- **Failure behaviour:** if the filter can't be built or loaded, or the probe doesn't see `Seccomp: 2` and
  `NoNewPrivs: 1`, the sandbox is unavailable and nothing is built or run.
- **Docker/Podman:** relies on the runtime's default seccomp profile (not replaced). The probe requires
  `Seccomp: 2`; untested here.

### Stage 8.1: verification probe additions

The probe now also requires:
- `Seccomp: 2` and `NoNewPrivs: 1` in `/proc/self/status`;
- `unshare -U` and `unshare -m` fail inside the sandbox.

Leaky-sandbox unit tests cover a missing filter, a missing `no_new_privs` and a possible escape.

### Stage 8.1: enforcement tests (real programs; `tests/test_evaluator_sandbox.py`)

- One C program tries 28 operations, and every one returns −1:
  - mount and umount;
  - unshare of user, mount and network namespaces; `clone` with `CLONE_NEWUSER`; `setns`, `chroot`,
    `pivot_root`;
  - `ptrace` attach, `process_vm_readv`, `bpf`, `perf_event_open`, `keyctl`, `add_key`, `io_uring_setup`,
    `userfaultfd`, `init_module`, `kexec_load`;
  - INET and UNIX sockets, `setuid(0)`, `personality`, `symlink`, `mkfifo`, `clock_settime`;
  - raising the hard process limit, and `clone3` (which returns `ENOSYS`).
- Threads, `fork`, `waitpid` and file writes still work.
- `int 0x80` is killed with SIGSYS.
- SSH, cloud, Kaggle, Docker and git credential locations under the host home, `/etc/shadow`, `/root/.ssh` and
  the Docker sockets are invisible.
- The earlier tests still pass: network, home, secrets, read-only mounts, output flood, infinite loop, sleep,
  fork limit, memory limit, file-size limit, mount/symlink validation, missing runtimes.

### Stage 8.1: trusted/untrusted boundary for test execution

- Each differential case runs in its own sandboxed process: the C++ case driver (translated code plus a generated
  `main`) or the Python reference runner.
- The trusted evaluator writes a read-only request (`protocol pt-diff-1`: case id and nonce) and enforces limits.
- The child writes exactly one JSON line to `response.jsonl` in its private scratch directory.
- The evaluator reads every sandbox-written file with `O_NOFOLLOW | O_NONBLOCK`, accepts only regular files
  (size-capped), validates the schema and the echo of protocol, case id and nonce, and does the comparison
  itself.
- Violations get their own status, `cpp_protocol_error`; crashes, timeouts and output floods are separate
  statuses too.
- The child never receives the reference outcome and can't write outside its scratch directory. A translation
  that hijacks the driver can only report values it computes itself; tests show a forged response doesn't pass.

### Known limitations

- **No LSM profile:** no AppArmor/SELinux profile; isolation relies on namespaces, seccomp, a read-only
  filesystem, no capabilities, `no_new_privs` and resource limits.
- **Host toolchain:** the bubblewrap backend exposes the host's read-only `/usr` (compiler, libraries, Python).
  It holds no user data, but it is the host toolchain: GCC 16.2.1 here, not the GCC 13 of the container image.
- **Coarse filter:** `ioctl`, `prctl`, `fcntl` and the file syscalls are allowed without argument filtering.
  Their effect is confined by the namespaces and mounts.
- **Driver output is untrusted:** the case driver shares its process with the translated code, so its *values*
  are untrusted (see above). Before using results as RL rewards (Stage 10), consider generated-code adversaries
  further.
- **Signal inference:** a signalled child is inferred from exit codes 129–192 (the bubblewrap/Docker convention).
- **Docker/Podman not validated:** both backends are untested; the local Docker daemon is not accessible to the
  user.
