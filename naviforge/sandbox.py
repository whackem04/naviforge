"""Run untrusted Python (model-written code plus test asserts) with the least access we can give it.

Used by the router's best_of_n test selection (only when the operator sets allow_code_exec = true) and by the
eval graders in bench/. Policy:

* bubblewrap (bwrap) when it works: read-only root, private /tmp, /home /root /run /mnt /media /srv hidden,
  no network (--unshare-all includes the network namespace), new PID namespace, cleared environment,
  dies with the parent.
* rlimits on top, sandboxed or not: CPU seconds, address space, file size and core size are set on the bwrap
  process before exec with soft = hard (the program can lower them, never raise them); the process count is set
  as the program's first statement inside the sandbox (see nproc_prelude) with soft = hard, and with all
  capabilities dropped it cannot be raised either (tests/test_router_security.py checks both). Unsandboxed, the
  kernel counts every task of the real uid, so RLIMIT_NPROC is set before exec to the uid's current task count
  plus nproc (see user_tasks).
* never as root: RLIMIT_NPROC is not enforced for real uid 0, so run_python refuses (SandboxUnavailable).
* /sys is an empty tmpfs, /dev is bwrap's minimal set (null, zero, full, random, urandom, tty), and the
  program file itself is mounted read-only. Every tmpfs bwrap creates (/dev, /sys, the hidden directories and any
  extra `hide` path such as the checkout) is remounted read-only: a writable tmpfs is host RAM that no rlimit
  counts, and each defaults to half of RAM. /tmp and /dev/shm are the .tbx-tmp / .tbx-shm folders inside the
  workdir (make_scratch), so every byte the program writes lands in the workdir, where watch_quota counts it.
* a disk quota on the workdir (Limits.disk_mib, entries too): RLIMIT_FSIZE caps each file, not how many, so a
  watchdog thread kills the process group once the workdir outgrows the quota.
* memfd_create and SysV shared memory are not counted by rlimits. Opt-in, each sandboxed command can run in its own
  memory cgroup: Limits.cgroup_mem_mib, router.code_exec_cgroup_mem_mib or TBX_SANDBOX_CGROUP_MEM_MIB wraps it in
  systemd-run [--user] --scope -p MemoryMax=<N>M -p MemorySwapMax=0 (see cgroup_wrap). Off by default.
* a wall-clock timeout; the whole process group is killed on expiry.
* fail closed: without a working bwrap, run_python raises SandboxUnavailable unless the caller explicitly
  allows unsandboxed execution (router: allow_unsandboxed = true; graders: TBX_ALLOW_UNSANDBOXED=1).
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

HIDDEN_DIRS = ("/home", "/root", "/run", "/mnt", "/media", "/srv", "/var/tmp")
SCRATCH_TMP = ".tbx-tmp"   # inside the workdir; mounted on /tmp in the sandbox
SCRATCH_SHM = ".tbx-shm"   # inside the workdir; mounted on /dev/shm (multiprocessing semaphores live there)


class SandboxUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    timeout_s: float = 8.0
    cpu_s: int = 10
    mem_mib: int = 1024
    fsize_mib: int = 16
    nproc: int = 256
    disk_mib: int = 64          # the whole workdir (with /tmp and /dev/shm, which live inside it)
    disk_entries: int = 10000   # files and directories in the workdir
    cgroup_mem_mib: int | None = None   # opt-in: run inside a memory cgroup of this size (None: env, else off)
    require_cgroup: bool = False        # with cgroup_mem_mib: fail instead of warning when no cgroup is available

    @classmethod
    def from_config(cls, cfg: dict | None) -> "Limits":
        cfg = cfg or {}
        return cls(timeout_s=float(cfg.get("code_exec_timeout", cls.timeout_s)),
                   cpu_s=int(cfg.get("code_exec_cpu_s", cls.cpu_s)),
                   mem_mib=int(cfg.get("code_exec_mem_mib", cls.mem_mib)),
                   fsize_mib=int(cfg.get("code_exec_fsize_mib", cls.fsize_mib)),
                   nproc=int(cfg.get("code_exec_nproc", cls.nproc)),
                   disk_mib=int(cfg.get("code_exec_disk_mib", cls.disk_mib)),
                   disk_entries=int(cfg.get("code_exec_disk_entries", cls.disk_entries)),
                   cgroup_mem_mib=_cgroup_cfg(cfg.get("code_exec_cgroup_mem_mib")),
                   require_cgroup=_as_bool(cfg.get("code_exec_require_cgroup", False)))

CGROUP_ENV = "TBX_SANDBOX_CGROUP_MEM_MIB"   # MiB, or 'auto' (= Limits.mem_mib); unset/0/off: no cgroup
CGROUP_REQUIRE_ENV = "TBX_SANDBOX_REQUIRE_CGROUP"
CGROUP_MIN_MIB = 64                          # below this Python itself does not start reliably
CGROUP_RETRY_S = 60.0                        # a failed probe is retried after this long
_CGROUP: dict[str, object] = {}              # 'mode' -> 'user' | 'system' once a probe passed; 'failed_at'; 'warned'
# Probes, rechecks and wrap decisions run one at a time. The router and the trader eval run sandboxed code from
# several threads: without this, a recheck that had cleared the cached mode left other threads probing a dead scope
# themselves, and one that saw "no scope" before the recheck marked it lost ran its candidate with no cgroup.
_CGROUP_LOCK = threading.RLock()
_PROBE_MIB = 64
# Run inside the probe scope: print this cgroup's memory.max and memory.swap.max. systemd-run accepts MemoryMax=
# (exit 0) even where the kernel will not enforce it: memory controller not delegated to the user manager, or
# disabled at boot (cgroup_disable=memory). Only the files in the scope's own cgroup show what applies.
_PROBE_SH = ('IFS= read -r l < /proc/self/cgroup; d="/sys/fs/cgroup${l#0::}"; '
             'cat "$d/memory.max" && { cat "$d/memory.swap.max" 2>/dev/null || echo absent; }')


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _cgroup_cfg(v) -> int | None:
    """router.code_exec_cgroup_mem_mib: unset/0 -> None (off unless the env var says otherwise)."""
    if v is None or v == "" or v is False:
        return None
    if isinstance(v, str) and v.strip().lower() == "auto":
        return 0   # resolved to mem_mib later
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise ValueError(f"code_exec_cgroup_mem_mib must be a whole number of MiB or 'auto', got {v!r}") from None
    if n < 0:
        raise ValueError(f"code_exec_cgroup_mem_mib must not be negative, got {v!r}")
    if 0 < n < CGROUP_MIN_MIB:
        raise ValueError(f"code_exec_cgroup_mem_mib must be at least {CGROUP_MIN_MIB} MiB, got {v!r}")
    return n or None


def cgroup_request(lim: "Limits") -> tuple[int | None, bool]:
    """(MiB, required) of the memory cgroup asked for: Limits.cgroup_mem_mib, else TBX_SANDBOX_CGROUP_MEM_MIB.
    None means no cgroup. 'auto' means Limits.mem_mib. Raises ValueError for an invalid env value."""
    required = lim.require_cgroup or cgroup_required()
    v: object = lim.cgroup_mem_mib
    if v is None:
        raw = os.environ.get(CGROUP_ENV, "").strip().lower()
        if raw in ("", "0", "off", "none", "false", "no"):
            return None, required
        if raw == "auto":
            v = 0
        else:
            try:
                v = int(raw)
            except ValueError:
                raise ValueError(f"{CGROUP_ENV} must be a whole number of MiB, 'auto' or unset, got {raw!r}") from None
            if v < 0:
                raise ValueError(f"{CGROUP_ENV} must not be negative, got {raw!r}")
            if v == 0:
                return None, required
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"cgroup_mem_mib must be a non-negative whole number of MiB or None, got {v!r}")
    mem = v or lim.mem_mib
    if mem < CGROUP_MIN_MIB:
        # e.g. TBX_SANDBOX_CGROUP_MEM_MIB=8: every run would be OOM-killed and graded as the model's failure
        raise ValueError(f"memory cgroup of {mem} MiB is below the {CGROUP_MIN_MIB} MiB minimum")
    return mem, required


def _cgroup_env() -> dict[str, str]:
    env = dict(os.environ)
    rt = f"/run/user/{os.getuid()}"
    if not env.get("XDG_RUNTIME_DIR") and os.path.isdir(rt):
        env["XDG_RUNTIME_DIR"] = rt   # ssh sessions often lack it
    return env


def _scope_cmd(mode: str, mem_mib: int) -> list[str]:
    """--collect: an OOM-killed run leaves a failed scope, which would otherwise stay loaded until reset-failed.
    --no-ask-password: never a polkit prompt (the system scope as a normal user)."""
    base = ["systemd-run"] + (["--user"] if mode == "user" else [])
    return base + ["--scope", "--collect", "--no-ask-password", "-p", f"MemoryMax={mem_mib}M",
                   "-p", "MemorySwapMax=0", "--quiet", "--"]


def _scope_enforced(out: str, mib: int) -> bool:
    """Whether the probe saw the limit in its own cgroup (memory.max) and no swap allowance (memory.swap.max 0, or
    no swap accounting at all)."""
    words = out.split()
    return len(words) >= 2 and words[0] == str(mib << 20) and words[1] in ("0", "absent")


def _probe_env() -> dict[str, str]:
    """The environment the sandbox commands get (sandbox_env), so a probe that passes means runs will too."""
    env = {"PATH": "/usr/bin:/bin"}
    rt = _cgroup_env().get("XDG_RUNTIME_DIR")
    if rt:
        env["XDG_RUNTIME_DIR"] = rt
    return env


def cgroup_memory_mode() -> str | None:
    """'user' if a systemd-run --user scope with MemoryMax works here and the kernel enforces it, else 'system' if
    the system scope does (root or a polkit rule), else None. A pass is cached; a failure is retried after
    CGROUP_RETRY_S (each probe costs one or two systemd-run calls). Threads wait for a probe in progress."""
    import time
    with _CGROUP_LOCK:
        if _CGROUP.get("mode"):
            return _CGROUP["mode"]  # type: ignore[return-value]
        failed = _CGROUP.get("failed_at")
        if isinstance(failed, float) and time.monotonic() - failed < CGROUP_RETRY_S:
            return None
        mode = None
        if shutil.which("systemd-run") and Path("/sys/fs/cgroup/cgroup.controllers").is_file():
            for m in ("user", "system"):
                try:
                    r = subprocess.run(_scope_cmd(m, _PROBE_MIB) + ["/bin/sh", "-c", _PROBE_SH], stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10,
                                       env=_probe_env(), check=False)
                except (OSError, subprocess.SubprocessError):
                    continue
                if r.returncode == 0 and _scope_enforced(r.stdout or "", _PROBE_MIB):
                    mode = m
                    break
        if mode:
            _CGROUP["mode"] = mode
            _CGROUP.pop("failed_at", None)
            _CGROUP.pop("lost", None)
        else:
            _CGROUP["failed_at"] = time.monotonic()
        return mode


def cgroup_recheck() -> bool:
    """After a wrapped run failed: does the memory scope still work? (Probes again, ignoring the cache.)

    systemd-run exits 1 without running anything when it cannot create the scope, e.g. after the user manager
    stopped with the last ssh session; that exit looked exactly like a candidate's failure, so every remaining
    answer was graded wrong. A candidate cannot make this separate probe fail, so callers treat a failed recheck as
    a setup error and a passing one as an ordinary failure of the program. Holds _CGROUP_LOCK throughout, so no other
    thread sees the cleared cache before 'lost' is set."""
    with _CGROUP_LOCK:
        _CGROUP.pop("mode", None)
        _CGROUP.pop("failed_at", None)
        ok = cgroup_memory_mode() is not None
        if not ok:
            _CGROUP["lost"] = True    # see cgroup_wrap: fail closed until a later probe passes again
        return ok


def is_cgroup_wrapped(argv: list[str]) -> bool:
    return bool(argv) and os.path.basename(argv[0]) == "systemd-run"


def cgroup_memory_works() -> bool:
    """Whether a memory cgroup can be created with systemd-run on this host."""
    return cgroup_memory_mode() is not None


def cgroup_lost() -> bool:
    """Whether a scope worked earlier in this process and a recheck then found it gone (see cgroup_wrap)."""
    with _CGROUP_LOCK:
        return bool(_CGROUP.get("lost"))


def cgroup_required() -> bool:
    """TBX_SANDBOX_REQUIRE_CGROUP=1: a requested memory cgroup that cannot be had is an error, not a warning."""
    return _as_bool(os.environ.get(CGROUP_REQUIRE_ENV, ""))


def cgroup_wrap(argv: list[str], lim: "Limits", warn=None) -> list[str]:
    """argv wrapped in a systemd-run memory scope when a cgroup is requested and available.

    Not requested: argv unchanged. Requested but unavailable: a warning and argv unchanged, unless the cgroup is
    required (Limits.require_cgroup or TBX_SANDBOX_REQUIRE_CGROUP=1), which raises SandboxUnavailable."""
    mem, required = cgroup_request(lim)
    if mem is None:
        return list(argv)
    with _CGROUP_LOCK:
        mode, lost = cgroup_memory_mode(), _CGROUP.get("lost")
    if mode is None and lost:
        # It worked earlier in this process and then stopped. Running on without it would change the limits of a
        # router or eval run half way (the first failure was already refused): refuse until the retried probe
        # (every CGROUP_RETRY_S) passes again, required or not.
        raise SandboxUnavailable(f"the memory cgroup of {mem} MiB worked earlier and has stopped (probe retried every "
                                 f"{CGROUP_RETRY_S:g} s); unset {CGROUP_ENV} / code_exec_cgroup_mem_mib to run without it")
    if mode is None:
        msg = (f"memory cgroup of {mem} MiB requested but no systemd-run scope with an enforced MemoryMax works here "
               "(no systemd user/system manager, no cgroup v2, or the memory controller is not available to it)")
        if required:
            raise SandboxUnavailable(msg)
        if warn is not None or not _CGROUP.get("warned"):   # once per process, not once per graded task
            _CGROUP["warned"] = True
            (warn or _warn)(msg + "; running without it (memfd and SysV shm stay unbounded)")
        return list(argv)
    return _scope_cmd(mode, mem) + list(argv)


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def sandbox_env(env: dict[str, str]) -> dict[str, str]:
    """env for a (possibly cgroup-wrapped) sandbox command: adds XDG_RUNTIME_DIR when systemd-run --user needs it."""
    out = dict(env)
    if _CGROUP.get("mode") == "user":
        ce = _cgroup_env()
        if ce.get("XDG_RUNTIME_DIR"):
            out["XDG_RUNTIME_DIR"] = ce["XDG_RUNTIME_DIR"]
    return out


_PROBE: dict[str, bool] = {}            # only successful probes are cached
_PROBE_FAIL: dict[str, float] = {}       # bwrap path -> time of the last failed probe
_PROBE_ERR: dict[str, str] = {}          # bwrap path -> stderr (or exception text) of the last failed probe
PROBE_RETRY_S = 60.0                     # a failed probe is retried after this long (e.g. bubblewrap installed later)


def bwrap_path() -> str | None:
    """Path of a usable bubblewrap binary, or None."""
    return os.environ.get("TBX_BWRAP") or shutil.which("bwrap")


def abs_interpreter(path: str) -> str:
    """An interpreter given as a path (../venv/bin/python) made absolute against the current directory.

    bwrap changes into the sandbox workdir (--chdir) before exec, so a relative path would be looked up there and
    fail. A bare command name (python3) is left alone so PATH lookup still works. The symlinks are kept (abspath,
    not realpath), so a venv interpreter still finds its pyvenv.cfg."""
    if os.sep in path or (os.altsep and os.altsep in path):
        return os.path.abspath(path)
    return path


def _under(p: str, roots) -> bool:
    return any(p == h or p.startswith(h.rstrip("/") + "/") for h in roots)


def _hidden_binds(paths, hidden=HIDDEN_DIRS) -> list[str]:
    """--ro-bind for each path that lives under a hidden directory (a venv or pyenv under /home, say, or a .venv
    inside a hidden checkout)."""
    out: list[str] = []
    for p in sorted({os.path.realpath(x) for x in paths if x}):
        if _under(p, hidden):
            out += ["--ro-bind", p, p]
    return out


def _python_binds(hidden=HIDDEN_DIRS) -> list[str]:
    """Re-expose the interpreter if it lives under a hidden directory (venv / pyenv under /home)."""
    return _hidden_binds([sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(sys.executable))], hidden)


def make_scratch(workdir: str) -> None:
    """Create the workdir folders that bwrap_command mounts on /tmp and /dev/shm (0700, owned by the caller)."""
    for name in (SCRATCH_TMP, SCRATCH_SHM):
        os.makedirs(os.path.join(workdir, name), mode=0o700, exist_ok=True)


def _hide_paths(hide) -> list[str]:
    """Extra directories to cover with an empty tmpfs (the checkout, the lab folder), minus those that do not exist
    or are already under a hidden directory."""
    out: list[str] = []
    for p in sorted({os.path.realpath(x) for x in hide if x}):
        if os.path.isdir(p) and p != "/" and not _under(p, HIDDEN_DIRS) and p not in out:
            out.append(p)
    return out


SYSTEM_DIRS = ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")


def _root_binds(minimal: bool, prefixes) -> list[str]:
    """The sandbox's view of the host filesystem. Not minimal: all of / read-only (the router's default). Minimal:
    only the system directories (merged-/usr symlinks kept as symlinks) and the interpreters' prefixes, so files
    elsewhere on the host (another copy of the trader tasks, model files, logs) are simply absent."""
    if not minimal:
        return ["--ro-bind", "/", "/"]
    out: list[str] = []
    for d in SYSTEM_DIRS:
        if os.path.islink(d):
            out += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            out += ["--ro-bind", d, d]
    for p in sorted({os.path.realpath(x) for x in prefixes if x}):
        if os.path.isdir(p) and not any(p == d or p.startswith(d + "/") for d in SYSTEM_DIRS):
            out += ["--ro-bind", p, p]
            if p.startswith("/nix/store/"):
                out += ["--ro-bind", "/nix", "/nix"]   # a nix interpreter's libraries live in other store paths
    return out


def bwrap_command(workdir: str, cmd: list[str], ro_files: tuple[str, ...] | list[str] = (),
                  expose: tuple[str, ...] | list[str] = (), env: dict[str, str] | None = None,
                  hide: tuple[str, ...] | list[str] = (), minimal_root: bool = False) -> list[str]:
    """The bubblewrap command line that runs cmd in workdir (writable). ro_files are mounted read-only on top of
    workdir; expose lists extra paths under the hidden directories to re-mount read-only (another interpreter's
    prefix, for example); env adds variables to the cleared environment; hide lists more directories to cover with
    an empty read-only tmpfs (the trader eval hides its checkout, which holds the answer key); minimal_root shows
    only the system directories and the interpreters (this one, and the expose prefixes) instead of all of /.

    /tmp and /dev/shm are the workdir's .tbx-tmp / .tbx-shm folders when they exist (make_scratch), else empty and
    read-only. Every tmpfs is remounted read-only once the binds inside it are in place."""
    bw = bwrap_path()
    if not bw:
        raise SandboxUnavailable("bwrap not found")
    extra = _hide_paths(hide)
    hidden = HIDDEN_DIRS + tuple(extra)
    s_tmp, s_shm = os.path.join(workdir, SCRATCH_TMP), os.path.join(workdir, SCRATCH_SHM)
    prefixes = [sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(sys.executable)), *expose]
    argv = [bw, *_root_binds(minimal_root, prefixes), "--dev", "/dev"]
    if os.path.isdir(s_shm):
        argv += ["--bind", s_shm, "/dev/shm"]
    argv += ["--proc", "/proc"]
    # /tmp before the workdir: the workdir usually lives under /tmp and must be mounted on top of it.
    argv += ["--bind", s_tmp, "/tmp"] if os.path.isdir(s_tmp) else ["--tmpfs", "/tmp"]
    argv += _hidden_binds(prefixes, ("/tmp",))   # a venv under /tmp would be shadowed by the sandbox's own /tmp
    ro_mounts = ["/dev", "/sys"] + ([] if os.path.isdir(s_tmp) else ["/tmp"])
    for d in HIDDEN_DIRS:
        if os.path.isdir(d) and not minimal_root:   # absent from a minimal root already
            argv += ["--tmpfs", d]
            ro_mounts.append(d)
    for d in extra:
        if minimal_root and not any(d == p or d.startswith(p + "/") or p.startswith(d + "/")
                                    for p in map(os.path.realpath, prefixes)):
            continue                                   # not visible in a minimal root unless near an interpreter
        argv += ["--tmpfs", d]
        ro_mounts.append(d)
    argv += (_hidden_binds(prefixes, tuple(extra)) if minimal_root
             else _python_binds(hidden) + _hidden_binds(expose, hidden))
    argv += ["--bind", workdir, workdir, "--chdir", workdir]
    for f in ro_files:
        f = os.path.abspath(f)
        argv += ["--ro-bind", f, f]
    argv += ["--tmpfs", "/sys"]
    for d in ro_mounts:
        argv += ["--remount-ro", d]
    argv += ["--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
             "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME", workdir,
             "--setenv", "TMPDIR", workdir, "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    for k, v in (env or {}).items():
        argv += ["--setenv", k, v]
    cmd = list(cmd)
    if cmd:
        cmd[0] = abs_interpreter(cmd[0])   # executed after --chdir workdir
    return argv + cmd


def bwrap_argv(workdir: str, script: str) -> list[str]:
    """The bubblewrap command line that runs script in workdir."""
    return bwrap_command(workdir, [sys.executable, "-I", script], ro_files=[script])


def dir_usage(path: str, max_entries: int) -> tuple[int, int]:
    """(bytes allocated, entries) under path, without following symlinks; stops counting past max_entries."""
    total = entries = 0
    stack = [path]
    while stack:
        try:
            it = os.scandir(stack.pop())
        except OSError:
            continue
        with it:
            for e in it:
                entries += 1
                if entries > max_entries:
                    return total, entries
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                total += max(st.st_size, st.st_blocks * 512)   # st_blocks lags delayed allocation
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
    return total, entries


def watch_quota(path: str, pid: int, max_bytes: int, max_entries: int, interval: float = 0.05):
    """Start a daemon thread that kills pid's process group once path holds more than max_bytes or max_entries.

    RLIMIT_FSIZE caps each file at fsize_mib, not how many files the program writes, so without this one run could
    fill the host disk (the workdir is a host directory). Returns (stop_event, result); result["exceeded"] holds the
    reason once the watchdog fired. Overshoot is bounded by what the program can write in one interval."""
    import threading
    stop = threading.Event()
    result: dict[str, str] = {}

    def run():
        while not stop.wait(interval):
            used, n = dir_usage(path, max_entries)
            if used > max_bytes or n > max_entries:
                result["exceeded"] = (f"workdir quota exceeded ({used >> 20} MiB / {n} entries; limit "
                                      f"{max_bytes >> 20} MiB / {max_entries})")
                try:
                    os.killpg(pid, signal.SIGKILL)
                except OSError:
                    pass
                return

    threading.Thread(target=run, name="tbx-quota", daemon=True).start()
    return stop, result


def user_tasks(uid: int) -> int:
    """Tasks (threads) the uid owns right now, the count RLIMIT_NPROC is checked against."""
    n = 0
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                if os.stat(f"/proc/{p}").st_uid == uid:
                    n += len(os.listdir(f"/proc/{p}/task"))
            except OSError:
                pass
    return n


def _rlimits(lim: Limits, nproc_total: int | None = None):
    """nproc_total: an RLIMIT_NPROC for the unsandboxed path. There the kernel counts every task of the real uid,
    so the cap is "what the uid runs now + lim.nproc" (looser while other runs are going, still bounded)."""
    def apply():
        import resource
        os.setsid()
        mib = 1 << 20
        for res, val in ((resource.RLIMIT_CPU, lim.cpu_s), (resource.RLIMIT_AS, lim.mem_mib * mib),
                         (resource.RLIMIT_FSIZE, lim.fsize_mib * mib), (resource.RLIMIT_CORE, 0)):
            try:
                soft, hard = resource.getrlimit(res)
                if hard != resource.RLIM_INFINITY:
                    val = min(val, hard)
                resource.setrlimit(res, (val, val))   # soft = hard: the program cannot raise it again
            except (ValueError, OSError):
                pass
        if nproc_total is not None:
            soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
            val = nproc_total if hard == resource.RLIM_INFINITY else min(nproc_total, hard)
            resource.setrlimit(resource.RLIMIT_NPROC, (val, val))
    return apply


def nproc_prelude(nproc: int) -> str:
    """RLIMIT_NPROC counts every task of the real uid, so it cannot be set on bwrap itself (bwrap would fail to
    create its namespaces on a busy machine). Inside the sandbox's user namespace the count starts near zero,
    so the limit is set there, as the first statement of the program; capabilities are dropped, so the
    program cannot raise it again."""
    return (f"import resource as _tbx_r\n_tbx_r.setrlimit(_tbx_r.RLIMIT_NPROC, ({int(nproc)}, {int(nproc)}))\n"
            "del _tbx_r\n")


def bwrap_works() -> bool:
    """True when bwrap exists and can start an isolated python (cached; user namespaces may be disabled)."""
    import time
    bw = bwrap_path()
    if not bw:
        return False
    if bw in _PROBE:
        return True
    last = _PROBE_FAIL.get(bw)
    if last is not None and time.monotonic() - last < PROBE_RETRY_S:
        return False
    with tempfile.TemporaryDirectory(prefix="tbx-probe-") as d:
        make_scratch(d)
        script = os.path.join(d, "p.py")
        with open(script, "w") as fh:
            fh.write("print('ok')\n")
        try:
            r = subprocess.run(bwrap_argv(d, script), capture_output=True, text=True, timeout=20)
            ok = r.returncode == 0 and r.stdout.strip() == "ok"
            err = r.stderr if isinstance(r.stderr, str) else ""
        except (OSError, subprocess.TimeoutExpired) as e:
            ok, err = False, f"{type(e).__name__}: {e}"
    if ok:
        _PROBE[bw] = True
        _PROBE_FAIL.pop(bw, None)
        _PROBE_ERR.pop(bw, None)
    else:
        _PROBE_FAIL[bw] = time.monotonic()
        _PROBE_ERR[bw] = err
    return ok


USERNS_SYSCTL = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"


USERNS_ERRORS = ("namespace", "userns", "uid map", "uid_map", "operation not permitted", "permission denied",
                 "no permissions", "apparmor")


def probe_error() -> str | None:
    """Why the last bwrap probe failed (its stderr), or None if no probe failed or bwrap is missing."""
    bw = bwrap_path()
    return _PROBE_ERR.get(bw) if bw else None


def userns_hint(path: str = USERNS_SYSCTL, error: str | None = None) -> str:
    """Ubuntu 24.04+ lets AppArmor block unprivileged user namespaces, which bwrap needs; say so when that is why.

    Only when the bwrap probe actually failed with a user-namespace or permission error (error, default: the last
    probe's stderr). A sysctl of 1 alone is not enough: the probe can fail for other reasons (bwrap missing a
    library, timeout), and the hint would then point at the wrong cause."""
    if error is None:
        error = probe_error()
    if not error or not any(k in error.lower() for k in USERNS_ERRORS):
        return ""
    try:
        with open(path) as fh:
            on = fh.read().strip() == "1"
    except OSError:
        on = False
    if on:
        return ("; AppArmor restricts unprivileged user namespaces here (kernel.apparmor_restrict_unprivileged_userns=1): "
                "allow them for bwrap with an AppArmor profile, or set that sysctl to 0")
    return ("; bwrap could not set up its user namespace (unprivileged user namespaces may be disabled or restricted "
            "on this host)")


def running_as_root() -> bool:
    """Whether the current process is root."""
    return os.geteuid() == 0


def run_python(prog: str, limits: Limits | None = None, allow_unsandboxed: bool = False) -> tuple[int | None, str]:
    """Run prog; return (returncode or None on timeout, how) where how is "bwrap" or "unsandboxed".

    Raises SandboxUnavailable when bwrap does not work and allow_unsandboxed is False."""
    lim = limits or Limits()
    if running_as_root():
        raise SandboxUnavailable("refusing to run generated code as root: RLIMIT_NPROC is not enforced for uid 0; "
                                 "run the router / evals as an unprivileged user")
    sandboxed = bwrap_works()
    if not sandboxed and not allow_unsandboxed:
        raise SandboxUnavailable("no working bubblewrap sandbox (install bubblewrap, or explicitly allow "
                                 "unsandboxed execution)" + userns_hint())
    with tempfile.TemporaryDirectory(prefix="tbx-run-") as d:   # mkdtemp: mode 0700
        make_scratch(d)
        script = os.path.join(d, "prog.py")
        with open(os.open(script, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
            fh.write((nproc_prelude(lim.nproc) if sandboxed else "") + prog)
        if sandboxed:
            argv = bwrap_argv(d, script)
            env = {"PATH": "/usr/bin:/bin"}
        else:
            argv = [abs_interpreter(sys.executable), "-I", script]
            env = {"PATH": "/usr/bin:/bin", "HOME": d}
        try:
            argv = cgroup_wrap(argv, lim)
        except ValueError as e:   # TBX_SANDBOX_CGROUP_MEM_MIB is server configuration, never the caller's input
            raise SandboxUnavailable(f"sandbox misconfigured: {e}") from None
        wrapped = is_cgroup_wrapped(argv)
        env = sandbox_env(env)
        p = subprocess.Popen(argv, cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL,
                             preexec_fn=_rlimits(lim, None if sandboxed else user_tasks(os.getuid()) + lim.nproc + 4))
        stop, quota = watch_quota(d, p.pid, lim.disk_mib << 20, lim.disk_entries)
        try:
            rc = p.wait(timeout=lim.timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            p.wait()
            rc = None
        finally:
            stop.set()
        if quota.get("exceeded"):
            rc = None if rc is None else (rc or -signal.SIGKILL)   # never report a quota kill as a pass
        elif wrapped and rc not in (0, None) and not cgroup_recheck():
            raise SandboxUnavailable("the memory cgroup (systemd-run scope) stopped working, so this program never "
                                     "ran; refusing to report that as its failure")
    return rc, ("bwrap" if sandboxed else "unsandboxed")


def passes(prog: str, limits: Limits | None = None, allow_unsandboxed: bool = False) -> bool:
    """Run a Python program in the sandbox; True if it exits 0."""
    rc, _ = run_python(prog, limits, allow_unsandboxed)
    return rc == 0
