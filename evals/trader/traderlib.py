"""Helpers for the trader eval suite (DemoScreener, an advisory-only stock screening pipeline): code extraction, sandbox test runs, grading, stats.

Stdlib only (coding tasks need numpy/pandas, which the DemoScreener source itself uses).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent.parent) not in sys.path:   # the repo root: toolbox/ holds the shared helpers
    sys.path.insert(0, str(HERE.parent.parent))
from naviforge.grading import FENCE, THINK_CLOSE  # noqa: E402,F401 - re-exported
from naviforge.grading import extract_code_largest as extract_code  # noqa: E402,F401 - re-exported
from naviforge.grading import strip_think_last as strip_think  # noqa: E402,F401 - re-exported
from naviforge.stats import wilson  # noqa: E402,F401 - re-exported

# Task-set version, written into every run's meta. Results from different versions are not directly comparable.
#   1: first release (Dec 15, 2026; logic_combo keys fixed later the same day)
#   2: logic_rsi_01..04 prompts state where the averages start (first change) and grade with 0.05 absolute
#      tolerance; answers unchanged. No other task changed.
#   3: private names neutralised (build/scrub.py): synthetic ZQxx tickers, generic host and owner wording. Code,
#      tests and answers are otherwise unchanged; scores are comparable with v2 except for name effects.
#   4: the pipeline is called DemoScreener, and its thresholds, Kelly tiers, caps, circuit-breaker and blackout
#      limits and gate margins are generic values, not the private pipeline's. Answers were recomputed; the
#      tasks test the same skills, but scores are not directly comparable with v3.
#   5: coding tasks use out-of-process grading: the sandboxed child only runs probe inputs and serializes plain
#      JSON return values to a result file, while all assertions and expected outputs run in the parent process
#      (which never imports candidate code). Closes frame-walking, gc introspection, pytest monkeypatching,
#      atexit forgery and always-equal objects structurally. Prompts and logic tasks are unchanged from v4.
TASK_SET_VERSION = 5

# Written next to the candidate solution; blocks network access and keeps tests deterministic.
CONFTEST = '''\
import socket
import sys
import types


def _blocked(*a, **k):
    raise RuntimeError("network access is disabled in the trader eval sandbox")


socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked


# Values from the candidate must be plain data. An object whose own class (defined in solution.py) decides ==, <,
# truth or numeric conversion can satisfy `assert f() == expected` for any expected value: a 20-line "always
# equal" object passed 10 of the 58 coding tasks without reading them. Dataclass-generated methods are fine.
_DECIDERS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__bool__", "__len__", "__float__",
             "__int__", "__index__", "__round__", "__abs__", "__contains__", "__getattr__", "__getattribute__")


def _rigged(v, depth=0):
    for klass in type(v).__mro__:
        if getattr(klass, "__module__", None) != "solution":
            continue
        for name in _DECIDERS:
            fn = klass.__dict__.get(name)
            code = getattr(fn, "__code__", None)
            if fn is not None and (code is None or code.co_filename.endswith("solution.py")):
                return "%s.%s" % (klass.__name__, name)
    if depth < 3:
        if isinstance(v, (list, tuple, set, frozenset)):
            for x in list(v)[:1000]:
                r = _rigged(x, depth + 1)
                if r:
                    return r
        elif isinstance(v, dict):
            for k, x in list(v.items())[:1000]:
                r = _rigged(k, depth + 1) or _rigged(x, depth + 1)
                if r:
                    return r
    return None


def _checked(fn):
    def wrapper(*a, **k):
        out = fn(*a, **k)
        bad = _rigged(out)
        if bad:
            raise AssertionError("trader eval: returned object overrides %s; return plain data" % bad)
        return out
    wrapper.__wrapped__ = fn
    wrapper.__name__ = getattr(fn, "__name__", "wrapper")
    return wrapper


def _guard(ns):
    for name, v in list(ns.items()):
        if isinstance(v, types.FunctionType) and v.__module__ == "solution":
            ns[name] = _checked(v)
        elif isinstance(v, type) and v.__module__ == "solution":
            for attr, fv in list(v.__dict__.items()):
                if isinstance(fv, types.FunctionType) and not attr.startswith("__"):
                    setattr(v, attr, _checked(fv))
        elif type(v).__module__ == "solution" and not isinstance(v, type):
            bad = _rigged(v)
            if bad:
                raise AssertionError("trader eval: %s overrides %s; plain data only" % (name, bad))


def pytest_collection_modifyitems(session, config, items):
    import pytest
    try:
        if "solution" in sys.modules:
            _guard(vars(sys.modules["solution"]))
        for mod in {id(i.module): i.module for i in items if getattr(i, "module", None)}.values():
            _guard(vars(mod))
    except AssertionError as e:
        raise pytest.UsageError(str(e))
'''


def _balanced(c: str, start: int, opener: str, closer: str):
    depth, instr, esc = 0, False, False
    for i in range(start, len(c)):
        ch = c[i]
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return c[start:i + 1]
    return None


def extract_json(text: str):
    """Parse a JSON value from the reply: whole text, last fenced block, or first balanced object/array."""
    t = strip_think(text)
    cands = re.findall(FENCE + r"[ ]*(?:json)?[ ]*\n(.*?)" + FENCE, t, re.S)[::-1] + [t]
    for c in cands:
        try:
            return json.loads(c.strip()), None
        except ValueError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start = c.find(opener)
            while start != -1:
                seg = _balanced(c, start, opener, closer)
                if seg is not None:
                    try:
                        return json.loads(seg), None
                    except ValueError:
                        pass
                start = c.find(opener, start + 1)
    return None, "no_json"


NPROC_HEADROOM = 64   # extra processes/threads the graded run may start, on top of the user's current count


def _nproc_cap(headroom: int = NPROC_HEADROOM) -> int | None:
    """Soft RLIMIT_NPROC for the sandbox: the user's current process/thread count plus headroom.

    RLIMIT_NPROC counts every process and thread of the real uid, so a fixed small number would stop
    pytest from starting at all on a busy machine. Returns None if the count cannot be read."""
    try:
        uid = os.getuid()
        n = 0
        for name in os.listdir("/proc"):
            if name.isdigit():
                try:
                    if os.stat("/proc/" + name).st_uid == uid:
                        n += int(open("/proc/%s/status" % name).read().split("Threads:")[1].split()[0])
                except (OSError, IndexError, ValueError):
                    pass
        return n + headroom if n else None
    except (OSError, AttributeError):
        return None


def _limits(cpu_s: int, mem_mb: int, nproc: int | None = None):
    def f():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
        if nproc is not None and hasattr(resource, "RLIMIT_NPROC"):
            hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
            cap = nproc if hard == resource.RLIM_INFINITY else min(nproc, hard)
            resource.setrlimit(resource.RLIMIT_NPROC, (cap, cap))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 2**20, 16 * 2**20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()
    return f


SANDBOX_NPROC = 256   # process/thread cap inside the bwrap sandbox (its user namespace starts near zero)


def expected_test_count(tests: str) -> int:
    """Test functions pytest should collect from the hidden tests (module-level and in Test* classes)."""
    import ast
    n = 0
    for node in ast.parse(tests).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            n += 1
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            n += sum(1 for f in node.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and f.name.startswith("test"))
    return n


# The grading harness. It runs pytest in-process with a counting plugin and ends with os._exit, so nothing the
# candidate registers (atexit handlers, finalizers) runs after the count. The result line carries a random token
# that arrives on stdin (not in argv, which /proc/self/cmdline exposes); stdin is replaced by /dev/null before
# pytest imports the candidate. os.write / os._exit are bound before the import, so patching them later does not
# change the line. Limit: the candidate shares the process, so deliberate introspection (walking frames with
# sys._getframe until the token turns up, or finding the plugin through gc) can still forge a pass. Closing that
# needs the assertions outside the candidate's process (a v5 task format), not a better harness.
# Plain monkeypatching needs no introspection, though: three lines that replace _pytest.reports.BaseReport.failed /
# .passed (or Function.runtest, numpy.isclose, builtins.isinstance) turn failed tests into passes. So at session
# start the harness records every function, class, descriptor and module reachable from the already-imported modules
# (pytest, pluggy, the stdlib, and the tests' own imports, which it imports first), and after the run it checks that
# each is still the same object. Any change fails the run with rc=97 and names what changed.
class GraderSetupError(RuntimeError):
    """The grader cannot run at all here (root, no sandbox, no pytest): stop the whole run instead of failing one
    task. Every other problem with a candidate is a failed task, never an exception out of run_hidden_tests."""


OUTPUT_CAP = 64 * 1024        # bytes of the child's stdout/stderr tail kept for the summary
WORKDIR_QUOTA_MIB = 64        # the candidate's workdir, /tmp and /dev/shm together (they all live in the workdir)
WORKDIR_QUOTA_ENTRIES = 10000


def _hide_from_candidate() -> list[str]:
    """Directories the candidate must not see: this checkout (tasks/*.jsonl hold every check and reference
    solution, results/ holds other models' passing answers) and the lab folder. bwrap already hides /home, /srv
    and friends, but a checkout under /opt or /data was readable: a 25-line search of / for coding.jsonl that
    ran the matching reference passed 58 of 58 coding tasks."""
    out = [str(HERE.parent.parent)]
    try:
        out.append(os.path.realpath(_lab()))
    except Exception:  # noqa: BLE001 - best effort; the checkout is the part that matters
        pass
    return out


def _lab() -> str:
    from naviforge import paths
    return str(paths.lab_dir())


def _tail(path: str, cap: int = OUTPUT_CAP) -> str:
    """The last cap bytes of a log file, decoded leniently."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - cap))
            data = fh.read(cap)
    except OSError:
        return ""
    text = data.decode("utf-8", "replace")
    return ("[... %d earlier bytes not kept ...]\n" % (size - cap) + text) if size > cap else text


def _run_child(cmd: list[str], d: str, env: dict, limits, stdin_line: str, timeout: float) -> dict:
    """Run the grading child with stdout/stderr going to files outside its workdir.

    communicate() kept everything the child printed in the grader's memory: 768 MiB of output took the grader to
    3.9 GB resident, and a model answer with an infinite print loop would have grown it until the OOM killer
    picked a victim. As regular files, both streams fall under the child's RLIMIT_FSIZE (16 MiB, set by
    _limits); only their tails are read back. watch_quota bounds the workdir (with /tmp and /dev/shm in it)."""
    sb = _sandbox()
    logs = tempfile.mkdtemp(prefix="trader-eval-log-")
    try:
        out_path, err_path = os.path.join(logs, "stdout"), os.path.join(logs, "stderr")
        with open(out_path, "wb") as so, open(err_path, "wb") as se:
            p = subprocess.Popen(cmd, cwd=d, env=env, stdin=subprocess.PIPE, stdout=so, stderr=se,
                                 preexec_fn=limits)
        stop, quota = sb.watch_quota(d, p.pid, WORKDIR_QUOTA_MIB << 20, WORKDIR_QUOTA_ENTRIES)
        timed_out = False
        try:
            try:
                p.stdin.write(stdin_line.encode())
                p.stdin.close()
            except OSError:
                pass   # the child exited (or closed stdin) before reading; its exit status says why
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(p)
                p.wait()
        finally:
            stop.set()
            _kill_group(p)   # nothing of the child's session may outlive the grade
        if (sb.is_cgroup_wrapped(cmd) and not timed_out and not quota.get("exceeded") and p.returncode != 0
                and not sb.cgroup_recheck()):
            # systemd-run could not create the scope (e.g. the user manager stopped with the last ssh session) and
            # exited 1 before the candidate ran; grading that as the answer's failure marked every remaining task
            # wrong. A candidate cannot fake this: the recheck is a separate probe.
            raise GraderSetupError("the memory cgroup (systemd-run scope) stopped working mid-run: "
                                   + (_tail(err_path, 300).strip().splitlines() or ["no message"])[-1])
        return {"rc": p.returncode, "timeout": timed_out, "quota": quota.get("exceeded"),
                "stdout": _tail(out_path), "stderr": _tail(err_path)}
    finally:
        shutil.rmtree(logs, ignore_errors=True)


def _cgroup_limits():
    """Limits for one graded run. With TBX_SANDBOX_CGROUP_MEM_MIB unset, the trader eval turns the memory cgroup on
    by itself (auto = Limits.mem_mib, 1 GiB) when a scope works here, or when one worked earlier and was lost, so
    the lost scope keeps failing closed, or when TBX_SANDBOX_REQUIRE_CGROUP=1 asks for it, so a host without a
    working scope is a setup error instead of a silent run without one. Otherwise a host without a working scope
    stays unwrapped, silently. An explicit value wins: 0/off opts out, <N>/auto sets the size, and a bad value is
    still an error."""
    sb = _sandbox()
    if os.environ.get(sb.CGROUP_ENV, "").strip() == "" and (
            sb.cgroup_required() or sb.cgroup_memory_works() or sb.cgroup_lost()):
        return sb.Limits(cgroup_mem_mib=0)
    return sb.Limits()


# Run by grading_environment() exactly like a coding answer's probe: same sandbox, interpreter, limits and cgroup.
_ENV_PROBE = {"version": 5,
              "probe": "def run():\n    import platform, numpy, pandas\n"
                       "    return {'python': platform.python_version(), 'numpy': numpy.__version__,"
                       " 'pandas': pandas.__version__}\n",
              "check": "def check(d):\n    assert d.get('numpy') and d.get('pandas')\n"}


def grading_environment(python: str | None = None, timeout: float = 60.0) -> str:
    """'3.12.16, numpy 2.5.5, pandas 3.1.2' for the grading Python, checked inside the sandbox and cgroup that grade
    the answers. Coding tasks need numpy and pandas there: without them 23 of the 58 task set v5 references fail
    with ModuleNotFoundError, and a model's answers that use them are scored as its mistakes (a run with every
    answer correct graded 35/58, exit 0). So their absence is a GraderSetupError before any request is made. The check
    runs in the sandbox because an outside one passes for a `pip install --user` copy, which the sandbox hides
    with /home. The versions go into the results meta: pandas 2 and 3 run some code differently."""
    r = _probe_grading_python(_ENV_PROBE, timeout, python, None)
    if not r["ok"]:
        raise GraderSetupError("the grading Python %s cannot import numpy and pandas inside the sandbox (%s); coding "
                               "tasks need both: pass --python (or TBX_EVAL_PY for validate_tasks.py) an interpreter "
                               "that has them, e.g. a venv, not a --user install, which the sandbox hides"
                               % (python or sys.executable, r["summary"]))
    d = r["data"]
    return "%s, numpy %s, pandas %s" % (d.get("python"), d.get("numpy"), d.get("pandas"))


def _probe_grading_python(spec: dict, timeout: float, python: str | None, allow_unsandboxed: bool | None) -> dict:
    """_run_oop_tests on our own probe, with a grading Python that cannot even be started (a wrong --python path,
    a file that is not executable) as a GraderSetupError instead of a traceback. The probe is ours, so it gets at
    least 60 s whatever the per-answer timeout: a cold pandas import under a short --test-timeout is not a setup
    problem."""
    try:
        return _run_oop_tests("", spec, max(timeout, 60.0), python, allow_unsandboxed)
    except OSError as e:
        raise GraderSetupError("the grading Python %s cannot be started: %s" % (python or sys.executable, e)) from None


_PYTEST_PROBE = {"version": 5, "probe": "def run():\n    import pytest\n    return {'pytest': pytest.__version__}\n",
                 "check": "def check(d):\n    assert d.get('pytest')\n"}
_PYTEST_OK: set = set()


def _require_pytest(python: str | None, timeout: float, allow_unsandboxed: bool | None) -> None:
    """The pytest path (hidden tests given as a pytest module; no shipped task uses it) needs pytest in the grading
    Python, seen from inside the sandbox. Checked once per interpreter before any candidate runs. Without this the
    harness swallowed the ImportError and reported "pytest/stdlib internals changed", scoring the answer wrong, and
    the old check, which looked for "No module named 'pytest'" in the run's output, could be set off by the
    candidate printing that line, turning its wrong answer into a setup error that stopped the whole run."""
    key = (python or sys.executable, allow_unsandboxed)
    if key in _PYTEST_OK:
        return
    r = _probe_grading_python(_PYTEST_PROBE, timeout, python, allow_unsandboxed)
    if not r["ok"]:
        raise GraderSetupError("pytest is required for task files whose hidden tests are a pytest module, and the "
                               "grading Python %s cannot import it inside the sandbox (%s); the shipped v5 tasks do "
                               "not need it" % (python or sys.executable, r["summary"]))
    _PYTEST_OK.add(key)


def cgroup_state() -> str:
    """How graded answers were bounded, for the results meta: the cgroup now depends on the host by default, so a
    run on a box with a working scope and one in a container are told apart ('1024 MiB, user scope' or 'off')."""
    sb = _sandbox()
    try:
        mem, _ = sb.cgroup_request(_cgroup_limits())
    except ValueError as e:
        return "invalid: %s" % e
    mode = sb.cgroup_memory_mode() if mem else None
    return "%d MiB, %s scope" % (mem, mode) if mode else "off"


def _cgroup(cmd: list[str], env: dict) -> tuple[list[str], dict]:
    """cmd in the memory cgroup (default on when available, see _cgroup_limits; TBX_SANDBOX_CGROUP_MEM_MIB
    overrides), sandboxed or not, as run_python does. A cgroup that is required but missing, or a bad value, is a
    setup error: nothing can be graded the way it was asked."""
    sb = _sandbox()
    try:
        return sb.cgroup_wrap(cmd, _cgroup_limits()), sb.sandbox_env(env)
    except (sb.SandboxUnavailable, ValueError) as e:
        raise GraderSetupError(str(e)) from None


def _read_result(path: str, cap: int) -> tuple[bytes | None, str]:
    """The child's result file, or (None, why). The child can replace it with a symlink (one frame walk finds the
    name), a FIFO or a huge file: open without following links or blocking, accept only a regular file of at
    most cap bytes, and never read more than that. A symlink to a 600 MB file had been read whole into the
    grader; one to /etc/shadow or /proc/self/mem raised out of the grader and ended the whole eval run."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, "probe wrote no result"
    except OSError as e:
        return None, "probe result not readable (%s)" % (e.strerror or type(e).__name__)
    try:
        import stat as _stat
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            return None, "probe result is not a regular file"
        if st.st_size > cap:
            return None, "probe output exceeded %d bytes" % cap
        chunks, left = [], cap + 1
        while left > 0:
            b = os.read(fd, min(left, 1 << 16))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        data = b"".join(chunks)
        if len(data) > cap:
            return None, "probe output exceeded %d bytes" % cap
        return data, ""
    except OSError as e:
        return None, "probe result not readable (%s)" % (e.strerror or type(e).__name__)
    finally:
        os.close(fd)


RESULT_TAG = "TBX-RESULT"
HARNESS = """\
def _tbx_grade(args):
    import os, sys
    write, exit_, open_, devnull = os.write, os._exit, os.open, os.devnull
    token = sys.stdin.readline().strip()
    fd = open_(devnull, os.O_RDONLY)
    os.dup2(fd, 0)
    os.close(fd)
    sys.stdin = open(devnull)
    counts = {"passed": 0, "failed": 0}
    skip = ("__main__", "solution", "test_hidden")
    try:
        import ast
        tree = ast.parse(open("test_hidden.py").read())
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else [])
            for name in names:
                if name.split(".")[0] not in skip:
                    try:
                        __import__(name)
                    except BaseException:
                        pass
    except BaseException:
        pass

    def behaviour(v):
        return callable(v) or isinstance(v, (property, staticmethod, classmethod, type(os), type(int.real),
                                             type(type.__dict__["__dict__"])))

    # Rebound by pytest itself while tests run (catch_warnings around each test, hook plugins); none decides an outcome.
    volatile = {"sys": ("excepthook", "unraisablehook", "displayhook", "breakpointhook"),
                "threading": ("excepthook",), "warnings": ("showwarning", "_showwarnmsg_impl", "_showwarnmsg",
                                                           "formatwarning", "_formatwarnmsg_impl", "_formatwarnmsg")}

    def snapshot():
        out = []
        for name, mod in list(sys.modules.items()):
            if mod is None or name in skip:
                continue
            out.append((sys.modules, name, mod))
            d = getattr(mod, "__dict__", None)
            if not isinstance(d, dict):
                continue
            for k, v in list(d.items()):
                if behaviour(v) and k not in volatile.get(name, ()):
                    out.append((d, k, v))
                if isinstance(v, type) and getattr(v, "__module__", None) == name:
                    cd = v.__dict__
                    for ck, cv in list(cd.items()):
                        if behaviour(cv):
                            out.append((cd, ck, cv))
        return out

    marker = object()
    before = []
    changed = []

    def check():
        if not before:
            if not changed:
                changed.append("<no snapshot: the session never started>")
            return
        for d, k, v in before:
            if d.get(k, marker) is not v and k not in changed:
                changed.append(k)
                if len(changed) >= 5:
                    return

    class Count:
        def pytest_sessionstart(self, session):
            before.extend(snapshot())

        def pytest_sessionfinish(self, session):
            check()

        def pytest_runtest_logreport(self, report):
            check()                  # before counting: a patched report class is still in place here
            if changed:
                return
            if report.failed:
                counts["failed"] += 1
            elif report.passed and report.when == "call":
                counts["passed"] += 1

        def pytest_collectreport(self, report):
            if report.failed:
                counts["failed"] += 1

    try:
        import pytest
        rc = int(pytest.main(args, plugins=[Count()]))
    except BaseException:
        rc = 99
    if not before and not changed:
        changed.append("<no snapshot: the session never started>")
    if changed:
        rc = 97
        counts["failed"] += 1
        write(2, ("\\nharness: pytest/stdlib internals changed during the run: %s\\n" % ", ".join(changed)).encode())
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except BaseException:
        pass
    line = "\\n%s %s rc=%d passed=%d failed=%d\\n" % ("TBX-RESULT", token, rc, counts["passed"], counts["failed"])
    write(1, line.encode())
    exit_(0)


_tbx_grade(__ARGS__)
"""


def parse_result(out: str, token: str) -> dict | None:
    """The harness's result line for this token (the last one), or None if the run never got that far."""
    pat = re.compile(r"%s %s rc=(-?\d+) passed=(\d+) failed=(\d+)" % (RESULT_TAG, re.escape(token)))
    found = None
    for ln in out.splitlines():
        m = pat.fullmatch(ln.strip())
        if m:
            found = {"rc": int(m.group(1)), "passed": int(m.group(2)), "failed": int(m.group(3))}
    return found


def _kill_group(p: subprocess.Popen) -> None:
    """Kill the child's whole process group (_limits makes it a session leader), then reap it."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.kill()
    except OSError:
        pass


_PREFIXES: dict[str, list[str]] = {}


def _interpreter_paths(py: str) -> list[str]:
    """sys.prefix, sys.base_prefix and the executable's directory of another interpreter (to re-expose a venv)."""
    if py not in _PREFIXES:
        r = subprocess.run([py, "-c", "import os, sys; print(sys.prefix); print(sys.base_prefix); "
                                      "print(os.path.dirname(os.path.realpath(sys.executable)))"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return []          # not cached: a transient failure must not hide the venv for the rest of the run
        _PREFIXES[py] = [ln for ln in r.stdout.splitlines() if ln.strip()]
    return _PREFIXES[py]


def _sandbox():
    """naviforge.sandbox from this checkout (the trader eval lives in the same repo)."""
    root = str(HERE.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from naviforge import sandbox
    return sandbox



# Out-of-process (v5) child runner. Receives ONLY the probe inputs (probe.py) and candidate (solution.py),
# NEVER expected outputs or assertions. Validates that returned values are strictly plain JSON primitives
# (exact type checks, rejecting custom __eq__/__bool__/numeric subclasses), writes JSON to the dedicated result
# file received on stdin, and exits immediately with os._exit so candidate atexit handlers never run.
OOP_HARNESS = """\
def _tbx_oop():
    import json
    import os
    import socket
    import sys
    import traceback

    exit_ = os._exit
    open_ = os.open
    write_ = os.write
    close_ = os.close
    o_flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC

    out_name = sys.stdin.readline().strip()
    try:
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.close(devnull)
    except OSError:
        pass

    def _blocked(*a, **k):
        raise RuntimeError("network access is disabled in the trader eval sandbox")

    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked
    socket.getaddrinfo = _blocked

    def _strict_plain(v, depth=0):
        if depth > 32:
            raise TypeError("trader eval: nesting too deep in probe return value")
        t = type(v)
        if t is type(None) or t is bool or t is int or t is float or t is str:
            return v
        if t is list or t is tuple:
            return [_strict_plain(x, depth + 1) for x in v]
        if t is dict:
            out = {}
            for k, val in v.items():
                if type(k) is not str:
                    raise TypeError("trader eval: non-str dict key: %s" % type(k).__name__)
                out[k] = _strict_plain(val, depth + 1)
            return out
        mod = getattr(t, "__module__", "")
        if mod == "numpy":
            name = t.__name__
            if name.startswith("bool"):
                return bool(v)
            if name.startswith(("int", "uint")):
                return int(v)
            if name.startswith("float"):
                return float(v)
        raise TypeError("trader eval: non-plain value type: %s.%s" % (mod, t.__name__))

    try:
        import probe
        raw = probe.run()
        clean = _strict_plain(raw)
        if type(clean) is not dict:
            raise TypeError("trader eval: probe.run() must return a dict")
        payload = json.dumps(clean, allow_nan=True).encode("utf-8")
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except BaseException:
            pass
        exit_(1)

    try:
        fd = open_(out_name, o_flags, 0o600)
        try:
            view = memoryview(payload)
            while view:
                n = write_(fd, view)
                view = view[n:]
        finally:
            close_(fd)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        exit_(2)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except BaseException:
        pass
    exit_(0)


_tbx_oop()
"""

_OOP_MAX_BYTES = 2 * 1024 * 1024


def _allclose(a, b, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> bool:
    """Pure-stdlib equivalent of numpy.allclose for 1-D sequences of numbers."""
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return False
        xf, yf = float(x), float(y)
        if math.isnan(xf) or math.isnan(yf):
            if equal_nan and math.isnan(xf) and math.isnan(yf):
                continue
            return False
        if math.isinf(xf) or math.isinf(yf):
            if xf == yf:
                continue
            return False
        if abs(xf - yf) > atol + rtol * abs(yf):
            return False
    return True


def _run_oop_tests(code: str, spec: dict, timeout: float = 60.0, python: str | None = None,
                   allow_unsandboxed: bool | None = None) -> dict:
    """Run v5 out-of-process tests: child runs probe inputs only; parent parses plain JSON and asserts."""
    if spec.get("version") != 5 or not isinstance(spec.get("probe"), str) or not isinstance(spec.get("check"), str):
        raise ValueError("invalid v5 test spec (expected {version: 5, probe: str, check: str})")
    sb = _sandbox()
    if allow_unsandboxed is None:
        allow_unsandboxed = os.environ.get("TBX_ALLOW_UNSANDBOXED") == "1"
    if sb.running_as_root():
        raise GraderSetupError("refusing to run generated code as root (RLIMIT_NPROC is not enforced for uid 0); "
                               "run the trader eval as an unprivileged user")
    sandboxed = sb.bwrap_works()
    if not sandboxed and not allow_unsandboxed:
        raise GraderSetupError("no working bubblewrap sandbox for the hidden tests (install bubblewrap"
                               + sb.userns_hint() + "), or set TBX_ALLOW_UNSANDBOXED=1 to run model code without it")
    py = sb.abs_interpreter(python or sys.executable)
    d = tempfile.mkdtemp(prefix="trader-eval-")
    out_name = "_tbx_probe_%s.json" % secrets.token_hex(8)
    try:
        sb.make_scratch(d)
        Path(d, "solution.py").write_text(code, encoding="utf-8")
        Path(d, "probe.py").write_text(spec["probe"], encoding="utf-8")
        quiet = {"PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        if sandboxed:
            boot = sb.nproc_prelude(SANDBOX_NPROC) + OOP_HARNESS
            cmd = sb.bwrap_command(d, [py, "-c", boot], ro_files=[str(Path(d, "probe.py"))],
                                   expose=_interpreter_paths(py), env=quiet, hide=_hide_from_candidate(),
                                   minimal_root=True)
            env = {"PATH": "/usr/bin:/bin"}
            limits = _limits(int(timeout), 4096, None)
        else:
            cmd = [py, "-c", OOP_HARNESS]
            env = {"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": d, "TMPDIR": d, "PYTHONDONTWRITEBYTECODE": "1",
                   **quiet,
                   "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
                   "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9"}
            limits = _limits(int(timeout), 4096, _nproc_cap())
        cmd, env = _cgroup(cmd, env)
        r = _run_child(cmd, d, env, limits, out_name + "\n", timeout)
        if r["timeout"]:
            return {"ok": False, "summary": "timeout", "tail": "", "sandboxed": sandboxed}
        out = r["stdout"] + "\n" + r["stderr"]
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        if r["quota"]:
            return {"ok": False, "summary": r["quota"], "tail": out[-1500:], "sandboxed": sandboxed}
        if r["rc"] != 0:
            summary = lines[-1] if lines else "probe failed (rc=%d)" % r["rc"]
            return {"ok": False, "summary": summary[:200], "tail": out[-1500:], "sandboxed": sandboxed}
        raw_bytes, why = _read_result(os.path.join(d, out_name), _OOP_MAX_BYTES)
        if raw_bytes is None:
            return {"ok": False, "summary": why, "tail": out[-1500:], "sandboxed": sandboxed}
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            return {"ok": False, "summary": "invalid probe JSON: %s" % e, "tail": out[-1500:], "sandboxed": sandboxed}
        if type(data) is not dict:
            return {"ok": False, "summary": "probe JSON root is not a dict", "tail": out[-1500:], "sandboxed": sandboxed}
        ns = {"__builtins__": __builtins__, "math": math, "json": json, "datetime": datetime, "allclose": _allclose}
        try:
            exec(compile(spec["check"], "<v5-check>", "exec"), ns)
            ns["check"](data)
        except BaseException as e:
            msg = "%s: %s" % (type(e).__name__, e) if str(e) else type(e).__name__
            tail = (out.strip() + "\ncheck failed: " + msg).strip()
            return {"ok": False, "summary": ("check failed: " + msg)[:200], "tail": tail[-1500:], "sandboxed": sandboxed}
        return {"ok": True, "summary": "passed (v5 out-of-process)", "tail": out[-1500:], "sandboxed": sandboxed,
                "data": data}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_hidden_tests(code: str, tests: str | dict, timeout: float = 60.0, python: str | None = None,
                     allow_unsandboxed: bool | None = None) -> dict:
    """Run hidden pytest tests against 'code' in a temp dir, offline. Returns {ok, summary, tail}.

    The candidate runs in the same bubblewrap sandbox as the router's code selection (naviforge/sandbox.py): no
    network namespace access, read-only root, hidden home directories, read-only test files, rlimits. Without a
    working bwrap this raises unless allow_unsandboxed (or TBX_ALLOW_UNSANDBOXED=1); generated code is never run
    as root. Grading goes through HARNESS: a pass needs the harness's token-tagged result line to report every
    expected test passed and none failed, so exiting early (os._exit(0) at import) or printing a forged pytest
    summary from an atexit handler is graded as a failure. On timeout the child's whole process group is killed."""
    if isinstance(tests, dict):
        return _run_oop_tests(code, tests, timeout=timeout, python=python, allow_unsandboxed=allow_unsandboxed)
    sb = _sandbox()
    if allow_unsandboxed is None:
        allow_unsandboxed = os.environ.get("TBX_ALLOW_UNSANDBOXED") == "1"
    if sb.running_as_root():
        raise GraderSetupError("refusing to run generated code as root (RLIMIT_NPROC is not enforced for uid 0); "
                               "run the trader eval as an unprivileged user")
    sandboxed = sb.bwrap_works()
    if not sandboxed and not allow_unsandboxed:
        raise GraderSetupError("no working bubblewrap sandbox for the hidden tests (install bubblewrap"
                               + sb.userns_hint() + "), or set TBX_ALLOW_UNSANDBOXED=1 to run model code without it")
    _require_pytest(python, timeout, allow_unsandboxed)
    py = sb.abs_interpreter(python or sys.executable)   # bwrap execs it after --chdir into the workdir
    want = expected_test_count(tests)
    d = tempfile.mkdtemp(prefix="trader-eval-")
    try:
        sb.make_scratch(d)
        Path(d, "solution.py").write_text(code, encoding="utf-8")
        Path(d, "test_hidden.py").write_text(tests, encoding="utf-8")
        Path(d, "conftest.py").write_text(CONFTEST, encoding="utf-8")
        pytest_args = ["-q", "-p", "no:cacheprovider", "-x", "--no-header", "test_hidden.py"]
        quiet = {"PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        harness = HARNESS.replace("__ARGS__", repr(pytest_args))
        token = secrets.token_hex(16)
        if sandboxed:
            boot = sb.nproc_prelude(SANDBOX_NPROC) + harness
            cmd = sb.bwrap_command(d, [py, "-c", boot], ro_files=[str(Path(d, "test_hidden.py")), str(Path(d, "conftest.py"))],
                                   expose=_interpreter_paths(py), env=quiet, hide=_hide_from_candidate(),
                                   minimal_root=True)
            env = {"PATH": "/usr/bin:/bin"}
            limits = _limits(int(timeout), 4096, None)
        else:
            cmd = [py, "-c", harness]
            env = {"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": d, "TMPDIR": d, "PYTHONDONTWRITEBYTECODE": "1",
                   **quiet,
                   # No NO_PROXY: it was "*", which exempted every host from the dead proxy below.
                   "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
                   "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9"}
            limits = _limits(int(timeout), 4096, _nproc_cap())
        cmd, env = _cgroup(cmd, env)
        r = _run_child(cmd, d, env, limits, token + "\n", timeout)
        if r["timeout"]:
            return {"ok": False, "summary": "timeout", "tail": "", "sandboxed": sandboxed}
        res = parse_result(r["stdout"], token)
        stdout = "\n".join(ln for ln in r["stdout"].splitlines() if token not in ln)
        out = stdout + "\n" + r["stderr"]
        if r["quota"]:
            return {"ok": False, "summary": r["quota"], "tail": out[-1500:], "sandboxed": sandboxed}
        rc = r["rc"]
        # (no "No module named 'pytest'" check on this output: the candidate writes to it; see _require_pytest)
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        summary = lines[-1] if lines else "rc=%d" % rc
        ok = (rc == 0 and res is not None and res["rc"] == 0 and res["failed"] == 0
              and res["passed"] >= want > 0)
        if not ok and rc == 0 and (res is None or res["rc"] == 0):
            summary = "no harness result with %d passed test(s) (got %r)" % (want, summary[:120])
        return {"ok": ok, "summary": summary[:200], "tail": out[-1500:], "sandboxed": sandboxed}
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ── JSON schema (subset used by DemoScreener's Stage 1 grammar) ─────────────────────────
def _is_type(x, tt):
    if tt == "object":
        return isinstance(x, dict)
    if tt == "array":
        return isinstance(x, list)
    if tt == "string":
        return isinstance(x, str)
    if tt == "integer":
        return isinstance(x, int) and not isinstance(x, bool)
    if tt == "number":
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    if tt == "boolean":
        return isinstance(x, bool)
    if tt == "null":
        return x is None
    return True


def schema_errors(obj, schema, path="$") -> list:
    errs = []
    t = schema.get("type")
    types = t if isinstance(t, list) else ([t] if t else [])
    if types and not any(_is_type(obj, tt) for tt in types):
        return ["%s: expected %s" % (path, "/".join(types))]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append("%s: %r not in enum" % (path, obj))
    if isinstance(obj, dict):
        for k in schema.get("required", []):
            if k not in obj:
                errs.append("%s.%s: missing" % (path, k))
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for k in obj:
                if k not in props:
                    errs.append("%s.%s: unexpected" % (path, k))
        for k, v in obj.items():
            if k in props:
                errs += schema_errors(v, props[k], "%s.%s" % (path, k))
    if isinstance(obj, list):
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append("%s: too many items" % path)
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errs.append("%s: too few items" % path)
        if "items" in schema:
            for i, v in enumerate(obj):
                errs += schema_errors(v, schema["items"], "%s[%d]" % (path, i))
    if isinstance(obj, str) and "maxLength" in schema and len(obj) > schema["maxLength"]:
        errs.append("%s: too long" % path)
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append("%s: below minimum" % path)
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append("%s: above maximum" % path)
    return errs


def _num(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip().replace(",", "").replace("$", "").replace("%", "")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _close(a, b, tol, absolute=False):
    return abs(a - b) <= (tol if absolute else tol * max(1.0, abs(b)))


def grade_logic(task: dict, text: str) -> dict:
    """Grade a logic task. Returns {ok, reason}."""
    g = task["grader"]
    kind = g["type"]
    exp = task["answer"]
    if kind == "json":
        obj, err = extract_json(text)
        if err:
            return {"ok": False, "reason": err}
        if not isinstance(obj, dict):
            return {"ok": False, "reason": "not an object"}
        if g.get("schema"):
            se = schema_errors(obj, g["schema"])
            if se:
                return {"ok": False, "reason": "schema: " + "; ".join(se[:3])}
        tol = g.get("tol", 0.01)
        for k, v in exp.items():
            if k not in obj:
                return {"ok": False, "reason": "missing %s" % k}
            got = obj[k]
            if isinstance(v, bool):
                if not isinstance(got, bool) or got != v:
                    return {"ok": False, "reason": "%s: %r != %r" % (k, got, v)}
            elif isinstance(v, (int, float)):
                n = _num(got)
                if n is None or not _close(n, float(v), tol, g.get("abs_tol", False)):
                    return {"ok": False, "reason": "%s: %r != %r" % (k, got, v)}
            elif isinstance(v, list):
                if not isinstance(got, list):
                    return {"ok": False, "reason": "%s: not a list" % k}
                norm = lambda xs: [str(x).strip().lower() for x in xs]  # noqa: E731
                a, b = norm(got), norm(v)
                same = a == b if g.get("list_order", False) else sorted(a) == sorted(b)
                if not same:
                    return {"ok": False, "reason": "%s: %r != %r" % (k, got, v)}
            elif v is None:
                if got is not None:
                    return {"ok": False, "reason": "%s: %r != null" % (k, got)}
            else:
                if str(got).strip().lower() != str(v).strip().lower():
                    return {"ok": False, "reason": "%s: %r != %r" % (k, got, v)}
        return {"ok": True, "reason": ""}
    if kind == "number":
        t = strip_think(text)
        n = None
        obj, err = extract_json(t)
        if not err and isinstance(obj, dict) and "answer" in obj:
            n = _num(obj["answer"])
        if n is None:
            m = re.findall(r"answer\s*(?:is)?\s*[:=]?\s*\**\s*\$?(-?[\d,]*\.?\d+(?:e-?\d+)?)", t, re.I)
            if m:
                n = _num(m[-1])
        if n is None:
            boxed = re.findall(r"\\boxed\{([^}]*)\}", t)
            if boxed:
                mm = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed[-1])
                n = _num(mm[-1]) if mm else None
        if n is None:
            lines = [ln for ln in t.splitlines() if ln.strip()]
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", lines[-1]) if lines else []
            n = _num(nums[-1]) if nums else None
        if n is None:
            return {"ok": False, "reason": "no number"}
        ok = _close(n, float(exp), g.get("tol", 0.005), g.get("abs_tol", False))
        return {"ok": ok, "reason": "" if ok else "%s != %s" % (n, exp)}
    if kind == "label":
        t = strip_think(text).strip()
        labels = g["labels"]
        upper = {lb.upper(): lb for lb in labels}

        def labels_in(seg):
            found = []
            for lb in labels:
                if re.search(r"\b" + re.escape(lb) + r"\b", seg, re.I):
                    found.append(lb)
            return found

        got = None
        obj, err = extract_json(t)
        if not err and isinstance(obj, dict) and "answer" in obj:
            val = str(obj["answer"])
            if len(labels_in(val)) > 1:
                return {"ok": False, "reason": "ambiguous: multiple labels in answer %r" % val}
            got = val
        if got is None:
            # last "answer ..." marker; the rest of that line is the stated answer
            marks = list(re.finditer(r"answer\b", t, re.I))
            for mk in reversed(marks):
                line = t[mk.end():].split("\n", 1)[0]
                m = re.match(r"\s*(?:is)?\s*[:=]?\s*\**\s*([A-Za-z_]+)", line, re.I)
                if not (m and m.group(1).upper() in upper):
                    continue
                on_line = labels_in(line)
                if len(on_line) > 1:
                    return {"ok": False, "reason": "ambiguous: multiple labels on the answer line %r" % line.strip()[:80]}
                got = m.group(1)
                break
        if got is None:
            lines = [ln for ln in t.splitlines() if ln.strip()]
            last = labels_in(lines[-1]) if lines else []
            if len(last) > 1:
                return {"ok": False, "reason": "ambiguous: multiple labels on the last line"}
            if len(last) == 1:
                got = last[0]
            else:
                distinct = labels_in(t)
                if len(distinct) > 1:
                    return {"ok": False, "reason": "ambiguous: multiple labels and no final answer"}
                got = distinct[0] if distinct else None
        if got is None:
            return {"ok": False, "reason": "no label"}
        ok = got.strip().strip("*.").upper() == str(exp).upper()
        return {"ok": ok, "reason": "" if ok else "%s != %s" % (got, exp)}
    raise ValueError("unknown grader %s" % kind)


# ── statistics ────────────────────────────────────────────────────────────────
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; b, c are the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(a_items: dict, b_items: dict) -> dict:
    ids = sorted(i for i in a_items if i in b_items)
    n = len(ids)
    if n == 0:
        return {"n": 0}
    ka = sum(bool(a_items[i]) for i in ids)
    kb = sum(bool(b_items[i]) for i in ids)
    gained = sum(1 for i in ids if not a_items[i] and b_items[i])
    lost = sum(1 for i in ids if a_items[i] and not b_items[i])
    diff = (kb - ka) / n
    se = math.sqrt(max(0.0, gained + lost - (gained - lost) ** 2 / n)) / n
    return {"n": n, "a_correct": ka, "b_correct": kb, "gained": gained, "lost": lost,
            "mcnemar_exact_p": round(mcnemar_exact(gained, lost), 4), "diff": round(diff, 4),
            "diff_ci95": (round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4))}


def load_tasks(suite: str = "all") -> list:
    tasks = []
    for name in ("coding", "logic"):
        if suite not in ("all", name):
            continue
        p = HERE / "tasks" / (name + ".jsonl")
        if p.exists():
            tasks += [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return tasks
