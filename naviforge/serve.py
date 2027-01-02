"""Launch backends + router from a preset TOML. Prints the plan by default; --run supervises processes."""
from __future__ import annotations

import argparse
from collections.abc import Callable
import ctypes
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

from . import paths, util
from . import rig as rigmod
from .timeguard import gpu_work_allowed
from .util import fmt_cmd

DEFAULT_PORTS = (18080, 18099)


def load(path: str) -> dict:
    """Load a serve preset TOML."""
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def resolve_vars(preset: dict, overrides: dict | None = None, env: dict | None = None) -> dict:
    """Preset [vars] < environment TBX_VAR_<NAME> < explicit overrides (--var / --model / --draft)."""
    env = os.environ if env is None else env
    out = {k: str(v) for k, v in (preset.get("vars") or {}).items()}
    for k in list(out):
        if env.get("TBX_VAR_" + k.upper()):
            out[k] = env["TBX_VAR_" + k.upper()]
    out.update({k: str(v) for k, v in (overrides or {}).items() if v is not None})
    return out


def backend_cmd(inst: dict, lab: str, variables: dict | None = None) -> tuple[list[str], dict]:
    """Command line and environment for one backend instance."""
    def expand(p: str, lab: str) -> str:
        return paths.expand(p, lab, variables or {})
    kind = inst["kind"]
    host = inst.get("host", "127.0.0.1")
    port = int(inst["port"])
    env = {}
    if kind == "citron":
        root = expand(inst["citron_root"], lab) if inst.get("citron_root") else str(paths.citron_root(lab))
        cmd = [f"{root}/bin/citron", "--listen", f"{host}:{port}", "--model", expand(inst["model"], lab),
               "--context-size", str(inst.get("ctx", 65536)), "--cache-ram", str(inst.get("cache_ram_mib", 2048)),
               "--gpu", str(inst.get("gpu", 0))]
        if inst.get("draft"):
            cmd += ["--draft", expand(inst["draft"], lab)]
        if inst.get("reasoning"):
            cmd += ["--reasoning", inst["reasoning"]]
        env["CITRON_GPU"] = str(inst.get("gpu", 0))  # bin/citron honours --gpu; citron-bench needs the env (patch 0001)
        if "split_at" in inst:  # layer split: groups >= split_at (and the head) run on split_gpu
            env["CITRON_SPLIT_AT"] = str(inst["split_at"])
            env["CITRON_SPLIT_GPU"] = str(inst.get("split_gpu", 1))
            # handoff sync: fence (0) is the default; the experimental semaphore (1) was ~1.6-1.9x slower to decode
            # at 64K/256K in the split handoff benchmark. Set explicitly so an inherited CITRON_SPLIT_SEMA cannot change it silently.
            env["CITRON_SPLIT_SEMA"] = "1" if inst.get("split_sema", False) else "0"
    elif kind == "llama.cpp":
        # default: the llama-server that 'tbx build llama.cpp-vulkan' (or llama.cpp-rocm via flavor) writes
        binp = expand(inst["bin"], lab) if inst.get("bin") else str(paths.llama_server(lab, inst.get("flavor", "llama.cpp-vulkan")))
        cmd = [binp, "-m", expand(inst["model"], lab), "--host", host, "--port", str(port),
               "-c", str(inst.get("ctx", 65536)), "-ngl", "99", "-fa", "on"]
        if "devices" in inst:
            cmd += ["--device", ",".join(inst["devices"])]
        if inst.get("split_mode"):
            cmd += ["--split-mode", inst["split_mode"]]
        if inst.get("tensor_split"):
            cmd += ["--tensor-split", inst["tensor_split"]]
        kv = inst.get("kv", "q8_0")
        cmd += ["-ctk", kv, "-ctv", kv]
        if inst.get("draft"):
            cmd += ["-md", expand(inst["draft"], lab), "-ngld", "99"]
        if inst.get("spec"):   # speculative decoding types, e.g. draft-mtp (see LLAMA_SPEC_TYPES)
            cmd += ["--spec-type", ",".join(_spec_types(inst["spec"]))]
        if "spec_draft_max" in inst:
            cmd += ["--spec-draft-n-max", str(inst["spec_draft_max"])]
        if "spec_draft_p_min" in inst:
            cmd += ["--spec-draft-p-min", f"{float(inst['spec_draft_p_min']):g}"]
        if "batch" in inst:
            cmd += ["-b", str(inst["batch"])]
        if "ubatch" in inst:
            cmd += ["-ub", str(inst["ubatch"])]
        cmd += [str(x) for x in inst.get("extra_args", [])]
    else:
        raise ValueError(f"unknown backend kind {kind}")
    return cmd, env


KINDS = ("citron", "llama.cpp")
# --spec-type values of the pinned llama.cpp (common/speculative.cpp at b13023). draft-mtp drafts with the model's
# own MTP heads; the other draft-* types need a drafter file (draft = ...).
LLAMA_SPEC_TYPES = ("none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dspark", "draft-dflash2",
                    "draft-lilicorr", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache")
LLAMA_DEFAULT_BATCH = 2048   # llama.cpp's -b default; -ub (512 by default) larger than -b is cut down to it
LLAMA_ONLY_KEYS = ("spec", "spec_draft_max", "spec_draft_p_min", "batch", "ubatch")


def _spec_types(spec) -> list[str]:
    """spec as a list of type names: a list, or one string (comma-separated, as --spec-type takes it)."""
    return [t.strip() for t in spec.split(",")] if isinstance(spec, str) else list(spec)


def llama_option_errors(inst: dict) -> list[str]:
    """Checks for the llama.cpp-only instance keys: speculative decoding (spec, spec_draft_max, spec_draft_p_min)
    and the prompt batch sizes (batch, ubatch), so a typo is refused here, not by a backend that exits later."""
    name, errs = inst.get("name"), []
    given = [k for k in LLAMA_ONLY_KEYS if k in inst]
    if inst.get("kind") != "llama.cpp":
        return [f"{name}: {', '.join(given)} {'only applies' if len(given) == 1 else 'only apply'} to llama.cpp instances"] if given else []
    spec = inst.get("spec")
    if spec is not None:
        types = _spec_types(spec) if isinstance(spec, (str, list)) else None
        if not types or not all(isinstance(t, str) for t in types):
            errs.append(f"{name}: spec must be a speculative decoding type or a list of them, got {spec!r}")
        else:
            bad = [t for t in types if t not in LLAMA_SPEC_TYPES]
            if bad:
                errs.append(f"{name}: unknown spec {', '.join(map(repr, bad))} (llama.cpp knows {', '.join(LLAMA_SPEC_TYPES)})")
            needs = [t for t in types if t in LLAMA_SPEC_TYPES and t.startswith("draft-") and t != "draft-mtp"]
            if needs and not inst.get("draft"):
                errs.append(f"{name}: spec {needs[0]!r} needs a drafter file (draft = ...); draft-mtp uses the "
                            "model's own MTP heads")
    if ("spec_draft_max" in inst or "spec_draft_p_min" in inst) and not (spec or inst.get("draft")):
        errs.append(f"{name}: spec_draft_max and spec_draft_p_min only apply with spec or draft")
    n = inst.get("spec_draft_max")
    if n is not None and (type(n) is not int or not 1 <= n <= 64):
        errs.append(f"{name}: spec_draft_max must be an integer from 1 to 64, got {n!r}")
    p = inst.get("spec_draft_p_min")
    if p is not None and (type(p) not in (int, float) or not 0 <= p <= 1):
        errs.append(f"{name}: spec_draft_p_min must be a number from 0 to 1, got {p!r}")
    for k in ("batch", "ubatch"):
        v = inst.get(k)
        if v is not None and (type(v) is not int or not 1 <= v <= 1 << 20):
            errs.append(f"{name}: {k} must be an integer from 1 to {1 << 20}, got {v!r}")
    b, ub = inst.get("batch", LLAMA_DEFAULT_BATCH), inst.get("ubatch")
    if type(b) is int and type(ub) is int and ub > b:
        errs.append(f"{name}: ubatch {ub} is larger than batch {b} (llama.cpp would cut it to {b}); set batch >= ubatch")
    return errs


def ports_in_use(preset: dict, timeout: float = 0.5) -> list[str]:
    """Instance and router ports that already accept a connection, as error messages (empty when all are free).

    wait_ready() only reads /health on each port, so when a port was already taken (a second tbx serve, say) the
    other server answered: tbx serve printed "listening" and "model loaded" for it, sent its Citron warm-up there,
    started the router, and only then saw its own backend exit with "address already in use" (exit 6)."""
    from . import router as routermod
    targets = [(str(i["name"]), i.get("host", "127.0.0.1"), int(i["port"])) for i in preset.get("instances", [])]
    targets.append(("router", *routermod.parse_listen(preset.get("router", {}).get("listen", "127.0.0.1:18099"))))
    busy = []
    for name, host, port in targets:
        probe = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}.get(host, host)   # wildcard: try loopback
        try:
            with socket.create_connection((probe, port), timeout=timeout):
                busy.append(f"{name}: port {port} is already in use (another tbx serve, or another server on {host}); "
                            "stop it or choose a free port")
        except OSError:
            pass
    return busy


def validate(preset: dict) -> list[str]:
    """Structural checks before anything starts (and before the router is constructed)."""
    errs = []
    for key in ("name", "instances", "backends"):
        if key not in preset:
            errs.append(f"missing required key {key!r}")
    if errs:
        return errs
    lo, hi = preset.get("allowed_ports", DEFAULT_PORTS)
    seen = set()
    names: dict[str, object] = {}   # log file-name form -> instance name
    for n, inst in enumerate(preset.get("instances", [])):
        missing = [k for k in ("name", "kind", "port", "model") if k not in inst]
        if missing:
            errs.append(f"instance #{n + 1}: missing {missing}")
            continue
        # a repeated name would share one run log, and wait_ready() would wait for only one of the two backends
        key = log_name(inst["name"])
        if key in names:
            errs.append(f"instance names {names[key]!r} and {inst['name']!r} must differ, also as log file names "
                        "(characters outside A-Z a-z 0-9 . _ - become _)")
        names[key] = inst["name"]
        if inst["kind"] not in KINDS:
            errs.append(f"{inst['name']}: unknown kind {inst['kind']!r} (choose from {KINDS})")
        errs += llama_option_errors(inst)
        try:
            p = int(inst["port"])
        except (TypeError, ValueError):
            errs.append(f"{inst['name']}: port {inst['port']!r} is not an integer")
            continue
        if not lo <= p <= hi:
            errs.append(f"{inst['name']}: port {p} outside allowed range {lo}-{hi}")
        if p in seen:
            errs.append(f"duplicate port {p}")
        seen.add(p)
        if inst.get("host", "127.0.0.1") not in ("127.0.0.1", "localhost", "::1") and not preset.get("allow_non_loopback"):
            errs.append(f"{inst['name']}: binds {inst.get('host')} - only loopback allowed unless allow_non_loopback = true")
    bnames = []
    for b in preset.get("backends", []):
        if "name" not in b or "url" not in b:
            errs.append(f"backend {b!r}: needs name and url")
        elif b["name"] in bnames:
            errs.append(f"duplicate backend name {b['name']!r} (the router tells backends apart by name)")
        else:
            bnames.append(b["name"])
    router_cfg = preset.get("router", {})
    from . import router as routermod
    if router_cfg.get("default_mode", "speed") not in routermod.MODES:
        errs.append(f"router.default_mode {router_cfg.get('default_mode')!r} not in {routermod.MODES}")
    try:
        routermod.SplitConfig(preset)
    except (ValueError, KeyError, TypeError) as e:
        errs.append(f"router.split: {e}")
    except Exception as e:  # noqa: BLE001 - e.g. a bad regex
        errs.append(f"router.split: {type(e).__name__}: {e}")
    if (router_cfg.get("allow_code_exec") and not router_cfg.get("allow_code_exec_without_token") and not (
            router_cfg.get("auth_token") or os.environ.get(router_cfg.get("auth_token_env", "TBX_ROUTER_TOKEN")))):
        errs.append("router.allow_code_exec needs a bearer token even on loopback (router.auth_token or TBX_ROUTER_TOKEN)")
    rl = router_cfg.get("listen", "127.0.0.1:18099")
    try:
        rhost, rport = routermod.parse_listen(rl)
    except ValueError as e:
        errs.append(f"router.{e}")
        return errs
    if (preset.get("allow_non_loopback") or rhost not in ("127.0.0.1", "localhost", "::1")) and not (
            router_cfg.get("auth_token") or os.environ.get(router_cfg.get("auth_token_env", "TBX_ROUTER_TOKEN"))):
        if rhost not in ("127.0.0.1", "localhost", "::1"):
            errs.append(f"router listens on {rhost} without a bearer token (router.auth_token or TBX_ROUTER_TOKEN)")
        else:
            errs.append("allow_non_loopback = true needs a router bearer token (router.auth_token or TBX_ROUTER_TOKEN)")
    if not lo <= rport <= hi:
        errs.append(f"router port {rport} outside allowed range")
    if rport in seen:
        errs.append("router port collides with a backend")
    return errs


PR_SET_PDEATHSIG = 1


def child_preexec() -> None:
    """Runs in the child between fork and exec (Linux): ask the kernel to send SIGTERM to this backend if tbx serve
    dies for any reason, including SIGKILL or the OOM killer, where no cleanup code can run. If serve died between
    fork and this call, the child is already reparented, so it exits straight away."""
    try:
        parent = os.getppid()
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        if os.getppid() != parent:
            os._exit(1)
    except Exception:  # noqa: BLE001 - best effort; stop() still cleans up on a normal exit
        pass


class Supervisor:
    """Children run in their own session (process group), so a terminal Ctrl-C reaches only tbx serve, and stop()
    takes down each child's whole group (anything a backend forks too): SIGTERM, wait up to grace seconds, then
    SIGKILL. Each child's process group id is saved at spawn, because once the child has exited and been reaped
    os.getpgid(pid) fails and the group could no longer be found, so a grandchild that ignores SIGTERM survived.
    Signal handlers only call request_stop(); the main loop notices the event and calls stop() once."""

    def __init__(self, grace: float = 30.0):
        self.grace = grace
        self.procs: list[tuple[str, subprocess.Popen]] = []
        self.pgids: dict[int, int] = {}     # id(Popen) -> process group id, recorded at spawn
        self.stop_requested = threading.Event()
        self.signum: int | None = None
        self._stopped = False

    def spawn(self, name: str, cmd: list[str], **kw) -> subprocess.Popen:
        if sys.platform.startswith("linux") and "preexec_fn" not in kw:
            kw["preexec_fn"] = child_preexec
        p = subprocess.Popen(cmd, start_new_session=True, **kw)
        self.procs.append((name, p))
        self.pgids[id(p)] = p.pid          # start_new_session: the child is the leader of a new group, pgid == pid
        return p

    def request_stop(self, signum=None, _frame=None) -> None:
        self.signum = signum
        self.stop_requested.set()

    def _signal(self, p: subprocess.Popen, sig: int) -> None:
        pgid = self.pgids.get(id(p))
        if pgid is None:                      # not spawned here: fall back to a lookup while the child still exists
            try:
                pgid = p.pid if os.getpgid(p.pid) == p.pid else None
            except (ProcessLookupError, PermissionError):
                pgid = None
        try:
            if pgid is not None:              # our own group leader: signal the whole group, even after it exited
                os.killpg(pgid, sig)
            else:
                p.send_signal(sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        live = [p for _, p in self.procs if p.poll() is None]
        for p in live:
            self._signal(p, signal.SIGTERM)
        deadline = time.monotonic() + self.grace
        for p in live:
            try:
                p.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for _, p in self.procs:      # SIGKILL the group even if the leader exited, in case a grandchild lingers
            self._signal(p, signal.SIGKILL)
        for p in live:
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                print(f"warning: pid {p.pid} did not exit after SIGKILL")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx serve."""
    ap = argparse.ArgumentParser(prog="tbx serve", description=__doc__)
    ap.add_argument("preset", help="preset TOML (configs/presets/*.toml)")
    ap.add_argument("--lab", default=None, help="lab prefix (default: $TBX_LAB, else ~/.local/share/rx7900-toolbox)")
    ap.add_argument("--run", action="store_true", help="start the backends and router (default: print the plan)")
    ap.add_argument("--var", action="append", default=[], metavar="NAME=VALUE", help="override a preset [vars] entry")
    ap.add_argument("--model", help="shortcut for --var model=PATH")
    ap.add_argument("--draft", help="shortcut for --var draft=PATH")
    ap.add_argument("--models", help="directory for {models} (default $TBX_MODELS_DIR, else {lab}/models)")
    ap.add_argument("--ready-timeout", type=float, default=900,
                    help="seconds to wait for every backend's /health before starting the router (default 900)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the 1-token warm-up request that loads each Citron model before the router starts")
    ap.add_argument("--rig", help="rig profile TOML (configs/rigs/*.toml); default $TBX_RIG")
    ap.add_argument("--rig-guards", action="store_true", help="enforce the rig profile's time window before --run")
    a = ap.parse_args(argv)
    a.lab = str(paths.lab_dir(a.lab))
    preset = load(a.preset)
    errs = validate(preset)
    if errs:
        for e in errs:
            print("error: " + e)
        return 2
    plan = []
    if a.models:
        os.environ["TBX_MODELS_DIR"] = os.path.abspath(os.path.expanduser(a.models))
    overrides = {"model": a.model, "draft": a.draft}
    for kv in a.var:
        k, sep, v = kv.partition("=")
        if not sep:
            print(f"error: --var needs NAME=VALUE, got {kv!r}")
            return 2
        overrides[k] = v
    variables = resolve_vars(preset, overrides)
    for inst in preset.get("instances", []):
        cmd, env = backend_cmd(inst, a.lab, variables)
        unresolved = sorted({m for c in cmd for m in re.findall(r"\{(\w+)\}", c)})
        if unresolved:
            print(f"error: {inst['name']}: unresolved preset variable(s) {unresolved}; set them with --var NAME=VALUE")
            return 2
        plan.append((inst["name"], cmd, env))
    rig = rigmod.load(a.rig)
    guards = bool(a.rig_guards or (rig and rig.get("guards")))
    if guards and not rig:
        print("error: --rig-guards needs a rig profile (--rig FILE or TBX_RIG)")
        return 2
    router_cmd = [sys.executable, "-m", "naviforge.cli", "router", "--config", os.path.abspath(a.preset)]
    if rig:
        router_cmd += ["--rig", os.path.abspath(os.path.expanduser(rig["path"]))]
    print(f"preset: {preset.get('name')} - {preset.get('description', '')}")
    for name, cmd, env in plan:
        print(f"  [{name}] {fmt_cmd(cmd, env)}")
    print(f"  [router] {fmt_cmd(router_cmd)}")
    if not a.run:
        print("(plan only; add --run to start)")
        return 0
    if guards:
        ok, why = gpu_work_allowed(rig)
        if not ok:
            print(f"refusing to start GPU servers: {why}")
            return 4
    busy = ports_in_use(preset)   # before anything starts: a taken port would answer the readiness checks
    if busy:
        for e in busy:
            print("error: " + e)
        return 2
    logs = Path(a.lab) / "logs"
    paths.private_dir(logs)
    sup = Supervisor()
    procs = sup.procs

    def stopped_by_signal() -> int:
        print(f"got signal {sup.signum}; stopping everything")
        return 130 if sup.signum == signal.SIGINT else 0

    # SIGHUP (closed terminal / dropped SSH session) takes the same clean-stop path: children run in their own
    # sessions, so the hangup does not reach them and they would otherwise be orphaned
    stop_signals = [signal.SIGTERM, signal.SIGINT] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    old = {s: signal.getsignal(s) for s in stop_signals}
    for s in stop_signals:
        signal.signal(s, sup.request_stop)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    try:
        for name, cmd, env in plan:
            if sup.stop_requested.is_set():
                return stopped_by_signal()
            # the child keeps its own copy of the descriptor; close ours right away
            log = run_log(logs, name, stamp)
            with open_log(log) as fh:
                sup.spawn(name, cmd, env={**os.environ, **env}, stdout=fh, stderr=subprocess.STDOUT)
            print(f"started {name} pid {procs[-1][1].pid} (log {log})")
        insts = preset.get("instances", [])
        if not wait_ready([(i["name"], f"http://{i.get('host', '127.0.0.1')}:{i['port']}/health") for i in insts],
                          [p for _, p in procs], a.ready_timeout, stop_event=sup.stop_requested):
            if sup.stop_requested.is_set():
                return stopped_by_signal()
            print("backends did not become ready; stopping everything (see the logs above)")
            return 5
        if not a.no_warmup and not warm_up(insts, [p for _, p in procs], a.ready_timeout, stop_event=sup.stop_requested):
            if sup.stop_requested.is_set():
                return stopped_by_signal()
            print("backends are listening but a model did not load; stopping everything (see the logs above)")
            return 5
        sup.spawn("router", router_cmd, cwd=str(Path(__file__).resolve().parent.parent))
        while all(p.poll() is None for _, p in procs):
            if sup.stop_requested.wait(1):
                return stopped_by_signal()
        dead = [(n, p.returncode) for n, p in procs if p.poll() is not None]
        print(f"process exited: {dead}; stopping the rest")
        return 6
    finally:
        sup.stop()
        for s, h in old.items():
            signal.signal(s, h)


def log_name(name: str) -> str:
    """An instance name made safe as a log file-name component: anything outside [A-Za-z0-9._-] becomes '_', so a
    preset name such as '../../../x' cannot put the log outside the logs folder."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(name))
    return safe if safe.strip("._") else "instance"


def open_log(path: Path):
    """Append-open a log file without following a symlink at that path (0600 when created)."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o600)
    return open(fd, "ab")


def run_log(logs: Path, name: str, stamp: str) -> Path:
    """One log file per run (serve-NAME-STAMP.log) so a restart does not bury the previous run's output; serve-NAME.log
    is a symlink to the newest one. A pre-existing regular serve-NAME.log (older versions appended to it) is moved to
    serve-NAME.legacy.log (serve-NAME.legacy-2.log, ... if that exists) so the symlink can take its place; if the move
    fails it is kept and a message says where this run's log is."""
    name = log_name(name)
    log = logs / f"serve-{name}-{stamp}.log"
    link = logs / f"serve-{name}.log"
    if link.exists() and not link.is_symlink():
        legacy = logs / f"serve-{name}.legacy.log"
        n = 2
        while legacy.exists() or legacy.is_symlink():
            legacy = logs / f"serve-{name}.legacy-{n}.log"
            n += 1
        try:
            link.rename(legacy)
            print(f"moved the old {link.name} to {legacy.name}; {link.name} now points at the newest run's log")
        except OSError as e:
            print(f"kept the old regular {link.name} ({e}); this run's log is {log.name}")
    if link.is_symlink() or not link.exists():
        tmp = logs / f".serve-{name}.log.tmp"
        try:
            if tmp.is_symlink() or tmp.exists():
                tmp.unlink()
            tmp.symlink_to(log.name)
            os.replace(tmp, link)
        except OSError:
            pass
    return log


def wait_ready(targets: list[tuple[str, str]], procs: list, timeout: float, interval: float = 2.0,
               opener: Callable[..., object] | None = None,
               stop_event: threading.Event | None = None) -> bool:
    """Poll each backend's /health until 200; fail fast if a process exits. Prints progress every ~30 s.

    Large contexts load slowly (a 256K Citron instance with a drafter can take minutes), so the default
    timeout is generous (--ready-timeout)."""
    opener = opener or util.urlopen   # loopback: never through an http_proxy
    pending = dict(targets)
    start = last = time.time()
    while pending:
        if stop_event is not None and stop_event.is_set():
            return False
        for p in procs:
            if p.poll() is not None:
                print(f"a backend process exited with {p.returncode} while loading")
                return False
        for name, url in list(pending.items()):
            try:
                with opener(url, timeout=3) as r:
                    if r.status == 200:
                        print(f"{name} listening after {time.time() - start:.0f} s (/health 200)")
                        pending.pop(name)
            except Exception:  # noqa: BLE001 - not up yet
                pass
        if not pending:
            return True
        if time.time() - start > timeout:
            print(f"timed out after {timeout:.0f} s waiting for: {', '.join(pending)}")
            return False
        if time.time() - last >= 30:
            print(f"waiting for {', '.join(pending)} ({time.time() - start:.0f} s)")
            last = time.time()
        if stop_event is not None:
            stop_event.wait(interval)
        else:
            time.sleep(interval)
    return True


def warm_up(insts: list[dict], procs: list, timeout: float, opener: Callable[..., object] | None = None,
            stop_event: threading.Event | None = None) -> bool:
    """Report "model loaded" separately from "listening".

    Citron answers /health as soon as its HTTP server is up and loads the model on the first request (13-14 s for
    the 35B on the test rig), so "ready" used to be printed before the model was in VRAM. One 1-token chat request
    per Citron instance loads it; a failed request means the instance is not ready. llama-server only answers
    /health 200 after loading, so it counts as loaded at once.

    Citron binds its GPU graph per sampling configuration - greedy vs sampled (top_k candidates), presence penalty
    (1.5 when reasoning is off, else 0) and repetition penalty (PromptCache#bind) - and rebuilds it, about as slowly
    as the first load (12-14 s for the 35B on the test rig), whenever a request's configuration differs from the
    previous request's. The warm-up sends no sampling fields, so it binds the instance's default configuration; a
    client that sends e.g. temperature 0 or reasoning_effort "off" pays one rebind on its first request."""
    import json
    import urllib.request
    opener = opener or util.urlopen   # loopback: never through an http_proxy
    start = time.time()
    for inst in insts:
        name = inst["name"]
        if inst.get("kind") != "citron":
            print(f"{name} model loaded (llama-server answers /health only after loading)")
            continue
        if stop_event is not None and stop_event.is_set():
            return False
        url = f"http://{inst.get('host', '127.0.0.1')}:{inst['port']}/v1/chat/completions"
        body = json.dumps({"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1, "stream": False})
        req = urllib.request.Request(url, data=body.encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        print(f"{name} warming up (loads the model)")
        try:
            with opener(req, timeout=max(5.0, timeout - (t0 - start))) as r:
                status = r.status
        except Exception as e:  # noqa: BLE001 - any failure means not loaded
            print(f"{name} warm-up request failed: {e}")
            return False
        if status != 200:
            print(f"{name} warm-up request returned HTTP {status}")
            return False
        for p in procs:
            if p.poll() is not None:
                print(f"a backend process exited with {p.returncode} during warm-up")
                return False
        print(f"{name} model loaded after {time.time() - t0:.0f} s (warm-up with default sampling; Citron rebinds "
              f"once if a client's sampling config differs)")
    return True


if __name__ == "__main__":
    raise SystemExit(main())
