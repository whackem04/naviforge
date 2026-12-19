"""Safe GPU tuning presets. Power caps <= the card default, performance level, nothing else.

There is deliberately NO voltage / undervolt / overclock code path in this toolbox.
By default every command is printed, not executed. --apply writes sysfs only when run as root.
Power caps are kept within the driver's [power1_cap_min, power1_cap_max] range (231-333 W on the reference rig's
RX 7900 XTs): the kernel refuses a cap outside it, so a lower request is raised to the minimum with a message.
--cap alone changes only the caps; a preset (--preset, or stock when neither is given) also sets the DPM level.
Leaving "manual" resets clock limits set in manual mode (pp_dpm_*), which restore cannot put back: it records only
the level and the cap.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import paths
from .doctor import gpus

PRESETS = {
    "stock": {"perf": "auto", "cap_frac": 1.0, "desc": "driver defaults (auto DPM, default power cap)"},
    "bench": {"perf": "high", "cap_frac": 1.0, "desc": "pinned DPM for reproducible benchmarks, default power cap"},
    "quiet": {"perf": "auto", "cap_frac": 0.85, "desc": "85% of default power cap (less heat/noise), stock voltage"},
}
FORBIDDEN = ("pp_od_clk_voltage", "vo ", "voltage", "undervolt", "vddgfx_offset")


class UnsafeTuning(ValueError):
    pass


def _watts(path: Path) -> float | None:
    try:
        return int(path.read_text().strip()) / 1e6
    except (OSError, ValueError):
        return None


def plan(preset: str | None, cards: list[dict], sysfs: str = "/sys", cap_watts: float | None = None,
         notes: list[str] | None = None, allow_unknown_live_cap: bool = False) -> list[tuple[str, str]]:
    """Planned (path, value) writes. notes (if given) gets one message per cap clamped to the driver's range or kept.

    preset None plans the caps only (cap_watts is then required): no performance-level writes.

    Caps only go down: the ceiling is the lower of the default cap and the card's live cap (power_cap_w). A target
    above the live cap leaves that card's cap alone (with a note) instead of raising it (on the test rig one card runs
    at 250 W under a 257 W default, so 'bench'/'stock' would have raised it).

    If a card's live cap cannot be read (power_cap_w missing), a raise cannot be ruled out, so that card's cap is
    left alone with a note unless allow_unknown_live_cap is true (--allow-unknown-live-cap); then the default cap is
    the only ceiling, as before."""
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"unknown preset {preset}")
    if preset is None and cap_watts is None:
        raise ValueError("nothing to plan: give a preset or a cap")
    p = PRESETS[preset] if preset is not None else None
    writes = []
    for c in cards:
        dev = Path(sysfs) / "class" / "drm" / c["card"] / "device"
        if p is not None:
            writes.append((str(dev / "power_dpm_force_performance_level"), p["perf"]))
        default = c.get("power_cap_default_w")
        if default:
            target = cap_watts if cap_watts is not None else default * p["cap_frac"]
            if target > default + 1e-6:
                raise UnsafeTuning(f"{c['card']}: power cap {target} W above default {default} W is not allowed")
            current = c.get("power_cap_w")
            hw = next(iter(sorted((dev / "hwmon").glob("hwmon*"))), None)
            if not current and not allow_unknown_live_cap:
                if notes is not None:
                    notes.append(f"{c['card']}: live power cap could not be read, so a new cap might raise it; "
                                 f"leaving the cap alone (--allow-unknown-live-cap sets it anyway, never above the default)")
                hw = None
            if current and float(int(target)) > current + 1e-6:
                if notes is not None:
                    notes.append(f"{c['card']}: power cap {target:g} W is above the live cap {current:g} W; "
                                 f"leaving it at {current:g} W (tbx tune never raises a cap)")
                hw = None
            if hw:
                lo, hi = _watts(hw / "power1_cap_min"), _watts(hw / "power1_cap_max")
                clamped = float(int(target))          # sysfs gets whole watts
                if lo is not None and clamped < lo:
                    clamped = lo
                if hi is not None and clamped > hi:
                    clamped = hi
                if current and clamped > current + 1e-6:   # clamped up to power1_cap_min above the live cap
                    if notes is not None:
                        notes.append(f"{c['card']}: power1_cap_min is above the live cap {current:g} W; leaving it")
                    continue
                if clamped != float(int(target)):
                    msg = (f"{c['card']}: power cap {target:g} W is outside the driver's range "
                           f"[{lo if lo is not None else '-'} , {hi if hi is not None else '-'}] W "
                           f"(power1_cap_min/max); using {clamped:g} W")
                    if notes is not None:
                        notes.append(msg)
                writes.append((str(hw / "power1_cap"), str(int(round(clamped * 1e6)))))
    for path, value in writes:
        check_write(path, value)
    return writes


def check_write(path: str, value: str) -> None:
    """Raise UnsafeTuning for any write outside the allow-list or touching voltage/overdrive."""
    low = (path + " " + value).lower()
    if any(f in low for f in FORBIDDEN):
        raise UnsafeTuning(f"refusing voltage/OD write: {path}")
    if not (path.endswith("power_dpm_force_performance_level") or path.endswith("power1_cap")):
        raise UnsafeTuning(f"refusing write outside the allow-list: {path}")


def validate_writes(writes: list[tuple[str, str]]) -> None:
    """Check every planned write before the first sysfs write: allow-list, and caps inside the driver's range."""
    for path, value in writes:
        check_write(path, value)
        if path.endswith("power1_cap"):
            try:
                cap = int(value)
            except ValueError:
                raise UnsafeTuning(f"{path}: {value!r} is not an integer microwatt value") from None
            hw = Path(path).parent
            lo, hi = _watts(hw / "power1_cap_min"), _watts(hw / "power1_cap_max")
            if lo is not None and cap < round(lo * 1e6):
                raise UnsafeTuning(f"{path}: {cap / 1e6:g} W is below power1_cap_min {lo:g} W; the kernel would refuse it")
            if hi is not None and cap > round(hi * 1e6):
                raise UnsafeTuning(f"{path}: {cap / 1e6:g} W is above power1_cap_max {hi:g} W; the kernel would refuse it")


def _read(path: str) -> str:
    return Path(path).read_text().strip()


def apply_writes(writes: list[tuple[str, str]], out: Callable[..., object] = print) -> list[str]:
    """Validate all writes, save the current values, write each and read it back. On a failed write or a readback
    mismatch, restore the saved values (rollback) and raise UnsafeTuning. Returns the log lines."""
    validate_writes(writes)
    before = [(path, _read(path)) for path, _ in writes]
    log: list[str] = []
    done: list[tuple[str, str]] = []
    problem = None
    for path, value in writes:
        try:
            Path(path).write_text(value)
            done.append((path, value))
            got = _read(path)
        except OSError as e:
            problem = f"write of {value} to {path} failed: {e}"
            break
        if got != str(value).strip():
            problem = f"readback mismatch at {path}: wrote {value}, read {got}"
            break
        log.append(f"wrote {value} -> {path} (read back {got})")
    if problem is None:
        for line in log:
            out(line)
        return log
    rollback = []
    for path, old in reversed(before):
        if path not in [d for d, _ in done]:
            continue
        try:
            Path(path).write_text(old)
            back = _read(path)
            rollback.append(f"{path} restored to {old}" if back == old else f"{path} rollback read back {back}, expected {old}")
        except OSError as e:
            rollback.append(f"{path} rollback failed: {e}")
    for line in log:
        out(line)
    raise UnsafeTuning(problem + "; rollback: " + ("; ".join(rollback) or "nothing had been written"))


def state_file(override: str | None = None) -> Path:
    """Where apply records the values it replaced ($TBX_TUNE_STATE, else {lab}/tune-saved.json)."""
    return Path(override or os.environ.get("TBX_TUNE_STATE") or paths.lab_dir() / "tune-saved.json")


PERF_LEVELS = ("auto", "low", "high", "manual", "profile_standard", "profile_min_sclk", "profile_min_mclk",
               "profile_peak")


def _state_path_ok(path: str, sysfs: str) -> bool:
    """Whether a recorded path is one of the two sysfs files tbx tune writes, under this sysfs root."""
    import re
    root = re.escape(str(Path(sysfs)))
    return re.fullmatch(root + r"/class/drm/card[0-9]+/device/(power_dpm_force_performance_level"
                        r"|hwmon/hwmon[0-9]+/power1_cap)", path) is not None


def load_state(state: Path) -> dict[str, str]:
    """Read the recorded values; a missing file is empty. A file that is not a JSON object of strings is refused."""
    import json
    if not state.is_file():
        return {}
    try:
        raw = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise UnsafeTuning(f"unreadable state file {state}: {e}") from None
    if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw.items()):
        raise UnsafeTuning(f"invalid state file {state}: expected a JSON object of path -> string value")
    return raw


def _write_state(state: Path, saved: dict) -> None:
    """Write the record atomically (temp file in the same directory, fsync, rename), mode 0600."""
    import json
    paths.private_dir(state.parent)
    tmp = state.with_name(f".{state.name}.{os.getpid()}.tmp")
    try:
        with paths.private_open(tmp, "w") as fh:
            json.dump(saved, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, state)
    finally:
        if tmp.exists():
            tmp.unlink()


def record_previous(writes: list[tuple[str, str]], state: Path) -> dict:
    """Save each written path's current value before the first apply changes it. An existing record is kept, so
    after several applies restore still goes back to the values from before the first one."""
    saved = load_state(state)
    for path, _ in writes:
        saved.setdefault(path, _read(path))
    _write_state(state, saved)
    return saved


def restore_plan(state: Path, sysfs: str = "/sys") -> list[tuple[str, str]]:
    """The writes that put back what apply replaced. Only the performance-level and power1_cap files of cards under
    sysfs are accepted, with the same allow-list and driver-range checks as apply; a power cap is never restored
    above the card's default cap, and is refused when that default cannot be read."""
    if not state.is_file():
        raise UnsafeTuning(f"nothing to restore: {state} does not exist (tbx tune apply records it)")
    writes = sorted(load_state(state).items())
    for path, value in writes:
        if not _state_path_ok(path, sysfs):
            raise UnsafeTuning(f"refusing to restore {path!r}: not a tbx tune file under {sysfs}/class/drm")
        if path.endswith("power_dpm_force_performance_level") and value not in PERF_LEVELS:
            raise UnsafeTuning(f"{path}: saved performance level {value!r} is not one of {', '.join(PERF_LEVELS)}")
    validate_writes(writes)
    for path, value in writes:
        if path.endswith("power1_cap"):
            default = _watts(Path(path).parent / "power1_cap_default")
            if default is None:
                raise UnsafeTuning(f"{path}: the card's default cap cannot be read, so a restore might exceed it")
            if int(value) > round(default * 1e6):
                raise UnsafeTuning(f"{path}: saved cap {int(value) / 1e6:g} W is above the default {default:g} W")
    return writes



DURATION_MIN_S = 10
DURATION_MAX_S = 24 * 3600
_DUR_RE = re.compile(r"^(?:(?P<h>\d+)h)?(?:(?P<m>\d+)m)?(?:(?P<s>\d+)s)?$", re.I)


def parse_duration(text: str) -> int:
    """Parse a positive duration string like '30m', '2h', '90s', '1h30m' into integer seconds in [10, 86400]."""
    raw = str(text).strip()
    m = _DUR_RE.fullmatch(raw) if raw else None
    if not m or not any(m.group(k) is not None for k in ("h", "m", "s")):
        raise argparse.ArgumentTypeError(f"invalid duration {text!r} (expected e.g. 90s, 30m, 2h, 1h30m)")
    secs = int(m.group("h") or 0) * 3600 + int(m.group("m") or 0) * 60 + int(m.group("s") or 0)
    if not DURATION_MIN_S <= secs <= DURATION_MAX_S:
        raise argparse.ArgumentTypeError(
            f"duration {text!r} ({secs}s) must be between {DURATION_MIN_S}s and {DURATION_MAX_S // 3600}h"
        )
    return secs


def timer_file(state: Path) -> Path:
    """Sibling 0600 JSON file recording any pending --for auto-restore timer."""
    return state.with_name(state.stem + ".timer.json")


def _has_systemd() -> bool:
    return bool(shutil.which("systemd-run")) and Path("/run/systemd/system").is_dir()


UNIT_RE = re.compile(r"naviforge-tune-restore-\d+")
HELPER_MARK = "naviforge-tune-restore-helper"


def _proc_starttime(pid: int) -> int | None:
    """Field 22 of /proc/<pid>/stat (start time in clock ticks since boot): with the pid it names one process."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        return int(raw[raw.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _is_our_helper(info: dict) -> bool:
    """Whether info's pid is still the helper that schedule_restore started: same start time, our marker on its
    command line. A bare pid from the timer file could name any process by now (the helper exited after a failed
    restore, the machine rebooted), and restore runs as root."""
    pid, start = info.get("pid"), info.get("starttime")
    if not isinstance(pid, int) or pid <= 1 or not isinstance(start, int):
        return False
    if _proc_starttime(pid) != start:
        return False
    try:
        return HELPER_MARK.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def cancel_scheduled_restore(state: Path, scheduled: bool = False) -> bool:
    """Cancel any pending auto-restore timer recorded alongside state; returns True if one existed.

    The timer file sits in the lab folder, which an unprivileged user may be able to write, while restore runs as
    root: only a unit named naviforge-tune-restore-N is ever stopped, and only a pid that is still our helper is
    signalled. scheduled=True is the timer's own restore: it only removes the file (stopping its own unit or
    killing its own parent would cut it short)."""
    tf = timer_file(state)
    if not tf.is_file():
        return False
    try:
        info = json.loads(tf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    info = info if isinstance(info, dict) else {}
    kind = info.get("kind")
    if scheduled:
        pass
    elif kind == "systemd" and isinstance(info.get("unit"), str) and UNIT_RE.fullmatch(info["unit"]) \
            and shutil.which("systemctl"):
        unit = info["unit"]
        subprocess.run(["systemctl", "stop", f"{unit}.timer", f"{unit}.service"],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    elif kind == "pid" and _is_our_helper(info):
        try:
            os.kill(info["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        tf.unlink()
    except OSError:
        pass
    return True


def schedule_restore(seconds: int, state: Path, sysfs: str, dry_run: bool = False,
                     use_systemd: bool | None = None) -> dict:
    """Schedule an automatic 'tbx tune restore' after seconds. Uses systemd-run when available, else a detached
    background sleep+restore process. Recorded in timer_file(state) so manual restore cancels it.

    The command must work without this process's environment: systemd starts the unit with a clean one in /, so
    ./tbx's PYTHONPATH (how a checkout finds naviforge without pip install) is passed explicitly, and the state
    and sysfs paths are made absolute. Without that the unit failed with "No module named naviforge" and the caps
    were never restored."""
    state = Path(os.path.abspath(state))
    sysfs = os.path.abspath(str(sysfs))
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    cmd = [sys.executable, "-m", "naviforge.tune", "restore", "--scheduled", "--sysfs", sysfs, "--state", str(state)]
    if dry_run:
        return {"kind": "dry_run", "seconds": seconds, "cmd": cmd}
    cancel_scheduled_restore(state)
    want_systemd = _has_systemd() if use_systemd is None else use_systemd
    if want_systemd:
        unit = f"naviforge-tune-restore-{os.getpid()}"
        r = subprocess.run(
            ["systemd-run", "--quiet", "--collect", "--unit", unit, f"--on-active={seconds}s",
             f"--setenv=PYTHONPATH={pkg_parent}", "--working-directory=/",
             "--description=tbx tune: restore power caps and DPM levels", "--", *cmd],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
        )
        if r.returncode == 0:
            info = {"kind": "systemd", "unit": unit, "seconds": seconds}
            _write_state(timer_file(state), info)
            return info
        print(f"note: systemd-run failed ({(r.stderr or '').strip()[:160]}); using a background helper instead")
    log = state.with_name(state.stem + ".timer.log")
    helper = ("import subprocess, sys, time; time.sleep(float(sys.argv[1])); "
              "subprocess.run(sys.argv[3:], check=False)")
    env = {**os.environ, "PYTHONPATH": pkg_parent + (os.pathsep + os.environ["PYTHONPATH"]
                                                     if os.environ.get("PYTHONPATH") else "")}
    with open(log, "ab") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-c", helper, str(seconds), HELPER_MARK, *cmd], cwd="/", env=env,
            start_new_session=True, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
        )
    info = {"kind": "pid", "pid": proc.pid, "starttime": _proc_starttime(proc.pid), "seconds": seconds,
            "log": str(log)}
    _write_state(timer_file(state), info)
    return info


def _cap_arg(text: str) -> float:
    """argparse type for --cap: a finite number of watts above 0 ("nan" ended in a traceback while planning)."""
    import math
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid power cap {text!r} (watts, e.g. 235)") from None
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"invalid power cap {text!r} (a number of watts above 0)")
    return v


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx tune."""
    ap = argparse.ArgumentParser(prog="tbx tune", description=__doc__)
    ap.add_argument("action", choices=["status", "plan", "apply", "restore"], nargs="?", default="status",
                    help="status (default), plan (print writes), apply (write as root; records the old values) "
                         "or restore (put back the values recorded by the first apply)")
    ap.add_argument("--preset", choices=sorted(PRESETS),
                    help="tuning preset: DPM level and power cap (default stock; with --cap alone the DPM level is "
                         "left as it is)")
    ap.add_argument("--cap", type=_cap_arg,
                    help="explicit power cap in W (must be <= default; raised to power1_cap_min if lower); without "
                         "--preset only the caps change")
    ap.add_argument("--allow-unknown-live-cap", action="store_true",
                    help="set the cap even when the card's current cap cannot be read (still never above the default)")
    ap.add_argument("--for", dest="duration", type=parse_duration,
                    help="auto-restore after duration (e.g. 30m, 2h, 90s; 10s..24h) on apply")
    ap.add_argument("--dry-run", action="store_true",
                    help="print planned writes (and auto-restore schedule) without modifying sysfs or state "
                         "(apply and restore)")
    ap.add_argument("--scheduled", action="store_true", help=argparse.SUPPRESS)   # set by the --for timer
    ap.add_argument("--sysfs", default="/sys", help="sysfs root (default /sys; tests use a fake tree)")
    ap.add_argument("--state", help="file for the recorded values (default $TBX_TUNE_STATE, else {lab}/tune-saved.json)")
    a = ap.parse_args(argv)
    cards = gpus(a.sysfs)
    if not cards:
        print(f"no AMD GPUs found under {a.sysfs}/class/drm (nothing to do)")
        return 1
    if a.action == "status":
        for c in cards:
            print(f"{c['card']}: perf={c['perf_level']} cap={c['power_cap_w']} W default={c['power_cap_default_w']} W busy={c['busy_pct']}%")
        for name, p in PRESETS.items():
            print(f"preset {name}: {p['desc']}")
        return 0
    if a.action == "restore":
        st = state_file(a.state)
        try:
            writes = restore_plan(st, a.sysfs)
        except UnsafeTuning as e:
            print(f"refusing: {e}")
            return 2
        if a.dry_run or os.geteuid() != 0:
            print("dry run: nothing restored" if a.dry_run else "not root: printing commands instead of restoring")
            for path, value in writes:
                print(f"echo {value} | sudo tee {path}")
            return 0
        try:
            apply_writes(writes)
        except UnsafeTuning as e:
            print(f"error: {e}")
            return 3
        st.unlink()
        if cancel_scheduled_restore(st, scheduled=a.scheduled) and not a.scheduled:
            print("cancelled pending auto-restore timer")
        print(f"restored {len(writes)} value(s) recorded in {st}")
        return 0
    notes: list[str] = []
    # --cap alone touches only the caps: a cap request switched cards in "manual" to the stock preset's "auto"
    # too, which resets manual clock limits that restore cannot bring back (it records only the level and the cap)
    preset = a.preset or (None if a.cap is not None else "stock")
    try:
        writes = plan(preset, cards, a.sysfs, a.cap, notes, allow_unknown_live_cap=a.allow_unknown_live_cap)
        validate_writes(writes)
    except UnsafeTuning as e:
        print(f"refusing: {e}")
        return 2
    if preset is not None:
        for c in cards:
            if c.get("perf_level") == "manual" and PRESETS[preset]["perf"] != "manual":
                notes.append(f"{c['card']}: DPM level manual -> {PRESETS[preset]['perf']}: clock limits set in manual "
                             "mode (pp_dpm_*) are reset, and tbx tune restore puts back only the level (use --cap "
                             "without --preset to change only the cap)")
    for n in notes:
        print("note: " + n)
    if not writes:   # e.g. --cap above every live cap (caps only go down): record nothing, schedule nothing
        print("nothing to change" + ("" if a.action == "plan" else "; no state recorded, no restore scheduled"))
        return 0
    if a.action == "plan" or a.dry_run or os.geteuid() != 0:
        if a.action == "apply" and not a.dry_run:
            print("not root: printing commands instead of applying")
        for path, value in writes:
            print(f"echo {value} | sudo tee {path}")
        if a.duration:
            print(f"dry-run: would schedule automatic 'tbx tune restore' in {a.duration}s")
        return 0
    st = state_file(a.state)
    try:
        record_previous(writes, st)
    except UnsafeTuning as e:
        print(f"refusing: {e}")
        return 2
    try:
        apply_writes(writes)
    except UnsafeTuning as e:
        print(f"error: {e}")
        return 3
    if a.duration:
        tinfo = schedule_restore(a.duration, st, a.sysfs)
        via = f"systemd unit {tinfo['unit']}" if tinfo["kind"] == "systemd" else f"background pid {tinfo['pid']}"
        print(f"auto-restore scheduled in {a.duration}s via {via}")
    print(f"previous values recorded in {st}; 'tbx tune restore' puts them back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
