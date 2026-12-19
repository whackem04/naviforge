"""Junction-temperature abort guard for GPU benchmark runs (read-only sysfs; never writes caps, clocks or voltage).

bench/phase0-run.sh starts it next to its VRAM sampler. When a card's junction temperature stays at or above the
limit for sustain seconds, the guard writes the run's stop file (the same one the time watchdog uses, so no further
step starts) and sends SIGTERM to the PID of the running step. Caps are left alone: on RX 7900 XT cards the driver's
power1_cap_min leaves only a few watts of headroom below a typical cap, so stopping the load is the dependable
action.

It fails closed: if no listed card has a readable junction temperature at start, or a card's temperature stays
unreadable for --max-unreadable consecutive polls (default 5), it stops the run the same way and exits 1.
--allow-unreadable restores the old warn-only behaviour for rigs without a junction sensor.

  python3 -m naviforge.thermal --sysfs /sys --stop STOPFILE --pid-file PIDFILE [--limit 100] [--sustain 5] card0 card1
  python3 -m naviforge.thermal --check-limit --limit VALUE     # validate a limit only
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path


def junction_c(sysfs: str, card: str) -> float | None:
    """Junction (hotspot) temperature in C: the hwmon temp*_input labelled "junction", else temp2_input."""
    hwdir = Path(sysfs) / "class" / "drm" / card / "device" / "hwmon"
    for hw in sorted(hwdir.glob("hwmon*")):
        chosen = None
        for label in sorted(hw.glob("temp*_label")):
            try:
                if label.read_text().strip().lower() == "junction":
                    chosen = hw / label.name.replace("_label", "_input")
                    break
            except OSError:
                continue
        chosen = chosen or hw / "temp2_input"
        try:
            return int(chosen.read_text().strip()) / 1000.0
        except (OSError, ValueError):
            continue
    return None


def _stop_step(stop_file: str, pid_file: str, reason: str) -> None:
    Path(stop_file).write_text(reason + "\n")
    try:
        pid = Path(pid_file).read_text().strip()
    except OSError:
        return
    if pid.isdigit():
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass


def _write_peak(path: str | None, peak: dict[str, float]) -> None:
    if not path or not peak:
        return
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    payload = {"cards": {k: round(v, 2) for k, v in sorted(peak.items())},
               "peak_junction_c": round(max(peak.values()), 2)}
    try:
        tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def watch(sysfs: str, cards: list[str], stop_file: str, pid_file: str, limit_c: float = 100.0, sustain_s: float = 5.0,
          interval: float = 0.5, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
          max_checks: int | None = None, out: Callable[..., object] = print, allow_unreadable: bool = False,
          max_unreadable: int = 5, peak_out: str | None = None, samples_out: str | None = None) -> str | None:
    """Poll the cards; return the abort reason once a card stayed >= limit_c for sustain_s (None if max_checks ran
    out first). An unreadable temperature never counts as hot, but it fails closed: no readable card on the first
    poll, or one card unreadable for max_unreadable consecutive polls, stops the run too (unless allow_unreadable,
    which only warns)."""
    since: dict[str, float] = {}
    peak: dict[str, float] = {}
    misses: dict[str, int] = {}
    n = 0

    def abort(reason: str) -> str:
        _write_peak(peak_out, peak)
        out(reason, flush=True)
        _stop_step(stop_file, pid_file, reason)
        return reason
    samples_fh = None
    if samples_out:
        samples_fh = open(samples_out, "w", encoding="utf-8")
        samples_fh.write("ts," + ",".join(cards) + "\n")
        samples_fh.flush()
    try:
        while max_checks is None or n < max_checks:
            n += 1
            now = clock()
            readable = 0
            row_vals: list[str] = []
            peak_changed = False
            for c in cards:
                t = junction_c(sysfs, c)
                if t is None:
                    row_vals.append("")
                    since.pop(c, None)
                    misses[c] = misses.get(c, 0) + 1
                    if not allow_unreadable and n > 1 and misses[c] >= max_unreadable:
                        return abort(f"THERMAL ABORT: {c} junction temperature unreadable for {misses[c]} consecutive "
                                     "polls; failing closed, stopping the running step, no further steps")
                    continue
                row_vals.append(f"{t:.2f}")
                misses[c] = 0
                readable += 1
                if c not in peak or t > peak[c]:
                    peak[c] = t
                    peak_changed = True
                if t >= limit_c:
                    since.setdefault(c, now)
                    if now - since[c] >= sustain_s:
                        return abort(f"THERMAL ABORT: {c} junction {t:.0f} C >= {limit_c:g} C for {sustain_s:g} s; "
                                     "stopping the running step, no further steps")
                else:
                    since.pop(c, None)
            if peak_changed:
                _write_peak(peak_out, peak)
            if samples_fh is not None:
                samples_fh.write(f"{time.time():.2f}," + ",".join(row_vals) + "\n")
                samples_fh.flush()
            if n == 1 and not readable:
                if not allow_unreadable:
                    return abort(f"THERMAL ABORT: no junction temperature readable for {' '.join(cards)} under {sysfs}; "
                                 "refusing to run unguarded (--allow-unreadable, or TBX_ABORT_JUNCTION_C=off in the "
                                 "scripts, to override)")
                out(f"WARNING: thermal guard: no junction temperature readable for {' '.join(cards)} under {sysfs}; "
                    "it cannot stop a hot card", flush=True)
            sleep(interval)
        return None
    finally:
        _write_peak(peak_out, peak)
        if samples_fh is not None:
            samples_fh.close()


def parse_limit(text: str) -> float:
    """A junction limit in C: a finite number above 0 and at most 150 (argparse type)."""
    import math
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid junction limit {text!r} (a number in C, e.g. 100)") from None
    if not math.isfinite(v) or v <= 0 or v > 150:
        raise argparse.ArgumentTypeError(f"invalid junction limit {text!r} (must be > 0 and <= 150 C)")
    return v


def _bounded(what: str, lo: float, hi: float):
    """argparse type: a finite number in [lo, hi]. NaN or inf for --sustain meant the guard never aborted, and a
    negative --interval crashed it after the first poll (time.sleep), leaving the run unguarded either way."""
    def parse(text: str) -> float:
        import math
        try:
            v = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid {what} {text!r} (a number of seconds)") from None
        if not math.isfinite(v) or not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"invalid {what} {text!r} (must be between {lo:g} and {hi:g} s)")
        return v
    return parse


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (used by bench/phase0-run.sh and bench/ext_evals.sh)."""
    ap = argparse.ArgumentParser(prog="python3 -m naviforge.thermal", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards", nargs="*", help="sysfs card names (card0 card1 ...)")
    ap.add_argument("--sysfs", default="/sys", help="sysfs root (default /sys)")
    ap.add_argument("--stop", help="stop file to create on abort")
    ap.add_argument("--pid-file", help="file holding the PID to stop on abort")
    ap.add_argument("--limit", type=parse_limit, default=100.0, help="junction limit in C (default 100)")
    ap.add_argument("--sustain", type=_bounded("sustain", 0, 60), default=5.0, help="seconds at or above the limit before aborting (default 5)")
    ap.add_argument("--interval", type=_bounded("interval", 0.05, 5), default=0.5, help="poll interval in seconds (default 0.5)")
    ap.add_argument("--allow-unreadable", action="store_true",
                    help="only warn when temperatures cannot be read (default: fail closed and stop the run)")
    ap.add_argument("--max-unreadable", type=int, default=5,
                    help="consecutive unreadable polls of one card before failing closed (default 5)")
    ap.add_argument("--peak-out", help="optional JSON file to record per-card and overall peak junction C")
    ap.add_argument("--samples-out", help="optional CSV file to record timestamped per-card junction C samples")
    ap.add_argument("--check-limit", action="store_true",
                    help="only validate --limit (and --sustain/--interval) and exit (0 = valid); the scripts call "
                         "this before any GPU work")
    a = ap.parse_args(argv)
    if a.check_limit:
        return 0
    if not a.cards or not a.stop or not a.pid_file:
        ap.error("cards, --stop and --pid-file are required")
    if a.max_unreadable < 1:
        ap.error("--max-unreadable must be at least 1")
    def _on_term(_sig, _frame):
        raise SystemExit(0)
    if a.peak_out or a.samples_out:
        signal.signal(signal.SIGTERM, _on_term)
    reason = watch(a.sysfs, a.cards, a.stop, a.pid_file, a.limit, a.sustain, a.interval,
                   allow_unreadable=a.allow_unreadable, max_unreadable=a.max_unreadable,
                   peak_out=a.peak_out, samples_out=a.samples_out)
    return 1 if reason else 0


if __name__ == "__main__":
    sys.exit(main())
