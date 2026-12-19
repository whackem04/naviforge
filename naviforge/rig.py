"""Optional rig profile: guards and routing extras for one specific machine (off unless asked for).

A rig file (TOML, e.g. configs/rigs/example.toml) has a [rig] table with the owner's operational limits:
time windows when GPU work is not allowed, production health endpoints that must stay up, and the
systemd unit of that production server. It may also carry [router.split] extras (extra_logic_patterns ...)
that are merged into any preset the router loads.

Enable with:  --rig FILE  (tbx serve / tbx router / bench/phase0-run.sh)  or  TBX_RIG=FILE
Guards run only with --rig-guards (or guards = true in the rig file). Public defaults: no rig, no guards.

python3 -m naviforge.rig shell FILE   prints shell assignments for bench/phase0-run.sh
"""
from __future__ import annotations

import os
import shlex
import sys
import tomllib
from datetime import datetime, time
from zoneinfo import ZoneInfo

DEFAULTS = {"name": "unnamed", "guards": False, "timezone": "UTC", "weekdays": [1, 2, 3, 4, 5],
            "gpu_block": None, "phase0_block": None, "watchdog": None, "prod_host": "127.0.0.1",
            "prod_required_ports": [], "prod_watch_ports": [], "prod_service": ""}


def load(path: str | None = None) -> dict | None:
    """Load a rig file (path, else $TBX_RIG); None when neither is given."""
    path = path or os.environ.get("TBX_RIG")
    if not path:
        return None
    with open(os.path.expanduser(path), "rb") as fh:
        data = tomllib.load(fh)
    rig = {**DEFAULTS, **(data.get("rig") or {})}
    if os.environ.get("TBX_PROD_HOST"):
        rig["prod_host"] = os.environ["TBX_PROD_HOST"]
    rig["router"] = data.get("router") or {}
    rig["path"] = path
    for key in ("gpu_block", "phase0_block"):
        if rig[key] is not None:
            if not isinstance(rig[key], list) or len(rig[key]) != 2:
                raise ValueError(f"rig.{key} must be [start, end] as HH:MM strings")
            start, end = (_t(x, f"rig.{key}") for x in rig[key])
            if start == end:
                raise ValueError(f"rig.{key}: start and end are both {rig[key][0]} (an empty or whole-day window is "
                                 "ambiguous; an end before the start means the window crosses midnight)")
    if rig.get("watchdog"):
        _t(rig["watchdog"], "rig.watchdog")
    try:
        ZoneInfo(str(rig["timezone"]))
    except (ValueError, KeyError) as e:
        raise ValueError(f"rig.timezone: unknown time zone {rig['timezone']!r}") from e
    wd = rig["weekdays"]
    if not isinstance(wd, list) or not all(isinstance(d, int) and not isinstance(d, bool) and 1 <= d <= 7 for d in wd):
        raise ValueError("rig.weekdays must be a list of ISO weekdays 1 (Mon) .. 7 (Sun)")
    return rig


def _t(s: str, what: str = "time") -> time:
    """HH:MM (00:00 .. 23:59), else ValueError naming the field: a bad value used to surface only when the guard ran."""
    import re
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(s))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError(f"{what}: {s!r} is not a HH:MM time")
    return time(int(m.group(1)), int(m.group(2)))


def window_contains(start: time, end: time, t: time, weekday: int, weekdays) -> bool:
    """Whether t on ISO weekday falls in [start, end) of a window that starts on one of weekdays.

    An end before the start crosses midnight: ["22:00", "06:00"] on Mon-Fri blocks Fri 23:00 and also Sat 03:00
    (Friday's window), but not Mon 03:00 (Sunday has none). Compared as start <= t < end, such a window never
    matched, so an overnight production schedule was never protected."""
    if start < end:
        return weekday in weekdays and start <= t < end
    previous = 7 if weekday == 1 else weekday - 1
    return (t >= start and weekday in weekdays) or (t < end and previous in weekdays)


def in_block(rig: dict, block: str = "gpu_block", when: datetime | None = None) -> tuple[bool, str]:
    """(True, reason) when the time falls in the rig's block on one of its weekdays."""
    rng = rig.get(block)
    if not rng:
        return False, f"no {block} configured"
    tz = ZoneInfo(rig.get("timezone", "UTC"))
    when = (when or datetime.now(tz)).astimezone(tz)
    start, end = _t(rng[0], f"rig.{block}"), _t(rng[1], f"rig.{block}")
    t = when.time()
    if window_contains(start, end, t, when.isoweekday(), rig.get("weekdays", [])):
        return True, f"{rig['name']} {block} {start:%H:%M}-{end:%H:%M} {when:%Z} (now {t:%H:%M})"
    return False, f"outside {block}"


def merge_router(cfg: dict, rig: dict | None) -> dict:
    """Merge the rig's [router.split] extras (extra_*_patterns lists are appended) into a preset config."""
    if not rig or not rig.get("router"):
        return cfg
    split_extra = (rig["router"].get("split") or {})
    split = cfg.setdefault("router", {}).setdefault("split", {})
    for k, v in split_extra.items():
        if k.startswith("extra_") and isinstance(v, list):
            split[k] = list(split.get(k, [])) + list(v)
        else:
            split.setdefault(k, v)
    return cfg


def shell_env(rig: dict) -> str:
    """A rig profile as shlex-quoted RIG_*=... lines for bench/phase0-run.sh."""
    def hm(s):
        return s.replace(":", "") if s else ""
    pb = rig.get("phase0_block") or rig.get("gpu_block") or ["", ""]
    vals = {"RIG_NAME": rig["name"], "RIG_TZ": rig["timezone"], "RIG_WEEKDAYS": " ".join(map(str, rig["weekdays"])),
            "RIG_BLOCK_START": hm(pb[0]), "RIG_BLOCK_END": hm(pb[1]), "RIG_WATCHDOG": hm(rig.get("watchdog") or ""),
            "RIG_PROD_HOST": rig["prod_host"], "RIG_PROD_PORTS": " ".join(map(str, rig["prod_required_ports"])),
            "RIG_WATCH_PORTS": " ".join(map(str, rig["prod_watch_ports"])), "RIG_PROD_SERVICE": rig["prod_service"]}
    return "\n".join(f"{k}={shlex.quote(str(v))}" for k, v in vals.items())


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for 'python -m naviforge.rig'."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] != "shell":
        print("usage: python3 -m naviforge.rig shell RIG.toml", file=sys.stderr)
        return 2
    print(shell_env(load(argv[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
