"""tbx: one entry point for the RX 7900 XT toolbox."""
from __future__ import annotations

import sys

from . import __version__

COMMANDS = {
    "doctor": ("naviforge.doctor", "read-only hardware/driver/tool checks"),
    "install": ("naviforge.install", "install drivers/deps (dry-run by default)"),
    "build": ("naviforge.build", "build pinned backends (dry-run by default)"),
    "fit": ("naviforge.fit", "VRAM/RAM fit calculator for 1x/2x cards"),
    "serve": ("naviforge.serve", "launch backends + router from a preset"),
    "router": ("naviforge.router", "run only the OpenAI-compatible router"),
    "bench": ("naviforge.bench", "speed benchmarks (http, phase0, table)"),
    "eval": ("naviforge.evalh", "accuracy evals (fetch, run)"),
    "tune": ("naviforge.tune", "safe tuning presets (no undervolt)"),
    "try": ("naviforge.trycmd", "plug-and-play: fetch/inspect a model, pick backend, fit, bench, scorecard"),
    "compare": ("naviforge.trycmd", "show the local scorecard leaderboard"),
}


def usage() -> str:
    """Print the tbx command list."""
    lines = [f"tbx {__version__} - RX 7900 XT toolbox", "", "usage: tbx <command> [options]", ""]
    lines += [f"  {k:8} {v[1]}" for k, v in COMMANDS.items()]
    return "\n".join(lines)


def debug_enabled() -> bool:
    """TBX_DEBUG=1/true/yes/on shows tracebacks for user errors; unset, empty, 0, false, no or off does not."""
    import os
    return os.environ.get("TBX_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def main(argv: list[str] | None = None) -> int:
    """Dispatch 'tbx <command>' to the command module."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    if argv[0] in ("-V", "--version"):
        print(__version__)
        return 0
    cmd = argv.pop(0)
    if cmd not in COMMANDS:
        print(f"unknown command {cmd}\n\n{usage()}", file=sys.stderr)
        return 2
    import importlib
    if cmd == "compare":   # same module as try; it dispatches on a leading "compare"
        argv = ["compare", *argv]
    mod = importlib.import_module(COMMANDS[cmd][0])
    import tomllib
    try:
        return int(mod.main(argv) or 0)
    except (FileNotFoundError, IsADirectoryError, PermissionError, tomllib.TOMLDecodeError) as e:
        # user mistakes (missing preset or suite file, bad TOML): one line, not a traceback
        if debug_enabled():
            raise
        msg = e
        name = getattr(e, "filename", None)
        where = f" ({name})" if name and str(name) not in str(msg) else ""
        print(f"tbx {cmd}: error: {msg}{where}  (TBX_DEBUG=1 shows the traceback)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
