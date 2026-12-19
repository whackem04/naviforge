"""r33: while one worker rechecked a dead memory scope, another could run its candidate with no cgroup.

The trader eval grades with --workers 2 by default, and the router runs code from several threads. After a wrapped
run failed, cgroup_recheck() cleared the cached mode and then probed. A second worker that built its command
during that probe found no cached mode, probed the dead scope itself, saw no scope and no 'lost' flag yet, and ran
its candidate without the cgroup, though a lost scope is meant to fail closed. Expected: probes, rechecks and
wrap decisions are serialized, so the second worker waits and then gets the setup error."""
import subprocess
import sys
import threading
from unittest import mock

from _fake import REPO, verdict

sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

sb = L._sandbox()
sb._CGROUP.clear()
sb._CGROUP["mode"] = "user"                     # the scope worked earlier in this run
entered, gate, out = threading.Event(), threading.Event(), {}


def dead_scope(argv, **kw):                     # the scope is gone now: every probe fails
    if threading.current_thread().name == "recheck":
        entered.set()
        gate.wait(5)                            # keep A's probe in flight (a real one takes ~0.1 s)
    return subprocess.CompletedProcess(argv, 1, "", "")


def worker_b():
    try:
        argv, _ = L._cgroup(["python3", "-c", "pass"], {})
        out["b"] = "wrapped" if sb.is_cgroup_wrapped(argv) else "UNWRAPPED (no cgroup)"
    except L.GraderSetupError:
        out["b"] = "setup error"


class Controllers:                              # pretend cgroup v2 is mounted, so the real probe code runs
    def __init__(self, *a):
        pass

    def is_file(self):
        return True


with mock.patch.dict("os.environ", {sb.CGROUP_ENV: "auto"}), \
        mock.patch.object(sb.shutil, "which", return_value="/usr/bin/systemd-run"), \
        mock.patch.object(sb, "Path", Controllers), mock.patch.object(sb.subprocess, "run", dead_scope):
    a = threading.Thread(target=sb.cgroup_recheck, name="recheck")
    a.start()
    entered.wait(5)
    b = threading.Thread(target=worker_b)
    b.start()
    b.join(0.5)
    gate.set()
    a.join(5)
    b.join(5)
verdict(out.get("b") == "UNWRAPPED (no cgroup)",
        f"scope lost; worker B built its command during worker A's recheck: {out.get('b')}")
