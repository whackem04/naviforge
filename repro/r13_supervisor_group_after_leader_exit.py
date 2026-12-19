"""r13: Supervisor.stop cannot kill a child's process group once the group leader has exited.

stop() signals through _signal(), which looks the group up with os.getpgid(p.pid). Once the leader has exited and
been reaped, getpgid raises ProcessLookupError, so killpg never runs. A grandchild that ignores SIGTERM (a backend's
helper process, for example) then survives stop(), although the Supervisor docstring says stop() takes down each
child's whole group.

The test starts a leader in its own session that ignores SIGTERM? No: the leader exits on SIGTERM and leaves a
grandchild that ignores SIGTERM. The leader exits by itself right after starting the grandchild, and the test waits
until the leader has been reaped before calling stop(). Expected: the grandchild is gone after stop()."""
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from _fake import cannot_run, verdict

try:
    from toolbox.serve import Supervisor
except ImportError:
    cannot_run("toolbox.serve has no Supervisor (before 2ba2607)")

if not sys.platform.startswith("linux"):
    cannot_run("needs /proc")


def alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


with tempfile.TemporaryDirectory() as d:
    pidfile = Path(d) / "grandchild.pid"
    # leader: start a grandchild that ignores SIGTERM, record its pid, then exit
    leader = ("import os, subprocess, sys, time\n"
              "g = subprocess.Popen([sys.executable, '-c', "
              "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])\n"
              f"open({str(pidfile)!r}, 'w').write(str(g.pid))\n")
    sup = Supervisor(grace=2.0)
    p = sup.spawn("leader", [sys.executable, "-c", leader], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while not pidfile.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not pidfile.exists():
        sup.stop()
        cannot_run("leader did not start its grandchild")
    gpid = int(pidfile.read_text())
    p.wait(10)                              # leader reaped before stop(), as when a backend died on its own
    grandchild_before = alive(gpid)
    sup.stop()
    time.sleep(0.5)
    survived = alive(gpid)
    try:
        os.kill(gpid, signal.SIGKILL)
    except ProcessLookupError:
        pass

verdict(survived or not grandchild_before,
        f"leader reaped before stop; grandchild ignoring SIGTERM alive before stop: {grandchild_before}, "
        f"after stop: {survived}")
