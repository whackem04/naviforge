"""r12: SIGHUP kills `tbx serve --run` but leaves its backends running (regression from 2ba2607).

2ba2607 starts every child in its own session (start_new_session=True), so a hangup of the terminal or SSH session
no longer reaches the backends, and tbx serve installs handlers only for SIGTERM and SIGINT. The default SIGHUP
action ends tbx serve without running its cleanup, so the backends keep running (and keep their VRAM and ports).
Before 2ba2607 the backends shared tbx serve's session and process group and got the hangup themselves.

The test gives tbx serve a pseudo-terminal as its controlling terminal, waits until the backend is running, then
closes the terminal master, which makes the kernel hang up the foreground process group, as a closed terminal does.
Expected: after tbx serve is gone, the backend it started is gone too."""
import os
import pty
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from _fake import REPO, cannot_run, verdict

if not sys.platform.startswith("linux"):
    cannot_run("needs Linux pseudo-terminals and hangup semantics")


def alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def children_of(pid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        if ppid == pid:
            out.append(int(d.name))
    return out


def descendants(pid: int) -> list[int]:
    out = []
    for k in children_of(pid):
        if alive(k):
            out.append(k)
        out += descendants(k)
    return out


def cmdline(pid: int) -> bytes:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return b""


with tempfile.TemporaryDirectory() as lab:
    fake = Path(lab) / "fake-backend"      # stands in for llama-server: ignores its arguments and stays up
    fake.write_text("#!/bin/sh\nexec sleep 300\n")
    fake.chmod(0o755)
    preset = Path(lab) / "p.toml"
    preset.write_text('name = "t"\n[[instances]]\nname = "x"\nkind = "llama.cpp"\nport = 18081\nmodel = "m.gguf"\n'
                      f'bin = "{fake}"\n[router]\nlisten = "127.0.0.1:18099"\n'
                      '[[backends]]\nname = "x"\nurl = "http://127.0.0.1:18081"\n')
    master, slave = pty.openpty()
    env = {**os.environ, "PYTHONPATH": str(REPO)}

    def controlling_tty():
        os.setsid()
        import fcntl
        import termios
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    serve = subprocess.Popen([sys.executable, "-m", "toolbox.cli", "serve", str(preset), "--lab", lab, "--run"],
                             stdin=slave, stdout=slave, stderr=slave, env=env, cwd=str(REPO),
                             preexec_fn=controlling_tty)
    os.close(slave)
    kids: list[int] = []
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        kids = descendants(serve.pid)
        if any(b"sleep" in cmdline(k) for k in kids):
            break
        if serve.poll() is not None:
            break
        time.sleep(0.2)
    if not any(b"sleep" in cmdline(k) for k in kids):
        os.close(master)
        serve.kill()
        serve.wait()
        cannot_run("tbx serve did not start its backend")
    os.close(master)                      # terminal gone: SIGHUP to the foreground process group
    deadline = time.monotonic() + 10
    while serve.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    serve_gone = serve.poll() is not None
    time.sleep(1.5)                       # give a clean stop time to finish
    orphans = [k for k in kids if alive(k)]
    for k in descendants(1) + kids:
        if k in kids or b"sleep" in cmdline(k) and b"300" in cmdline(k):
            try:
                os.kill(k, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if serve.poll() is None:
        serve.kill()
    serve.wait()

verdict(bool(orphans) or not serve_gone,
        f"tbx serve exited after the hangup: {serve_gone}; backend processes still running afterwards: {orphans or 'none'}")
