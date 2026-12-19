"""r08: a SIGTERM/SIGINT that arrives while `tbx serve --run` is starting a backend orphans that backend.

serve.main installs handlers that call stop() and then sys.exit(). stop() only signals the processes already in
`procs`. Python runs the handler at the next safe point; if that is inside subprocess.Popen (it reads the exec
status pipe after fork) or before `procs.append(...)`, the handler's SystemExit leaves the just-started backend
out of `procs`: nothing stops it, and on a GPU rig it keeps its VRAM after tbx serve has exited.

To hit the window deterministically, the Popen wrapper below starts a harmless `sleep 30`, then sends SIGTERM to
this process and sleeps briefly (PEP 475: the handler runs during that sleep), i.e. before Popen returns.
Expected: after serve.main exits, no child it started is still running."""
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from _fake import verdict
from toolbox import serve

started: list = []
real_popen = subprocess.Popen


def popen_hit_by_signal(cmd, **kw):
    p = real_popen(["sleep", "30"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    started.append(p)
    os.kill(os.getpid(), signal.SIGTERM)   # the user's Ctrl-C / systemd stop lands while the child is starting
    time.sleep(0.2)                        # handler runs here, before Popen "returns" to serve.main
    return p


with tempfile.TemporaryDirectory() as lab:
    preset = Path(lab) / "p.toml"
    preset.write_text('name = "t"\n[[instances]]\nname = "x"\nkind = "llama.cpp"\nport = 18081\nmodel = "m.gguf"\n'
                      'bin = "/bin/sleep"\n[router]\nlisten = "127.0.0.1:18099"\n'
                      '[[backends]]\nname = "x"\nurl = "http://127.0.0.1:18081"\n')
    serve.subprocess.Popen = popen_hit_by_signal
    try:
        serve.main([str(preset), "--lab", lab, "--run"])
    except SystemExit as e:
        print(f"serve.main exited ({e.code}) after the signal")
    finally:
        serve.subprocess.Popen = real_popen
    time.sleep(0.5)
    orphans = [p.pid for p in started if p.poll() is None]
    for p in started:
        if p.poll() is None:
            p.kill()
            p.wait()
verdict(bool(orphans), f"{len(started)} backend started, still running after tbx serve exited: {orphans or 'none'}")
