"""r44: tbx serve --run on a port another server already owned reported that server as its own backend.

wait_ready() only reads /health on the instance port. With the port taken (a second tbx serve, say), the other
server answered: tbx serve printed "x listening" and "x model loaded", sent its warm-up there (Citron instances),
started the router, and only then saw its own backend exit with "address already in use" (exit 6). Here a recording
server owns the instance port and the fake backend fails to bind after 1 s. Expected: tbx serve refuses before it
starts anything, naming the port, and sends nothing to the other server."""
import json
import os
import socket
import subprocess
import sys
import tempfile

from _fake import REPO, backend, verdict

seen = []
u, _ = backend(lambda body: (seen.append(body) or {"choices": [{"index": 0, "message": {"content": "x"}}]}))
port = int(u.rsplit(":", 1)[1])
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    rport = s.getsockname()[1]
with tempfile.TemporaryDirectory() as lab:
    fake = os.path.join(lab, "fake-server")
    with open(fake, "w") as fh:
        fh.write("#!/bin/sh\nsleep 1\necho 'bind: address already in use' >&2\nexit 1\n")
    os.chmod(fake, 0o755)
    preset = os.path.join(lab, "p.toml")
    with open(preset, "w") as fh:
        fh.write(f'name = "t"\nallowed_ports = [1024, 65535]\n[[instances]]\nname = "x"\nkind = "llama.cpp"\n'
                 f'port = {port}\nmodel = "m.gguf"\nbin = "{fake}"\n[router]\nlisten = "127.0.0.1:{rport}"\n'
                 f'[[backends]]\nname = "x"\nurl = "{u}"\n')
    r = subprocess.run([sys.executable, "-m", "naviforge.cli", "serve", preset, "--lab", lab, "--run",
                        "--ready-timeout", "20"], capture_output=True, text=True, timeout=90,
                       env={**os.environ, "PYTHONPATH": str(REPO)}, cwd=lab)
out = r.stdout + r.stderr
claimed = "listening" in out
verdict(r.returncode != 2 or claimed,
        f"exit {r.returncode}; " + ("printed 'x listening' for the other server; " if claimed else "")
        + f"{len(seen)} warm-up request(s) reached it" if (r.returncode != 2 or claimed)
        else f"refused before starting anything: {out.strip().splitlines()[-1][:110]}"
        + ("" if not seen else f" (but {len(seen)} request(s) reached the other server: {json.dumps(seen)[:60]})"))
