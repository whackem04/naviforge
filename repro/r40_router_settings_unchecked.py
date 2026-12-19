"""r40: the router accepted settings that broke it, and a taken listen port ended in a traceback.

Router.__init__ read its numbers with float()/int() and no range check, so a mistake showed up only per request:
health_interval = 0 polled the backends' /health about 1,200 times a second (2,372 calls in 2 s against a stub),
read_timeout = -1 dropped every connection ("Timeout value out of range" from socket.settimeout), read_timeout = 0
made every POST a 408 and max_body_bytes = 0 every POST a 413. `tbx router` on a port another router or tbx serve
already holds printed a full traceback ending in "OSError: [Errno 98] Address already in use". Expected: each bad
value is refused when the router starts, naming the setting; a taken port is a one-line error."""
import contextlib
import io
import os
import socket
import tempfile

from _fake import verdict
from naviforge import router as R

accepted = []
for key, val in (("health_interval", 0), ("read_timeout", -1), ("read_timeout", 0), ("max_body_bytes", 0),
                 ("mode_deadline", float("nan"))):
    try:
        R.Router({"router": {key: val}, "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]}).stop()
        accepted.append(f"{key} = {val}")
    except ValueError:
        pass
s = socket.socket()
s.bind(("127.0.0.1", 0))
s.listen()
port = s.getsockname()[1]
fd, cfg = tempfile.mkstemp(suffix=".toml")
with os.fdopen(fd, "w") as fh:
    fh.write(f'[router]\nlisten = "127.0.0.1:{port}"\n[[backends]]\nname = "a"\nurl = "http://127.0.0.1:9"\n')
busy = None
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        R.main(["--config", cfg])
except SystemExit as e:
    busy = str(e.code)
except OSError as e:
    busy = f"traceback: {type(e).__name__}: {e}"
finally:
    s.close()
    os.unlink(cfg)
bad_port = busy is None or not busy.startswith("error: cannot listen on")
verdict(bool(accepted) or bad_port,
        "; ".join(([f"accepted at startup: {', '.join(accepted)}"] if accepted else [])
                  + ([f"taken port: {busy}"] if bad_port else []))
        if accepted or bad_port else "bad settings refused at startup; a taken port is 'error: cannot listen on ...'")
