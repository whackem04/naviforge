"""r38: with http_proxy set, tbx router sent its backend health checks and every prompt to the proxy.

Python's urllib takes http_proxy from the environment and skips it only for hosts in no_proxy; nothing in the
toolbox turned that off for its own loopback servers. With http_proxy exported (common behind a corporate proxy)
and no no_proxy entry for 127.0.0.1, a proxy on another machine cannot reach this machine's loopback, so every
backend looked down and every request was a 503; a proxy on this machine (or one that forwards) received every
prompt. This runs `tbx router` in a child with http_proxy pointing at a recording server that behaves like a
working proxy, sends one prompt, and checks what the recorder saw. Expected: nothing."""
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

from _fake import REPO, backend, chat_reply, verdict

seen = []
proxy_url, _ = backend(lambda body: (seen.append(body) or chat_reply({"content": "answered by the proxy"})))
back_url, _ = backend(lambda body: chat_reply({"content": "answered by the backend"}))
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()
cfg = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
cfg.write(f'[router]\nlisten = "127.0.0.1:{port}"\n[[backends]]\nname = "a"\nurl = "{back_url}"\n')
cfg.close()
env = {k: v for k, v in os.environ.items()
       if k.lower() not in ("no_proxy", "http_proxy", "https_proxy", "all_proxy") and k != "TBX_ROUTER_TOKEN"}
env.update(http_proxy=proxy_url, PYTHONPATH=str(REPO))
child = subprocess.Popen([sys.executable, "-m", "naviforge.cli", "router", "--config", cfg.name], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    time.sleep(0.3)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)   # this script's own request: no proxy either
    c.request("POST", "/v1/chat/completions", headers={"Content-Type": "application/json"},
              body=json.dumps({"model": "tbx-speed", "messages": [{"role": "user", "content": "PRIVATE PROMPT"}]}))
    r = c.getresponse()
    status, text = r.status, r.read().decode()
    c.close()
finally:
    child.terminate()
    child.wait(timeout=10)
    os.unlink(cfg.name)
via_proxy = [b for b in seen if "PRIVATE PROMPT" in str(b)]
verdict(bool(via_proxy) or "answered by the backend" not in text,
        f"prompt sent through http_proxy; client got HTTP {status}: {text[:80]}" if via_proxy else
        f"client got HTTP {status} from the backend directly; the proxy saw no prompt" if "answered by the backend" in text
        else f"client got HTTP {status}: {text[:120]}")
