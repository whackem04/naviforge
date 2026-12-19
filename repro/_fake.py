"""Shared stdlib helpers for the repro scripts: repo import path, a fake OpenAI backend, router start, verdict.

Every rNN script exits 1 when the bug reproduces, 0 when it is fixed, 2 when it cannot run here.
Point NF_REPO at a checkout to test it (default: the repo this folder lives in)."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(os.environ.get("NF_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO))
# the helpers only talk to loopback servers started here: never through an http_proxy from the environment
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def backend(reply, record=None):
    """Start a fake backend. reply(body) -> (status, bytes). record: list that collects request bodies."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if record is not None:
                record.append(body)
            status, out = reply(body)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


def chat_reply(msg: dict, finish: str = "stop"):
    return 200, json.dumps({"id": "x", "choices": [{"index": 0, "message": {"role": "assistant", **msg},
                                                    "finish_reason": finish}]}).encode()


def is_judge(body: dict) -> bool:
    m = body.get("messages") or []
    return bool(m) and "strict verifier" in (m[0].get("content") or "")


def router(router_cfg: dict, backends: list):
    from toolbox import router as R, router_http
    R.print = router_http.print = lambda *a, **k: None   # silence the access log (module-level name shadows the builtin)
    httpd = R.serve({"router": router_cfg, "backends": backends}, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}", httpd


def post(url: str, body, headers: dict | None = None, method: str = "POST"):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with _DIRECT.open(req, timeout=20) as r:
            return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


def verdict(bug: bool, detail: str):
    print(("BUG REPRODUCED: " if bug else "OK (fixed): ") + detail)
    sys.exit(1 if bug else 0)


def cannot_run(why: str):
    print("CANNOT RUN HERE: " + why)
    sys.exit(2)
