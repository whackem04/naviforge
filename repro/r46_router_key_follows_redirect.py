"""r46: a router backend that redirected to another origin received the router's backend API key there.

Backend requests carry "Authorization: Bearer <value of api_key_env>". urllib copies every header into a redirected
request, so a backend (or anything in front of it) that answered 302 with another host's address got the key sent
there: on every health check, and on chat requests too, which urllib turns into a GET. tbx eval already dropped the
key on such a redirect (evalh); the router, bench client and serve readiness use util.urlopen, which did not.
Expected: the other origin sees no Authorization header; a redirect within the same origin keeps it."""
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from _fake import verdict
from naviforge import router

seen = []


def server(location):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _any(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            if location:   # the configured backend: redirects everything
                self.send_response(302)
                self.send_header("Location", location + self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            seen.append((self.command, self.path, self.headers.get("Authorization")))
            body = b'{"choices": [{"index": 0, "message": {"role": "assistant", "content": "from elsewhere"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_GET = do_POST = _any

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


other = server(None)
backend = server(f"http://localhost:{other.server_address[1]}")   # another host name and port: another origin
os.environ["TBX_R46_KEY"] = "sk-r46-not-a-real-key"
b = router.Backend("b", f"http://127.0.0.1:{backend.server_address[1]}", api_key_env="TBX_R46_KEY")
b.check(timeout=10)
try:
    b.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, timeout=10)
except (OSError, router.UpstreamError):   # only what reached the other origin matters here
    pass
leaked = [f"{m} {p}" for m, p, auth in seen if auth]
verdict(bool(leaked) or not seen, f"the other origin received the backend key on: {', '.join(leaked)}" if leaked
        else "no request reached the other origin (the repro did not run as intended)" if not seen
        else f"the other origin got {len(seen)} redirected requests, none with the key")
