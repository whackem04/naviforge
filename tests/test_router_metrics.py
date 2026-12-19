"""Tests for the router's Prometheus /metrics endpoint."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from naviforge import router as R


class _StubBackend:
    def __init__(self, reply="42", completion_tokens=11):
        self.reply = reply
        self.completion_tokens = completion_tokens
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                body = json.dumps({
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": outer.reply},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": outer.completion_tokens,
                              "total_tokens": 5 + outer.completion_tokens
                              if type(outer.completion_tokens) is int else None},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.t = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.t.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class RouterMetricsTests(unittest.TestCase):
    def test_prometheus_metrics_endpoint_and_auth(self):
        b = _StubBackend(reply="42", completion_tokens=11)
        cfg = {
            "router": {"default_mode": "speed", "auth_token": "secret-tok-xyz"},
            "backends": [{"name": "gen0", "url": b.url, "role": "speed"}],
        }
        httpd = R.serve(cfg, "127.0.0.1", 0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5)
            self.assertEqual(ctx.exception.code, 401)

            hdrs = {"Authorization": "Bearer secret-tok-xyz", "Content-Type": "application/json"}
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"model": "tbx-speed", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)

            mreq = urllib.request.Request(
                f"http://127.0.0.1:{port}/metrics",
                headers={"Authorization": "Bearer secret-tok-xyz"},
            )
            with urllib.request.urlopen(mreq, timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("text/plain; version=0.0.4", r.headers.get("Content-Type", ""))
                body = r.read().decode("utf-8")
            self.assertNotIn("secret-tok-xyz", body)
            self.assertIn('naviforge_router_requests_total{route="direct",mode="speed",status="200"} 1', body)
            self.assertIn('naviforge_router_backend_inflight{backend="gen0"} 0', body)
            self.assertIn('naviforge_router_backend_requests_total{backend="gen0",status="200"} 1', body)
            self.assertIn('naviforge_router_request_duration_seconds_count{route="direct",mode="speed"} 1', body)
            self.assertIn('naviforge_router_completion_tokens_total{backend="gen0",route="direct"} 11', body)
        finally:
            httpd.shutdown()
            httpd.router.stop()
            httpd.server_close()
            b.close()

    def test_odd_usage_from_a_backend_never_breaks_the_reply(self):
        """int(usage["completion_tokens"]) ran after the completion succeeded: a backend reporting "n/a" (or null,
        or a list) turned a good answer into a dropped connection. Metrics are best effort."""
        for odd in ("n/a", [], {"x": 1}, -3, True):
            b = _StubBackend(reply="42", completion_tokens=odd)
            httpd = R.serve({"router": {"default_mode": "speed"},
                             "backends": [{"name": "gen0", "url": b.url, "role": "speed"}]}, "127.0.0.1", 0)
            t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                    data=json.dumps({"model": "tbx-speed", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200, odd)
                    self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "42")
                self.assertNotIn("naviforge_router_completion_tokens_total{", httpd.router.prometheus_metrics())
            finally:
                httpd.shutdown()
                httpd.router.stop()
                httpd.server_close()
                b.close()

    def test_prometheus_metrics_open_on_loopback_without_token(self):
        b = _StubBackend(reply="ok", completion_tokens=7)
        cfg = {
            "router": {"default_mode": "speed"},
            "backends": [{"name": "gen0", "url": b.url, "role": "speed"}],
        }
        httpd = R.serve(cfg, "127.0.0.1", 0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
                self.assertEqual(r.status, 200)
                body = r.read().decode("utf-8")
            self.assertIn("# TYPE naviforge_router_requests_total counter", body)
            self.assertIn('naviforge_router_backend_inflight{backend="gen0"} 0', body)
        finally:
            httpd.shutdown()
            httpd.router.stop()
            httpd.server_close()
            b.close()


if __name__ == "__main__":
    unittest.main()
