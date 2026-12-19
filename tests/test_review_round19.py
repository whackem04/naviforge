"""Final review: tbx serve refuses a taken port, a tune plan with nothing to change says so, the bench eval
scripts count failed requests, a router backend's key does not follow a redirect to another origin, and the router
helpers that replaced copied code behave as the copies did."""
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from naviforge import router, serve, tune, util
from naviforge.util import REPO_ROOT
from tests.helpers import fake_sysfs, serve_in_thread


def recording_server(seen):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _any(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            seen.append((self.command, self.path, body))
            prompt = body.decode(errors="replace")
            text = "The answer is 4." if "2+2" in prompt else "The answer is 6." if "3+3" in prompt else "ok"
            out = b"{}" if self.command == "GET" else json.dumps(
                {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        do_GET = do_POST = _any

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServePortsInUse(unittest.TestCase):
    """A port that already answers is refused before any backend starts (it used to answer for them)."""

    def setUp(self):
        self.seen = []
        self.other = recording_server(self.seen)          # another server already on the instance port
        self.addCleanup(self.other.server_close)
        self.addCleanup(self.other.shutdown)
        self.lab = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.lab, ignore_errors=True)
        self.marker = Path(self.lab) / "backend-started"
        fake = Path(self.lab) / "fake-server"
        fake.write_text(f"#!/bin/sh\ntouch '{self.marker}'\nsleep 1\nexit 1\n")
        fake.chmod(0o755)
        self.port, self.rport = self.other.server_address[1], closed_port()
        self.preset = Path(self.lab) / "p.toml"
        self.preset.write_text(
            f'name = "t"\nallowed_ports = [1024, 65535]\n[[instances]]\nname = "x"\nkind = "llama.cpp"\n'
            f'port = {self.port}\nmodel = "m.gguf"\nbin = "{fake}"\n[router]\nlisten = "127.0.0.1:{self.rport}"\n'
            f'[[backends]]\nname = "x"\nurl = "http://127.0.0.1:{self.port}"\n')

    def test_ports_in_use(self):
        p = serve.load(str(self.preset))
        busy = serve.ports_in_use(p)
        self.assertEqual(len(busy), 1, busy)
        self.assertIn(f"x: port {self.port} is already in use", busy[0])
        p["instances"][0]["port"] = closed_port()
        self.assertEqual(serve.ports_in_use(p), [])

    def test_run_refuses_before_starting_anything(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = serve.main([str(self.preset), "--lab", self.lab, "--run", "--ready-timeout", "20"])
        out = buf.getvalue()
        self.assertEqual(rc, 2, out)
        self.assertIn(f"error: x: port {self.port} is already in use", out)
        self.assertNotIn("listening", out)
        self.assertFalse(self.marker.exists(), "the backend was started")
        self.assertEqual(self.seen, [], "tbx serve talked to the server already on that port")


class TuneNothingToChange(unittest.TestCase):
    def setUp(self):
        self.s = fake_sysfs()   # live caps 250 W, default 257 W
        self.addCleanup(shutil.rmtree, self.s, ignore_errors=True)

    def run_tune(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = tune.main([*args, "--sysfs", self.s])
        return rc, buf.getvalue()

    def test_cap_above_every_live_cap(self):
        with tempfile.TemporaryDirectory() as d:
            st = Path(d) / "state.json"
            rc, out = self.run_tune("apply", "--cap", "255", "--state", str(st))
            self.assertEqual(rc, 0, out)
            self.assertIn("nothing to change; no state recorded, no restore scheduled", out)
            self.assertFalse(st.exists())
        rc, out = self.run_tune("apply", "--cap", "255", "--for", "30s", "--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("would schedule", out)
        rc, out = self.run_tune("plan", "--cap", "240")   # something to change: unchanged behaviour
        self.assertNotIn("nothing to change", out)
        self.assertEqual(out.count("power1_cap"), 2)


class EvalScriptsCountFailedRequests(unittest.TestCase):
    """A request that fails counts as a wrong answer; the scripts now say so and exit 3, as tbx eval run does."""

    def run_script(self, script, url, suite):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "q.jsonl"
            data.write_text('{"id": "a", "prompt": "What is 2+2?", "answer": "4"}\n'
                            '{"id": "b", "prompt": "What is 3+3?", "answer": "6"}\n')
            out = Path(d) / "out.json"
            r = subprocess.run([sys.executable, str(REPO_ROOT / "bench" / script), "run", url, suite, str(data),
                                "speed", str(out)], capture_output=True, text=True, timeout=120)
            return r, json.loads(out.read_text())

    def test_dead_router(self):
        url = f"http://127.0.0.1:{closed_port()}"
        for script, suite in (("eval_modes.py", "gsm8k"), ("eval_hard.py", "gsmhard")):
            r, res = self.run_script(script, url, suite)
            self.assertEqual(r.returncode, 3, (script, r.stdout, r.stderr))
            self.assertEqual(res["errors"], 2, script)
            self.assertIn("2 of 2 requests failed", r.stderr)
            self.assertIn("(first: URLError(", r.stderr)   # the same warning as tbx eval run, with the first error
            self.assertTrue(all("error" in it for it in res["items"]), (script, res["items"]))   # speed mode dropped it

    def test_working_router_still_exits_0(self):
        srv = recording_server([])
        try:
            for script, suite in (("eval_modes.py", "gsm8k"), ("eval_hard.py", "gsmhard")):
                r, res = self.run_script(script, f"http://127.0.0.1:{srv.server_address[1]}", suite)
                self.assertEqual(r.returncode, 0, (script, r.stdout, r.stderr))
                self.assertEqual((res["errors"], res["correct"]), (0, 2), script)
        finally:
            srv.shutdown()
            srv.server_close()


def redirecting_server(target, seen):
    """Answers a request under /go/ with a 302 to target(path); records any other request with the Authorization
    header it carried, and answers it with a chat completion."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _any(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            if self.path.startswith("/go/"):
                self.send_response(302)
                self.send_header("Location", target(self.path))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            seen.append((self.command, self.path, self.headers.get("Authorization")))
            out = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "elsewhere"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        do_GET = do_POST = _any

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv


class RouterKeyOnRedirect(unittest.TestCase):
    """A router backend that redirects to another origin no longer hands that origin the api_key_env key."""

    def setUp(self):
        env = mock.patch.dict(os.environ, {"TBX_R19_KEY": "sk-test-7f3a"})
        env.start()
        self.addCleanup(env.stop)

    def server(self, target, seen):
        srv = redirecting_server(target, seen)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv

    def backend(self, srv):
        return router.Backend("b", f"http://127.0.0.1:{srv.server_address[1]}/go", api_key_env="TBX_R19_KEY")

    def test_health_check_and_chat_request(self):
        seen = []
        other = self.server(lambda p: p, seen)
        port = other.server_address[1]
        b = self.backend(self.server(lambda p: f"http://localhost:{port}{p[3:]}", []))   # another host and port
        self.assertTrue(b.check(timeout=5))
        b.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, timeout=5)
        self.assertEqual(seen, [("GET", "/health", None), ("GET", "/v1/chat/completions", None)])

    def test_same_origin_redirect_keeps_the_key(self):
        seen = []
        b = self.backend(self.server(lambda p: p[3:], seen))   # a relative Location: same scheme, host and port
        self.assertTrue(b.check(timeout=5))
        self.assertEqual(seen, [("GET", "/health", "Bearer sk-test-7f3a")])

    def test_keyed_requests_to_other_hosts_use_the_safe_opener(self):
        keyed = urllib.request.Request("https://api.example.invalid/v1/models", headers={"Authorization": "Bearer k"})
        plain = urllib.request.Request("https://api.example.invalid/v1/models")
        with mock.patch.object(util._KEYED, "open", return_value="keyed") as ko, \
                mock.patch.object(urllib.request, "urlopen", return_value="env") as uo:
            self.assertEqual(util.urlopen(keyed, timeout=3), "keyed")
            self.assertEqual(util.urlopen(plain, timeout=3), "env")   # no key: urllib's own opener, as before
        ko.assert_called_once()
        uo.assert_called_once()

    def test_redirect_rules(self):
        def follow(dst):
            req = urllib.request.Request("http://127.0.0.1:1/a", headers={"Authorization": "Bearer k"})
            return util.SafeRedirects().redirect_request(req, None, 302, "Found", {}, dst)
        self.assertTrue(follow("http://127.0.0.1:1/b").has_header("Authorization"))
        for dst in ("http://localhost:1/b", "http://127.0.0.1:2/b", "https://127.0.0.1:1/b"):
            self.assertFalse(follow(dst).has_header("Authorization"), dst)
        with self.assertRaises(urllib.error.URLError):
            follow("ftp://127.0.0.1/b")


class RouterHelpers(unittest.TestCase):
    """The helpers that replaced copied blocks in router.py and router_backend.py keep the old behaviour."""

    def test_backend_request_model_field(self):
        body = {"model": "tbx-speed", "messages": []}
        for model, sent in (("gen", {"model": "gen", "messages": []}), (None, {"messages": []})):
            req = router.Backend("b", "http://127.0.0.1:1/", model=model)._request("/v1/chat/completions", body)
            self.assertEqual((req.full_url, req.get_method(), json.loads(req.data)),
                             ("http://127.0.0.1:1/v1/chat/completions", "POST", sent))
        req = router.Backend("b", "http://127.0.0.1:1", model="gen")._request("/v1/x", {"messages": []})
        self.assertEqual(json.loads(req.data), {"messages": []})   # no "model" in the request: none is added
        self.assertEqual(body, {"model": "tbx-speed", "messages": []})   # the caller's body is not changed

    def test_add_usage(self):
        u = {"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84}
        self.assertFalse(router.add_usage(u, {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100}))
        self.assertEqual(u, {"prompt_tokens": 110, "completion_tokens": 74, "total_tokens": 184})
        u = {"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84}
        self.assertTrue(router.add_usage(u, {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": None}))
        self.assertEqual(u, {"prompt_tokens": 110, "completion_tokens": 74, "total_tokens": None})
        u = {"completion_tokens": 5}
        self.assertTrue(router.add_usage(u, {"completion_tokens": 3}))   # neither side has a total
        self.assertEqual(u, {"completion_tokens": 8})


if __name__ == "__main__":
    unittest.main()
