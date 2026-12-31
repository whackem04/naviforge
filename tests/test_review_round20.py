"""Round 20 review (after the public release): a split route refuses a "messages" field that is not a list with a
clear 400, and the release metadata names the repository that was published."""
import contextlib
import http.client
import io
import json
import re
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from naviforge import router as R, router_split
from naviforge.util import REPO_ROOT
from tests.helpers import serve_in_thread


def stub(calls):
    """A backend that answers every chat request with "ok" and records each body it gets."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            calls.append(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            out = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                           "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv


class SplitMessagesNotAList(unittest.TestCase):
    """A split route reads the messages itself: true or 5 got Python's own error text, and a string or an object was
    classified as an empty request and sent on to a backend."""

    @classmethod
    def setUpClass(cls):
        cls.calls = []
        cls.backend = stub(cls.calls)
        cls.httpd = R.serve({"router": {}, "backends": [
            {"name": "s", "url": f"http://127.0.0.1:{cls.backend.server_address[1]}"}]}, "127.0.0.1", 0)
        serve_in_thread(cls.httpd)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.httpd.router.stop()
        cls.backend.shutdown()
        cls.backend.server_close()

    def post(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_non_list_messages_are_a_clear_400(self):
        with contextlib.redirect_stdout(io.StringIO()):
            before = len(self.calls)
            for v in (True, 5, "x", {"role": "user", "content": "hi"}):
                self.assertEqual(self.post({"model": "tbx-split", "messages": v}),
                                 (400, {"error": "messages must be a list of message objects"}), v)
            self.assertEqual(len(self.calls), before)   # refused before any backend call
            status, _ = self.post({"model": "tbx-split", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(status, 200)

    def test_request_text(self):
        self.assertEqual(router_split.request_text({}), "")
        self.assertEqual(router_split.request_text({"messages": None, "prompt": "p"}), "p")   # null: no messages
        parts = [{"type": "text", "text": 5}, {"type": "text", "text": "two"}, {"type": "image_url"}]
        self.assertEqual(router_split.request_text({"messages": [{"role": "user", "content": parts}]}), "two")


class PublishedRepository(unittest.TestCase):
    """The docs said the repository was still named rx7900-toolbox and cloned "<this repo>"; NOTICE named a different
    copyright holder than LICENSE."""

    def test_one_repository_url_and_holder(self):
        url = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["urls"]["Homepage"]
        self.assertIn(f"git clone {url} ", (REPO_ROOT / "README.md").read_text())
        notice = (REPO_ROOT / "NOTICE").read_text()
        self.assertIn(url, notice)
        holder = re.search(r"Copyright \(c\) (\d{4} .+)", (REPO_ROOT / "LICENSE").read_text()).group(1)
        self.assertIn(f"Copyright (c) {holder}", notice)
        self.assertIn("Report a vulnerability", (REPO_ROOT / "SECURITY.md").read_text())


if __name__ == "__main__":
    unittest.main()
