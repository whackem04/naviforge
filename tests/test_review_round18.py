"""Round 18 review: tbx tune --cap alone leaves the DPM level, an infinite best_of_n answer, a huge Content-Length,
repro temp files, and test_build's git isolation."""
import contextlib
import http.client
import io
import itertools
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from naviforge import doctor, evalh, grading, router as R, tune
from naviforge.util import REPO_ROOT
from tests.helpers import fake_sysfs, serve_in_thread

PERF = "power_dpm_force_performance_level"


def run_tune(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = tune.main(list(args))
    return rc, buf.getvalue()


class TuneCapOnly(unittest.TestCase):
    """A cap request changes only the caps; a preset still sets the DPM level, with a note when it leaves manual."""

    def setUp(self):
        self.s = fake_sysfs()   # both cards: DPM level "manual", live cap 250 W, default 257 W
        self.addCleanup(shutil.rmtree, self.s, ignore_errors=True)
        self.cards = doctor.gpus(self.s)

    def test_plan_without_a_preset_writes_caps_only(self):
        w = tune.plan(None, self.cards, self.s, cap_watts=240)
        self.assertEqual([k for k, _ in w if k.endswith(PERF)], [])
        self.assertEqual({v for k, v in w if k.endswith("power1_cap")}, {"240000000"})
        with self.assertRaises(ValueError):
            tune.plan(None, self.cards, self.s)

    def test_cli_cap_alone_leaves_the_dpm_level(self):
        rc, out = run_tune("plan", "--cap", "240", "--sysfs", self.s)
        self.assertEqual(rc, 0, out)
        self.assertNotIn(PERF, out)
        self.assertEqual(out.count("power1_cap"), 2)
        self.assertNotIn("manual ->", out)

    def test_presets_still_set_the_level_and_say_what_leaving_manual_costs(self):
        for args, level in ((("plan",), "auto"), (("plan", "--preset", "bench", "--cap", "240"), "high")):
            rc, out = run_tune(*args, "--sysfs", self.s)
            self.assertEqual(rc, 0, out)
            self.assertEqual(out.count(f"echo {level} | sudo tee"), 2, out)
            self.assertEqual(out.count(f"DPM level manual -> {level}"), 2, out)
            self.assertIn("restore puts back only the level", out)

    def test_bad_cap_values_are_usage_errors(self):
        for bad in ("nan", "inf", "0", "abc", "-5"):
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
                tune.main(["plan", f"--cap={bad}", "--sysfs", self.s])
            self.assertEqual(cm.exception.code, 2, bad)


def stub(replies):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            out = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": next(replies)},
                                           "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv


class InfiniteAnswers(unittest.TestCase):
    """An answer of "infinity" is an answer: the vote and tbx eval grade it instead of failing."""

    def test_normalise_and_majority(self):
        for text in ("inf", "Infinity", "-inf", "1e400"):
            self.assertEqual(grading.normalise(text), text.lower())
        self.assertEqual(grading.normalise("4.0"), "4")
        self.assertEqual(R.majority(["4", "4", "4", "infinity"]), (0, {"4": 3, "infinity": 1}))

    def test_best_of_n_returns_the_vote(self):
        be = stub(itertools.cycle(["Answer: 4", "Answer: 4", "Answer: 4", "Answer: infinity"]))
        httpd = R.serve({"router": {}, "backends": [{"name": "s", "url": f"http://127.0.0.1:{be.server_address[1]}"}]},
                        "127.0.0.1", 0)
        serve_in_thread(httpd)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", "/v1/chat/completions", headers={"Content-Type": "application/json"},
                          body=json.dumps({"model": "tbx-best_of_n", "tbx_n": 4,
                                           "messages": [{"role": "user", "content": "2+2?"}]}))
                r = c.getresponse()
                body = r.read()
        finally:
            httpd.shutdown()
            httpd.server_close()
            httpd.router.stop()
            be.shutdown()
            be.server_close()
        self.assertEqual(r.status, 200, body)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "Answer: 4")

    def test_eval_grades_it_as_wrong_not_as_a_failed_request(self):
        be = stub(itertools.cycle(["Answer: infinity"]))
        with tempfile.TemporaryDirectory() as d:
            suite = Path(d) / "s.jsonl"
            suite.write_text(json.dumps({"id": "a", "prompt": "lim 1/x, x->0+?", "answer": "0", "grader": "number"}) + "\n")
            try:
                res = evalh.run_suite(f"http://127.0.0.1:{be.server_address[1]}", suite, None, None, None, 16, None)
            finally:
                be.shutdown()
                be.server_close()
        self.assertEqual((res["correct"], res["errors"]), (0, 0), res["items"])


class HugeContentLength(unittest.TestCase):
    """int() refuses more than 4,300 digits (leading zeros count): the header got no reply at all."""

    @classmethod
    def setUpClass(cls):
        cls.backend = stub(itertools.cycle(["ok"]))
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

    def status_for(self, length: str) -> str:
        s = socket.create_connection(("127.0.0.1", self.httpd.server_address[1]), timeout=20)
        try:
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: " + length.encode() + b"\r\n\r\n{}")
            data = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        finally:
            s.close()
        return data.split(b" ", 2)[1].decode() if data else "no reply"

    def test_too_many_digits_is_413(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.status_for("9" * 5000), "413")
            self.assertEqual(self.status_for("1" + "0" * 18), "413")

    def test_leading_zeros_are_still_a_valid_length(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.status_for("0" * 5000 + "2"), "200")


class ReproTempFiles(unittest.TestCase):
    def test_run_all_gives_repros_a_private_tmpdir_and_removes_it(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(REPO_ROOT / "repro" / "run_all.py", d)
            Path(d, "r00_leaves_a_file.py").write_text(
                "import tempfile\nd = tempfile.mkdtemp(prefix='left-')\nprint(d)\n")
            r = subprocess.run([sys.executable, "run_all.py"], cwd=d, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            left = r.stdout.strip().rsplit(": ", 1)[1]
        self.assertIn("tbx-repros-", left)
        self.assertFalse(os.path.exists(left))


class TestBuildIsolation(unittest.TestCase):
    def test_patch_stack_tests_pass_with_commit_signing_on_and_leave_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "gitconfig"
            cfg.write_text("[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = /bin/false\n")
            tmp = Path(d) / "tmp"
            tmp.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_CONFIG")}
            env.update(GIT_CONFIG_GLOBAL=str(cfg), TMPDIR=str(tmp))
            r = subprocess.run([sys.executable, "-m", "unittest", "tests.test_build.PatchStack"], cwd=REPO_ROOT,
                               env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertEqual(list(tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
