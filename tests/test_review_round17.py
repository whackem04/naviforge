"""Round 17 review: router input that dropped the connection, loopback calls through an http_proxy, router settings
checked at startup, install.sh --help and --prefix, doctor's sandbox section, CI workflow, test temp files."""
import contextlib
import http.client
import io
import json
import os
import re
import socket
import stat
import subprocess
import tempfile
import tomllib
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from naviforge import doctor, router as R, util
from naviforge.util import REPO_ROOT
from tests.helpers import serve_in_thread


def stub(record=None, reply=b'{"choices": [{"index": 0, "message": {"role": "assistant", "content": "42"}, '
                                b'"finish_reason": "stop"}], "usage": {"completion_tokens": 1}}'):
    """Loopback server answering GET with {} and POST with reply; record collects (method, path, body)."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _answer(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            if record is not None:
                record.append((self.command, self.path, body))
            out = b"{}" if self.command == "GET" else reply
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        do_GET = do_POST = _answer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv


def raw_post(port: int, payload: bytes):
    """(status, body) or (None, exception name) when the router closed the connection without a reply."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode()
    except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError) as e:
        return None, type(e).__name__
    finally:
        c.close()


class RouterStrictJson(unittest.TestCase):
    """Non-finite numbers, NaN/Infinity literals and deep nesting are 400s, never a dropped connection."""

    @classmethod
    def setUpClass(cls):
        cls.backend = stub()
        cls.httpd = R.serve({"router": {}, "backends": [
            {"name": "s", "url": f"http://127.0.0.1:{cls.backend.server_address[1]}"}]}, "127.0.0.1", 0)
        serve_in_thread(cls.httpd)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.httpd.router.stop()
        cls.backend.shutdown()
        cls.backend.server_close()

    MSGS = '[{"role": "user", "content": "solve 2+2"}]'

    def check_400(self, payload: str):
        status, text = raw_post(self.port, payload.encode())
        self.assertEqual(status, 400, f"{payload[:80]!r} -> {text}")
        return text

    def test_infinite_tbx_n(self):
        self.assertIn("out of range", self.check_400('{"model": "tbx-best_of_n", "tbx_n": 1e400, "messages": %s}' % self.MSGS))

    def test_nan_and_infinity_literals(self):
        for lit in ("NaN", "Infinity", "-Infinity"):
            self.assertIn("not valid JSON", self.check_400('{"model": "tbx-best_of_n", "tbx_n": %s, "messages": %s}'
                                                           % (lit, self.MSGS)))

    def test_infinite_max_tokens_on_split_and_retry(self):
        for model in ("tbx-split", "tbx-retry"):   # split: no reply at all; retry: 500 for the client's mistake
            self.check_400('{"model": "%s", "max_tokens": 1e400, "messages": %s}' % (model, self.MSGS))

    def test_deep_nesting(self):
        self.assertIn("nested too deeply", self.check_400("[" * 200_000 + "]" * 200_000))

    def test_wrong_type_on_split_route(self):
        self.check_400('{"model": "tbx-split", "messages": true}')

    def test_ordinary_requests_unchanged(self):
        status, text = raw_post(self.port, ('{"model": "tbx-speed", "temperature": 0.5, "messages": %s}'
                                            % self.MSGS).encode())
        self.assertEqual(status, 200, text)
        self.assertEqual(json.loads(text)["choices"][0]["message"]["content"], "42")

    def test_parse_body_unit(self):
        self.assertEqual(R.parse_body(b'{"a": 1.5, "b": 10}'), {"a": 1.5, "b": 10})
        self.assertEqual(R.parse_body(b""), {})
        for bad in (b'{"a": 1e999}', b'{"a": -1e999}', b'{"a": NaN}', b"[1]", b'"x"'):
            with self.assertRaises(ValueError, msg=bad):
                R.parse_body(bad)


class LoopbackNoProxy(unittest.TestCase):
    """Calls to this machine's own servers never go through http_proxy / https_proxy / all_proxy."""

    def test_is_loopback_url(self):
        for u in ("http://127.0.0.1:8080/x", "http://127.9.9.9/", "http://[::1]:18099/health", "http://localhost:1",
                  "http://LOCALHOST./", "https://api.localhost/v1"):
            self.assertTrue(util.is_loopback_url(u), u)
        for u in ("http://192.0.2.10:8080", "https://huggingface.co/x", "http://localhost.example.com/", "", "not a url",
                  "http://[::1"):   # 192.0.2.0/24: TEST-NET-1, reserved for documentation
            self.assertFalse(util.is_loopback_url(u), u)

    def test_backend_calls_bypass_an_environment_proxy(self):
        seen_by_proxy, seen_by_backend = [], []
        proxy, backend = stub(seen_by_proxy), stub(seen_by_backend)
        env = {k: v for k, v in os.environ.items() if k.lower() not in ("no_proxy", "http_proxy", "https_proxy", "all_proxy")}
        env["http_proxy"] = f"http://127.0.0.1:{proxy.server_address[1]}"
        try:
            # urlopen builds its global opener from the environment on first use: rebuild it under this environment
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(urllib.request, "_opener", None):
                b = R.Backend("s", f"http://127.0.0.1:{backend.server_address[1]}")
                self.assertTrue(b.check(timeout=5))
                out = b.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "PRIVATE 7f3a"}]})
                self.assertEqual(seen_by_proxy, [])   # before: the /health check and the prompt, both via the proxy
                with util.urlopen(f"http://localhost:{backend.server_address[1]}/health", timeout=5) as r:
                    self.assertEqual(r.status, 200)
        finally:
            for s in (proxy, backend):
                s.shutdown()
                s.server_close()
        self.assertEqual(out["choices"][0]["message"]["content"], "42")
        self.assertEqual(seen_by_proxy, [])
        self.assertTrue(any(b"PRIVATE 7f3a" in body for _, _, body in seen_by_backend))

    def test_other_hosts_keep_the_environment_proxy(self):
        with mock.patch.object(urllib.request, "urlopen", return_value="env") as uo:
            self.assertEqual(util.urlopen("https://huggingface.co/api/models", timeout=3), "env")
        uo.assert_called_once()

    def test_no_bare_urlopen_for_local_servers(self):
        """Files that talk to the user's own servers use util.urlopen (the HF downloads in trycmd and the dataset
        fetch in bench/eval_modes.py keep urllib's proxy handling)."""
        for rel in ("naviforge/router_backend.py", "naviforge/serve.py", "naviforge/doctor.py", "naviforge/bench.py",
                    "evals/trader/run_trader_eval.py", "bench/eval_hard.py", "bench/ext_eval_shim.py",
                    "bench/dual_client.py"):
            self.assertNotIn("urllib.request.urlopen(", (REPO_ROOT / rel).read_text(), rel)
        src = (REPO_ROOT / "bench" / "eval_modes.py").read_text()
        self.assertEqual(src.count("urllib.request.urlopen("), 1)   # datasets-server.huggingface.co only
        import inspect
        from naviforge import trycmd
        for fn in (trycmd.http_json, trycmd.wait_health):
            self.assertIn("util.urlopen(", inspect.getsource(fn), fn.__name__)

    def test_shell_health_checks_skip_the_proxy(self):
        """curl, like urllib, sends 127.0.0.1 through http_proxy unless no_proxy lists it: phase0's production-port
        check then read the proxy's 502 as "production down", and ext_evals.sh took it for a busy / ready shim."""
        phase0 = (REPO_ROOT / "bench" / "phase0-run.sh").read_text()
        self.assertRegex(phase0, r"(?m)^code\(\) \{ curl -s --noproxy '127\.0\.0\.1,localhost,::1' ")
        shim_curls = [ln for ln in (REPO_ROOT / "bench" / "ext_evals.sh").read_text().splitlines()
                      if "curl " in ln and "$SHIM" in ln]
        self.assertEqual(len(shim_curls), 2)
        for ln in shim_curls:
            self.assertIn("--noproxy '127.0.0.1,localhost,::1'", ln)


class RouterSettings(unittest.TestCase):
    """Numeric router settings are checked when the router starts, not discovered per request."""

    BACKENDS = [{"name": "s", "url": "http://127.0.0.1:9"}]

    def make(self, **r):
        rt = R.Router({"router": r, "backends": self.BACKENDS})
        rt.stop()
        return rt

    def test_bad_values_are_refused_naming_the_key(self):
        for key, val in (("health_interval", 0), ("read_timeout", -1), ("read_timeout", 0), ("max_body_bytes", 0),
                         ("mode_deadline", float("nan")), ("stream_deadline", float("inf")), ("max_n", 0),
                         ("verifier_rounds", -1), ("retry_factor", True), ("stream_idle_timeout", "soon"),
                         ("code_exec_deadline", 0), ("retry_final_tokens", 0), ("judge_question_head", -1)):
            with self.assertRaises(ValueError, msg=(key, val)) as cm:
                self.make(**{key: val})
            self.assertIn(f"router.{key}", str(cm.exception))

    def test_defaults_and_small_positive_values_still_work(self):
        rt = self.make()
        self.assertEqual((rt.health_interval, rt.read_timeout, rt.max_body_bytes, rt.max_n), (5.0, 30.0, 8 << 20, 8))
        rt = self.make(read_timeout=0.05, mode_deadline=0.3, verifier_rounds=0, judge_question_head=0)
        self.assertEqual((rt.read_timeout, rt.verifier_rounds), (0.05, 0))

    def test_busy_listen_port_is_a_clear_error(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "p.toml"
            cfg.write_text(f'[router]\nlisten = "127.0.0.1:{port}"\n[[backends]]\nname = "s"\nurl = "http://127.0.0.1:9"\n')
            try:
                with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
                    R.main(["--config", str(cfg)])
            finally:
                s.close()
        self.assertIn(f"error: cannot listen on 127.0.0.1:{port}:", str(cm.exception.code))


def run_install(*args, cwd=None, env=None, script="install.sh"):
    e = {k: v for k, v in os.environ.items() if k != "TBX_LAB"}
    e.update(env or {})
    return subprocess.run(["bash", script, *args], capture_output=True, text=True, timeout=120, cwd=cwd or REPO_ROOT,
                          env=e)


class InstallShHelpAndPrefix(unittest.TestCase):
    def test_help_from_another_directory(self):
        rel = os.path.relpath(REPO_ROOT / "install.sh", REPO_ROOT.parent)
        r = run_install("--help", cwd=REPO_ROOT.parent, script=rel)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("One-command setup", r.stdout)

    def fake_pm(self, d: Path) -> str:
        """A PATH whose apt-get and sudo only record that they ran (install.sh --apply must never reach real ones)."""
        b = d / "bin"
        b.mkdir()
        for name in ("apt-get", "sudo"):
            p = b / name
            p.write_text('#!/bin/sh\nif [ "$(basename "$0")" = sudo ]; then exec "$@"; fi\necho "$@" >> "$(dirname "$0")/ran"\n')
            p.chmod(p.stat().st_mode | stat.S_IXUSR)
        return f"{b}{os.pathsep}{os.environ.get('PATH', '')}"

    def test_custom_prefix_reaches_the_next_commands(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            prefix = d / "nf lab"
            env = {"HOME": str(d), "PATH": self.fake_pm(d)}
            dry = run_install("--prefix", str(prefix), env=env)
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn(f"when TBX_LAB points to it: export TBX_LAB={str(prefix).replace(' ', chr(92) + ' ')}", dry.stdout)
            done = run_install("--apply", "--no-build", "--prefix", str(prefix), env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("install -y", (d / "bin" / "ran").read_text())
            last = done.stdout.strip().splitlines()[-1]
            self.assertTrue(last.startswith("done. Next: export TBX_LAB="), last)
            self.assertIn("; ./tbx try", last)
            self.assertFalse(prefix.exists())   # --no-build: nothing built, nothing created

    def test_default_prefix_needs_no_export(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            env = {"HOME": str(d), "PATH": self.fake_pm(d)}
            done = run_install("--apply", "--no-build", env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout.strip().splitlines()[-1], "done. Next: ./tbx try <model.gguf | hf-repo[:quant]> --plan")
            self.assertNotIn("TBX_LAB", done.stdout)


class DoctorSandboxSection(unittest.TestCase):
    def cgroup(self, d: Path, root: str, manager: str | None) -> str:
        (d / "cgroup.controllers").write_text(root)
        if manager is not None:
            uid = os.getuid()
            m = d / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service"
            m.mkdir(parents=True)
            (m / "cgroup.controllers").write_text(manager)
        return str(d)

    def test_memory_must_reach_the_user_manager(self):
        with tempfile.TemporaryDirectory() as d:
            cg = doctor.sandbox_readiness(self.cgroup(Path(d), "cpu io memory pids", "cpu pids"))["systemd_user_cgroup"]
        self.assertFalse(cg["memory_controller"])
        self.assertEqual(cg["memory_checked_on"], "user manager")
        with tempfile.TemporaryDirectory() as d:
            cg = doctor.sandbox_readiness(self.cgroup(Path(d), "cpu io memory pids", "cpu memory pids"))["systemd_user_cgroup"]
        self.assertTrue(cg["memory_controller"])
        with tempfile.TemporaryDirectory() as d:   # no user manager cgroup visible: the root decides, as before
            cg = doctor.sandbox_readiness(self.cgroup(Path(d), "memory pids", None))["systemd_user_cgroup"]
        self.assertEqual((cg["memory_controller"], cg["memory_checked_on"]), (True, "cgroup root"))

    def test_heading_names_every_user_of_the_sandbox(self):
        buf = io.StringIO()
        from tests.helpers import fake_proc, fake_sysfs
        with contextlib.redirect_stdout(buf):
            doctor.main(["--sysfs", fake_sysfs(), "--proc", fake_proc()])
        head = next(ln for ln in buf.getvalue().splitlines() if ln.startswith("== sandbox"))
        for word in ("router", "bench/eval_", "trader eval"):
            self.assertIn(word, head)
        self.assertNotIn("only for the trader eval", buf.getvalue())


class CiWorkflow(unittest.TestCase):
    WF = REPO_ROOT / ".github" / "workflows" / "ci.yml"

    def test_read_only_token_and_a_job_timeout(self):
        text = self.WF.read_text()
        self.assertRegex(text, r"(?m)^permissions:\n  contents: read$")
        self.assertRegex(text, r"(?m)^    timeout-minutes: \d+")
        self.assertIn("persist-credentials: false", text)

    def test_node20_releases_are_gone(self):
        text = self.WF.read_text()
        for sha in ("11d5960a326750d5838078e36cf38b85af677262", "a26af69be951a213d495a4c3e4e4022e16d87065"):
            self.assertNotIn(sha, text)   # checkout v4.4.0 / setup-python v5.6.0: node20, removed from runners

    def test_matrix_matches_the_classifiers(self):
        text = self.WF.read_text()
        matrix = re.search(r'python: \[([^\]]*)\]', text).group(1)
        tested = sorted(v.strip().strip('"') for v in matrix.split(","))
        meta = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
        claimed = sorted(c.rsplit(":: ", 1)[1] for c in meta["classifiers"] if re.search(r"Python :: 3\.\d+$", c))
        self.assertEqual(tested, claimed)


class TestTempFiles(unittest.TestCase):
    def test_runner_gives_each_run_a_private_tmpdir_and_removes_it(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_tests_r17", REPO_ROOT / "tools" / "run_tests.py")
        rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt)
        seen = []

        def fake_run(cmd, **kw):
            tmp = kw["env"]["TMPDIR"]
            seen.append(tmp)
            Path(tmp, "left-behind").mkdir()   # what a test that never cleans up does
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with mock.patch.object(rt.subprocess, "run", fake_run):
            self.assertEqual(rt.main(["--serial"]), 0)
        self.assertEqual(len(seen), 1)
        self.assertTrue(Path(seen[0]).name.startswith("tbx-tests-"))
        self.assertFalse(os.path.exists(seen[0]))


if __name__ == "__main__":
    unittest.main()
