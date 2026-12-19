"""Security regression tests for the router: the cross-origin code-execution hole must stay closed."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock
import urllib.request

from tests.helpers import serve_in_thread
from tests.test_router import fake_backend
from toolbox import router as R
from toolbox import sandbox

CODE = "~~~python\ndef f(x):\n    return x * 2\n~~~".replace("~~~", chr(96) * 3)


def raw_post(url, data: bytes, headers: dict):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class RouterSecurity(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.tmp = tempfile.mkdtemp(prefix="tbx-sec-")
        self.marker = os.path.join(self.tmp, "pwned")

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
            if hasattr(s, "router"):
                s.router.stop()

    def start(self, router_cfg=None, answers=(CODE,)):
        srv, st = fake_backend(list(answers), judge_verdicts=["CHOICE: 1"])
        self.servers.append(srv)
        rc = dict(router_cfg or {})
        if rc.get("allow_code_exec") and "auth_token" not in rc:
            rc["allow_code_exec_without_token"] = True   # these tests are about the sandbox; token tests are below
        cfg = {"router": rc, "backends": [{"name": "a", "url": f"http://127.0.0.1:{srv.server_address[1]}"}]}
        httpd = R.serve(cfg, "127.0.0.1", 0)
        serve_in_thread(httpd)
        self.servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", st

    def attack_body(self, **extra):
        return {"tbx_mode": "best_of_n", "tbx_n": 2, "messages": [{"role": "user", "content": "write f"}],
                "tbx_tests": [f"open({self.marker!r}, 'w').write('x')"], **extra}

    def test_old_attack_text_plain_is_refused(self):
        # The original exploit: a browser "simple" cross-origin POST (text/plain, no preflight) with tbx_tests.
        url, st = self.start({"allow_code_exec": True, "allow_unsandboxed": True})
        code, out = raw_post(url, json.dumps(self.attack_body()).encode(),
                             {"Content-Type": "text/plain", "Origin": "https://evil.example"})
        self.assertIn(code, (403, 415))
        code, out = raw_post(url, json.dumps(self.attack_body()).encode(), {"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        self.assertFalse(os.path.exists(self.marker))
        self.assertEqual(st["requests"], [])   # nothing reached the model either

    def test_origin_refused_unless_allowlisted(self):
        url, _ = self.start({"allowed_origins": ["http://localhost:3000"]})
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        code, _ = raw_post(url, body, {"Content-Type": "application/json", "Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        code, _ = raw_post(url, body, {"Content-Type": "application/json", "Origin": "http://localhost:3000"})
        self.assertEqual(code, 200)

    def test_content_type_media_type_parsing(self):
        url, _ = self.start()
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        for ok in ("application/json; charset=utf-8", 'Application/JSON; Charset="UTF-8"', "application/json;charset=utf8"):
            self.assertEqual(raw_post(url, body, {"Content-Type": ok})[0], 200, ok)
        for bad in ("application/json; charset=latin-1", "application/jsonx", "text/json", "application/x-www-form-urlencoded",
                    "multipart/form-data; boundary=x", "text/plain; application/json"):
            self.assertEqual(raw_post(url, body, {"Content-Type": bad})[0], 415, bad)
        self.assertEqual(R.parse_media_type(' application/json ; charset = "UTF-8" ; x'),
                         ("application/json", {"charset": "utf-8"}))
        self.assertEqual(R.parse_media_type(None), ("", {}))

    def test_origin_null_refused_unless_allowlisted(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        url, st = self.start({"allow_code_exec": True, "allow_unsandboxed": True})
        for o in ("null", "NULL", " null ", ""):
            code, _ = raw_post(url, json.dumps(self.attack_body()).encode(), {"Content-Type": "application/json", "Origin": o})
            self.assertEqual(code, 403, repr(o))
        self.assertEqual(st["requests"], [])
        self.assertFalse(os.path.exists(self.marker))
        url2, _ = self.start({"allowed_origins": ["null"]})
        self.assertEqual(raw_post(url2, body, {"Content-Type": "application/json", "Origin": "null"})[0], 200)
        self.assertTrue(R.origin_allowed(None, set()))
        self.assertFalse(R.origin_allowed("null", {"http://localhost:3000"}))
        self.assertTrue(R.origin_allowed("http://localhost:3000/", {"http://localhost:3000"}))

    def test_missing_content_type_refused(self):
        url, _ = self.start()
        code, _ = raw_post(url, b'{"messages": []}', {})
        self.assertEqual(code, 415)

    def test_json_body_must_be_object(self):
        url, _ = self.start()
        code, _ = raw_post(url, b"[1, 2]", {"Content-Type": "application/json"})
        self.assertEqual(code, 400)

    def test_tbx_tests_refused_by_default(self):
        url, st = self.start()
        code, out = raw_post(url, json.dumps(self.attack_body()).encode(), {"Content-Type": "application/json"})
        self.assertEqual(code, 403)
        self.assertIn("allow_code_exec", out["error"])
        self.assertFalse(os.path.exists(self.marker))
        self.assertEqual(st["requests"], [])

    def test_tbx_tests_refused_in_other_modes_too(self):
        url, st = self.start()
        code, _ = raw_post(url, json.dumps(self.attack_body(tbx_mode="speed")).encode(), {"Content-Type": "application/json"})
        self.assertEqual(code, 403)

    def test_tbx_test_setup_removed(self):
        url, _ = self.start({"allow_code_exec": True})
        b = self.attack_body(tbx_test_setup="import os")
        code, out = raw_post(url, json.dumps(b).encode(), {"Content-Type": "application/json"})
        self.assertEqual(code, 400)
        self.assertIn("tbx_test_setup", out["error"])

    def test_tbx_n_capped(self):
        url, st = self.start({"max_n": 3, "best_of_n": 2})
        for n, want in ((4, 400), (0, 400), ("x", 400), (3, 200)):
            b = {"tbx_mode": "best_of_n", "tbx_n": n, "messages": [{"role": "user", "content": "Answer: 1"}]}
            code, _ = raw_post(url, json.dumps(b).encode(), {"Content-Type": "application/json"})
            self.assertEqual(code, want, n)
        self.assertEqual(len(st["requests"]), 3)

    def test_best_of_n_default_above_cap_rejected_at_start(self):
        with self.assertRaises(ValueError):
            R.Router({"router": {"best_of_n": 9}, "backends": [{"name": "a", "url": "http://127.0.0.1:1"}]})

    def test_fail_closed_without_sandbox(self):
        url, st = self.start({"allow_code_exec": True})
        orig = sandbox.bwrap_works
        sandbox.bwrap_works = lambda: False
        try:
            b = self.attack_body()
            b["tbx_tests"] = ["assert f(2) == 4"]
            code, out = raw_post(url, json.dumps(b).encode(), {"Content-Type": "application/json"})
        finally:
            sandbox.bwrap_works = orig
        self.assertEqual(code, 503)
        self.assertIn("bubblewrap", out["error"])
        self.assertEqual(st["requests"], [])          # refused before any generation
        r = R.Router({"router": {"allow_code_exec": True, "auth_token": "t"}, "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        with mock.patch.object(sandbox, "bwrap_works", return_value=False):
            with self.assertRaises(R.RequestRejected) as cm:
                r.check_request({"tbx_tests": ["assert True"]}, "best_of_n")
        self.assertEqual(cm.exception.status, 503)
        r.stop()

    @unittest.skipUnless(sandbox.bwrap_works(), "bubblewrap not usable here")
    def test_enabled_code_exec_is_sandboxed(self):
        url, _ = self.start({"allow_code_exec": True})
        b = self.attack_body()
        b["tbx_tests"] = [f"open({self.marker!r}, 'w').write('x')", "assert f(2) == 4"]
        code, out = raw_post(url, json.dumps(b).encode(), {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertFalse(os.path.exists(self.marker))       # host path is read-only / hidden in the sandbox
        self.assertEqual(out["tbx"]["passed"], [False, False])
        b["tbx_tests"] = ["assert f(2) == 4"]
        code, out = raw_post(url, json.dumps(b).encode(), {"Content-Type": "application/json"})
        self.assertEqual(out["tbx"]["select"], "tests")
        self.assertEqual(out["tbx"]["passed"], [True, True])


class SandboxUnit(unittest.TestCase):
    def test_missing_bwrap_fails_closed(self):
        old = os.environ.get("TBX_BWRAP")
        os.environ["TBX_BWRAP"] = "/nonexistent/bwrap"
        try:
            self.assertFalse(sandbox.bwrap_works())
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.run_python("pass\n")
            rc, how = sandbox.run_python("pass\n", allow_unsandboxed=True)
            self.assertEqual((rc, how), (0, "unsandboxed"))
        finally:
            if old is None:
                os.environ.pop("TBX_BWRAP")
            else:
                os.environ["TBX_BWRAP"] = old

    def test_timeout_kills(self):
        rc, _ = sandbox.run_python("while True:\n    pass\n", sandbox.Limits(timeout_s=1), allow_unsandboxed=True)
        self.assertIsNone(rc)

    @unittest.skipUnless(sandbox.bwrap_works(), "bubblewrap not usable here")
    def test_no_network_no_host_writes_limits(self):
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "x")
            self.assertNotEqual(sandbox.run_python(f"open({target!r}, 'w').write('x')\n")[0], 0)
            self.assertFalse(os.path.exists(target))
        net = "import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        self.assertNotEqual(sandbox.run_python(net)[0], 0)
        self.assertNotEqual(sandbox.run_python("x = bytearray(4 << 30)\n")[0], 0)            # RLIMIT_AS
        self.assertNotEqual(sandbox.run_python("open('big', 'wb').write(b'0' * (64 << 20))\n")[0], 0)  # RLIMIT_FSIZE
        fork = ("import os, time\ntry:\n    for _ in range(2000):\n        if os.fork() == 0:\n"
                "            time.sleep(3)\n            os._exit(0)\nexcept OSError:\n    raise SystemExit(7)\n")
        self.assertEqual(sandbox.run_python(fork)[0], 7)                                       # RLIMIT_NPROC
        self.assertEqual(sandbox.run_python("assert 2 + 2 == 4\n")[0], 0)


class SandboxHardening(unittest.TestCase):
    def test_userns_restriction_is_named_in_the_error(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "restrict")
            with open(f, "w") as fh:
                fh.write("1\n")
            userns_err = "bwrap: No permissions to create a new namespace"
            self.assertIn("apparmor_restrict_unprivileged_userns", sandbox.userns_hint(f, error=userns_err))
            with open(f, "w") as fh:
                fh.write("0\n")
            self.assertNotIn("AppArmor", sandbox.userns_hint(f, error=userns_err))
            # the sysctl alone is not a reason: the probe has to have failed on a userns/permission error
            self.assertEqual(sandbox.userns_hint(f), "")
            with mock.patch.object(sandbox, "bwrap_works", return_value=False), \
                    mock.patch.object(sandbox, "USERNS_SYSCTL", f), \
                    mock.patch.object(sandbox, "userns_hint", lambda: "; HINT"):
                with self.assertRaises(sandbox.SandboxUnavailable) as cm:
                    sandbox.run_python("pass")
            self.assertIn("HINT", str(cm.exception))

    def test_unsandboxed_path_caps_process_count(self):
        from unittest import mock
        prog = ("import os, time\ntry:\n    for _ in range(64):\n        if os.fork() == 0:\n"
                "            time.sleep(1)\n            os._exit(0)\nexcept OSError:\n    raise SystemExit(7)\n")
        # The cap is "tasks this uid runs now + nproc + 4". Under the parallel runner other workers' threads come and
        # go, so that count, and with it this test, depended on timing (all 64 forks once succeeded on Python 3.14).
        # With the count pinned at 0 the cap (20) is below what the uid already runs: the forks fail at once, which
        # still shows a cap is applied on the unsandboxed path. user_tasks itself is tested below.
        with mock.patch.object(sandbox, "bwrap_works", return_value=False), \
                mock.patch.object(sandbox, "user_tasks", return_value=0):
            rc, how = sandbox.run_python(prog, sandbox.Limits(nproc=16, timeout_s=15), allow_unsandboxed=True)
        self.assertEqual(how, "unsandboxed")
        self.assertEqual(rc, 7)

    def test_user_tasks_counts_this_process(self):
        self.assertGreaterEqual(sandbox.user_tasks(os.getuid()), 1)

    def test_sandbox_available_when_required(self):
        # CI sets TBX_REQUIRE_BWRAP=1 so the bwrap tests below cannot silently skip there
        if os.environ.get("TBX_REQUIRE_BWRAP") != "1":
            self.skipTest("TBX_REQUIRE_BWRAP not set")
        self.assertTrue(sandbox.bwrap_works(), "bubblewrap is required here but does not work")

    def test_argv_hardening(self):
        if not sandbox.bwrap_path():
            self.skipTest("bwrap not installed")
        argv = sandbox.bwrap_argv("/tmp/w", "/tmp/w/p.py")
        s = " ".join(argv)
        for flag in ("--cap-drop ALL", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
                     "--tmpfs /sys", "--ro-bind /tmp/w/p.py /tmp/w/p.py", "--dev /dev"):
            self.assertIn(flag, s)
        self.assertLess(s.index("--bind /tmp/w /tmp/w"), s.index("--ro-bind /tmp/w/p.py"))   # ro mount wins

    @unittest.skipUnless(sandbox.bwrap_works(), "bubblewrap not usable here")
    def test_limits_cannot_be_raised_and_fork_bomb_is_capped(self):
        raise_then_fork = (
            "import os, resource, time\n"
            "for r in (resource.RLIMIT_NPROC, resource.RLIMIT_AS, resource.RLIMIT_CPU, resource.RLIMIT_FSIZE):\n"
            "    try:\n"
            "        resource.setrlimit(r, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))\n"
            "        raise SystemExit(9)\n"
            "    except (ValueError, OSError):\n"
            "        pass\n"
            "n = 0\n"
            "try:\n"
            "    for _ in range(5000):\n"
            "        if os.fork() == 0:\n"
            "            time.sleep(3)\n"
            "            os._exit(0)\n"
            "        n += 1\n"
            "except OSError:\n"
            "    raise SystemExit(7 if n < 64 else 8)\n")
        rc, how = sandbox.run_python(raise_then_fork, sandbox.Limits(nproc=32, timeout_s=20))
        self.assertEqual(how, "bwrap")
        self.assertEqual(rc, 7)        # no limit could be raised (9), and forking stopped near the cap (not 8)

    @unittest.skipUnless(sandbox.bwrap_works(), "bubblewrap not usable here")
    def test_sys_empty_dev_minimal_script_read_only(self):
        prog = ("import os\n"
                "assert os.listdir('/sys') == [], os.listdir('/sys')\n"
                "assert set(os.listdir('/dev')) <= {'null', 'zero', 'full', 'random', 'urandom', 'tty', 'pts', 'ptmx', "
                "'shm', 'fd', 'stdin', 'stdout', 'stderr', 'core', 'console', 'mqueue'}, os.listdir('/dev')\n"
                "import sys\n"
                "try:\n"
                "    open(sys.argv[0], 'a').write('#')\n"
                "    raise SystemExit(5)\n"
                "except OSError:\n"
                "    pass\n")
        self.assertEqual(sandbox.run_python(prog)[0], 0)

    def test_refuses_as_root(self):
        with mock.patch.object(sandbox.os, "geteuid", return_value=0):
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.run_python("pass\n", allow_unsandboxed=True)
            with self.assertRaises(ValueError):
                R.Router({"router": {"allow_code_exec": True, "auth_token": "t"}, "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})

    def test_failed_probe_is_not_sticky(self):
        with mock.patch.object(sandbox, "bwrap_path", return_value="/nonexistent/bwrap-test"), \
                mock.patch.object(sandbox, "_PROBE", {}), mock.patch.object(sandbox, "_PROBE_FAIL", {}):
            with mock.patch.object(sandbox.subprocess, "run", side_effect=OSError("nope")) as run:
                self.assertFalse(sandbox.bwrap_works())
                self.assertFalse(sandbox.bwrap_works())          # within PROBE_RETRY_S: no new probe
                self.assertEqual(run.call_count, 1)
            sandbox._PROBE_FAIL["/nonexistent/bwrap-test"] -= sandbox.PROBE_RETRY_S + 1
            ok = mock.Mock(returncode=0, stdout="ok\n")
            with mock.patch.object(sandbox.subprocess, "run", return_value=ok):
                self.assertTrue(sandbox.bwrap_works())           # retried after the window, now cached
            self.assertTrue(sandbox.bwrap_works())


class EvalGraderSandbox(unittest.TestCase):
    def test_eval_hard_routes_through_sandbox(self):
        import importlib.util
        from toolbox.util import REPO_ROOT
        spec = importlib.util.spec_from_file_location("eval_hard", REPO_ROOT / "bench" / "eval_hard.py")
        eh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eh)
        calls = []
        orig = eh.sandbox.passes
        eh.sandbox.passes = lambda prog, lim, unsandboxed: calls.append(prog) or True
        try:
            self.assertTrue(eh.grade_mbpp({"tests": ["assert f(1) == 2"]}, CODE))
        finally:
            eh.sandbox.passes = orig
        self.assertEqual(len(calls), 1)
        it = {"tests": ["assert a", "assert b"], "setup": "import math"}
        self.assertEqual(eh.selection_tests(it, "graded"), ["import math", "assert a", "assert b"])
        self.assertEqual(eh.selection_tests(it, "heldout"), ["import math", "assert a"])
        self.assertIsNone(eh.selection_tests(it, "none"))


class RouterHardening(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
            if hasattr(s, "router"):
                s.router.stop()

    def start(self, router_cfg=None, host="127.0.0.1"):
        srv, st = fake_backend(["Answer: 1"])
        self.servers.append(srv)
        cfg = {"router": dict(router_cfg or {}), "backends": [{"name": "a", "url": f"http://127.0.0.1:{srv.server_address[1]}"}]}
        httpd = R.serve(cfg, host, 0)
        serve_in_thread(httpd)
        self.servers.append(httpd)
        return httpd.server_address[1], st

    def raw(self, port, payload: bytes, timeout=10):
        import socket
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
            s.sendall(payload)
            return s.recv(65536).split(b"\r\n", 1)[0]

    def test_body_too_large_refused_before_reading(self):
        port, st = self.start({"max_body_bytes": 1024})
        line = self.raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                              b"Content-Length: 999999999\r\n\r\n{")
        self.assertIn(b"413", line)
        self.assertEqual(st["requests"], [])

    def test_missing_or_bad_content_length(self):
        port, _ = self.start()
        line = self.raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n\r\n")
        self.assertIn(b"411", line)
        line = self.raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                              b"Content-Length: -5\r\n\r\n")
        self.assertIn(b"400", line)

    def _post(self, port, cl_headers: bytes):
        body = b'{"messages": [{"role": "user", "content": "hi"}]}'
        return self.raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                        + cl_headers + b"Connection: close\r\n\r\n" + body), len(body)

    def test_content_length_digits_only(self):
        port, _ = self.start()
        body = b'{"messages": [{"role": "user", "content": "hi"}]}'
        n = str(len(body)).encode()
        for bad in (b"+" + n, b"4_5", b"-0", "\u0664\u0665".encode(), b"0x10", b""):
            line, _ = self._post(port, b"Content-Length: " + bad + b"\r\n")
            self.assertIn(b" 400 ", line, bad)
        line, _ = self._post(port, b"Content-Length: " + n + b"\r\n")
        self.assertIn(b" 200 ", line)

    def test_conflicting_duplicate_content_length_is_400(self):
        port, st = self.start()
        body = b'{"messages": [{"role": "user", "content": "hi"}]}'
        n = str(len(body)).encode()
        line, _ = self._post(port, b"Content-Length: " + n + b"\r\nContent-Length: " + str(len(body) + 5).encode() + b"\r\n")
        self.assertIn(b" 400 ", line)
        line, _ = self._post(port, b"Content-Length: " + n + b", " + str(len(body) + 5).encode() + b"\r\n")
        self.assertIn(b" 400 ", line)
        self.assertEqual(st["requests"], [])
        # identical duplicates are not conflicting
        line, _ = self._post(port, b"Content-Length: " + n + b"\r\nContent-Length: " + n + b"\r\n")
        self.assertIn(b" 200 ", line)
        line, _ = self._post(port, b"Content-Length: " + n + b", " + n + b"\r\n")
        self.assertIn(b" 200 ", line)

    def test_slow_client_dropped(self):
        import socket
        import time
        port, _ = self.start({"read_timeout": 1})
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: 100\r\n\r\n{")
            t0 = time.time()
            data = s.recv(65536)            # server gives up on the body and closes
            self.assertLess(time.time() - t0, 8)
        self.assertNotIn(b"200 OK", data)

    def test_transfer_encoding_refused(self):
        port, st = self.start()
        line = self.raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                              b"Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n")
        self.assertIn(b"501", line)
        line = self.raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                              b"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{}")
        self.assertIn(b"501", line)
        self.assertEqual(st["requests"], [])

    def test_short_body_is_400_not_parsed(self):
        import socket
        port, st = self.start({"read_timeout": 5})
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: 50\r\n\r\n{}")
            s.shutdown(socket.SHUT_WR)      # EOF after 2 of 50 bytes; "{}" alone would parse
            data = b""
            while chunk := s.recv(65536):
                data += chunk
        self.assertIn(b" 400 ", data.split(b"\r\n", 1)[0])
        self.assertIn(b"shorter than Content-Length", data)
        self.assertEqual(st["requests"], [])

    def test_trickling_client_hits_overall_deadline(self):
        import socket
        import time
        port, st = self.start({"read_timeout": 0.6})
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: 100\r\n\r\n")
            t0 = time.time()
            s.settimeout(0.15)
            data = b""
            while time.time() - t0 < 10:    # one byte every 0.15 s never trips a per-read timeout (0.6 s)
                try:
                    s.sendall(b" ")
                except OSError:
                    break
                try:
                    data = s.recv(65536)
                    if data:
                        break
                except socket.timeout:
                    pass
            elapsed = time.time() - t0
        self.assertLess(elapsed, 5)
        self.assertIn(b"408", data.split(b"\r\n", 1)[0])
        self.assertEqual(st["requests"], [])

    def test_client_reset_before_408_prints_no_traceback(self):
        # Regression: a client that resets the connection while its body is still incomplete made the 408 reply
        # fail with ConnectionResetError, which escaped to socketserver.handle_error and printed a traceback from
        # the handler thread. A daemon thread still writing to stderr at interpreter shutdown could then abort
        # the process (seen as a flaky SIGABRT from repro r07).
        import contextlib
        import io
        import socket
        import struct
        import time
        port, _ = self.start({"read_timeout": 0.05})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            for _ in range(20):
                s = socket.create_connection(("127.0.0.1", port), timeout=10)
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                          b"Content-Length: 100\r\n\r\n{")
                time.sleep(0.08)                                  # past the deadline: the 408 is on its way
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                s.close()                                         # RST instead of FIN
            time.sleep(0.2)
        self.assertNotIn("Exception occurred during processing of request", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_split_bad_max_tokens_type_is_400(self):
        port, _ = self.start()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = json.dumps({"tbx_mode": "split", "max_tokens": [1],
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json"})[0], 400)

    def test_code_exec_requires_token_even_on_loopback(self):
        old = os.environ.pop("TBX_ROUTER_TOKEN", None)
        try:
            be = [{"name": "a", "url": "http://127.0.0.1:9"}]
            with self.assertRaises(ValueError) as cm:
                R.Router({"router": {"allow_code_exec": True}, "backends": be})
            self.assertIn("bearer token", str(cm.exception))
            for rc in ({"allow_code_exec": True, "auth_token": "t"},
                       {"allow_code_exec": True, "allow_code_exec_without_token": True}):
                R.Router({"router": rc, "backends": be}).stop()
            os.environ["TBX_ROUTER_TOKEN"] = "envtoken"
            R.Router({"router": {"allow_code_exec": True}, "backends": be}).stop()
        finally:
            os.environ.pop("TBX_ROUTER_TOKEN", None)
            if old is not None:
                os.environ["TBX_ROUTER_TOKEN"] = old

    def test_code_exec_token_is_enforced(self):
        port, _ = self.start({"allow_code_exec": True, "allow_unsandboxed": True, "auth_token": "s3cret"})
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json"})[0], 401)
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Authorization": "Bearer s3cret"})[0], 200)

    def test_origin_normalisation(self):
        allowed = {R.normalize_origin("https://App.example:443/"), R.normalize_origin("http://localhost:3000")}
        self.assertEqual(allowed, {"https://app.example", "http://localhost:3000"})
        for o in ("https://app.example", "HTTPS://APP.EXAMPLE", "https://app.example:443", "https://app.example/",
                  "http://LOCALHOST:3000"):
            self.assertTrue(R.origin_allowed(o, allowed), o)
        for o in ("http://app.example", "https://app.example:8443", "https://app.example.evil", "https://evil.example",
                  "https://app.example/path", "https://user@app.example", "app.example", "", "null", "http://x:99999"):
            self.assertFalse(R.origin_allowed(o, allowed), o)
        self.assertEqual(R.normalize_origin("http://[::1]:80"), "http://[::1]")
        with self.assertRaises(ValueError):
            R.Router({"router": {"allowed_origins": ["not an origin"]}, "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        port, _ = self.start({"allowed_origins": ["https://App.example/"]})
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Origin": "https://app.example:443"})[0], 200)
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Origin": "https://app.example:8443"})[0], 403)

    def test_cors_preflight_and_response_headers(self):
        port, st = self.start({"allowed_origins": ["https://App.example"]})
        url = f"http://127.0.0.1:{port}/v1/chat/completions"

        def options(origin):
            req = urllib.request.Request(url, method="OPTIONS", headers={
                **({"Origin": origin} if origin else {}), "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, authorization"})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, {k.lower(): v for k, v in r.headers.items()}
            except urllib.error.HTTPError as e:
                return e.code, {k.lower(): v for k, v in e.headers.items()}
        code, h = options("https://app.example:443")
        self.assertEqual(code, 204)
        self.assertEqual(h["access-control-allow-origin"], "https://app.example")
        self.assertIn("Authorization", h["access-control-allow-headers"])
        self.assertIn("POST", h["access-control-allow-methods"])
        for bad in ("https://evil.example", None):
            code, h = options(bad)
            self.assertEqual(code, 403)
            self.assertNotIn("access-control-allow-origin", h)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Origin": "https://app.example"})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.headers["Access-Control-Allow-Origin"], "https://app.example")
            self.assertIn("Origin", r.headers["Vary"])
        req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertIsNone(r.headers.get("Access-Control-Allow-Origin"))
        self.assertEqual(len(st["requests"]), 2)

    def test_ipv6_loopback_listen(self):
        import socket
        try:
            socket.socket(socket.AF_INET6).close()
            s6 = socket.socket(socket.AF_INET6)
            s6.bind(("::1", 0))
            s6.close()
        except OSError:
            self.skipTest("no IPv6 loopback here")
        srv, _ = fake_backend(["Answer: 1"])
        self.servers.append(srv)
        httpd = R.serve({"backends": [{"name": "a", "url": f"http://127.0.0.1:{srv.server_address[1]}"}]}, "::1", 0)
        serve_in_thread(httpd)
        self.servers.append(httpd)
        with urllib.request.urlopen(f"http://[::1]:{httpd.server_address[1]}/health", timeout=10) as r:
            self.assertEqual(r.status, 200)

    def test_bearer_token(self):
        port, _ = self.start({"auth_token": "s3cret"})
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json"})[0], 401)
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Authorization": "Bearer nope"})[0], 401)
        self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Authorization": "Bearer s3cret"})[0], 200)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:   # health stays open
            self.assertEqual(r.status, 200)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models")
        self.assertEqual(cm.exception.code, 401)

    def test_bearer_check_is_constant_time(self):
        import hmac
        from unittest import mock
        port, _ = self.start({"auth_token": "s3cret"})
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        with mock.patch.object(R.hmac, "compare_digest", wraps=hmac.compare_digest) as cd:
            self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Authorization": "Bearer nope"})[0], 401)
            self.assertEqual(raw_post(url, body, {"Content-Type": "application/json", "Authorization": "Bearer s3cret"})[0], 200)
        self.assertEqual(cd.call_count, 2)
        self.assertEqual(cd.call_args_list[1].args, (b"Bearer s3cret", b"Bearer s3cret"))

    def test_non_loopback_requires_token(self):
        old = os.environ.pop("TBX_ROUTER_TOKEN", None)
        try:
            with self.assertRaises(ValueError):
                R.serve({"backends": [{"name": "a", "url": "http://127.0.0.1:1"}]}, "0.0.0.0", 0)
            os.environ["TBX_ROUTER_TOKEN"] = "envtoken"
            httpd = R.serve({"backends": [{"name": "a", "url": "http://127.0.0.1:1"}]}, "0.0.0.0", 0)
            self.assertEqual(httpd.router.auth_token, "envtoken")
            httpd.server_close()
            httpd.router.stop()
        finally:
            os.environ.pop("TBX_ROUTER_TOKEN", None)
            if old is not None:
                os.environ["TBX_ROUTER_TOKEN"] = old


class PrivateFiles(unittest.TestCase):
    def test_private_dir_and_open(self):
        import stat
        from toolbox import paths
        with tempfile.TemporaryDirectory() as d:
            p = paths.private_dir(os.path.join(d, "a", "logs"))
            self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o700)
            with paths.private_open(p / "x.log", "ab") as fh:
                fh.write(b"1")
            self.assertEqual(stat.S_IMODE(os.stat(p / "x.log").st_mode), 0o600)

    def test_plan_headers_are_private(self):
        import stat
        from pathlib import Path
        from toolbox import trycmd
        from tests.test_try import make_gguf
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.gguf"
            make_gguf(src)
            blob = src.read_bytes()
            orig = trycmd.range_get
            trycmd.range_get = lambda url, n: blob[:n]
            try:
                out = trycmd.fetch_headers("o/r", ["m.gguf"], {"m.gguf": len(blob)}, Path(d) / "models", start=1 << 16)
            finally:
                trycmd.range_get = orig
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(out.parent).st_mode), 0o700)



@unittest.skipUnless(sandbox.bwrap_works() and os.geteuid() != 0, "needs a working bubblewrap and a non-root user")
class SandboxMounts(unittest.TestCase):
    """Every tmpfs bwrap created was writable and unbounded (each defaults to half of RAM, and no rlimit counts it):
    256 MiB into each of /tmp, /dev/shm, /dev, /home, /run, /var/tmp, /srv and /mnt took 2 GiB of host RAM. And
    RLIMIT_FSIZE capped files, not their number: 64 files of 16 MiB put 1 GiB in the host workdir."""

    def test_tmpfs_mounts_are_read_only(self):
        prog = ("import os\nfor d in ('/home', '/run', '/dev', '/sys', '/srv', '/var/tmp', '/mnt', '/media', '/root'):\n"
                "    if os.path.isdir(d):\n"
                "        try:\n            open(os.path.join(d, 'x'), 'w').write('x')\n"
                "        except OSError:\n            continue\n"
                "        raise SystemExit('writable: ' + d)\n"
                "open('/tmp/ok', 'w').write('x'); open('/dev/shm/ok', 'w').write('x')\n"
                "open('/dev/null', 'w').write('x')\n")
        self.assertTrue(sandbox.passes(prog, sandbox.Limits(timeout_s=20, cpu_s=20)))

    def test_scratch_and_workdir_share_one_disk_quota(self):
        prog = ("for i in range(8):\n    open('/tmp/f%d' % i, 'wb').write(b'x' * (15 << 20))\n")
        rc, how = sandbox.run_python(prog, sandbox.Limits(timeout_s=30, cpu_s=30, disk_mib=32))
        self.assertEqual(how, "bwrap")
        self.assertNotEqual(rc, 0)
        ok = "open('/tmp/small', 'wb').write(b'x' * (4 << 20))\n"
        self.assertTrue(sandbox.passes(ok, sandbox.Limits(timeout_s=30, cpu_s=30, disk_mib=32)))

    def test_interpreter_in_a_venv_under_tmp_still_runs(self):
        """The sandbox mounts its own /tmp, which hid a venv living there (true before the scratch change too)."""
        import subprocess
        import sys
        import tempfile
        from naviforge.util import REPO_ROOT
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", d], check=True, timeout=120)
            code = ("import sys; sys.path.insert(0, %r); from naviforge import sandbox; "
                    "print(sandbox.run_python('print(1)', sandbox.Limits(timeout_s=20, cpu_s=20)))" % str(REPO_ROOT))
            r = subprocess.run([os.path.join(d, "bin", "python"), "-c", code], capture_output=True, text=True,
                               timeout=120, cwd="/")
        self.assertIn("(0, 'bwrap')", r.stdout, r.stderr[-500:])

    def test_minimal_root_shows_no_other_top_level_dirs(self):
        argv = sandbox.bwrap_command("/tmp/w", ["python3", "-c", "pass"], minimal_root=True)
        self.assertNotIn(["--ro-bind", "/", "/"], [argv[i:i + 3] for i in range(len(argv) - 2)])
        self.assertIn("/usr", argv)

    def test_hide_covers_a_directory_outside_the_hidden_ones(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            argv = sandbox.bwrap_command("/tmp/w", ["python3"], hide=["/opt" if os.path.isdir("/opt") else d])
        hidden = "/opt" if os.path.isdir("/opt") else os.path.realpath(d)
        self.assertIn(["--tmpfs", hidden], [argv[i:i + 2] for i in range(len(argv) - 1)])
        self.assertIn(["--remount-ro", hidden], [argv[i:i + 2] for i in range(len(argv) - 1)])


class CgroupMemoryLimit(unittest.TestCase):
    """Opt-in memory cgroup around the sandbox (bounds memfd_create and SysV shm, which rlimits do not count)."""

    def setUp(self):
        sandbox._CGROUP.clear()
        self.addCleanup(sandbox._CGROUP.clear)
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        for k in (sandbox.CGROUP_ENV, sandbox.CGROUP_REQUIRE_ENV):
            os.environ.pop(k, None)

    def test_off_by_default(self):
        self.assertEqual(sandbox.cgroup_request(sandbox.Limits()), (None, False))
        with mock.patch.object(sandbox, "cgroup_memory_mode", side_effect=AssertionError("must not probe")):
            self.assertEqual(sandbox.cgroup_wrap(["bwrap", "x"], sandbox.Limits()), ["bwrap", "x"])

    def test_wraps_with_user_scope(self):
        with mock.patch.object(sandbox, "cgroup_memory_mode", return_value="user"):
            got = sandbox.cgroup_wrap(["bwrap", "--", "python3"], sandbox.Limits(cgroup_mem_mib=128))
        self.assertEqual(got, ["systemd-run", "--user", "--scope", "--collect", "--no-ask-password",
                               "-p", "MemoryMax=128M", "-p", "MemorySwapMax=0", "--quiet", "--", "bwrap", "--", "python3"])

    def test_wraps_with_system_scope(self):
        with mock.patch.object(sandbox, "cgroup_memory_mode", return_value="system"):
            got = sandbox.cgroup_wrap(["bwrap"], sandbox.Limits(cgroup_mem_mib=64))
        self.assertEqual(got[:2], ["systemd-run", "--scope"])
        self.assertIn("MemoryMax=64M", got)

    def test_env_var_and_auto(self):
        os.environ[sandbox.CGROUP_ENV] = "256"
        self.assertEqual(sandbox.cgroup_request(sandbox.Limits()), (256, False))
        os.environ[sandbox.CGROUP_ENV] = "auto"
        self.assertEqual(sandbox.cgroup_request(sandbox.Limits(mem_mib=512)), (512, False))
        os.environ[sandbox.CGROUP_ENV] = "off"
        self.assertEqual(sandbox.cgroup_request(sandbox.Limits()), (None, False))
        self.assertEqual(sandbox.cgroup_request(sandbox.Limits(cgroup_mem_mib=0)), (1024, False))

    def test_router_config_key(self):
        self.assertEqual(sandbox.Limits.from_config({"code_exec_cgroup_mem_mib": 300}).cgroup_mem_mib, 300)
        self.assertIsNone(sandbox.Limits.from_config({}).cgroup_mem_mib)
        self.assertTrue(sandbox.Limits.from_config({"code_exec_require_cgroup": True}).require_cgroup)
        with self.assertRaises(ValueError):
            sandbox.Limits.from_config({"code_exec_cgroup_mem_mib": "lots"})

    def test_invalid_values(self):
        for bad in ("many", "-5", "12.5"):
            os.environ[sandbox.CGROUP_ENV] = bad
            with self.assertRaises(ValueError, msg=bad):
                sandbox.cgroup_request(sandbox.Limits())
        os.environ.pop(sandbox.CGROUP_ENV)
        for bad in (-1, "64", True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                sandbox.cgroup_request(sandbox.Limits(cgroup_mem_mib=bad))

    def test_falls_back_with_warning_when_unavailable(self):
        msgs = []
        with mock.patch.object(sandbox, "cgroup_memory_mode", return_value=None):
            got = sandbox.cgroup_wrap(["bwrap"], sandbox.Limits(cgroup_mem_mib=128), warn=msgs.append)
        self.assertEqual(got, ["bwrap"])
        self.assertEqual(len(msgs), 1)
        self.assertIn("without it", msgs[0])

    def test_required_but_unavailable_fails_closed(self):
        with mock.patch.object(sandbox, "cgroup_memory_mode", return_value=None):
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.cgroup_wrap(["bwrap"], sandbox.Limits(cgroup_mem_mib=128, require_cgroup=True))
            os.environ[sandbox.CGROUP_REQUIRE_ENV] = "1"
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.cgroup_wrap(["bwrap"], sandbox.Limits(cgroup_mem_mib=128))

    def test_probe_without_systemd_run(self):
        with mock.patch.object(sandbox.shutil, "which", return_value=None):
            self.assertFalse(sandbox.cgroup_memory_works())

    def _probe(self, stdout, rc=0):
        """cgroup_memory_mode() with systemd-run answering rc/stdout and cgroup v2 present."""
        calls = []

        def fake_run(argv, **kw):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, rc, stdout, "")
        with mock.patch.object(sandbox.shutil, "which", return_value="/usr/bin/systemd-run"), \
             mock.patch.object(sandbox, "Path", lambda p: mock.Mock(is_file=lambda: True)), \
             mock.patch.object(sandbox.subprocess, "run", fake_run):
            return sandbox.cgroup_memory_mode(), calls

    def test_probe_requires_the_limit_to_be_enforced(self):
        """systemd-run exits 0 for -p MemoryMax=... even where the kernel will not apply it (memory controller not
        delegated to the user manager, cgroup_disable=memory). The probe checked only that exit status, so
        require_cgroup could pass with no limit at all; it now reads memory.max inside its own scope."""
        mib = sandbox._PROBE_MIB << 20
        for out, want in (("max\nmax\n", None), ("", None), (f"{mib}\nmax\n", None),
                          (f"{mib}\n0\n", "user"), (f"{mib}\nabsent\n", "user")):
            sandbox._CGROUP.clear()
            mode, calls = self._probe(out)
            self.assertEqual(mode, want, out)
            self.assertIn("/proc/self/cgroup", calls[0][-1])

    def test_failed_probe_is_retried_later_not_every_run(self):
        mode, calls = self._probe("", rc=1)
        self.assertIsNone(mode)
        self.assertEqual(len(calls), 2)                       # user, then system
        mode, calls = self._probe("", rc=1)
        self.assertEqual(calls, [])                           # cached for CGROUP_RETRY_S

    def test_unavailable_cgroup_warns_once_per_process(self):
        with mock.patch.object(sandbox, "cgroup_memory_mode", return_value=None), \
             mock.patch.object(sandbox, "_warn") as warn:
            for _ in range(5):
                sandbox.cgroup_wrap(["bwrap"], sandbox.Limits(cgroup_mem_mib=128))
        self.assertEqual(warn.call_count, 1)

    def test_too_small_limits_are_refused(self):
        os.environ[sandbox.CGROUP_ENV] = "8"
        with self.assertRaises(ValueError):
            sandbox.cgroup_request(sandbox.Limits())
        os.environ.pop(sandbox.CGROUP_ENV)
        with self.assertRaises(ValueError):
            sandbox.cgroup_request(sandbox.Limits(cgroup_mem_mib=32))
        with self.assertRaises(ValueError):
            sandbox.Limits.from_config({"code_exec_cgroup_mem_mib": 8})

    def _fake_systemd_run(self, mode):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, True)
        fake = os.path.join(d, "systemd-run")
        with open(fake, "w") as fh:
            fh.write('#!/bin/sh\nmode=$(cat "$(dirname "$0")/mode")\n'
                     'while [ $# -gt 0 ] && [ "$1" != "--" ]; do shift; done\nshift\n'
                     'if [ "$mode" = ok ]; then exec "$@"; fi\n'
                     'echo "Failed to connect to bus: No medium found" >&2\nexit 1\n')
        os.chmod(fake, 0o755)
        with open(os.path.join(d, "mode"), "w") as fh:
            fh.write(mode)
        os.chmod(d, 0o755)
        return fake

    @unittest.skipUnless(sandbox.bwrap_works() and os.geteuid() != 0, "needs a working bubblewrap and a non-root user")
    def test_scope_that_stops_working_is_a_setup_error_not_a_failure(self):
        """systemd-run exits 1 without running anything when it cannot create the scope (the user manager stopped
        with the last ssh session); that looked like the program failing. A failed recheck now raises."""
        lim = sandbox.Limits(timeout_s=20, cpu_s=20, cgroup_mem_mib=256)
        for mode, recheck, prog, expect in (("ok", True, "pass\n", 0), ("ok", True, "raise SystemExit(3)\n", 3),
                                            ("busfail", True, "pass\n", 1), ("busfail", False, "pass\n", "raise")):
            fake = self._fake_systemd_run(mode)
            with mock.patch.object(sandbox, "cgroup_memory_mode", return_value="user"), \
                 mock.patch.object(sandbox, "_scope_cmd", lambda m, mib, f=fake: [f, "--"]), \
                 mock.patch.object(sandbox, "cgroup_recheck", return_value=recheck):
                if expect == "raise":
                    with self.assertRaises(sandbox.SandboxUnavailable):
                        sandbox.run_python(prog, lim)
                else:
                    self.assertEqual(sandbox.run_python(prog, lim)[0], expect, (mode, prog))

    def test_router_reports_a_bad_cgroup_value_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "p.toml")
            with open(cfg, "w") as fh:
                fh.write('[router]\ncode_exec_cgroup_mem_mib = "lots"\n\n[[backends]]\nname = "b"\n'
                         'url = "http://127.0.0.1:9"\nrole = "speed"\n')
            from naviforge import router
            with self.assertRaises(SystemExit) as ctx:
                router.main(["--config", cfg, "--listen", "127.0.0.1:18779"])
        self.assertTrue(str(ctx.exception.code).startswith("error: "), ctx.exception.code)
        self.assertIn("code_exec_cgroup_mem_mib", str(ctx.exception.code))

    def test_bad_cgroup_env_fails_at_router_startup_not_per_request(self):
        """TBX_SANDBOX_CGROUP_MEM_MIB is read per run, so a bad value (or one under the 64 MiB floor) turned every
        code-checking request into "400 bad request", blaming the client for the server's configuration."""
        for bad in ("abc", "8"):
            os.environ[sandbox.CGROUP_ENV] = bad
            cfg = {"router": {"allow_code_exec": True, "allow_code_exec_without_token": True},
                   "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]}
            with self.assertRaises(ValueError, msg=bad):
                R.serve(cfg, "127.0.0.1", 0)
            with self.assertRaises(sandbox.SandboxUnavailable, msg=bad):   # 503 if it ever reaches a run
                sandbox.run_python("pass\n", sandbox.Limits(), allow_unsandboxed=True)

    def test_lost_scope_fails_closed_until_it_works_again(self):
        """Requested but not required: a scope that stopped mid-life refused the run that found out, then the cached
        failure let later runs go on without any limit. It now refuses until the retried probe passes again."""
        sandbox._CGROUP["mode"] = "user"
        lim = sandbox.Limits(cgroup_mem_mib=128)
        with mock.patch.object(sandbox.shutil, "which", return_value=None):      # probe: no systemd-run now
            self.assertFalse(sandbox.cgroup_recheck())
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.cgroup_wrap(["bwrap"], lim)
        sandbox._CGROUP.pop("failed_at", None)                                   # the retry interval has passed
        with mock.patch.object(sandbox.shutil, "which", return_value="/usr/bin/systemd-run"), \
             mock.patch.object(sandbox, "Path", lambda p: mock.Mock(is_file=lambda: True)), \
             mock.patch.object(sandbox.subprocess, "run", lambda argv, **k: subprocess.CompletedProcess(
                 argv, 0, "%d\n0\n" % (sandbox._PROBE_MIB << 20), "")):
            self.assertEqual(sandbox.cgroup_wrap(["bwrap"], lim)[0], "systemd-run")
        self.assertNotIn("lost", sandbox._CGROUP)

    def test_real_memfd_allocation_is_bounded(self):
        if not sandbox.bwrap_works():
            self.skipTest("bubblewrap does not work here")
        if not sandbox.cgroup_memory_works():
            self.skipTest("no systemd-run memory scope on this host")
        prog = ("import os, sys\n"
                "fd = os.memfd_create('t')\n"
                "n = int(sys.argv[1]) << 20\n"
                "os.ftruncate(fd, n)\n"
                "m = __import__('mmap').mmap(fd, n)\n"
                "for i in range(0, n, 4096):\n"
                "    m[i] = 1\n")
        lim = sandbox.Limits(timeout_s=30, cpu_s=30, mem_mib=4096, cgroup_mem_mib=128, require_cgroup=True)
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "m.py")
            with open(script, "w") as fh:
                fh.write(prog)
            rcs = []
            for mib in (4, 256):
                argv = sandbox.cgroup_wrap(sandbox.bwrap_command(d, [sys.executable, "-I", script, str(mib)]), lim)
                self.assertEqual(argv[0], "systemd-run")
                rcs.append(subprocess.run(argv, env=sandbox.sandbox_env({"PATH": "/usr/bin:/bin"}),
                                          capture_output=True, timeout=60).returncode)
        self.assertEqual(rcs[0], 0)
        self.assertNotEqual(rcs[1], 0)


if __name__ == "__main__":
    unittest.main()
