import json
import os
import subprocess
import unittest

from tests.helpers import serve_in_thread
from toolbox.util import REPO_ROOT

SCRIPT = str(REPO_ROOT / "bench" / "ext_evals.sh")
SHIM = str(REPO_ROOT / "bench" / "ext_eval_shim.py")


def cool_sysfs(milli=50000):
    """fake_sysfs with a readable junction temperature on both cards."""
    from pathlib import Path

    from tests.helpers import fake_sysfs
    s = fake_sysfs()
    for c in ("card0", "card1"):
        (Path(s) / "class" / "drm" / c / "device" / "hwmon" / "hwmon3" / "temp2_input").write_text(str(milli))
    return s


def run(*args):
    return subprocess.run(["bash", SCRIPT, *args], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "TBX_EVAL_PY": "/nonexistent-python"})


FAKE_PY = """#!/usr/bin/env bash
# stands in for the eval env's python: the shim runs for real, the harnesses exit with FAKE_RC_<module>
case "$*" in
  *ext_eval_shim.py*) exec python3 "$@" ;;
  *evalplus.codegen*) [ -n "${FAKE_KILL_GUARD:-}" ] && { sleep 1.5; pkill -KILL -f -- "--stop $FAKE_KILL_GUARD"; }
                      sleep "${FAKE_SLEEP:-0}"; exit "${FAKE_RC_CODEGEN:-0}" ;;
  *evalplus.evaluate*) exit "${FAKE_RC_EVALUATE:-0}" ;;
  *lm_eval*) exit "${FAKE_RC_LMEVAL:-0}" ;;
esac
exit 99
"""


class ExtEvalsExitCode(unittest.TestCase):
    def run_fake(self, suite, sysfs=None, extra_env=None, out=None, **rcs):
        import socket
        import tempfile
        d = tempfile.mkdtemp(prefix="tbx-ext-")
        py = os.path.join(d, "fakepy")
        with open(py, "w") as fh:
            fh.write(FAKE_PY)
        os.chmod(py, 0o755)
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        env = {**os.environ, "TBX_EVAL_PY": py, "TBX_SHIM_PORT": str(port), **{k: str(v) for k, v in rcs.items()},
               "TBX_SYSFS": sysfs or cool_sysfs(), **(extra_env or {})}
        if "TBX_ABORT_JUNCTION_C" not in (extra_env or {}):
            env.pop("TBX_ABORT_JUNCTION_C", None)
        out = out or os.path.join(d, "out dir")   # a space in the path, too
        r = subprocess.run(["bash", SCRIPT, "--suite", suite, "--base-url", "http://127.0.0.1:9", "--out", out],
                           capture_output=True, text=True, timeout=120, env=env)
        self.out = out
        try:
            with open(os.path.join(out, "summary.txt")) as fh:
                return r, fh.read()
        except FileNotFoundError:          # stopped before any suite (the thermal guard refused to start)
            return r, ""

    def test_thermal_abort_stops_the_shim_and_later_suites(self):
        from pathlib import Path

        s = cool_sysfs()
        (Path(s) / "class" / "drm" / "card1" / "device" / "hwmon" / "hwmon3" / "temp2_input").write_text("101000")
        # sustain 1.5 s (default 5 s), so the fake codegen only needs to stay busy for FAKE_SLEEP=3 s. The guard
        # must outlive the script's 1 s start-up check, so sustain cannot go much below this.
        r, summary = self.run_fake("all", sysfs=s, FAKE_SLEEP=3, TBX_THERMAL_SUSTAIN_S=1.5)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("[humaneval mode=speed] rc=", summary)
        self.assertIn("[mbpp mode=speed] skipped: THERMAL ABORT: card1", summary)
        self.assertIn("[gsm8k mode=speed] skipped: THERMAL ABORT: card1", summary)
        self.assertTrue(os.path.exists(os.path.join(self.out, ".thermal-stop")))

    def test_guard_that_dies_mid_run_stops_later_suites(self):
        """The guard was only checked at start; if it died later (crash, OOM kill) the run went on unguarded."""
        import tempfile
        marker = tempfile.mkdtemp(prefix="tbx-guardkill-")
        out = os.path.join(marker, "out dir")
        r, summary = self.run_fake("all", FAKE_SLEEP=3, FAKE_KILL_GUARD=os.path.join(out, ".thermal-stop"),
                                   out=out)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("[mbpp mode=speed] skipped: THERMAL GUARD EXITED", summary)
        self.assertIn("[gsm8k mode=speed] skipped: THERMAL GUARD EXITED", summary)

    def test_bad_sustain_or_interval_is_refused(self):
        for k, v in (("TBX_THERMAL_SUSTAIN_S", "nan"), ("TBX_THERMAL_SUSTAIN_S", "inf"),
                     ("TBX_THERMAL_INTERVAL_S", "-1"), ("TBX_THERMAL_INTERVAL_S", "0")):
            r, summary = self.run_fake("gsm8k", **{k: v})
            self.assertEqual(r.returncode, 2, (k, v, r.stderr))
            self.assertIn("invalid TBX_THERMAL_", r.stderr)

    def test_cool_cards_and_guard_off(self):
        r, summary = self.run_fake("gsm8k", sysfs=cool_sysfs())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("THERMAL ABORT", summary)
        r, summary = self.run_fake("gsm8k", sysfs=cool_sysfs(), extra_env={"TBX_ABORT_JUNCTION_C": "off"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("thermal guard off", r.stderr)

    def test_unreadable_temperatures_fail_closed(self):
        """The guard skipped unreadable temperatures and ran unguarded; now it refuses to start."""
        from tests.helpers import fake_sysfs
        r, summary = self.run_fake("gsm8k", sysfs=fake_sysfs())     # cards, but no temperature files
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("thermal guard exited at start", r.stderr)
        self.assertEqual(summary, "")
        with open(os.path.join(self.out, "thermal.log")) as fh:
            self.assertIn("refusing to run unguarded", fh.read())
        r, summary = self.run_fake("gsm8k", sysfs=fake_sysfs(), extra_env={"TBX_THERMAL_ALLOW_UNREADABLE": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)                 # explicit override: warned, not aborted
        with open(os.path.join(self.out, "thermal.log")) as fh:
            self.assertIn("no junction temperature readable", fh.read())

    def test_no_cards_on_a_local_endpoint_fails_closed(self):
        import tempfile
        r, summary = self.run_fake("gsm8k", sysfs=tempfile.mkdtemp(prefix="tbx-nosysfs-"))
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("no amdgpu cards", r.stderr)
        self.assertEqual(summary, "")

    def test_all_suites_ok_exit_zero(self):
        r, summary = self.run_fake("all")
        self.assertEqual(r.returncode, 0, r.stderr)
        for s in ("humaneval", "mbpp", "gsm8k"):
            self.assertIn(f"[{s} mode=speed] rc=0", summary)
        self.assertIn("shim stats:", summary)

    def test_failure_is_reported_and_later_suites_still_run(self):
        r, summary = self.run_fake("all", FAKE_RC_EVALUATE=1)
        self.assertEqual(r.returncode, 1)
        self.assertIn("[humaneval mode=speed] rc=1", summary)
        self.assertIn("[gsm8k mode=speed] rc=0", summary)        # kept going after the failure
        self.assertIn("FAILED suites: humaneval mbpp", summary)
        r, summary = self.run_fake("humaneval", FAKE_RC_CODEGEN=3)
        self.assertEqual(r.returncode, 1)
        self.assertIn("[humaneval mode=speed] rc=3", summary)


class ExtEvalsDryRun(unittest.TestCase):
    def test_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", SCRIPT]).returncode, 0)

    def test_dry_run_all_suites_no_network(self):
        r = run("--suite", "all", "--mode", "retry", "--limit", "200", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("evalplus.codegen --model tbx-retry --dataset humaneval --backend openai", r.stdout)
        self.assertIn("--dataset mbpp", r.stdout)
        self.assertIn("evalplus.evaluate --dataset mbpp", r.stdout)
        self.assertIn("lm_eval --model local-chat-completions", r.stdout)
        self.assertIn("--tasks gsm8k", r.stdout)
        self.assertIn("--limit 200", r.stdout)
        self.assertIn("--mode retry", r.stdout)

    def test_base_url_v1_suffix_and_id_range(self):
        r = run("--base-url", "http://127.0.0.1:18080/v1", "--id-range", "0", "20", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--upstream http://127.0.0.1:18080 ", r.stdout)
        self.assertIn("--id-range [0,20]", r.stdout.replace("\\", ""))

    def test_invalid_thermal_limit_is_refused(self):
        for bad in ("100C", "hot", "0", "-1", "nan", "1000"):
            r = subprocess.run(["bash", SCRIPT, "--dry-run"], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "TBX_ABORT_JUNCTION_C": bad})
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("invalid TBX_ABORT_JUNCTION_C", r.stderr)
        for ok in ("off", "95"):
            r = subprocess.run(["bash", SCRIPT, "--dry-run"], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "TBX_ABORT_JUNCTION_C": ok})
            self.assertEqual(r.returncode, 0, ok)

    def test_rejects_bad_args(self):
        for bad in (["--mode", "bogus"], ["--suite", "bogus"], ["--lmeval-model", "hf"], ["--nope"]):
            self.assertEqual(run(*bad, "--dry-run").returncode, 2, bad)

    def test_shim_repairs_reasoning_only_replies(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("shim", SHIM)
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)
        stats = {k: 0 for k in ("requests", "null_content", "reasoning_only", "recovered_from_reasoning", "finish_length")}
        d = {"choices": [{"message": {"content": None, "reasoning_content": "hmm</think>\n42"}}]}
        out = shim.fix_response(d, stats)
        self.assertEqual(out["choices"][0]["message"]["content"], "42")
        d = {"choices": [{"message": {"content": "ok"}}]}
        self.assertEqual(shim.fix_response(d, stats)["choices"][0]["message"]["content"], "ok")
        self.assertEqual(stats["recovered_from_reasoning"], 1)
        json.dumps(stats)

    def load_shim(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("shim", SHIM)
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)
        return shim

    def test_unterminated_reasoning_is_not_promoted(self):
        shim = self.load_shim()
        stats = {}
        d = {"choices": [{"message": {"content": "", "reasoning_content": "let me think... the answer might be 41"},
                          "finish_reason": "length"}]}
        out = shim.fix_response(d, stats)
        self.assertEqual(out["choices"][0]["message"]["content"], "")
        self.assertEqual((stats["unterminated_reasoning"], stats["recovered_from_reasoning"], stats["reasoning_only"],
                          stats["finish_length"]), (1, 0, 1, 1))

    def test_only_chat_completion_json_is_repaired(self):
        shim = self.load_shim()
        chat = {"object": "chat.completion", "choices": [{"message": {"content": None}}]}
        self.assertTrue(shim.is_chat_completion("/v1/chat/completions", "application/json; charset=utf-8", chat))
        self.assertTrue(shim.is_chat_completion("/v1/chat/completions?x=1", "application/json", {"choices": []}))
        self.assertFalse(shim.is_chat_completion("/v1/completions", "application/json", chat))
        self.assertFalse(shim.is_chat_completion("/v1/chat/completions", "text/event-stream", chat))
        self.assertFalse(shim.is_chat_completion("/v1/chat/completions", "application/json", None))
        self.assertFalse(shim.is_chat_completion("/v1/chat/completions", "application/json", {"choices": "x"}))
        self.assertFalse(shim.is_chat_completion("/v1/chat/completions", "application/json",
                                                 {"object": "text_completion", "choices": []}))

    def test_proxy_leaves_non_chat_responses_untouched(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import urllib.request
        shim = self.load_shim()
        raw = b'{"choices": [{"text": null}], "object": "text_completion"}'

        class Up(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = raw if self.path.endswith("/v1/completions") else \
                    b'{"object": "chat.completion", "choices": [{"message": {"content": null}}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        up = ThreadingHTTPServer(("127.0.0.1", 0), Up)
        stats = {k: 0 for k in shim.STAT_KEYS}
        sh = ThreadingHTTPServer(("127.0.0.1", 0), shim.make_handler(f"http://127.0.0.1:{up.server_port}", None, False,
                                                                       10, stats, threading.Lock()))
        for s in (up, sh):
            serve_in_thread(s)
        try:
            def post(path):
                req = urllib.request.Request(f"http://127.0.0.1:{sh.server_port}{path}", data=b'{"prompt": "x"}',
                                             headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.read()
            self.assertEqual(post("/v1/completions"), raw)
            self.assertEqual(json.loads(post("/v1/chat/completions"))["choices"][0]["message"]["content"], "")
            self.assertEqual(stats["null_content"], 1)
        finally:
            for s in (up, sh):
                s.shutdown()
                s.server_close()
