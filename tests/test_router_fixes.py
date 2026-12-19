"""Regression tests for router bugs found in review of f193bb8.

1. A backend that answers 200 with a non-JSON body was reported to the client as 400 "bad request".
2. Retry merged a reply cut inside a code block with a continuation that restarted the block, so the first-block
   extractor (router best_of_n, eval_modes) picked the truncated code.
3. The judge saw only the first 20,000 characters of the conversation, so in long prompts it never saw the
   question at the end.
4. Tool calls through verifier / retry_verifier (and so the split "code" route, which tools route to) were judged
   on their empty content, failed, and regenerated (3 generator + 3 judge calls); the stream wrapper then dropped
   the tool_calls.
"""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tests.helpers import serve_in_thread
from toolbox import router as R

F3 = chr(96) * 3
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "get_quote", "arguments": "{\"ticker\": \"X\"}"}}


def scripted_backend(gen_replies, judge_replies=None, raw=None):
    """Fake OpenAI server. gen_replies / judge_replies: list of (message dict, finish_reason), cycled.
    raw: bytes to send instead of JSON (status 200). Records every request body."""
    state = {"gen": [], "judge": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = body.get("messages") or []
            is_judge = bool(msgs) and "strict verifier" in (msgs[0].get("content") or "")
            seq = judge_replies if is_judge else gen_replies
            log = state["judge" if is_judge else "gen"]
            log.append(body)
            if raw is not None:
                out = raw
            else:
                msg, finish = seq[(len(log) - 1) % len(seq)]
                out = json.dumps({"id": "x", "choices": [{"index": 0, "message": {"role": "assistant", **msg},
                                                          "finish_reason": finish}],
                                  "usage": {"completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv, state


class Base(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
            if hasattr(s, "router"):
                s.router.stop()

    def backend(self, *a, **k):
        srv, st = scripted_backend(*a, **k)
        self.servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}", st

    def router(self, router_cfg, backends):
        httpd = R.serve({"router": router_cfg, "backends": backends}, "127.0.0.1", 0)
        serve_in_thread(httpd)
        self.servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"

    def post(self, url, body):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()


class UpstreamErrors(Base):
    def test_non_json_upstream_is_502_not_400(self):
        u, _ = self.backend(None, raw=b"<html>proxy error</html>")
        url = self.router({}, [{"name": "a", "url": u}])
        for mode in ("speed", "retry", "verifier"):
            st, body = self.post(url, {"tbx_mode": mode, "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 502, (mode, body))
            self.assertIn("non-JSON", json.loads(body)["error"])

    def test_json_that_is_not_an_object_is_502(self):
        u, _ = self.backend(None, raw=b"[1, 2]")
        url = self.router({}, [{"name": "a", "url": u}])
        self.assertEqual(self.post(url, {"messages": [{"role": "user", "content": "hi"}]})[0], 502)

    def test_all_best_of_n_samples_failing_is_502(self):
        u, _ = self.backend(None, raw=b"not json")
        url = Base.router(self, {"best_of_n": 2}, [{"name": "a", "url": u}])
        st, body = self.post(url, {"tbx_mode": "best_of_n", "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(st, 502, body)
        self.assertIn("best-of-n samples failed", json.loads(body)["error"])

    def test_client_errors_stay_400(self):
        self.assertEqual(R.error_status(KeyError("messages"))[0], 400)
        self.assertEqual(R.error_status(R.UpstreamError("x"))[0], 502)


class RetryMerge(Base):
    CUT = F3 + "python\ndef add(a, b):\n    return a +"
    RESTART = F3 + "python\ndef add(a, b):\n    return a + b\n" + F3

    def test_restarted_block_replaces_the_truncated_one(self):
        merged = R.merge_continuation("Here you go:\n" + self.CUT, self.RESTART)
        self.assertEqual(R.extract_code(merged), "def add(a, b):\n    return a + b\n")
        self.assertEqual(R.extract_code(merged, "last"), "def add(a, b):\n    return a + b\n")
        self.assertTrue(merged.startswith("Here you go:"))          # prose before the cut block is kept

    def test_real_continuation_is_kept(self):
        # continuation closes the open block (odd fence count): genuine continuation, nothing dropped
        merged = R.merge_continuation(self.CUT, "b\n" + F3 + "\nDone.")
        self.assertEqual(merged, self.CUT + "\nb\n" + F3 + "\nDone.")

    def test_text_without_fences_unchanged(self):
        self.assertEqual(R.merge_continuation("step 1 step 2", "so 4"), "step 1 step 2\nso 4")
        # a closed block followed by a new block in the continuation is not touched either
        closed = self.RESTART + "\nexplanation"
        self.assertEqual(R.merge_continuation(closed, self.RESTART), closed + "\n" + self.RESTART)

    def test_retry_mode_end_to_end(self):
        u, st = self.backend([({"content": self.CUT}, "length"), ({"content": self.RESTART}, "stop")])
        url = self.router({}, [{"name": "a", "url": u}])
        status, body = self.post(url, {"tbx_mode": "retry", "max_tokens": 40, "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(R.extract_code(R.message_text(out)), "def add(a, b):\n    return a + b\n")
        self.assertEqual(out["tbx"]["retries"][0]["step"], "continue")
        # the model was still shown its own truncated text when asked to continue
        self.assertEqual(st["gen"][1]["messages"][1]["content"], self.CUT)


class JudgeQuestion(Base):
    def test_short_question_unchanged(self):
        body = {"messages": [{"role": "user", "content": "2+2?"}]}
        self.assertEqual(R.judge_question(body), json.dumps(body["messages"]))

    def test_long_question_keeps_head_and_tail(self):
        long_doc = "HEADMARK " + "filler " * 20000 + " QUESTION: what is the code? TAILMARK"
        q = R.judge_question({"messages": [{"role": "user", "content": long_doc}]})
        self.assertIn("HEADMARK", q)
        self.assertIn("TAILMARK", q)
        self.assertIn("characters omitted", q)
        self.assertLess(len(q), R.JUDGE_QUESTION_CHARS + 100)

    def test_verifier_sends_the_tail_to_the_judge(self):
        g, gs = self.backend([({"content": "Answer: 7"}, "stop")])
        j, js = self.backend(None, judge_replies=[({"content": "ok\nVERDICT: PASS"}, "stop")])
        url = self.router({}, [{"name": "gen", "url": g}, {"name": "judge", "url": j, "role": "judge"}])
        doc = "filler " * 20000 + " QUESTION_AT_THE_END"
        self.post(url, {"tbx_mode": "verifier", "messages": [{"role": "user", "content": doc}]})
        self.assertIn("QUESTION_AT_THE_END", js["judge"][0]["messages"][1]["content"])


class ToolCalls(Base):
    def start(self, mode_cfg):
        g, gs = self.backend([({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls")])
        j, js = self.backend(None, judge_replies=[({"content": "no answer\nVERDICT: FAIL"}, "stop")])
        url = self.router(mode_cfg, [{"name": "gen", "url": g}, {"name": "judge", "url": j, "role": "judge"}])
        return url, gs, js

    BODY = {"messages": [{"role": "user", "content": "price of X?"}],
            "tools": [{"type": "function", "function": {"name": "get_quote"}}]}

    def test_split_code_route_does_not_judge_tool_calls(self):
        url, gs, js = self.start({"default_mode": "split"})
        status, body = self.post(url, self.BODY)
        out = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(out["tbx"]["split"]["route"], "code")              # tools still route to code
        self.assertEqual((len(gs["gen"]), len(js["judge"])), (1, 0))        # was 3 and 3
        self.assertEqual(out["choices"][0]["message"]["tool_calls"], [TOOL_CALL])
        self.assertEqual(out["tbx"]["rounds"][0]["skipped"], "tool_calls")

    def test_verifier_and_retry_verifier_modes(self):
        url, gs, js = self.start({})
        for mode in ("verifier", "retry_verifier"):
            status, body = self.post(url, {**self.BODY, "tbx_mode": mode})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual((len(gs["gen"]), len(js["judge"])), (2, 0))

    def test_stream_wrapper_keeps_tool_calls(self):
        url, _, _ = self.start({"default_mode": "split"})
        status, sse = self.post(url, {**self.BODY, "stream": True})
        self.assertEqual(status, 200)
        chunk = json.loads(sse.split("data: ", 2)[1].split("\n\n")[0])
        choice = chunk["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["delta"]["tool_calls"], [{**TOOL_CALL, "index": 0}])
        self.assertNotIn("content", choice["delta"])
        self.assertTrue(sse.rstrip().endswith("data: [DONE]"))

    def test_sse_chunk_plain_answer_unchanged_shape(self):
        out = {"id": "a", "choices": [{"message": {"content": "hi"}, "finish_reason": "length"}]}
        c = R.sse_chunk(out)["choices"][0]
        self.assertEqual(c["delta"], {"role": "assistant", "content": "hi"})
        self.assertEqual(c["finish_reason"], "length")                      # was hard-coded "stop"



class PortedExtras(Base):
    """Additions on top of the review tests: judge sizes from config, and a reply still cut off is flagged."""

    def test_judge_question_sizes_from_config(self):
        r = R.Router({"router": {"judge_question_chars": 300, "judge_question_head": 100},
                      "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        try:
            self.assertEqual((r.judge_question_chars, r.judge_question_head), (300, 100))
        finally:
            r.stop()
        q = R.judge_question({"messages": [{"role": "user", "content": "A" * 1000 + "LASTQ"}]}, 300, 100)
        self.assertIn("LASTQ", q)
        self.assertLess(len(q), 300 + 60)
        with self.assertRaises(ValueError):
            R.Router({"router": {"judge_question_chars": 100, "judge_question_head": 100},
                      "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})

    def test_still_truncated_after_final_step_is_flagged(self):
        u, _ = self.backend([({"content": "partial"}, "length")])
        url = self.router({}, [{"name": "a", "url": u}])
        status, body = self.post(url, {"tbx_mode": "retry", "max_tokens": 8, "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(body)
        self.assertEqual(status, 200)
        self.assertTrue(out["tbx"]["truncated"])
        self.assertEqual([s["step"] for s in out["tbx"]["retries"]], ["continue", "final"])

class HealthyFlagLocking(unittest.TestCase):
    """Backend._mark_down_if_refused wrote self.healthy without self.lock, while check()
    read and wrote it partly under the lock. Every healthy read/write now takes the lock, so a mark-down waits
    for a health check that holds it, and vice versa."""

    def refused_port(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))          # bound, not listening: connections are refused
        self.addCleanup(s.close)
        return s.getsockname()[1]

    def run_while_locked(self, b, fn):
        done = threading.Event()

        def target():
            try:
                fn()
            finally:
                done.set()
        b.lock.acquire()
        try:
            t = threading.Thread(target=target, daemon=True)
            t.start()
            blocked = not done.wait(0.3)     # True: fn could not proceed while another thread held b.lock
        finally:
            b.lock.release()
        t.join(5)
        self.assertTrue(done.is_set())
        return blocked

    def test_mark_down_on_refused_post_takes_the_lock(self):
        b = R.Backend("a", f"http://127.0.0.1:{self.refused_port()}")
        b.healthy = True

        def call():
            with self.assertRaises(urllib.error.URLError):
                # reserved=True: no reserve()/release(), which take b.lock themselves and would hide whether
                # _mark_down_if_refused takes it (with reserved=False this passed even before the fix)
                b.post("/v1/chat/completions", {"messages": []}, timeout=2, reserved=True)
        self.assertTrue(self.run_while_locked(b, call), "refused post changed healthy without taking b.lock")
        self.assertFalse(b.healthy)

    def test_mark_down_on_refused_stream_takes_the_lock(self):
        b = R.Backend("a", f"http://127.0.0.1:{self.refused_port()}")
        b.healthy = True

        def call():
            with self.assertRaises((urllib.error.URLError, ConnectionRefusedError)):
                b.open_stream("/v1/chat/completions", {"messages": []}, timeout=2)
        self.assertTrue(self.run_while_locked(b, call), "refused stream changed healthy without taking b.lock")
        self.assertFalse(b.healthy)

    def test_health_check_success_takes_the_lock(self):
        srv, _ = scripted_backend([])
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        b = R.Backend("a", f"http://127.0.0.1:{srv.server_address[1]}")
        self.assertTrue(self.run_while_locked(b, lambda: b.check(timeout=2)),
                        "successful /health check set healthy without taking b.lock")
        self.assertTrue(b.healthy)

    def test_readers_take_the_lock(self):
        b = R.Backend("a", "http://127.0.0.1:9")
        b.healthy = True
        self.assertTrue(self.run_while_locked(b, b.is_healthy), "is_healthy read healthy without b.lock")
        r = R.Router({"backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        try:
            rb = r.backends[0]
            rb.healthy = True
            self.assertTrue(self.run_while_locked(rb, lambda: r.pick("speed")),
                            "pick/_choose read healthy without b.lock")
        finally:
            r.stop()

class BestOfNDeadline(Base):
    """_best_of_n submitted b.post(path, q) with the default 600 s timeout and waited on
    f.result() without a limit, unlike retry / verifier, which bound every call by router.mode_deadline."""

    def router(self, **rc):
        r = R.Router({"router": rc, "backends": [{"name": "g", "url": "http://127.0.0.1:9"},
                                                 {"name": "j", "url": "http://127.0.0.1:9", "role": "judge"}]})
        for b in r.backends:
            b.healthy = True
        return r

    def test_samples_get_the_mode_deadline_as_timeout(self):
        from unittest import mock
        r = self.router(mode_deadline=5.0, best_of_n=3)
        timeouts = []

        def post(self_b, path, body, timeout=600.0, reserved=False):
            timeouts.append(timeout)
            return {"choices": [{"message": {"content": "Answer: 1"}, "finish_reason": "stop"}]}
        try:
            with mock.patch.object(R.Backend, "post", post):
                out = r._best_of_n("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})
        finally:
            r.stop()
        self.assertEqual(len(timeouts), 3)
        self.assertTrue(all(t <= 5.0 for t in timeouts), timeouts)
        self.assertEqual(out["tbx"]["select"], "answer_vote")
        self.assertNotIn("deadline_exceeded", out["tbx"])

    def test_default_deadline_keeps_the_old_600s_cap(self):
        from unittest import mock
        r = self.router(best_of_n=2)
        timeouts = []

        def post(self_b, path, body, timeout=600.0, reserved=False):
            timeouts.append(timeout)
            return {"choices": [{"message": {"content": "Answer: 1"}, "finish_reason": "stop"}]}
        try:
            with mock.patch.object(R.Backend, "post", post):
                r._best_of_n("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})
        finally:
            r.stop()
        self.assertEqual(timeouts, [600.0, 600.0])

    def test_slow_sample_is_dropped_at_the_deadline(self):
        from unittest import mock
        r = self.router(mode_deadline=0.5, best_of_n=3)
        release = threading.Event()

        def post(self_b, path, body, timeout=600.0, reserved=False):
            if body.get("seed") == 3:          # third sample ignores its timeout and hangs
                release.wait(10)
            return {"choices": [{"message": {"content": "Answer: 1"}, "finish_reason": "stop"}]}
        try:
            with mock.patch.object(R.Backend, "post", post):
                t0 = time.monotonic()
                out = r._best_of_n("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})
                took = time.monotonic() - t0
        finally:
            release.set()
            r.stop()
        self.assertLess(took, 3.0)
        self.assertEqual(out["tbx"]["ok"], 2)
        self.assertEqual(out["tbx"]["deadline_exceeded"], 1)

    def test_all_samples_late_is_an_error_not_a_hang(self):
        from unittest import mock
        r = self.router(mode_deadline=0.3, best_of_n=2)
        release = threading.Event()

        def post(self_b, path, body, timeout=600.0, reserved=False):
            release.wait(10)
            return {"choices": [{"message": {"content": "Answer: 1"}, "finish_reason": "stop"}]}
        try:
            with mock.patch.object(R.Backend, "post", post):
                t0 = time.monotonic()
                with self.assertRaises(R.DeadlineExceeded) as cm:
                    r._best_of_n("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})
                took = time.monotonic() - t0
        finally:
            release.set()
            r.stop()
        self.assertLess(took, 3.0)
        self.assertIn("mode_deadline", str(cm.exception))
        self.assertEqual(R.error_status(cm.exception)[0], 504)   # a deadline is a timeout, not a bad upstream reply

    def test_deadline_over_http_is_504(self):
        from unittest import mock
        release = threading.Event()

        def post(self_b, path, body, timeout=600.0, reserved=False):
            release.wait(10)
            return {"choices": [{"message": {"content": "Answer: 1"}, "finish_reason": "stop"}]}
        u, _ = self.backend([({"content": "Answer: 1"}, "stop")])
        url = Base.router(self, {"mode_deadline": 0.3, "best_of_n": 2}, [{"name": "a", "url": u}])
        try:
            with mock.patch.object(R.Backend, "post", post):
                status, body = self.post(url, {"tbx_mode": "best_of_n", "messages": [{"role": "user", "content": "q"}]})
        finally:
            release.set()
        self.assertEqual(status, 504, body)

    def test_samples_failing_before_the_deadline_stay_502(self):
        from unittest import mock

        def post(self_b, path, body, timeout=600.0, reserved=False):
            raise ConnectionResetError("reset")
        u, _ = self.backend([({"content": "Answer: 1"}, "stop")])
        url = Base.router(self, {"best_of_n": 2}, [{"name": "a", "url": u}])
        with mock.patch.object(R.Backend, "post", post):
            status, body = self.post(url, {"tbx_mode": "best_of_n", "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(status, 502, body)

    def test_judge_is_bounded_by_the_same_deadline(self):
        from unittest import mock
        r = self.router(mode_deadline=5.0, best_of_n=2)
        calls = []

        def post(self_b, path, body, timeout=600.0, reserved=False):
            judge = "strict verifier" in (body["messages"][0].get("content") or "")
            calls.append((judge, timeout))
            if judge:
                return {"choices": [{"message": {"content": "CHOICE: 2"}, "finish_reason": "stop"}]}
            ans = "def f():\n    return 1\n" if body.get("seed") == 1 else "def f():\n    return 2\n"
            return {"choices": [{"message": {"content": ans}, "finish_reason": "stop"}]}
        try:
            with mock.patch.object(R.Backend, "post", post):
                out = r._best_of_n("/v1/chat/completions", {"messages": [{"role": "user", "content": "write f"}]})
        finally:
            r.stop()
        self.assertEqual(out["tbx"]["select"], "judge")
        judge_timeouts = [t for j, t in calls if j]
        self.assertEqual(len(judge_timeouts), 1)
        self.assertLessEqual(judge_timeouts[0], 5.0)

class CheckRequestNoMutationOnReject(unittest.TestCase):
    """check_request wrote body["tbx_n"] = n before validating tbx_tests, so a request rejected
    for its tbx_tests came back with tbx_n already changed. Validation now finishes before any change to body."""

    def router(self, **rc):
        return R.Router({"router": rc, "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})

    def assert_rejected_untouched(self, r, body, mode, status):
        import copy
        before = copy.deepcopy(body)
        try:
            with self.assertRaises(R.RequestRejected) as cm:
                r.check_request(body, mode)
            self.assertEqual(cm.exception.status, status)
            self.assertEqual(body, before)
            self.assertIs(type(body.get("tbx_n")), type(before.get("tbx_n")))
        finally:
            r.stop()

    def test_bad_tests_after_valid_tbx_n(self):
        r = self.router(allow_code_exec=True, allow_code_exec_without_token=True, allow_unsandboxed=True)
        self.assert_rejected_untouched(r, {"tbx_n": "3", "tbx_tests": "assert True"}, "best_of_n", 400)
        self.assert_rejected_untouched(r, {"tbx_n": 2.0, "tbx_tests": ["x" * (64 * 1024 + 1)]}, "best_of_n", 400)

    def test_tests_disabled_after_valid_tbx_n(self):
        r = self.router()
        self.assert_rejected_untouched(r, {"tbx_n": "2", "tbx_tests": ["assert True"]}, "best_of_n", 403)

    def test_no_sandbox_after_valid_tbx_n(self):
        from unittest import mock
        from toolbox import sandbox
        r = self.router(allow_code_exec=True, allow_code_exec_without_token=True)
        with mock.patch.object(sandbox, "bwrap_works", lambda: False):
            self.assert_rejected_untouched(r, {"tbx_n": "4", "tbx_tests": ["assert True"]}, "best_of_n", 503)

    def test_removed_setup_field(self):
        r = self.router(allow_code_exec=True, allow_code_exec_without_token=True, allow_unsandboxed=True)
        self.assert_rejected_untouched(r, {"tbx_n": "2", "tbx_test_setup": "import os"}, "best_of_n", 400)

    def test_accepted_requests_are_still_normalised(self):
        r = self.router(allow_code_exec=True, allow_code_exec_without_token=True, allow_unsandboxed=True)
        try:
            body = {"tbx_n": "3", "tbx_tests": ["assert True"]}
            r.check_request(body, "best_of_n")
            self.assertEqual(body, {"tbx_n": 3, "tbx_tests": ["assert True"]})
            body = {"tbx_n": "2", "tbx_tests": ["assert True"]}
            r.check_request(body, "speed")
            self.assertEqual(body, {"tbx_n": 2})
        finally:
            r.stop()


if __name__ == "__main__":
    unittest.main()
