import json
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tests.helpers import serve_in_thread
from toolbox import router as R


def fake_backend(answers, judge_verdicts=None):
    """Loopback fake OpenAI server. answers: list cycled per request; judge_verdicts for judge prompts."""
    state = {"i": 0, "j": 0, "requests": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(body)
            msgs = body.get("messages") or []
            is_judge = msgs and "strict verifier" in (msgs[0].get("content") or "")
            if is_judge:
                text = judge_verdicts[min(state["j"], len(judge_verdicts) - 1)]
                state["j"] += 1
            else:
                text = answers[state["i"] % len(answers)]
                state["i"] += 1
            finish = "stop"
            if text.startswith("LEN:"):
                text, finish = text[4:], "length"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for w in text.split(" "):
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": w + " "}}]}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            msg = {"role": "assistant", "content": text}
            if text.startswith("TOOL:"):     # a tool call instead of an answer
                msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": text[5:], "arguments": "{}"}}]}
                finish = "tool_calls"
            out = json.dumps({"id": "x", "choices": [{"index": 0, "message": msg,
                                            "finish_reason": finish}],
                              "usage": {"completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv, state


def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status, r.read()


class Extraction(unittest.TestCase):
    def test_extract(self):
        self.assertEqual(R.extract_answer("blah \\boxed{42} end"), "42")
        self.assertEqual(R.extract_answer("<think>7</think>Final answer: 12."), "12")
        self.assertEqual(R.extract_answer("so it is 1,234 apples"), "1234")

    def test_majority(self):
        idx, votes = R.majority(["12", "12.0", "13", "Answer"])
        self.assertEqual(idx, 0)
        self.assertEqual(votes["12"], 2)


class RouterHTTP(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
            if hasattr(s, "router"):
                s.router.stop()

    def start(self, cfg):
        httpd = R.serve(cfg, "127.0.0.1", 0)
        serve_in_thread(httpd)
        self.servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}", httpd.router

    def backend(self, *a, **k):
        srv, st = fake_backend(*a, **k)
        self.servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}", st

    def test_speed_and_models_and_health(self):
        u, _ = self.backend(["Answer: 5"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        st, body = post(url + "/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(json.loads(body)["tbx"]["backend"], "a")
        with urllib.request.urlopen(url + "/v1/models") as r:
            self.assertIn("tbx-best_of_n", r.read().decode())
        with urllib.request.urlopen(url + "/health") as r:
            self.assertEqual(json.loads(r.read())["status"], "ok")

    def test_best_of_n_majority_across_backends(self):
        u1, s1 = self.backend(["Answer: 7", "Answer: 7"])
        u2, s2 = self.backend(["Answer: 9", "Answer: 7"])
        url, _ = self.start({"router": {"best_of_n": 4},
                             "backends": [{"name": "a", "url": u1}, {"name": "b", "url": u2}]})
        st, body = post(url + "/v1/chat/completions", {"model": "tbx-best_of_n", "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(body)
        self.assertEqual(out["tbx"]["answer"], "7")
        self.assertEqual(out["tbx"]["votes"]["7"], 3)
        self.assertEqual(len(s1["requests"]) + len(s2["requests"]), 4)
        seeds = {r["seed"] for r in s1["requests"] + s2["requests"]}
        self.assertEqual(len(seeds), 4)

    def test_verifier_retries_then_passes(self):
        g, gs = self.backend(["wrong", "right"])
        j, js = self.backend(["unused"], judge_verdicts=["bad\nVERDICT: FAIL", "ok\nVERDICT: PASS"])
        url, _ = self.start({"router": {"verifier_rounds": 2},
                             "backends": [{"name": "gen", "url": g, "role": "speed"},
                                          {"name": "judge", "url": j, "role": "judge"}]})
        st, body = post(url + "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "q"}]},
                        {"X-TBX-Mode": "verifier"})
        out = json.loads(body)
        self.assertEqual(R.message_text(out), "right")
        self.assertEqual([r["pass"] for r in out["tbx"]["rounds"]], [False, True])
        self.assertEqual(len(js["requests"]), 2)
        self.assertEqual(len(gs["requests"]), 2)

    def test_retry_continues_after_length_cutoff(self):
        u, st = self.backend(["LEN:step 1 step 2", "so the answer is \\boxed{4}"])
        url, _ = self.start({"router": {"retry_factor": 2}, "backends": [{"name": "a", "url": u}]})
        _, body = post(url + "/v1/chat/completions", {"model": "tbx-retry", "max_tokens": 100,
                                                       "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(body)
        self.assertEqual(R.message_text(out), "step 1 step 2\nso the answer is \\boxed{4}")
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertEqual(out["usage"]["completion_tokens"], 10)
        self.assertEqual(out["tbx"]["retries"], [{"step": "continue", "max_tokens": 200, "finish": "stop"}])
        second = st["requests"][1]
        self.assertEqual(second["max_tokens"], 200)
        self.assertEqual([m["role"] for m in second["messages"]], ["user", "assistant", "user"])
        self.assertEqual(second["messages"][1]["content"], "step 1 step 2")

    def test_retry_forces_final_answer_and_skips_when_not_cut(self):
        u, st = self.backend(["LEN:a", "LEN:b", "Answer: 3"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        _, body = post(url + "/v1/chat/completions", {"model": "tbx-retry", "max_tokens": 50,
                                                       "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(body)
        self.assertEqual([s["step"] for s in out["tbx"]["retries"]], ["continue", "final"])
        self.assertEqual(st["requests"][2]["max_tokens"], 256)
        self.assertTrue(R.message_text(out).endswith("Answer: 3"))
        u2, st2 = self.backend(["Answer: 1"])
        url2, _ = self.start({"backends": [{"name": "a", "url": u2}]})
        _, body = post(url2 + "/v1/chat/completions", {"model": "tbx-retry", "messages": [{"role": "user", "content": "q"}]})
        self.assertNotIn("retries", json.loads(body)["tbx"])
        self.assertEqual(len(st2["requests"]), 1)

    def test_retry_verifier_retries_generator_before_judging(self):
        g, gs = self.backend(["LEN:half", "rest. Answer: 2"])
        j, js = self.backend(["unused"], judge_verdicts=["ok\nVERDICT: PASS"])
        url, _ = self.start({"backends": [{"name": "gen", "url": g, "role": "speed"},
                                          {"name": "judge", "url": j, "role": "judge"}]})
        _, body = post(url + "/v1/chat/completions", {"model": "tbx-retry_verifier", "max_tokens": 40,
                                                       "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(body)
        self.assertEqual(out["tbx"]["mode"], "retry_verifier")
        self.assertEqual(len(gs["requests"]), 2)
        self.assertIn("half\nrest. Answer: 2", js["requests"][0]["messages"][1]["content"])

    def test_quality_prefers_quality_role_and_falls_back(self):
        a, sa = self.backend(["fast"])
        b, sb = self.backend(["slow-good"])
        url, router = self.start({"backends": [{"name": "a", "url": a, "role": "speed"},
                                               {"name": "b", "url": b, "role": "quality"}]})
        st, body = post(url + "/v1/chat/completions", {"tbx_mode": "quality", "messages": []})
        self.assertEqual(json.loads(body)["tbx"]["backend"], "b")
        router._stop.set()          # stop the health loop first, or it can re-mark b healthy (flaky before)
        time.sleep(0.3)
        router.backends[1].healthy = False
        st, body = post(url + "/v1/chat/completions", {"tbx_mode": "quality", "messages": []})
        self.assertEqual(json.loads(body)["tbx"]["backend"], "a")

    def test_stream_passthrough(self):
        u, _ = self.backend(["one two three"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        st, body = post(url + "/v1/chat/completions", {"stream": True, "messages": []})
        self.assertIn(b"three", body)
        self.assertIn(b"[DONE]", body)

    def test_bad_mode_and_unhealthy(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))     # bound, never listening: connections are refused, nothing else can take it
        self.addCleanup(s.close)
        url, router = self.start({"backends": [{"name": "dead", "url": f"http://127.0.0.1:{s.getsockname()[1]}"}]})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            post(url + "/v1/chat/completions", {"tbx_mode": "nope", "messages": []})
        self.assertEqual(cm.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            post(url + "/v1/chat/completions", {"messages": []})
        self.assertEqual(cm.exception.code, 503)

    def test_tbx_model_name_not_forwarded(self):
        u, state = self.backend(["ok"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        st, _ = post(url + "/v1/chat/completions", {"model": "tbx-speed", "messages": []})
        self.assertEqual(st, 200)
        self.assertNotIn("model", state["requests"][-1])
        # any incoming model name (e.g. a llama-swap preset id) is dropped unless the backend sets one
        post(url + "/v1/chat/completions", {"model": "my-model", "messages": []})
        self.assertNotIn("model", state["requests"][-1])

    def test_incoming_model_dropped_unless_backend_sets_one(self):
        u, state = self.backend(["ok"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        for name in ("iq3-single", "qwen-split", "tbx-speed"):
            st, _ = post(url + "/v1/chat/completions", {"model": name, "messages": []})
            self.assertEqual(st, 200)
            self.assertNotIn("model", state["requests"][-1])
        # streaming path (speed/quality passthrough)
        st, _ = post(url + "/v1/chat/completions", {"model": "iq3-single", "stream": True, "messages": []})
        self.assertEqual(st, 200)
        self.assertNotIn("model", state["requests"][-1])
        # a backend that configures its own model name gets that name, not the incoming one
        u2, state2 = self.backend(["ok"])
        url2, _ = self.start({"backends": [{"name": "b", "url": u2, "model": "backend-model"}]})
        post(url2 + "/v1/chat/completions", {"model": "iq3-single", "messages": []})
        self.assertEqual(state2["requests"][-1].get("model"), "backend-model")
        post(url2 + "/v1/chat/completions", {"model": "iq3-single", "stream": True, "messages": []})
        self.assertEqual(state2["requests"][-1].get("model"), "backend-model")

    def test_refused_connection_marks_backend_down(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))          # bound, not listening: connections are refused
        port = s.getsockname()[1]
        try:
            b = R.Backend("a", f"http://127.0.0.1:{port}")
            b.healthy = True
            b.last_busy_end = time.time()  # the busy-grace that used to keep a dead backend "healthy"
            with self.assertRaises(urllib.error.URLError):
                b.post("/v1/chat/completions", {"messages": []}, timeout=2)
            self.assertFalse(b.healthy)
            self.assertEqual(b.inflight, 0)
            b.healthy = True
            with self.assertRaises(urllib.error.URLError):
                b.open_stream("/v1/chat/completions", {"messages": []}, timeout=2)
            self.assertFalse(b.healthy)
        finally:
            s.close()

    def test_health_check_brings_a_refused_backend_back(self):
        srv, _ = fake_backend(["ok"])
        try:
            b = R.Backend("a", f"http://127.0.0.1:{srv.server_address[1]}")
            b.healthy = False          # as after a refused connection
            b.last_busy_end = time.time()
            self.assertTrue(b.check(timeout=2))
            self.assertTrue(b.healthy)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_timeout_does_not_mark_backend_down(self):
        from unittest import mock
        b = R.Backend("a", "http://127.0.0.1:9")
        b.healthy = True
        with mock.patch("naviforge.util.urlopen", side_effect=urllib.error.URLError(TimeoutError())):
            with self.assertRaises(urllib.error.URLError):
                b.post("/x", {})
        self.assertTrue(b.healthy)       # slow is not dead

    def test_busy_backend_not_marked_down_when_health_times_out(self):
        b = R.Backend("a", "http://127.0.0.1:9")
        b.healthy = True
        b.inflight = 1          # a long prefill is running; /health cannot answer
        self.assertTrue(b.check(timeout=0.2))
        b.inflight = 0          # idle and unreachable => really down
        self.assertFalse(b.check(timeout=0.2))

    def test_health_failure_right_after_busy_request_keeps_backend_up(self):
        import time
        b = R.Backend("a", "http://127.0.0.1:9")
        b.healthy = True
        b.last_busy_end = time.time()   # long request just finished, /health still unanswered
        self.assertTrue(b.check(timeout=0.2))
        b.last_busy_end = time.time() - 60   # idle for a minute and unreachable => down
        self.assertFalse(b.check(timeout=0.2))

    def test_no_backends_rejected(self):
        with self.assertRaises(ValueError):
            R.Router({"backends": []})



class ReasoningOnlyTests(unittest.TestCase):
    # Shape of a real Citron reply through the split preset: thinking used the whole 256-token budget.
    REPLY = {"choices": [{"index": 0, "finish_reason": "length",
                          "message": {"role": "assistant", "content": "",
                                      "reasoning_content": "The user wants a Python function..."}}],
             "usage": {"completion_tokens": 256}}

    def test_detects_reasoning_only_and_adds_note(self):
        import copy
        r = R.annotate_reasoning(copy.deepcopy(self.REPLY))
        self.assertTrue(R.reasoning_only(self.REPLY))
        self.assertEqual(r["tbx"]["empty_content"], "reasoning_only")
        self.assertIn("max_tokens", r["tbx"]["note"])
        self.assertEqual(R.message_text(r), "")  # reasoning is never passed off as the answer

    def test_normal_reply_untouched(self):
        ok = {"choices": [{"finish_reason": "stop", "message": {"content": "Answer: 5", "reasoning_content": "x"}}]}
        self.assertFalse(R.reasoning_only(ok))
        self.assertNotIn("tbx", R.annotate_reasoning(dict(ok)))

    def test_reasoning_only_but_stopped_has_no_length_note(self):
        r = {"choices": [{"finish_reason": "stop", "message": {"content": " ", "reasoning_content": "hm"}}]}
        out = R.annotate_reasoning(r)
        self.assertEqual(out["tbx"]["empty_content"], "reasoning_only")
        self.assertNotIn("note", out["tbx"])


    def test_retry_asks_again_without_reasoning(self):
        import copy
        from unittest import mock
        r = R.Router({"backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        answer = {"choices": [{"finish_reason": "stop", "message": {"content": "Answer: 5"}}],
                  "usage": {"completion_tokens": 10}}
        sent = []

        def post(path, body, timeout=600.0, reserved=False):
            sent.append(copy.deepcopy(body))
            return copy.deepcopy(self.REPLY if len(sent) == 1 else answer)
        try:
            b = r.backends[0]
            with mock.patch.object(b, "post", post):
                out = r._post_with_retry(b, "/v1/chat/completions",
                                         {"messages": [{"role": "user", "content": "q"}], "max_tokens": 256,
                                          "chat_template_kwargs": {"enable_thinking": True}})
        finally:
            r.stop()
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[1]["reasoning_effort"], "off")
        self.assertFalse(sent[1]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(sent[1]["messages"], [{"role": "user", "content": "q"}])   # no empty "continue" turn
        self.assertEqual(R.message_text(out), "Answer: 5")
        self.assertEqual(out["tbx"]["retries"], [{"step": "no_reasoning", "max_tokens": 256, "finish": "stop"}])
        self.assertEqual(out["usage"]["completion_tokens"], 266)

class RetryUsageTotal(unittest.TestCase):
    """After a retry merge, total_tokens can be missing or null."""

    def run_retry(self, first_usage, second_usage):
        import copy
        from unittest import mock
        r = R.Router({"backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        replies = [
            {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "part one"}}],
             "usage": dict(first_usage)},
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": " part two"}}],
             "usage": dict(second_usage)},
        ]
        n = []

        def post(path, body, timeout=600.0, reserved=False):
            n.append(1)
            return copy.deepcopy(replies[min(len(n), 2) - 1])
        try:
            with mock.patch.object(r.backends[0], "post", post):
                return r._post_with_retry(r.backends[0], "/v1/chat/completions",
                                          {"messages": [{"role": "user", "content": "q"}], "max_tokens": 64})
        finally:
            r.stop()

    def test_total_filled_when_omitted_or_null(self):
        out = self.run_retry({"prompt_tokens": 20, "completion_tokens": 64},
                             {"prompt_tokens": 90, "completion_tokens": 10})
        self.assertEqual(out["usage"]["total_tokens"], 110 + 74)
        out = self.run_retry({"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": None},
                             {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": None})
        self.assertEqual(out["usage"]["total_tokens"], 184)

    def test_total_filled_when_one_side_omits_it(self):
        out = self.run_retry({"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84},
                             {"prompt_tokens": 90, "completion_tokens": 10})
        self.assertEqual(out["usage"]["total_tokens"], 184)

    def test_reported_total_kept(self):
        out = self.run_retry({"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84},
                             {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100})
        self.assertEqual(out["usage"]["total_tokens"], 184)


class ErrorMapping(unittest.TestCase):
    def test_status_mapping(self):
        import io
        import socket
        import urllib.error
        he = urllib.error.HTTPError("http://b", 500, "boom", {}, io.BytesIO(b"model exploded"))
        self.assertEqual(R.error_status(he), (502, "backend HTTP 500: model exploded"))
        self.assertEqual(R.error_status(urllib.error.URLError(socket.timeout("t")))[0], 504)
        self.assertEqual(R.error_status(TimeoutError())[0], 504)
        self.assertEqual(R.error_status(urllib.error.URLError(ConnectionRefusedError()))[0], 502)
        self.assertEqual(R.error_status(R.NoBackend("x"))[0], 503)
        self.assertEqual(R.error_status(KeyError("messages"))[0], 400)
        self.assertEqual(R.error_status(R.RequestRejected(415, "x"))[0], 415)
        self.assertEqual(R.error_status(ZeroDivisionError())[0], 500)


class StreamErrors(unittest.TestCase):
    setUp, tearDown, start = RouterHTTP.setUp, RouterHTTP.tearDown, RouterHTTP.start

    def _error_backend(self, status):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"nope")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        serve_in_thread(srv)
        self.servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    def test_stream_upstream_http_error_is_clean_json(self):
        url, _ = self.start({"backends": [{"name": "a", "url": self._error_backend(500)}]})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            post(url + "/v1/chat/completions", {"stream": True, "messages": []})
        self.assertEqual(cm.exception.code, 502)
        self.assertEqual(cm.exception.headers["Content-Type"], "application/json")
        self.assertIn("backend HTTP 500", json.loads(cm.exception.read())["error"])

    def test_non_stream_upstream_error_is_502(self):
        url, _ = self.start({"backends": [{"name": "a", "url": self._error_backend(404)}]})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            post(url + "/v1/chat/completions", {"messages": []})
        self.assertEqual(cm.exception.code, 502)


class NoInPlaceMutation(unittest.TestCase):
    """Backend.post / open_stream and the retry path must not change the caller's body."""

    def test_post_and_open_stream_copy_the_body(self):
        import copy
        srv, st = fake_backend(["ok"])
        self.addCleanup(srv.shutdown)
        b = R.Backend("a", f"http://127.0.0.1:{srv.server_address[1]}")
        body = {"model": "preset-id", "messages": [{"role": "user", "content": "q"}], "stream": True}
        before = copy.deepcopy(body)
        b.post("/v1/chat/completions", {**body, "stream": False})
        with b.open_stream("/v1/chat/completions", body) as r:
            r.read()
        self.assertEqual(body, before)
        self.assertNotIn("model", st["requests"][-1])

    def test_retry_reuses_the_original_body(self):
        import copy
        srv, st = fake_backend(["LEN:a", "LEN:b", "done"])
        self.addCleanup(srv.shutdown)
        router = R.Router({"backends": [{"name": "a", "url": f"http://127.0.0.1:{srv.server_address[1]}"}]})
        self.addCleanup(router.stop)
        b = router.backends[0]
        body = {"max_tokens": 50, "messages": [{"role": "user", "content": "q"}]}
        before = copy.deepcopy(body)
        router._post_with_retry(b, "/v1/chat/completions", body)
        self.assertEqual(body, before)
        # each retry starts from the original conversation, not from the previous retry's messages
        self.assertEqual([len(r["messages"]) for r in st["requests"]], [1, 3, 3])
        self.assertEqual(st["requests"][2]["messages"][1]["content"], "a\nb")   # everything so far
        self.assertEqual(st["requests"][1]["messages"][0], before["messages"][0])


class InflightAccounting(unittest.TestCase):
    setUp, tearDown, start, backend = RouterHTTP.setUp, RouterHTTP.tearDown, RouterHTTP.start, RouterHTTP.backend

    def router(self, n=2):
        r = R.Router({"backends": [{"name": f"b{i}", "url": "http://127.0.0.1:9"} for i in range(n)]})
        for b in r.backends:
            b.healthy = True
        return r

    def test_pick_reserves_under_the_lock(self):
        r = self.router(2)
        try:
            a = r.pick("speed", reserve=True)
            b = r.pick("speed", reserve=True)     # sees the first reservation: the other backend
            self.assertNotEqual(a.name, b.name)
            self.assertEqual([x.inflight for x in r.backends], [1, 1])
            a.release()
            b.release()
            self.assertEqual([x.inflight for x in r.backends], [0, 0])
            self.assertGreater(a.last_busy_end, 0)
        finally:
            r.stop()

    def test_concurrent_picks_spread_evenly(self):
        r = self.router(4)
        go = threading.Barrier(16)
        got = []

        def worker():
            go.wait()
            got.append(r.pick("speed", reserve=True).name)
        try:
            ts = [threading.Thread(target=worker) for _ in range(16)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(sorted(b.inflight for b in r.backends), [4, 4, 4, 4])
        finally:
            r.stop()

    def test_use_releases_on_error(self):
        r = self.router(1)
        try:
            with self.assertRaises(OSError):
                with r.use("speed") as b:
                    self.assertEqual(b.inflight, 1)
                    b.post("/v1/chat/completions", {"messages": []}, timeout=0.5, reserved=True)   # port 9: refused
            self.assertEqual(r.backends[0].inflight, 0)
        finally:
            r.stop()

    def test_stream_and_modes_leave_inflight_at_zero(self):
        u, _ = self.backend(["Answer: 1"], judge_verdicts=["VERDICT: PASS"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        for mode, stream in (("speed", True), ("speed", False), ("retry", False), ("verifier", False)):
            st, _ = post(url + "/v1/chat/completions", {"tbx_mode": mode, "stream": stream,
                                                        "messages": [{"role": "user", "content": "q"}]})
            self.assertEqual(st, 200, mode)
        b = self.servers[-1].router.backends[0]
        self.assertEqual(b.inflight, 0)
        self.assertGreater(b.last_busy_end, 0)

class BestOfNTestDeadline(unittest.TestCase):
    def router(self, **rc):
        r = R.Router({"router": {"allow_code_exec": True, "allow_code_exec_without_token": True, **rc},
                      "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        return r

    def test_candidates_run_in_parallel_under_one_deadline(self):
        from unittest import mock
        r = self.router(code_exec_deadline=1.0, max_n=8)
        good = [{"choices": [{"message": {"content": f"c{i}"}}]} for i in range(6)]

        def slow(text, tests, limits, unsandboxed):
            time.sleep(0.4 if text != "c5" else 5)
            return text == "c3"
        try:
            with mock.patch.object(R, "code_passes", slow):
                t0 = time.monotonic()
                passed, timed_out = r._run_tests(good, ["assert True"])
                took = time.monotonic() - t0
            self.assertLess(took, 2.0)          # serial would be 0.4 * 5 + 5 s
            self.assertEqual(passed, [False, False, False, True, False, False])
            self.assertEqual(timed_out, [5])
        finally:
            r.stop()

    def test_sandbox_unavailable_is_503(self):
        from unittest import mock
        r = self.router()

        def boom(*a):
            raise R.sandbox.SandboxUnavailable("no bwrap")
        try:
            with mock.patch.object(R, "code_passes", boom):
                with self.assertRaises(R.RequestRejected) as cm:
                    r._run_tests([{"choices": [{"message": {"content": "x"}}]}], ["assert True"])
            self.assertEqual(cm.exception.status, 503)
        finally:
            r.stop()


class ToolCalls(unittest.TestCase):
    setUp, tearDown, start, backend = RouterHTTP.setUp, RouterHTTP.tearDown, RouterHTTP.start, RouterHTTP.backend

    def test_verifier_skips_judge_and_keeps_tool_calls(self):
        u, st = self.backend(["TOOL:get_weather"], judge_verdicts=["VERDICT: FAIL"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        code, raw = post(url + "/v1/chat/completions", {"tbx_mode": "verifier", "messages": [{"role": "user", "content": "q"}],
                                                        "tools": [{"type": "function", "function": {"name": "get_weather"}}]})
        out = json.loads(raw)
        self.assertEqual(code, 200)
        self.assertEqual(st["j"], 0)                       # judge never asked
        self.assertEqual(out["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(out["tbx"]["rounds"], [{"round": 0, "generator": "a", "skipped": "tool_calls"}])

    def test_best_of_n_returns_tool_call_unjudged(self):
        u, st = self.backend(["Answer: 1", "TOOL:lookup"], judge_verdicts=["CHOICE: 1"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        code, raw = post(url + "/v1/chat/completions", {"tbx_mode": "best_of_n", "tbx_n": 2,
                                                        "messages": [{"role": "user", "content": "q"}]})
        out = json.loads(raw)
        self.assertEqual(out["tbx"]["select"], "tool_calls")
        self.assertEqual(len(out["tbx"]["tool_call_candidates"]), 1)   # samples run concurrently: either order
        self.assertEqual(st["j"], 0)
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")

    def test_sse_reencoding_keeps_tool_calls(self):
        u, _ = self.backend(["TOOL:lookup"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        code, raw = post(url + "/v1/chat/completions", {"tbx_mode": "verifier", "stream": True,
                                                        "messages": [{"role": "user", "content": "q"}]})
        events = [json.loads(line[6:]) for line in raw.decode().splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        ch = events[0]["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertEqual(ch["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(ch["delta"]["tool_calls"][0]["function"]["name"], "lookup")

    def test_sse_keeps_finish_reason(self):
        u, _ = self.backend(["LEN:cut"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        code, raw = post(url + "/v1/chat/completions", {"tbx_mode": "best_of_n", "tbx_n": 1, "stream": True,
                                                        "messages": [{"role": "user", "content": "q"}]})
        ev = json.loads(raw.decode().splitlines()[0][6:])
        self.assertEqual(ev["choices"][0]["finish_reason"], "length")


class StreamLimits(unittest.TestCase):
    setUp, tearDown, start = RouterHTTP.setUp, RouterHTTP.tearDown, RouterHTTP.start

    def _slow_backend(self, gaps):
        """Streams one event per gap (seconds to sleep before it); then [DONE]."""
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for g in gaps:
                        time.sleep(g)
                        self.wfile.write(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n')
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        serve_in_thread(srv)
        self.servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    def events(self, raw):
        return [line[6:] for line in raw.decode().splitlines() if line.startswith("data: ")]

    def test_idle_backend_gets_an_error_event(self):
        url, _ = self.start({"router": {"stream_idle_timeout": 0.5},
                             "backends": [{"name": "a", "url": self._slow_backend([0, 3])}]})
        t0 = time.monotonic()
        st, raw = post(url + "/v1/chat/completions", {"stream": True, "messages": []})
        self.assertLess(time.monotonic() - t0, 2.5)
        ev = self.events(raw)
        self.assertEqual(json.loads(ev[-2])["error"]["type"], "stream_idle_timeout")
        self.assertEqual(ev[-1], "[DONE]")

    def test_overall_deadline(self):
        url, _ = self.start({"router": {"stream_deadline": 1.0},
                             "backends": [{"name": "a", "url": self._slow_backend([0.3] * 20)}]})
        t0 = time.monotonic()
        st, raw = post(url + "/v1/chat/completions", {"stream": True, "messages": []})
        self.assertLess(time.monotonic() - t0, 3)
        ev = self.events(raw)
        self.assertEqual(json.loads(ev[-2])["error"]["type"], "stream_deadline")
        self.assertLess(len(ev), 10)


class JudgeFallback(unittest.TestCase):
    setUp, tearDown, start, backend = RouterHTTP.setUp, RouterHTTP.tearDown, RouterHTTP.start, RouterHTTP.backend

    def test_unit_reasons(self):
        r = R.Router({"backends": [{"name": "a", "url": "http://127.0.0.1:9"}]})
        r.backends[0].healthy = True
        good = [{"choices": [{"message": {"content": "a"}}]}, {"choices": [{"message": {"content": "b"}}]}]
        try:
            fb = {}
            self.assertEqual(r._judge_pick({"messages": []}, good, fb), 0)     # port 9: request fails
            self.assertTrue(fb["judge_fallback"])
            self.assertIn("judge request failed", fb["judge_fallback_reason"])
            from unittest import mock
            r.backends[0].healthy = True     # the refused request above marked it down
            for reply, why in (("no idea", "no CHOICE line"), ("CHOICE: 7", "outside 1-2")):
                fb = {}
                resp = {"choices": [{"message": {"content": reply}}]}
                with mock.patch.object(R.Backend, "post", return_value=resp):
                    self.assertEqual(r._judge_pick({"messages": []}, good, fb), 0)
                self.assertIn(why, fb["judge_fallback_reason"])
            fb = {}
            with mock.patch.object(R.Backend, "post", return_value={"choices": [{"message": {"content": "CHOICE: 2"}}]}):
                self.assertEqual(r._judge_pick({"messages": []}, good, fb), 1)
            self.assertEqual(fb, {})
        finally:
            r.stop()

    def test_best_of_n_reports_fallback(self):
        F = chr(96) * 3
        u, _ = self.backend([F + "python\ndef f():\n    return 1\n" + F, F + "python\ndef f():\n    return 2\n" + F],
                            judge_verdicts=["I cannot decide"])
        url, _ = self.start({"backends": [{"name": "a", "url": u}]})
        st, raw = post(url + "/v1/chat/completions", {"tbx_mode": "best_of_n", "tbx_n": 2,
                                                      "messages": [{"role": "user", "content": "q"}]})
        tbx = json.loads(raw)["tbx"]
        self.assertEqual(tbx["select"], "judge")
        self.assertTrue(tbx["judge_fallback"])
        self.assertIn("no CHOICE line", tbx["judge_fallback_reason"])


class ModeDeadline(unittest.TestCase):
    def router(self, **rc):
        r = R.Router({"router": rc, "backends": [{"name": "g", "url": "http://127.0.0.1:9"},
                                                 {"name": "j", "url": "http://127.0.0.1:9", "role": "judge"}]})
        for b in r.backends:
            b.healthy = True
        return r

    def test_verifier_rounds_share_one_deadline(self):
        from unittest import mock
        r = self.router(mode_deadline=1.0, verifier_rounds=10)
        timeouts = []

        def post(self_b, path, body, timeout=600.0, reserved=False):
            timeouts.append(timeout)
            time.sleep(0.3)
            judge = "strict verifier" in (body["messages"][0].get("content") or "")
            return {"choices": [{"message": {"content": "VERDICT: FAIL" if judge else "Answer: 1"}, "finish_reason": "stop"}]}
        try:
            with mock.patch.object(R.Backend, "post", post):
                t0 = time.monotonic()
                out = r._verifier("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})
                took = time.monotonic() - t0
        finally:
            r.stop()
        self.assertLess(took, 2.0)                  # 10 rounds would be 6 s
        self.assertIn("stopped", out["tbx"]["rounds"][-1])
        self.assertEqual(R.message_text(out), "Answer: 1")
        self.assertTrue(all(t <= 1.0 for t in timeouts))

    def test_retry_step_after_deadline_is_skipped(self):
        from unittest import mock
        r = self.router()
        cut = {"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]}
        try:
            b = r.backends[0]
            with mock.patch.object(b, "post", lambda *a, **k: json.loads(json.dumps(cut))):
                out = r._post_with_retry(b, "/x", {"messages": [{"role": "user", "content": "q"}]},
                                         deadline=time.monotonic() - 1)
        finally:
            r.stop()
        self.assertEqual(out["tbx"]["retries"], [{"step": "continue", "skipped": "deadline"}])
        self.assertTrue(out["tbx"]["truncated"])

    def test_call_timeout_bounds(self):
        now = time.monotonic()
        self.assertEqual(R._call_timeout(now + 5000), 600.0)
        self.assertLessEqual(R._call_timeout(now + 10), 10.0)
        self.assertEqual(R._call_timeout(now - 10), 1.0)


if __name__ == "__main__":
    unittest.main()
