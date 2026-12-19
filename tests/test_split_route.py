import json
import tomllib
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from toolbox import router as R
from tests.helpers import serve_in_thread
from tests.test_router import fake_backend

PRESET = Path(__file__).resolve().parent.parent / "configs" / "presets" / "2x-gen-plus-judge-split.toml"


def chat(text, **kw):
    return {"messages": [{"role": "user", "content": text}], **kw}


def post_h(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


class Classifier(unittest.TestCase):
    def setUp(self):
        self.sc = R.SplitConfig({})

    def route(self, body):
        return R.classify(body, self.sc)["route"]

    def test_code_prompts(self):
        f3 = chr(96) * 3
        for t in ["Write a Python function that returns the n-th Fibonacci number.",
                  "Fix this bug: my script crashes on empty input",
                  "Traceback (most recent call last):\n  File x\nTypeError: bad",
                  f3 + "python\ndef f(x):\n    return x\n" + f3 + "\nwhy does this fail?",
                  "Complete the function below.\ndef add(a, b):",
                  "Refactor this class to use dataclasses",
                  "Implement a function is_prime(n)."]:
            self.assertEqual(self.route(chat(t)), "code", t)

    def test_logic_prompts(self):
        for t in ["Let S be the sum of all positive integers n such that n^2 divides 20!. Compute S.",
                  "How many ways can 5 people sit in a row?",
                  "Prove that the square root of 2 is irrational.",
                  "AAPL beat earnings and raised guidance. Should I buy, sell or hold? Reason step by step.",
                  "Three boxes are labelled wrong. Which box has the gold? Solve the logic puzzle."]:
            self.assertEqual(self.route(chat(t)), "logic", t)

    def test_no_signal_uses_default_route(self):
        c = R.classify(chat("hello there"), self.sc)
        self.assertEqual((c["route"], c["source"]), ("logic", "default"))
        sc2 = R.SplitConfig({"router": {"split": {"default_route": "code"}}})
        self.assertEqual(R.classify(chat("hello there"), sc2)["route"], "code")

    def test_code_signal_outweighs_logic_word(self):
        self.assertEqual(self.route(chat("Write a function to solve the equation x^2 = 4")), "code")

    def test_tool_and_schema_signals_are_code(self):
        self.assertEqual(self.route(chat("What is the weather?", tools=[{"type": "function"}])), "code")
        self.assertEqual(self.route(chat("Give me the price", response_format={"type": "json_schema"})), "code")
        sc = R.SplitConfig({"router": {"split": {"tool_signals": False}}})
        self.assertEqual(R.classify(chat("What is the weather?", tools=[{}]), sc)["route"], "logic")

    def test_completions_prompt_and_content_parts(self):
        self.assertEqual(self.route({"prompt": "def foo(x):\n    \"\"\"Docstring\"\"\""}), "code")
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Fix this bug in my code"}]}]}
        self.assertEqual(self.route(body), "code")

    def test_assistant_turns_ignored(self):
        body = {"messages": [{"role": "user", "content": "How many primes are below 100?"},
                             {"role": "assistant", "content": "def primes(): pass"},
                             {"role": "user", "content": "and below 1000?"}]}
        self.assertEqual(self.route(body), "logic")

    def test_configurable_patterns(self):
        sc = R.SplitConfig({"router": {"split": {"extra_code_patterns": [r"\bpine ?script\b"]}}})
        self.assertEqual(R.classify(chat("convert this pinescript"), self.sc)["route"], "logic")
        self.assertEqual(R.classify(chat("convert this pinescript"), sc)["route"], "code")
        sc = R.SplitConfig({"router": {"split": {"code_patterns": [r"\bzzz\b"], "logic_patterns": []}}})
        self.assertEqual(R.classify(chat("Write a Python function"), sc)["source"], "default")
        self.assertEqual(R.classify(chat("zzz"), sc)["route"], "code")

    def test_bad_config_rejected(self):
        with self.assertRaises(ValueError):
            R.SplitConfig({"router": {"split": {"default_route": "other"}}})
        with self.assertRaises(ValueError):
            R.SplitConfig({"router": {"split": {"code": {"mode": "split"}}}})

    def test_preset_file(self):
        with open(PRESET, "rb") as fh:
            cfg = tomllib.load(fh)
        self.assertEqual(cfg["router"]["default_mode"], "split")
        self.assertNotIn("reasoning", cfg["instances"][0])
        sc = R.SplitConfig(cfg)
        self.assertEqual(sc.routes["code"]["mode"], "retry_verifier")
        self.assertEqual((sc.routes["logic"]["reasoning"], sc.routes["logic"]["min_max_tokens"]), ("low", 16384))


class SplitHTTP(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
            if hasattr(s, "router"):
                s.router.stop()

    def backend(self, answers, verdicts=None):
        srv, st = fake_backend(answers, judge_verdicts=verdicts)
        self.servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}", st

    def start(self, router_cfg=None):
        g, gs = self.backend(["Answer: 5"])
        j, js = self.backend(["unused"], verdicts=["ok\nVERDICT: PASS"])
        cfg = {"router": router_cfg if router_cfg is not None else {"default_mode": "split"},
               "backends": [{"name": "gen", "url": g, "role": "speed"}, {"name": "judge", "url": j, "role": "judge"}]}
        httpd = R.serve(cfg, "127.0.0.1", 0)
        serve_in_thread(httpd)
        self.servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}", gs, js

    def test_logic_route_thinking_on_speed(self):
        url, gs, js = self.start()
        st, out, h = post_h(url + "/v1/chat/completions", chat("How many primes are below 100?"))
        self.assertEqual(st, 200)
        sp = out["tbx"]["split"]
        self.assertEqual((sp["route"], sp["mode"], sp["reasoning"]), ("logic", "speed", "high"))
        self.assertEqual(h["X-TBX-Route"], "logic")
        self.assertEqual(h["X-TBX-Route-Mode"], "speed")
        self.assertEqual(h["X-TBX-Reasoning"], "high")
        self.assertEqual(gs["requests"][0]["reasoning_effort"], "high")
        self.assertEqual(gs["requests"][0]["max_tokens"], 16384)
        self.assertEqual(len(js["requests"]), 0)  # no verifier on the logic route

    def test_code_route_thinking_off_retry_verifier(self):
        url, gs, js = self.start()
        st, out, h = post_h(url + "/v1/chat/completions", chat("Write a Python function that adds two numbers."))
        sp = out["tbx"]["split"]
        self.assertEqual((sp["route"], sp["mode"], sp["reasoning"]), ("code", "retry_verifier", "off"))
        self.assertEqual(out["tbx"]["mode"], "retry_verifier")
        self.assertEqual(h["X-TBX-Route"], "code")
        self.assertEqual(gs["requests"][0]["reasoning_effort"], "off")
        self.assertEqual(gs["requests"][0]["max_tokens"], 8192)
        self.assertEqual(len(js["requests"]), 1)
        self.assertNotIn("tbx_route", gs["requests"][0])

    def test_route_override_precedence(self):
        url, gs, js = self.start()
        code_q = "Write a Python function that adds two numbers."
        _, out, h = post_h(url + "/v1/chat/completions", chat(code_q, tbx_route="logic"))
        self.assertEqual(out["tbx"]["split"]["source"], "override:tbx_route")
        self.assertEqual(out["tbx"]["split"]["route"], "logic")
        self.assertEqual(out["tbx"]["split"]["heuristic"], "code")
        _, out, _ = post_h(url + "/v1/chat/completions", chat(code_q), {"X-TBX-Route": "logic"})
        self.assertEqual(out["tbx"]["split"]["source"], "override:X-TBX-Route")
        _, out, _ = post_h(url + "/v1/chat/completions", chat(code_q, tbx_route="code"), {"X-TBX-Route": "logic"})
        self.assertEqual(out["tbx"]["split"]["route"], "code")  # field beats header
        for req in gs["requests"]:
            self.assertNotIn("tbx_route", req)
        st, out, _ = post_h(url + "/v1/chat/completions", chat(code_q, tbx_route="bogus"))
        self.assertEqual(st, 400)

    def test_reasoning_override_precedence(self):
        url, gs, js = self.start()
        logic_q = "How many primes are below 100?"
        _, out, _ = post_h(url + "/v1/chat/completions", chat(logic_q, tbx_reasoning="off"))
        sp = out["tbx"]["split"]
        self.assertEqual((sp["route"], sp["reasoning"], sp["reasoning_source"]), ("logic", "off", "override:tbx_reasoning"))
        self.assertEqual(gs["requests"][-1]["reasoning_effort"], "off")
        _, out, _ = post_h(url + "/v1/chat/completions", chat("Write a Python function"), {"X-TBX-Reasoning": "on"})
        self.assertEqual(out["tbx"]["split"]["reasoning"], "high")
        self.assertEqual(gs["requests"][-1]["reasoning_effort"], "high")
        # a client's own reasoning_effort beats the route default but not an explicit tbx override
        _, out, _ = post_h(url + "/v1/chat/completions", chat("Write a Python function", reasoning_effort="high"))
        self.assertEqual(out["tbx"]["split"]["reasoning_source"], "client:reasoning_effort")
        self.assertEqual(gs["requests"][-1]["reasoning_effort"], "high")
        _, out, _ = post_h(url + "/v1/chat/completions",
                           chat("Write a Python function", reasoning_effort="high", tbx_reasoning="off"))
        self.assertEqual(gs["requests"][-1]["reasoning_effort"], "off")
        _, out, _ = post_h(url + "/v1/chat/completions",
                           chat(logic_q, chat_template_kwargs={"enable_thinking": False}))
        sp = out["tbx"]["split"]
        self.assertEqual((sp["reasoning"], sp["reasoning_source"]), ("off", "client:enable_thinking"))
        self.assertNotIn("reasoning_effort", gs["requests"][-1])

    def test_logic_route_default_min_max_tokens(self):
        # default split logic route raises a client max_tokens below 8192 (4096 cut off RSI tasks while thinking)
        url, gs, js = self.start({"default_mode": "split"})
        _, out, _ = post_h(url + "/v1/chat/completions", chat("How many primes are below 100?", max_tokens=4096))
        self.assertEqual(gs["requests"][-1]["max_tokens"], 8192)
        self.assertEqual(out["tbx"]["split"]["max_tokens_source"], "route_min")
        _, out, _ = post_h(url + "/v1/chat/completions", chat("Write a Python function", max_tokens=4096))
        self.assertEqual(gs["requests"][-1]["max_tokens"], 4096)  # code route unchanged

    def test_max_tokens_params(self):
        url, gs, js = self.start({"default_mode": "split",
                                  "split": {"logic": {"max_tokens": 1000, "min_max_tokens": 500},
                                            "code": {"max_tokens": 300}}})
        _, out, _ = post_h(url + "/v1/chat/completions", chat("How many primes are below 100?", max_tokens=2000))
        self.assertEqual(gs["requests"][-1]["max_tokens"], 2000)  # client value kept
        self.assertEqual(out["tbx"]["split"]["max_tokens_source"], "client")
        _, out, _ = post_h(url + "/v1/chat/completions", chat("How many primes are below 100?", max_tokens=100))
        self.assertEqual(gs["requests"][-1]["max_tokens"], 500)  # raised to the route minimum
        self.assertEqual(out["tbx"]["split"]["max_tokens_source"], "route_min")
        _, out, _ = post_h(url + "/v1/chat/completions", chat("How many primes are below 100?"))
        self.assertEqual(gs["requests"][-1]["max_tokens"], 1000)
        _, out, _ = post_h(url + "/v1/chat/completions", chat("Write a Python function"))
        self.assertEqual(gs["requests"][-1]["max_tokens"], 300)

    def test_route_mode_configurable(self):
        url, gs, js = self.start({"default_mode": "split", "split": {"code": {"mode": "retry"}}})
        _, out, _ = post_h(url + "/v1/chat/completions", chat("Write a Python function"))
        self.assertEqual(out["tbx"]["split"]["mode"], "retry")
        self.assertEqual(len(js["requests"]), 0)

    def test_selectable_by_model_header_and_field_on_other_presets(self):
        url, gs, js = self.start({"default_mode": "speed"})
        for body, hdr in [(chat("How many primes are below 100?", model="tbx-split"), None),
                          (chat("How many primes are below 100?"), {"X-TBX-Mode": "split"}),
                          (chat("How many primes are below 100?", tbx_mode="split"), None)]:
            _, out, h = post_h(url + "/v1/chat/completions", body, hdr)
            self.assertEqual(out["tbx"]["split"]["route"], "logic")
            self.assertEqual(gs["requests"][-1]["reasoning_effort"], "high")
        with urllib.request.urlopen(url + "/v1/models") as r:
            self.assertIn("tbx-split", r.read().decode())

    def test_explicit_mode_beats_split_default(self):
        url, gs, js = self.start()
        _, out, h = post_h(url + "/v1/chat/completions", chat("Write a Python function", tbx_mode="speed"))
        self.assertNotIn("split", out["tbx"])
        self.assertNotIn("X-TBX-Route", h)
        self.assertNotIn("reasoning_effort", gs["requests"][-1])

    def test_default_behavior_unchanged_without_split(self):
        url, gs, js = self.start({"default_mode": "speed"})
        body = chat("Write a Python function", tbx_route="logic", max_tokens=77)
        _, out, h = post_h(url + "/v1/chat/completions", body)
        self.assertNotIn("split", out.get("tbx", {}))
        self.assertNotIn("X-TBX-Route", h)
        sent = gs["requests"][-1]
        self.assertEqual(sent["max_tokens"], 77)
        self.assertNotIn("reasoning_effort", sent)
        self.assertEqual(sent["tbx_route"], "logic")  # untouched when split is not selected

    def test_streaming_logic_route_carries_headers(self):
        url, gs, js = self.start()
        req = urllib.request.Request(url + "/v1/chat/completions",
                                     data=json.dumps(chat("How many primes are below 100?", stream=True)).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            self.assertEqual(r.headers["X-TBX-Route"], "logic")
            self.assertIn(b"[DONE]", r.read())
        self.assertEqual(gs["requests"][-1]["reasoning_effort"], "high")

    def test_streaming_code_route_single_sse(self):
        url, gs, js = self.start()
        req = urllib.request.Request(url + "/v1/chat/completions",
                                     data=json.dumps(chat("Write a Python function", stream=True)).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            self.assertEqual(r.headers["X-TBX-Route"], "code")
            data = r.read().decode()
        self.assertIn('"route": "code"', data)


if __name__ == "__main__":
    unittest.main()
