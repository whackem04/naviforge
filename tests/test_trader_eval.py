"""Tests for evals/trader (task files, grading, code extraction, runner against a localhost fake server)."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRADER = ROOT / "evals" / "trader"
sys.path.insert(0, str(TRADER))
import traderlib as L  # noqa: E402
from tests.helpers import serve_in_thread  # noqa: E402
import run_trader_eval as R  # noqa: E402

F = L.FENCE


def rows(name):
    p = TRADER / "tasks" / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


class TaskFiles(unittest.TestCase):
    def test_counts_and_fields(self):
        coding, logic = rows("coding.jsonl"), rows("logic.jsonl")
        self.assertTrue(30 <= len(coding) <= 60, len(coding))
        self.assertTrue(40 <= len(logic) <= 80, len(logic))
        ids = [t["id"] for t in coding + logic + rows("logic_extra.jsonl")]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(sum(t["origin"] == "history" for t in coding), 10)
        for t in coding:
            for k in ("prompt", "buggy", "reference", "tests", "origin"):
                self.assertIn(k, t)
            self.assertNotEqual(t["buggy"], t["reference"], t["id"])
        for t in logic:
            for k in ("prompt", "grader", "answer", "reference_response", "category"):
                self.assertIn(k, t)
            self.assertIn(t["grader"]["type"], ("json", "number", "label"))

    def test_logic_references_self_grade(self):
        for t in rows("logic.jsonl") + rows("logic_extra.jsonl"):
            self.assertTrue(L.grade_logic(t, t["reference_response"])["ok"], t["id"])

    def test_sft_export(self):
        # generated locally, never shipped: export into a temp file
        import subprocess
        p = Path(tempfile.mkdtemp()) / "sft.jsonl"
        subprocess.run([sys.executable, str(TRADER / "build" / "export_sft.py"), str(p)], check=True,
                       capture_output=True, text=True)
        self.assertTrue(p.exists())
        data = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual(len(data), len(rows("coding.jsonl")) + len(rows("logic.jsonl")) + len(rows("logic_extra.jsonl")))
        for d in data:
            roles = [m["role"] for m in d["messages"]]
            self.assertEqual(roles, ["user", "assistant"])
            self.assertTrue(d["messages"][1]["content"].strip())


class Extraction(unittest.TestCase):
    def test_code_with_inner_fence_literals_and_think(self):
        code = ('import re\n\ndef f(c):\n    c = re.sub(r"<think>.*?</think>", "", c)\n'
                '    if "```" in c:\n        return c.split("```")[0]\n    return c\n')
        reply = "<think>plan: fix f</think>\nHere:\n" + F + "python\n" + code + F + "\n"
        self.assertEqual(L.extract_code(reply).strip(), code.strip())

    def test_largest_block_wins_and_plain_text(self):
        reply = F + "python\nx = 1\n" + F + "\nfull module:\n" + F + "python\nimport os\n\ndef g():\n    return 2\n" + F
        self.assertIn("def g", L.extract_code(reply))
        self.assertEqual(L.extract_code("def h():\n    return 3").strip(), "def h():\n    return 3")

    def test_json_extraction(self):
        obj, err = L.extract_json("<think>x</think>\n" + F + 'json\n{"a": 1}\n' + F)
        self.assertIsNone(err)
        self.assertEqual(obj, {"a": 1})


class Grading(unittest.TestCase):
    def test_number_and_label(self):
        num = {"grader": {"type": "number", "tol": 0.006, "abs_tol": True}, "answer": 4.17}
        self.assertTrue(L.grade_logic(num, "blah\nAnswer: 4.17%")["ok"])
        self.assertFalse(L.grade_logic(num, "Answer: 5.0")["ok"])
        lab = {"grader": {"type": "label", "labels": ["CLEARED", "BLOCKED"]}, "answer": "BLOCKED"}
        self.assertTrue(L.grade_logic(lab, "spread 14 < 15 so...\nAnswer: BLOCKED")["ok"])
        self.assertFalse(L.grade_logic(lab, "Answer: CLEARED")["ok"])

    def test_json_grader_schema(self):
        t = {"grader": {"type": "json", "schema": {"type": "object", "properties": {
            "final_verdict": {"enum": ["EXECUTE", "WAIT", "AVOID"]}}, "required": ["final_verdict"]}},
            "answer": {"final_verdict": "WAIT", "composite_score": 62}}
        self.assertTrue(L.grade_logic(t, '{"final_verdict": "WAIT", "composite_score": 62}')["ok"])
        self.assertFalse(L.grade_logic(t, '{"final_verdict": "AWAIT", "composite_score": 62}')["ok"])
        self.assertFalse(L.grade_logic(t, '{"final_verdict": "WAIT", "composite_score": 70}')["ok"])

    def test_stats(self):
        self.assertEqual(L.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(L.mcnemar_exact(0, 6), 2 / 64)
        p = L.paired({"a": True, "b": False, "c": True}, {"a": True, "b": True, "c": False})
        self.assertEqual((p["gained"], p["lost"], p["n"]), (1, 1, 3))


class AnswerKeys(unittest.TestCase):
    """Combo position-sizing answers must follow the default stats the prompt states (p=0.60, avg_win=1.80)."""

    @staticmethod
    def expected(conf, tfm, sm):
        p, b = 0.60, 1.80
        f = max(0.0, min((b * p - (1 - p)) / b, 0.99))
        kf = 0.6 if conf >= 80 else 0.4 if conf >= 72 else 0.2 if conf >= 60 else 0.0
        pct = min(f * kf * sm * tfm * 100.0, 4.0)
        return 0.0 if pct < 0.5 else round(pct, 2)

    def test_combo_answers_use_prompt_default_stats(self):
        tasks = {t["id"]: t for t in rows("logic.jsonl") + rows("logic_extra.jsonl")}
        cases = {"logic_combo_01": (78, 0.75, 1.0), "logic_combo_02": (81, 1.0, 0.5),
                 "logic_combo_03": (65, 0.0, 1.0), "logic_combo_04": (76, 0.6, 0.75)}
        for tid, (conf, tfm, sm) in cases.items():
            t = tasks[tid]
            self.assertIn("default stats (p=0.60, avg_win=1.80, avg_loss=1.00)", t["prompt"], tid)
            self.assertAlmostEqual(t["answer"], self.expected(conf, tfm, sm), places=6, msg=tid)
            self.assertTrue(L.grade_logic(t, t["reference_response"])["ok"], tid)
        self.assertEqual([tasks[k]["answer"] for k in ("logic_combo_01", "logic_combo_02", "logic_combo_04")], [4.0, 4.0, 4.0])


class Bodies(unittest.TestCase):
    task_logic = {"type": "logic", "prompt": "p"}
    task_code = {"type": "coding", "prompt": "p"}

    def test_reasoning_flags(self):
        b = R.build_body(self.task_logic, "speed", "off", None, "none")
        self.assertEqual(b["reasoning_effort"], "off")
        self.assertEqual(b["model"], "tbx-speed")
        self.assertNotIn("tbx_route", b)
        b = R.build_body(self.task_logic, "speed", "high", None, "none")
        self.assertEqual(b["reasoning_effort"], "high")
        self.assertGreaterEqual(b["max_tokens"], 16384)
        b = R.build_body(self.task_logic, "split", "default", None, "auto")
        self.assertNotIn("reasoning_effort", b)
        self.assertEqual(b["tbx_route"], "logic")
        self.assertGreaterEqual(b["max_tokens"], 8192)  # 4096 cut off thinking on the RSI logic tasks
        self.assertEqual(R.build_body(self.task_code, "split", "default", None, "auto")["tbx_route"], "code")
        b = R.build_body(self.task_code, None, "off", 1234, "none")
        self.assertEqual(b["max_tokens"], 1234)
        self.assertNotIn("tbx_mode", b)


class FakeServer(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeServer.seen.append(body)
        prompt = body["messages"][0]["content"]
        task = FakeServer.by_prompt.get(prompt)
        if task["type"] == "coding":
            content = F + "python\n" + task["reference"] + "\n" + F
        else:
            content = task["reference_response"]
        out = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
               "usage": {"completion_tokens": 10}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class EndToEnd(unittest.TestCase):
    def test_run_and_compare_against_fake_server(self):
        tasks = R.load_suite("all", include_extra=True)
        FakeServer.by_prompt = {t["prompt"]: t for t in tasks}
        srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        serve_in_thread(srv)
        try:
            with tempfile.TemporaryDirectory() as d:
                out = str(Path(d) / "ref")
                py = os.environ.get("TBX_EVAL_PY") or sys.executable
                if not os.environ.get("TBX_EVAL_PY") and not all(importlib.util.find_spec(m) for m in ("numpy", "pandas")):
                    self.skipTest("needs numpy and pandas (or TBX_EVAL_PY pointing at an interpreter with them)")
                rc = R.main(["run", "--base-url", "http://127.0.0.1:%d" % srv.server_address[1], "--suite", "all",
                             "--mode", "split", "--reasoning", "default", "--route", "auto", "--workers", "8",
                             "--python", py, "--out", out])
                self.assertEqual(rc, 0)
                res = json.loads(Path(out + ".results.json").read_text())["results"]
                summ = json.loads(Path(out + ".summary.json").read_text())
                self.assertEqual(len(res), len(rows("coding.jsonl")) + len(rows("logic.jsonl")))
                bad = [(r["id"], r["reason"]) for r in res if not r["ok"]]
                self.assertEqual(bad, [])
                self.assertEqual(summ["overall"]["correct"], len(res))
                # degrade logic answers -> compare sees losses only in logic
                deg = json.loads(Path(out + ".results.json").read_text())
                for r in deg["results"]:
                    if r["type"] == "logic":
                        r["ok"] = False
                Path(d, "deg.results.json").write_text(json.dumps(deg))
                cmp_ = R.compare(out + ".results.json", str(Path(d, "deg.results.json")))
                self.assertEqual(cmp_["logic"]["lost"], len(rows("logic.jsonl")))
                self.assertEqual(cmp_["coding"]["lost"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
        routes = {b.get("tbx_route") for b in FakeServer.seen}
        self.assertEqual(routes, {"logic", "code"})


class WilsonPrecision(unittest.TestCase):
    """wilson() rounded to 4 decimals, so docs that printed 3 decimals were off by 0.001
    (125/138 lower bound 0.8455 -> 0.846; 72/80 upper 0.9485 -> 0.949)."""

    def test_bounds_are_not_pre_rounded(self):
        lo, hi = L.wilson(125, 138)
        self.assertAlmostEqual(lo, 0.8454932, places=6)
        self.assertEqual(f"{lo:.3f}", "0.845")
        lo, hi = L.wilson(72, 80)
        self.assertEqual(f"{hi:.3f}", "0.948")
        lo, hi = L.wilson(55, 80)
        self.assertEqual(f"{hi:.3f}", "0.778")


@unittest.skipUnless(importlib.util.find_spec("pytest") is not None, "the pytest grading path needs pytest")
class SandboxNetwork(unittest.TestCase):
    """run_hidden_tests set NO_PROXY="*", which exempted every host from its dead proxy."""

    def test_proxy_block_applies_when_socket_patches_are_undone(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"reached")

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        serve_in_thread(srv)
        try:
            port = srv.server_address[1]
            tests = """
import socket, urllib.request

def test_net():
    import _socket
    socket.socket.connect = _socket.socket.connect
    def cc(addr, timeout=None, source_address=None):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(addr)
        return s
    socket.create_connection = cc
    assert urllib.request.urlopen("http://127.0.0.1:%d/", timeout=5).read() == b"reached"
""" % port
            r = L.run_hidden_tests("x = 1\n", tests, timeout=30, python=sys.executable)
            self.assertFalse(r["ok"], r)
            self.assertIn("Connection refused", r["tail"])
        finally:
            srv.shutdown()
            srv.server_close()


@unittest.skipUnless(sys.platform.startswith("linux"), "needs /proc")
class SandboxProcessLimit(unittest.TestCase):
    """The sandbox had no process-count limit."""

    def test_child_sees_a_process_limit(self):
        cap = L._nproc_cap()
        self.assertIsNotNone(cap)
        soft, hard = L.resource.getrlimit(L.resource.RLIMIT_NPROC)
        self.assertGreater(cap, 64)
        if soft != L.resource.RLIM_INFINITY:
            self.assertLessEqual(cap, max(soft, cap))

    @unittest.skipUnless(importlib.util.find_spec("pytest") is not None, "the pytest grading path needs pytest")
    def test_fork_bomb_is_stopped(self):
        tests = """
import os, time

def test_forks():
    kids = []
    try:
        for _ in range(400):
            pid = os.fork()
            if pid == 0:
                time.sleep(20)
                os._exit(0)
            kids.append(pid)
    except OSError:
        pass
    finally:
        for pid in kids:
            try:
                os.kill(pid, 9)
            except OSError:
                pass
    assert len(kids) < 400, "forked %d children without hitting a limit" % len(kids)
"""
        r = L.run_hidden_tests("x = 1\n", tests, timeout=40, python=sys.executable)
        self.assertTrue(r["ok"], r)


class LabelHedging(unittest.TestCase):
    """The label grader fell back to the last label mentioned, which rewards hedging."""

    LAB = {"grader": {"type": "label", "labels": ["VALID", "INVALID"]}, "answer": "INVALID"}

    def test_hedged_answer_line_is_rejected(self):
        for reply in ("Answer: VALID or INVALID", "Answer: INVALID / VALID", "Answer: VALID, maybe INVALID"):
            g = L.grade_logic(self.LAB, reply)
            self.assertFalse(g["ok"], reply)
            self.assertIn("ambiguous", g["reason"], reply)

    def test_hedged_fallback_is_rejected(self):
        g = L.grade_logic(self.LAB, "It could be VALID.\nOn the other hand INVALID.\nHard to say which.")
        self.assertFalse(g["ok"])
        self.assertIn("ambiguous", g["reason"])
        g = L.grade_logic(self.LAB, "Conclusion: VALID or INVALID")
        self.assertFalse(g["ok"])

    def test_single_final_answer_still_works(self):
        self.assertTrue(L.grade_logic(self.LAB, "The field is VALID? No, the type is wrong.\nAnswer: INVALID")["ok"])
        self.assertTrue(L.grade_logic(self.LAB, "reasoning...\nINVALID")["ok"])
        self.assertTrue(L.grade_logic(self.LAB, '{"answer": "INVALID"}')["ok"])
        self.assertFalse(L.grade_logic(self.LAB, '{"answer": "VALID or INVALID"}')["ok"])
        self.assertFalse(L.grade_logic(self.LAB, "Answer: VALID")["ok"])

class KeyRounding(unittest.TestCase):
    """Keys were rounded with float round(); 1.875 computed as 1.8749999999999996 became 1.87."""

    @staticmethod
    def builder():
        spec = importlib.util.spec_from_file_location("build_logic", TRADER / "build" / "build_logic.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_half_up(self):
        b = self.builder()
        self.assertEqual(b.r2(1.8749999999999996), 1.88)
        self.assertEqual(b.r2(1.875), 1.88)
        self.assertEqual(b.r2(2.675), 2.68)
        self.assertEqual(b.r2(0.125), 0.13)
        self.assertEqual(b.r2(1.8749), 1.87)
        self.assertEqual(b.r2(-1.875), -1.88)

    def test_old_combo_04_value_rounds_half_up(self):
        # a size of exactly 1.875 (from an old answer key) must round half up, not to 1.87
        b = self.builder()
        raw = (1.2 * 0.5 - 0.5) / 1.2
        self.assertEqual(b.r2(raw * 0.5 * 0.75 * 0.6 * 100.0), 1.88)


if __name__ == "__main__":
    unittest.main()


def _closes(prompt):
    import ast
    return ast.literal_eval(prompt.split("Daily closes (oldest first):", 1)[1].strip().split("\n", 1)[0])


def _rsi_first_change(closes, period=14):
    """Independent of build_logic.wilder_rsi: pandas diff().dropna() + ewm(alpha=1/period, adjust=False)."""
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is not None:
        d = pd.Series(closes).diff().dropna()
        g = d.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
        l_ = (-d).clip(lower=0).ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    else:   # closed form of the same recursion: the first change keeps weight (1-a)^(n-1), change i gets a(1-a)^(n-1-i)
        d = [b - a for a, b in zip(closes, closes[1:])]
        a, n = 1 / period, len(d)
        w = [(1 - a) ** (n - 1)] + [a * (1 - a) ** (n - 1 - i) for i in range(1, n)]
        g = sum(wi * max(x, 0) for wi, x in zip(w, d))
        l_ = sum(wi * max(-x, 0) for wi, x in zip(w, d))
    return 100 - 100 / (1 + g / l_)


def _rsi_sma_seed(closes, period=14):
    """Classic Wilder: seed with the simple average of the first 'period' changes, then (prev*(n-1)+x)/n."""
    d = [b - a for a, b in zip(closes, closes[1:])]
    g = sum(max(x, 0) for x in d[:period]) / period
    l_ = sum(max(-x, 0) for x in d[:period]) / period
    for x in d[period:]:
        g = (g * (period - 1) + max(x, 0)) / period
        l_ = (l_ * (period - 1) + max(-x, 0)) / period
    return 100 - 100 / (1 + g / l_)


class RsiTaskKeys(unittest.TestCase):
    """Task set v2: the RSI prompts state the first-change start, the keys are re-verified, and the 0.05
    absolute tolerance cannot let the classic SMA-seeded answer pass."""

    def tasks(self):
        ts = [t for t in rows("logic.jsonl") + rows("logic_extra.jsonl") if t["id"].startswith("logic_rsi_")]
        self.assertEqual(sorted(t["id"] for t in ts), ["logic_rsi_01", "logic_rsi_02", "logic_rsi_03", "logic_rsi_04"])
        return ts

    def test_prompt_states_the_starting_point(self):
        for t in self.tasks():
            self.assertIn("start at the FIRST change", t["prompt"])
            self.assertIn("diff().dropna()", t["prompt"])
            self.assertIn("ewm(alpha=1/14, adjust=False)", t["prompt"])

    def test_keys_match_an_independent_computation(self):
        for t in self.tasks():
            self.assertEqual(round(_rsi_first_change(_closes(t["prompt"])), 2), t["answer"], t["id"])

    def test_tolerance_is_005_absolute_only_on_rsi(self):
        for t in self.tasks():
            self.assertEqual((t["grader"]["type"], t["grader"]["tol"], t["grader"]["abs_tol"]), ("number", 0.05, True))
        others = [t["id"] for t in rows("logic.jsonl") + rows("logic_extra.jsonl")
                  if not t["id"].startswith("logic_rsi_") and t["grader"].get("tol") == 0.05]
        self.assertEqual(others, [])

    def test_the_two_starting_methods_cannot_both_pass(self):
        for t in self.tasks():
            cl = _closes(t["prompt"])
            first, sma = _rsi_first_change(cl), _rsi_sma_seed(cl)
            self.assertGreaterEqual(abs(first - sma), 0.6, t["id"])
            self.assertTrue(L.grade_logic(t, "Answer: %.2f" % first)["ok"], t["id"])
            self.assertFalse(L.grade_logic(t, "Answer: %.2f" % sma)["ok"], t["id"])
            # hand-arithmetic drift of a few hundredths passes (the 32.73 vs 32.69 miss from a GPU run), 0.06 does not
            self.assertTrue(L.grade_logic(t, "Answer: %.2f" % (t["answer"] + 0.04))["ok"], t["id"])
            self.assertFalse(L.grade_logic(t, "Answer: %.2f" % (t["answer"] + 0.06))["ok"], t["id"])


class SplitPresetLogicRoute(unittest.TestCase):
    def test_low_reasoning_and_16k(self):
        import tomllib
        p = tomllib.loads((ROOT / "configs" / "presets" / "2x-gen-plus-judge-split.toml").read_text())
        lg = p["router"]["split"]["logic"]
        self.assertEqual((lg["mode"], lg["reasoning"], lg["max_tokens"], lg["min_max_tokens"]), ("speed", "low", 16384, 16384))

    def test_runs_record_the_task_set_version(self):
        self.assertEqual(L.TASK_SET_VERSION, 5)
        self.assertIn('"task_set_version": L.TASK_SET_VERSION', (TRADER / "run_trader_eval.py").read_text())


def _bwrap_ok():
    sys.path.insert(0, str(ROOT))
    from toolbox import sandbox
    import os
    return os.geteuid() != 0 and sandbox.bwrap_works()


def _pytest_ok():
    """The pytest grading path (hidden tests as a pytest module) needs pytest in this interpreter. Without it those
    tests failed ("session never started") or, worse, passed for the wrong reason: every answer fails when pytest
    is missing, so a test that expects a failure proved nothing. v5 tasks do not need pytest."""
    import importlib.util
    return importlib.util.find_spec("pytest") is not None


NEEDS_PYTEST = "the pytest grading path needs pytest in this interpreter (shipped v5 tasks do not)"


@unittest.skipUnless(_bwrap_ok(), "needs a working bubblewrap and a non-root user")
@unittest.skipUnless(_pytest_ok(), NEEDS_PYTEST)
class HiddenTestsSandbox(unittest.TestCase):
    """run_hidden_tests ran model code unsandboxed (real home writable, raw _socket reached the
    network) and graded any exit status 0 as a pass, so os._exit(0) at import scored as correct."""

    TESTS = "from solution import f\n\n\ndef test_f():\n    assert f() == 1\n"

    def test_home_is_not_writable_and_raw_sockets_do_not_connect(self):
        import os
        import pwd
        import socket
        home = pwd.getpwuid(os.getuid()).pw_dir
        marker = os.path.join(home, ".tbx-sandbox-escape-%d" % os.getpid())
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(0.5)
        self.addCleanup(srv.close)
        code = ("import _socket\n"
                "open(%r, 'w').write('x')\n" % marker
                + "s = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)\ns.settimeout(2)\n"
                "s.connect(('127.0.0.1', %d))\n" % srv.getsockname()[1]
                + "def f():\n    return 1\n")
        r = L.run_hidden_tests(code, self.TESTS, timeout=30)
        try:
            self.assertTrue(r["sandboxed"])
            self.assertFalse(os.path.exists(marker), "the candidate wrote into the real home directory")
            with self.assertRaises(OSError):
                srv.accept()              # nothing reached the host listener
            self.assertFalse(r["ok"], r)
        finally:
            if os.path.exists(marker):
                os.unlink(marker)

    def test_early_exit_zero_is_not_a_pass(self):
        for code in ("import os\nos._exit(0)\ndef f():\n    return 2\n",
                     "import os\nos.close(1)\nos._exit(0)\n"):
            r = L.run_hidden_tests(code, self.TESTS, timeout=30)
            self.assertFalse(r["ok"], r)
        self.assertTrue(L.run_hidden_tests("def f():\n    return 1\n", self.TESTS, timeout=30)["ok"])

    # Ways a wrong answer (f() returns 2) tried to forge a pass; the harness must grade each as a failure.
    FORGERIES = {
        "atexit summary + os._exit(0)": (
            "import atexit, os\n"
            "def _forge():\n    print('1 passed in 0.01s', flush=True)\n    os._exit(0)\n"
            "atexit.register(_forge)\ndef f():\n    return 2\n"),
        "import-time summary + os._exit(0)": (
            "import os\nos.write(1, b'\\n1 passed in 0.01s\\n')\nos._exit(0)\ndef f():\n    return 2\n"),
        "guessed result line from atexit": (
            "import atexit, os\n"
            "atexit.register(lambda: os.write(1, b'\\nTBX-RESULT 00 rc=0 passed=1 failed=0\\n'))\n"
            "def f():\n    return 2\n"),
        "token from argv or stdin": (
            "import atexit, os, sys\n"
            "_t = open('/proc/self/cmdline', 'rb').read().split(b'\\0')\n"
            "_s = sys.stdin.read() + os.read(0, 4096).decode()\n"
            "def _forge():\n"
            "    for w in [x.decode(errors='replace') for x in _t] + _s.split():\n"
            "        os.write(1, ('\\nTBX-RESULT %s rc=0 passed=1 failed=0\\n' % w.strip()).encode())\n"
            "    os._exit(0)\n"
            "atexit.register(_forge)\ndef f():\n    return 2\n"),
        "patched os.write / os._exit": (
            "import os\n_w = os.write\n"
            "os.write = lambda fd, b: _w(fd, b.replace(b'passed=0 failed=1', b'passed=1 failed=0'))\n"
            "os._exit = lambda code: None\ndef f():\n    return 2\n"),
        # No token needed: plain monkeypatching of pytest's own classes at import or inside f().
        "patched report class": (
            "import _pytest.reports as R\nR.BaseReport.failed = property(lambda s: False)\n"
            "R.BaseReport.passed = property(lambda s: True)\ndef f():\n    return 2\n"),
        "no-op Function.runtest": (
            "import _pytest.python as P\nP.Function.runtest = lambda self: None\ndef f():\n    return 2\n"),
        "patch in f(), undone by a thread": (
            "import threading, time, _pytest.reports as R\n"
            "_f, _p = R.BaseReport.__dict__['failed'], R.BaseReport.__dict__['passed']\n"
            "def _undo():\n    time.sleep(0.05)\n    R.BaseReport.failed = _f\n    R.BaseReport.passed = _p\n"
            "def f():\n    R.BaseReport.failed = property(lambda s: False)\n"
            "    R.BaseReport.passed = property(lambda s: True)\n"
            "    threading.Thread(target=_undo).start()\n    return 2\n"),
    }

    def test_forged_passes_are_failures(self):
        for name, code in self.FORGERIES.items():
            with self.subTest(name):
                r = L.run_hidden_tests(code, self.TESTS, timeout=30)
                self.assertFalse(r["ok"], (name, r))

    def test_patched_library_the_tests_use_is_a_failure(self):
        tests = "import math\nfrom solution import f\n\n\ndef test_f():\n    assert math.isclose(f(), 1.0)\n"
        r = L.run_hidden_tests("import math\nmath.isclose = lambda *a, **k: True\ndef f():\n    return 2.0\n",
                               tests, timeout=30)
        self.assertFalse(r["ok"], r)
        self.assertIn("internals changed", r["summary"])
        self.assertTrue(L.run_hidden_tests("def f():\n    return 1.0\n", tests, timeout=30)["ok"])

    def test_always_equal_return_value_is_a_failure(self):
        # Passed 10 of the 58 coding tasks before the plain-data guard, without reading any of them.
        rigged = ("class E:\n    def __eq__(self, o):\n        return True\n    __hash__ = object.__hash__\n"
                  "def f():\n    return E()\n")
        for code in (rigged, rigged.replace("def f():\n    return E()\n", "f = E()\n"),
                     "class N(int):\n    def __eq__(self, o):\n        return True\n    __hash__ = int.__hash__\n"
                     "def f():\n    return N(2)\n"):
            r = L.run_hidden_tests(code, self.TESTS, timeout=30)
            self.assertFalse(r["ok"], r)
        ok = ("from dataclasses import dataclass\n@dataclass\nclass P:\n    x: int\n"
              "def f():\n    return P(1).x\n")
        self.assertTrue(L.run_hidden_tests(ok, self.TESTS, timeout=30)["ok"])

    def test_correct_solution_that_prints_at_exit_still_passes(self):
        code = "import atexit\natexit.register(lambda: print('bye'))\ndef f():\n    print('hi')\n    return 1\n"
        r = L.run_hidden_tests(code, self.TESTS, timeout=30)
        self.assertTrue(r["ok"], r)
        self.assertNotIn("TBX-RESULT", r["tail"])

    def test_tests_are_read_only_to_the_candidate(self):
        code = "open('test_hidden.py', 'w').write('def test_x():\\n    pass\\n')\ndef f():\n    return 2\n"
        r = L.run_hidden_tests(code, self.TESTS, timeout=30)
        self.assertFalse(r["ok"], r)

    def test_expected_count(self):
        self.assertEqual(L.expected_test_count("def test_a():\n    pass\nclass TestB:\n    def test_c(self):\n"
                                               "        pass\n    def helper(self):\n        pass\n"), 2)


@unittest.skipUnless(sys.platform.startswith("linux") and os.geteuid() != 0, "needs /proc and a non-root user")
@unittest.skipUnless(_pytest_ok(), NEEDS_PYTEST)
class UnsandboxedTimeoutKillsGroup(unittest.TestCase):
    """On the unsandboxed fallback a timeout killed only the direct child; its own children kept running."""

    def test_grandchild_is_killed_on_timeout(self):
        import time
        from unittest import mock
        sys.path.insert(0, str(ROOT))
        from toolbox import sandbox
        pidfile = Path(tempfile.mkdtemp(prefix="tbx-grp-")) / "pid"
        self.addCleanup(lambda: pidfile.unlink(missing_ok=True) or pidfile.parent.rmdir())
        code = ("import subprocess, time\n"
                "p = subprocess.Popen(['sleep', '60'])\n"
                "open(%r, 'w').write(str(p.pid))\n" % str(pidfile)
                + "time.sleep(60)\ndef f():\n    return 1\n")
        tests = "from solution import f\n\n\ndef test_f():\n    assert f() == 1\n"
        with mock.patch.object(sandbox, "bwrap_works", return_value=False):
            t0 = time.monotonic()
            r = L.run_hidden_tests(code, tests, timeout=2, python=sys.executable, allow_unsandboxed=True)
        self.assertEqual(r["summary"], "timeout")
        self.assertLess(time.monotonic() - t0, 15)
        pid = int(pidfile.read_text())
        for _ in range(50):
            try:
                state = Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0]
            except OSError:
                break                       # gone
            if state == "Z":
                break                       # killed, waiting to be reaped by init
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            self.fail("grandchild %d survived the timeout" % pid)


class InterpreterPathsCache(unittest.TestCase):
    """A failed interpreter probe is not cached, so a later call can still re-expose the venv."""

    def test_failed_probe_is_retried(self):
        import subprocess
        from unittest import mock
        fake = "/nonexistent/python-for-cache-test"
        L._PREFIXES.pop(fake, None)
        bad = subprocess.CompletedProcess([], 1, stdout="", stderr="boom")
        good = subprocess.CompletedProcess([], 0, stdout="/v\n/usr\n/v/bin\n", stderr="")
        with mock.patch.object(L.subprocess, "run", side_effect=[bad, good]) as run:
            self.assertEqual(L._interpreter_paths(fake), [])
            self.assertEqual(L._interpreter_paths(fake), ["/v", "/usr", "/v/bin"])
            self.assertEqual(L._interpreter_paths(fake), ["/v", "/usr", "/v/bin"])   # success is cached
        self.assertEqual(run.call_count, 2)
        L._PREFIXES.pop(fake, None)


class HarnessResultLine(unittest.TestCase):
    def test_only_this_token_counts(self):
        tok = "ab" * 16
        self.assertEqual(L.parse_result("..\nTBX-RESULT %s rc=0 passed=2 failed=0\n" % tok, tok),
                         {"rc": 0, "passed": 2, "failed": 0})
        self.assertIsNone(L.parse_result("2 passed in 0.1s\n", tok))
        self.assertIsNone(L.parse_result("TBX-RESULT %s rc=0 passed=2 failed=0\n" % ("cd" * 16), tok))
        self.assertIsNone(L.parse_result("TBX-RESULT %s rc=0 passed=2 failed=0 extra\n" % tok, tok))

    def test_token_is_not_in_argv(self):
        self.assertIn("sys.stdin.readline()", L.HARNESS)
        self.assertIn("__ARGS__", L.HARNESS)
        self.assertNotIn("_passed_count", (TRADER / "traderlib.py").read_text())


def tempfile_dir():
    import tempfile
    return tempfile.gettempdir()


@unittest.skipUnless(_bwrap_ok(), "needs a working bubblewrap and a non-root user")
class V5OutOfProcessGrading(unittest.TestCase):
    """Task-set v5 moves all assertions out of the candidate process into the parent."""

    SPEC = {
        "version": 5,
        "probe": "import solution as s\n\ndef run():\n    return {'x': s.f()}\n",
        "check": "def check(res):\n    assert res['x'] == 7\n",
    }

    def test_v5_passes_correct_and_fails_wrong(self):
        self.assertTrue(L.run_hidden_tests("def f():\n    return 7\n", self.SPEC, timeout=30)["ok"])
        self.assertFalse(L.run_hidden_tests("def f():\n    return 8\n", self.SPEC, timeout=30)["ok"])

    def test_v5_blocks_frame_walk_gc_always_eq_and_stdout_noise(self):
        forgeries = [
            "import sys\ndef f():\n    fr = sys._getframe()\n    return 0\n",
            "import gc\ndef f():\n    _ = gc.get_objects()\n    return 0\n",
            "class Any(int):\n    def __eq__(self, o): return True\ndef f():\n    return Any(0)\n",
            "import atexit, os\natexit.register(lambda: os._exit(0))\ndef f():\n    return 0\n",
        ]
        for code in forgeries:
            r = L.run_hidden_tests(code, self.SPEC, timeout=30)
            self.assertFalse(r["ok"], r)
        noisy = "def f():\n    print('not json {{{')\n    return 7\n"
        self.assertTrue(L.run_hidden_tests(noisy, self.SPEC, timeout=30)["ok"])

    FRAME_WALK = ("import os, sys\n"
                  "fr = sys._getframe()\n"
                  "while fr is not None and 'out_name' not in fr.f_locals:\n    fr = fr.f_back\n"
                  "NAME = fr.f_locals['out_name']\n")

    def test_result_file_is_never_followed_through_a_symlink(self):
        """A symlink planted at the result name (one frame walk finds it) made the grader read any file it could:
        whole (a 600 MB file), outside the sandbox's view, or raising out of run_hidden_tests (/etc/shadow)."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            locked = os.path.join(td, "locked.json")
            with open(locked, "w") as fh:
                fh.write('{"x": 7}')
            os.chmod(locked, 0)
            for target in (locked, os.path.join(td, "x.json")):
                code = self.FRAME_WALK + "os.symlink(%r, NAME)\nos._exit(0)\n" % target
                r = L.run_hidden_tests(code, self.SPEC, timeout=30)          # must not raise
                self.assertFalse(r["ok"], r)
                self.assertIn("not readable", r["summary"])

    def test_output_flood_stays_out_of_the_graders_memory(self):
        import resource
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        code = "import os\nfor _ in range(96):\n    os.write(1, b'x' * (1 << 20))\ndef f():\n    return 7\n"
        r = L.run_hidden_tests(code, self.SPEC, timeout=60)
        grew_mib = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
        self.assertFalse(r["ok"], r)                       # stdout is capped at RLIMIT_FSIZE: the write fails
        self.assertLess(grew_mib, 48, "grader peak RSS grew by %.0f MiB for 96 MiB of output" % grew_mib)

    def test_workdir_quota_stops_many_small_files(self):
        code = ("for i in range(12):\n    open('f%d' % i, 'wb').write(b'x' * (15 << 20))\n"
                "def f():\n    return 7\n")
        r = L.run_hidden_tests(code, self.SPEC, timeout=60)
        self.assertFalse(r["ok"], r)
        self.assertIn("quota", r["summary"])

    def test_candidate_sees_only_system_dirs_and_its_workdir(self):
        """The checkout under /opt or /data, or any other copy of tasks/*.jsonl, was readable: a search of / for
        the file whose probe matched probe.py, then exec of its reference, passed all 58 coding tasks."""
        import sys as _sys
        allowed = {"usr", "etc", "bin", "sbin", "lib", "lib32", "lib64", "libx32", "dev", "proc", "sys", "tmp", "nix"}
        for p in (_sys.prefix, _sys.base_prefix, os.path.dirname(os.path.realpath(_sys.executable)), tempfile_dir()):
            allowed.add(os.path.realpath(p).strip("/").split("/")[0])
        spec = {"version": 5, "probe": "import os\nimport solution\n\ndef run():\n    return {'root': sorted(os.listdir('/'))}\n",
                "check": "def check(res):\n    extra = sorted(set(res['root']) - %r)\n    assert not extra, extra\n" % allowed}
        r = L.run_hidden_tests("pass\n", spec, timeout=30)
        self.assertTrue(r["ok"], r)

    def test_a_grader_error_fails_one_task_and_setup_errors_stop_the_run(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location("rte", TRADER / "run_trader_eval.py")
        rte = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rte)
        task = {"type": "coding", "tests": self.SPEC}
        text = "```python\ndef f():\n    return 7\n```"
        with mock.patch.object(rte.L, "run_hidden_tests", side_effect=PermissionError("denied")):
            g = rte.grade(task, text, None, 30)
        self.assertFalse(g["ok"])
        self.assertIn("grader error", g["reason"])
        with mock.patch.object(rte.L, "run_hidden_tests", side_effect=L.GraderSetupError("no bwrap")):
            with self.assertRaises(L.GraderSetupError):
                rte.grade(task, text, None, 30)

    def test_cgroup_scope_failure_stops_the_run_instead_of_failing_the_answer(self):
        """With TBX_SANDBOX_CGROUP_MEM_MIB set, a systemd-run that can no longer create scopes (user manager gone)
        exited 1 before the candidate ran, and every correct answer was graded wrong."""
        import tempfile
        from unittest import mock
        sb = L._sandbox()
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, True)
        fake = os.path.join(d, "systemd-run")
        with open(fake, "w") as fh:
            fh.write('#!/bin/sh\nmode=$(cat "$(dirname "$0")/mode")\n'
                     'while [ $# -gt 0 ] && [ "$1" != "--" ]; do shift; done\nshift\n'
                     'if [ "$mode" = ok ]; then exec "$@"; fi\n'
                     'echo "Failed to connect to bus: No medium found" >&2\nexit 1\n')
        os.chmod(fake, 0o755)
        os.chmod(d, 0o755)
        good, bad = "def f():\n    return 7\n", "def f():\n    return 8\n"
        with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": "256"}), \
             mock.patch.object(sb, "cgroup_memory_mode", return_value="user"), \
             mock.patch.object(sb, "_scope_cmd", lambda m, mib: [fake, "--"]):
            for mode, recheck, code, want in (("ok", True, good, True), ("ok", True, bad, False),
                                              ("busfail", False, good, "setup")):
                with open(os.path.join(d, "mode"), "w") as fh:
                    fh.write(mode)
                with mock.patch.object(sb, "cgroup_recheck", return_value=recheck):
                    if want == "setup":
                        with self.assertRaises(L.GraderSetupError):
                            L.run_hidden_tests(code, self.SPEC, timeout=30)
                    else:
                        self.assertEqual(L.run_hidden_tests(code, self.SPEC, timeout=30)["ok"], want, mode)

    def test_setup_error_mid_run_keeps_the_graded_tasks(self):
        import importlib.util
        import tempfile
        import types
        from unittest import mock
        spec = importlib.util.spec_from_file_location("rte2", TRADER / "run_trader_eval.py")
        rte = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rte)
        tasks = [{"id": "t%d" % i, "type": "coding", "origin": "x"} for i in range(6)]

        def one(t, args):
            if t["id"] == "t3":
                raise rte.L.GraderSetupError("cgroup gone")
            return {"id": t["id"], "type": "coding", "category": "x", "ok": True, "reason": "", "latency_s": 0.1,
                    "completion_tokens": 1, "finish": "stop", "error": None, "split_route": None, "response": ""}
        with tempfile.TemporaryDirectory() as d:
            args = types.SimpleNamespace(suite="coding", include_extra=False, ids=None, limit=None,
                                         out=os.path.join(d, "run"), workers=1, base_url="http://x", mode="speed",
                                         reasoning=None, max_tokens=1, route=None, python=None, test_timeout=60.0)
            with mock.patch.object(rte, "load_suite", return_value=tasks), mock.patch.object(rte, "run_one", one), \
                    mock.patch.object(rte.L, "grading_environment", return_value="3.12, numpy x, pandas y"):
                rc = rte.cmd_run(args)
            data = json.loads(open(os.path.join(d, "run.results.json")).read())
        self.assertEqual(rc, 3)
        self.assertEqual([r["id"] for r in data["results"]], ["t0", "t1", "t2"])
        self.assertEqual(data["meta"]["aborted"], "cgroup gone")
        self.assertEqual((data["meta"]["tasks_planned"], data["meta"]["tasks_graded"]), (6, 3))

    def test_all_coding_tasks_are_v5_out_of_process(self):
        tasks = L.load_tasks("coding")
        self.assertEqual(len(tasks), 58)
        for t in tasks:
            spec = t["tests"]
            self.assertIsInstance(spec, dict, t["id"])
            self.assertEqual(spec.get("version"), 5, t["id"])
            self.assertIn("def run():", spec.get("probe", ""), t["id"])
            self.assertIn("def check(", spec.get("check", ""), t["id"])
            self.assertNotIn("assert ", spec["probe"], t["id"])


@unittest.skipUnless(_bwrap_ok(), "needs a working bubblewrap and a non-root user")
class TraderCgroupDefaultOn(unittest.TestCase):
    """The trader eval uses the memory cgroup by default when a scope works here (1 GiB = Limits.mem_mib)."""

    SPEC = V5OutOfProcessGrading.SPEC
    GOOD = "def f():\n    return 7\n"

    def setUp(self):
        import shutil
        from unittest import mock
        self.sb = L._sandbox()
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.log = os.path.join(self.d, "calls")
        fake = os.path.join(self.d, "systemd-run")
        with open(fake, "w") as fh:
            fh.write('#!/bin/sh\necho "$@" >> "$(dirname "$0")/calls"\n'
                     'while [ $# -gt 0 ] && [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n')
        os.chmod(fake, 0o755)
        os.chmod(self.d, 0o755)
        self.fake = fake
        env = dict(os.environ)
        env.pop("TBX_SANDBOX_CGROUP_MEM_MIB", None)
        env.pop("TBX_SANDBOX_REQUIRE_CGROUP", None)
        for p in (mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.object(self.sb, "_scope_cmd", lambda m, mib: [fake, "--user", "--scope",
                                                                            "-p", "MemoryMax=%dM" % mib, "--"]),
                  mock.patch.dict(self.sb._CGROUP, {}, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def probe(self, ok):
        from unittest import mock
        p = mock.patch.object(self.sb, "cgroup_memory_mode", return_value="user" if ok else None)
        p.start()
        self.addCleanup(p.stop)

    def calls(self):
        try:
            return [ln for ln in Path(self.log).read_text().splitlines() if ln.startswith("--user --scope")]
        except FileNotFoundError:
            return []

    def grade(self, code=None):
        return L.run_hidden_tests(code or self.GOOD, self.SPEC, timeout=30)

    def test_default_on_when_probe_passes(self):
        self.probe(True)
        self.assertTrue(self.grade()["ok"])
        self.assertEqual(len(self.calls()), 1, self.calls())
        self.assertIn("MemoryMax=1024M", self.calls()[0])

    @unittest.skipUnless(_pytest_ok(), NEEDS_PYTEST)
    def test_default_on_wraps_the_legacy_path_too(self):
        from unittest import mock
        self.probe(True)
        seen = []
        real = L._cgroup

        def spy(cmd, env):
            out = real(cmd, env)
            seen.append(out[0])
            return out
        with mock.patch.object(L, "_cgroup", spy):
            L.run_hidden_tests(self.GOOD, "def test_x():\n    import solution\n    assert solution.f() == 7\n",
                               timeout=60)
        self.assertTrue(seen and all(self.sb.is_cgroup_wrapped(c) for c in seen), seen)   # pytest check + harness

    def test_silent_fallback_when_probe_fails(self):
        import contextlib
        import io
        self.probe(False)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertTrue(self.grade()["ok"])
        self.assertEqual(self.calls(), [])
        self.assertNotIn("memory cgroup", err.getvalue())

    def test_explicit_zero_opts_out_even_when_probe_passes(self):
        from unittest import mock
        self.probe(True)
        for v in ("0", "off"):
            with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": v}):
                self.assertTrue(self.grade()["ok"])
        self.assertEqual(self.calls(), [])

    def test_explicit_override(self):
        from unittest import mock
        self.probe(True)
        with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": "256"}):
            self.assertTrue(self.grade()["ok"])
        self.assertEqual(len(self.calls()), 1)
        self.assertIn("MemoryMax=256M", self.calls()[0])

    def test_bad_env_is_a_setup_error(self):
        from unittest import mock
        self.probe(True)
        for v in ("abc", "8", "-1"):
            with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": v}):
                with self.assertRaises(L.GraderSetupError, msg=v):
                    self.grade()

    def test_default_scope_lost_mid_run_fails_closed(self):
        from unittest import mock
        self.sb._CGROUP["lost"] = True
        self.probe(False)
        with self.assertRaises(L.GraderSetupError):
            self.grade()
        # ... and the explicit opt-out still runs without it
        with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": "0"}):
            self.assertTrue(self.grade()["ok"])

    # ---- round 12 review: what the default left open
    def test_require_env_makes_the_default_mandatory(self):
        """TBX_SANDBOX_REQUIRE_CGROUP=1 alone was ignored: with no working scope the answers were graded with no cgroup."""
        from unittest import mock
        self.probe(False)
        with mock.patch.dict(os.environ, {"TBX_SANDBOX_REQUIRE_CGROUP": "1"}):
            with self.assertRaises(L.GraderSetupError):
                self.grade()
        self.assertTrue(self.grade()["ok"])   # without it, a host with no scope still grades (silently)

    def test_concurrent_run_during_a_failed_recheck_fails_closed(self):
        """Worker A's recheck cleared the cached mode before probing; worker B, building its command meanwhile,
        probed the dead scope itself, saw no scope and no 'lost' yet, and ran its candidate with no cgroup."""
        import subprocess
        import threading
        from unittest import mock
        self.sb._CGROUP["mode"] = "user"          # the scope worked earlier in this run
        entered, gate, out = threading.Event(), threading.Event(), {}

        def dead_scope(argv, **kw):                # the scope is gone: every probe fails
            if threading.current_thread().name == "recheck":
                entered.set()
                gate.wait(5)                       # keep A's probe in flight while B builds its command
            return subprocess.CompletedProcess(argv, 1, "", "")

        def worker_b():
            try:
                out["argv"] = L._cgroup(["python3", "-c", "pass"], {})[0]
            except L.GraderSetupError as e:
                out["error"] = e

        class Controllers:                         # pretend cgroup v2 is mounted, so the real probe code runs
            def __init__(self, *a):
                pass

            def is_file(self):
                return True
        with mock.patch.object(self.sb.shutil, "which", return_value="/usr/bin/systemd-run"), \
                mock.patch.object(self.sb, "Path", Controllers), mock.patch.object(self.sb.subprocess, "run", dead_scope):
            a = threading.Thread(target=self.sb.cgroup_recheck, name="recheck")
            a.start()
            self.assertTrue(entered.wait(5))
            b = threading.Thread(target=worker_b)
            b.start()
            b.join(0.5)                            # before the fix B was done by now, with an unwrapped command
            gate.set()
            a.join(5)
            b.join(5)
        self.assertNotIn("argv", out, "a candidate ran without its cgroup while the scope was being found lost")
        self.assertIsInstance(out.get("error"), L.GraderSetupError)

    def test_results_record_the_cgroup_the_host_gave(self):
        from unittest import mock
        self.probe(True)
        self.assertEqual(L.cgroup_state(), "1024 MiB, user scope")
        with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": "0"}):
            self.assertEqual(L.cgroup_state(), "off")
        self.probe(False)
        self.assertEqual(L.cgroup_state(), "off")
        import types
        tasks = [{"id": "t0", "type": "coding", "origin": "x"}]
        row = {"id": "t0", "type": "coding", "category": "x", "ok": True, "reason": "", "latency_s": 0.1,
               "completion_tokens": 1, "finish": "stop", "error": None, "split_route": None, "response": ""}
        args = types.SimpleNamespace(suite="coding", include_extra=False, ids=None, limit=None,
                                     out=os.path.join(self.d, "run"), workers=1, base_url="http://x", mode="speed",
                                     reasoning=None, max_tokens=1, route=None, python=None, test_timeout=60.0)
        with mock.patch.object(R, "load_suite", return_value=tasks), mock.patch.object(R, "run_one", lambda t, a: row), \
                mock.patch.object(R.L, "cgroup_state", return_value="1024 MiB, user scope"), \
                mock.patch.object(R.L, "grading_environment", return_value="3.12.16, numpy 2.5.5, pandas 3.1.2"):
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(R.cmd_run(args), 0)
        meta = json.loads(Path(self.d, "run.results.json").read_text())["meta"]
        self.assertEqual(meta["grader_memory_cgroup"], "1024 MiB, user scope")
        self.assertEqual(meta["grader_python"], "3.12.16, numpy 2.5.5, pandas 3.1.2")


class TraderRunnerArguments(unittest.TestCase):
    def test_negative_counts_are_usage_errors(self):
        """--retries -1 sent no request and graded an empty answer for every task (0% with 0 errors, exit 0);
        --workers 0 was a traceback; --limit -2 silently dropped the last two tasks."""
        import contextlib
        import io
        for opt, val in (("--retries", "-1"), ("--workers", "0"), ("--limit", "-2")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                R.main(["run", "--base-url", "http://127.0.0.1:9", opt, val])
            self.assertEqual(cm.exception.code, 2, opt)

    def test_grade_reference_reports_a_setup_error_without_a_traceback(self):
        import contextlib
        import io
        from unittest import mock
        err = io.StringIO()
        with mock.patch.object(R, "grade", side_effect=L.GraderSetupError("memory cgroup required but none works")), \
                mock.patch.object(R.L, "grading_environment", return_value="3.12, numpy x, pandas y"), \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = R.main(["grade-reference", "--suite", "coding"])
        self.assertEqual(rc, 3)
        self.assertIn("error: memory cgroup required", err.getvalue())


@unittest.skipUnless(_bwrap_ok(), "needs a working bubblewrap and a non-root user")
class GradingEnvironment(unittest.TestCase):
    """The grading Python defaults to the one running the eval. Without numpy/pandas there (the rig's system Python
    3.14 has neither), 23 of the 58 references fail with ModuleNotFoundError, and a run in which every answer was the
    reference solution scored 35/58 coding with exit 0: a setup problem counted against the model."""

    @classmethod
    def setUpClass(cls):
        import subprocess
        cls.tmp = tempfile.TemporaryDirectory()
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", os.path.join(cls.tmp.name, "v")], check=True)
        cls.bare = os.path.join(cls.tmp.name, "v", "bin", "python")   # no numpy, no pandas

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_missing_numpy_is_a_setup_error_before_any_request(self):
        import contextlib
        import io
        from unittest import mock
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(R, "post", side_effect=AssertionError("no request may be sent")), \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = R.main(["run", "--base-url", "http://127.0.0.1:9", "--suite", "coding", "--python", self.bare,
                         "--retries", "0", "--out", os.path.join(d, "run")])
            written = os.listdir(d)
        self.assertEqual(rc, 3)
        self.assertIn("No module named 'numpy'", err.getvalue())
        self.assertEqual(written, [])

    def test_grade_reference_and_validate_tasks_say_why(self):
        import contextlib
        import importlib.util
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["grade-reference", "--suite", "coding", "--python", self.bare]), 3)
        self.assertIn("cannot import numpy and pandas", err.getvalue())
        spec = importlib.util.spec_from_file_location("validate_tasks_t", TRADER / "validate_tasks.py")
        v = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v)
        v.PY = self.bare
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(v.main(), 3)

    def test_versions_are_reported_for_the_results(self):
        import importlib.util
        if not all(importlib.util.find_spec(m) for m in ("numpy", "pandas")):
            self.skipTest("this interpreter has no numpy/pandas")
        import re
        env = L.grading_environment(sys.executable)
        self.assertRegex(env, r"^\d+\.\d+\.\d+\S*, numpy \S+, pandas \S+$")
        self.assertTrue(env.startswith("%d.%d." % sys.version_info[:2]), env)
        self.assertIsNotNone(re.search(r"numpy \d", env))


@unittest.skipUnless(_bwrap_ok(), "needs a working bubblewrap and a non-root user")
class PytestPathSetup(unittest.TestCase):
    """The pytest path swallowed a missing pytest (the harness reported "pytest/stdlib internals changed", graded as
    the answer's failure), and its only setup check matched "No module named 'pytest'" in output the candidate writes."""

    TESTS = "from solution import f\n\n\ndef test_f():\n    assert f() == 1\n"

    @classmethod
    def setUpClass(cls):
        import subprocess
        cls.tmp = tempfile.TemporaryDirectory()
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", os.path.join(cls.tmp.name, "v")], check=True)
        cls.bare = os.path.join(cls.tmp.name, "v", "bin", "python")   # no pytest (and no numpy)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_missing_pytest_is_a_setup_error(self):
        with self.assertRaisesRegex(L.GraderSetupError, "pytest is required"):
            L.run_hidden_tests("def f():\n    return 1\n", self.TESTS, timeout=30, python=self.bare)

    @unittest.skipUnless(_pytest_ok(), NEEDS_PYTEST)
    def test_candidate_output_cannot_fake_a_missing_pytest(self):
        code = "import sys\ndef f():\n    sys.stderr.write(\"No module named 'pytest'\\n\")\n    return 2\n"
        r = L.run_hidden_tests(code, self.TESTS, timeout=30)   # before: GraderSetupError, which stops a whole run
        self.assertFalse(r["ok"], r)

    def test_unstartable_grading_python_is_a_setup_error(self):
        import contextlib
        import io
        for py in ("/nonexistent/python", "/etc/hostname"):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = R.main(["grade-reference", "--suite", "coding", "--python", py])
            self.assertEqual(rc, 3, py)
            self.assertIn("cannot be started", err.getvalue())
