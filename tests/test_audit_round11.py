"""Round 11 audit fixes: evalh, trycmd, serve logs, fit/kvcache, install.sh."""
import contextlib
import io
import json
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from naviforge import evalh, fit, kvcache, serve, trycmd
from naviforge.util import REPO_ROOT


class _Server:
    def __init__(self, handler):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _handler(responses, seen=None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _do(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n:
                self.rfile.read(n)
            if seen is not None:
                seen.append(self.headers.get("Authorization"))
            r = responses(self)
            if isinstance(r, tuple):
                self.send_response(r[0])
                self.send_header("Location", r[1])
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(r if isinstance(r, bytes) else json.dumps(r).encode())
        do_GET = do_POST = _do
    return H


class EvalhAudit(unittest.TestCase):
    def ask(self, body):
        s = _Server(_handler(lambda h: body))
        try:
            return evalh.ask(s.url, "p", None, None, 8, None)
        finally:
            s.close()

    def test_malformed_usage_is_ignored(self):
        self.assertEqual(self.ask({"choices": [{"message": {"content": "hi"}}], "usage": "n/a"})[1], {})
        self.assertEqual(evalh._usage_tokens({"completion_tokens": "3"}), 0)
        self.assertEqual(evalh._usage_tokens("n/a"), 0)
        self.assertEqual(evalh._usage_tokens({"completion_tokens": float("nan")}), 0)
        self.assertEqual(evalh._usage_tokens({"completion_tokens": 7}), 7)

    def test_non_object_shapes(self):
        for body in ([{"choices": []}], {"choices": ["x"]}, {"choices": []}):
            with self.assertRaises(ValueError):
                self.ask(body)
        self.assertEqual(self.ask({"choices": [{"message": "x", "text": "t"}]})[0], "t")
        self.assertEqual(self.ask({"choices": [{"message": {"content": [{"text": "a"}, {"text": "b"}]}}]})[0], "ab")

    def test_oversized_response_is_refused(self):
        with mock.patch.object(evalh, "MAX_RESPONSE_BYTES", 64):
            with self.assertRaises(ValueError):
                self.ask({"choices": [{"message": {"content": "x" * 200}}]})

    def test_api_key_not_sent_across_origins_on_redirect(self):
        seen_b = []
        b = _Server(_handler(lambda h: {"choices": [{"message": {"content": "ok"}}]}, seen_b))
        a = _Server(_handler(lambda h: (302, b.url + "/v1/chat/completions")))
        try:
            evalh.ask(a.url, "p", None, None, 8, "SECRET")
        finally:
            a.close()
            b.close()
        self.assertEqual(seen_b, [None])

    def test_same_origin_redirect_keeps_key(self):
        seen = []

        def resp(h):
            if h.path.startswith("/v1/"):
                return (302, "/other")
            return {"choices": [{"message": {"content": "ok"}}]}
        s = _Server(_handler(resp, seen))
        try:
            evalh.ask(s.url, "p", None, None, 8, "SECRET")
        finally:
            s.close()
        self.assertEqual(seen, ["Bearer SECRET", "Bearer SECRET"])


class TrycmdAudit(unittest.TestCase):
    def test_unsafe_repo_paths_rejected(self):
        for p in ("../x.gguf", "a/../../x", "/etc/x.gguf", "a\\b", "", "a//b", "./a", "x\x00.gguf", None):
            self.assertFalse(trycmd.safe_repo_path(p), repr(p))
        for p in ("model.gguf", "Q4_K_M/model-Q4_K_M.gguf"):
            self.assertTrue(trycmd.safe_repo_path(p), p)

    def test_download_refuses_unsafe_path_and_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                trycmd.download("o/r", ["../../escape.gguf"], Path(d), revision="a" * 40)
            victim = Path(d) / "victim"
            victim.write_text("keep")
            out = Path(d) / "o__r" / "m.gguf"
            out.parent.mkdir(parents=True)
            out.symlink_to(victim)
            with self.assertRaises(SystemExit):
                trycmd.download("o/r", ["m.gguf"], Path(d), revision="a" * 40)
            self.assertEqual(victim.read_text(), "keep")

    def test_compare_skips_malformed_rows(self):
        with tempfile.TemporaryDirectory() as d:
            lb = Path(d) / "lb.jsonl"
            lb.write_bytes(b'{"date":"d","model_name":"good"}\n[1,2]\n"s"\n{"bench":"oops"}\n{"bench":["oops"]}\n'
                           b'{"eval":[1]}\n{bad json\n{"model_name":"\xff\xfe"}\n')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = trycmd.compare(lb)
            self.assertEqual(rc, 0)
            self.assertIn("| d | good |", buf.getvalue())
            self.assertIn("3 unreadable leaderboard line(s) skipped", buf.getvalue())


class ServeLogAudit(unittest.TestCase):
    def test_instance_name_cannot_escape_logs_dir(self):
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d) / "a" / "logs"
            logs.mkdir(parents=True)
            for name in ("../../../escape", "/abs/x", "..", "a b"):
                p = serve.run_log(logs, name, "s").resolve()
                self.assertEqual(p.parent, logs.resolve(), name)

    def test_log_open_does_not_follow_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            victim = Path(d) / "victim"
            victim.write_text("keep")
            link = Path(d) / "serve-gen-s.log"
            link.symlink_to(victim)
            with self.assertRaises(OSError):
                serve.open_log(link)
            self.assertEqual(victim.read_text(), "keep")


class FitKvcacheAudit(unittest.TestCase):
    META = {"general.architecture": "qwen3", "qwen3.block_count": 36, "qwen3.embedding_length": 4096,
            "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8,
            "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128}

    def test_formula(self):
        lay = kvcache.layout(self.META)
        self.assertEqual(lay["kv_elems_per_token"], 36 * 8 * 256)
        self.assertAlmostEqual(kvcache.kv_gib(lay, 32768, "f16"), 4.5)
        self.assertAlmostEqual(kvcache.kv_bytes(lay, 100, "q8_0"), 36 * 8 * 256 * 34 / 32 * 100)

    def test_negative_header_values_ignored(self):
        lay = kvcache.layout(dict(self.META, **{"qwen3.attention.key_length": -128}))
        self.assertEqual(lay["key_length"], 128)
        self.assertGreater(lay["kv_elems_per_token"], 0)
        self.assertEqual(kvcache._int(float("inf")), 0)

    def test_negative_ctx_rejected(self):
        with self.assertRaises(ValueError):
            kvcache.kv_bytes(kvcache.layout(self.META), -1)

    def test_fit_rejects_invalid_numbers(self):
        for kw in (dict(ctx=-5), dict(ctx=0), dict(gpus=0), dict(vram_gib=float("nan")), dict(vram_gib=-1),
                   dict(reserve=-1), dict(ram_gib=float("inf"))):
            with self.assertRaises(ValueError, msg=repr(kw)):
                fit.fit("gsq-rco-iq3_xxs", **kw)
        self.assertTrue(fit.fit("gsq-rco-iq3_xxs").fits in (True, False))


class InstallShAudit(unittest.TestCase):
    def run_sh(self, *args):
        return subprocess.run(["bash", str(REPO_ROOT / "install.sh"), *args], capture_output=True, text=True, timeout=60)

    def test_prefix_requires_directory(self):
        r = self.run_sh("--prefix")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--prefix needs a directory", r.stderr)
        r = self.run_sh("--prefix", "--apply")
        self.assertEqual(r.returncode, 2)
        self.assertIn("got option --apply", r.stderr)

    def test_relative_prefix_is_relative_to_the_callers_directory(self):
        import shutil
        if not any(shutil.which(pm) for pm in ("apt-get", "dnf", "pacman")):
            self.skipTest("install.sh needs apt-get, dnf or pacman to get as far as printing the prefix")
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(["bash", str(REPO_ROOT / "install.sh"), "--prefix", "mylab", "--no-build"], cwd=d,
                               capture_output=True, text=True, timeout=120)
            self.assertIn(f"build prefix: {Path(d).resolve()}/mylab", r.stdout)


# ---------------------------------------------------------------- round 11 review: what the audit fixes missed
def _gguf(path: Path, ints: dict, floats: dict | None = None):
    """A tensor-less GGUF v3 header: general.architecture=llama plus uint64 and float64 llama.* keys."""
    import struct

    def key(k):
        k = k.encode()
        return struct.pack("<Q", len(k)) + k
    kvs = [key("general.architecture") + struct.pack("<IQ", 8, 5) + b"llama"]
    kvs += [key("llama." + k) + struct.pack("<IQ", 10, v) for k, v in ints.items()]
    kvs += [key("llama." + k) + struct.pack("<Id", 12, v) for k, v in (floats or {}).items()]
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))


class CraftedHeaderNumbers(unittest.TestCase):
    """kvcache.layout() built per-layer lists from block_count, so a 276-byte header claiming 50M layers took 850 MiB
    and 6 s in tbx try --plan (linear: ~16 bytes and ~0.1 us per claimed layer), and float64 values past the uint32
    range made the KV estimate raise OverflowError."""
    HEADS = {"embedding_length": 4096, "attention.head_count": 32, "attention.head_count_kv": 8}

    def test_implausible_layer_count_is_refused_without_allocating(self):
        import tracemalloc
        tracemalloc.start()
        try:
            with self.assertRaisesRegex(ValueError, "not plausible"):
                kvcache.layout({"general.architecture": "llama", "llama.block_count": 5_000_000,
                                **{f"llama.{k}": v for k, v in self.HEADS.items()}, "llama.full_attention_interval": 4})
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 1 << 20)
        lay = kvcache.layout({"general.architecture": "llama", "llama.block_count": kvcache.MAX_LAYERS,
                              **{f"llama.{k}": v for k, v in self.HEADS.items()}})
        self.assertEqual(lay["layers"], kvcache.MAX_LAYERS)

    def test_values_outside_uint32_fall_back_instead_of_overflowing(self):
        for bad in (1.7e308, 2 ** 32, 2 ** 64 - 1, True, "8", 128.0, {"array_length": 9}):
            self.assertEqual(kvcache._int(bad, 5), 5, repr(bad))
        meta = {"general.architecture": "llama", "llama.block_count": 4, "llama.attention.head_count": 32,
                "llama.attention.head_count_kv": 1.7e308, "llama.attention.key_length": 1.7e308,
                "llama.embedding_length": 4096}
        lay = kvcache.layout(meta)
        self.assertEqual(lay["kv_elems_per_token"], 4 * 32 * 256)   # fell back to head_count and n_embd / n_head
        self.assertGreater(kvcache.kv_gib(lay, 32768), 0)

    def test_tbx_try_plan_refuses_the_crafted_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "layers.gguf"
            _gguf(p, {"block_count": 5_000_000, "embedding_length": 4096, "attention.head_count": 32,
                      "attention.head_count_kv": 8})
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = trycmd.main([str(p), "--plan"])
            self.assertEqual(rc, 2)
            self.assertIn("not plausible", err.getvalue())
            q = Path(d) / "floats.gguf"
            _gguf(q, {"block_count": 4, "attention.head_count": 32},
                  {"attention.head_count_kv": 1.7e308, "attention.key_length": 1.7e308})
            with mock.patch.object(trycmd, "cards", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(trycmd.main([str(q), "--plan"]), 0)

    def test_cli_rejects_non_positive_ctx_instead_of_a_traceback(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            trycmd.main(["x.gguf", "--plan", "--ctx", "-5"])
        self.assertEqual(cm.exception.code, 2)


class EvalErrorsAreNotWrongAnswers(unittest.TestCase):
    """tbx eval run against a dead or unauthorised endpoint reported 0/N = 0.0% and exit 0, with nothing in the
    results to show that no request was answered."""

    def suite(self, d, n=3):
        p = Path(d) / "s.jsonl"
        p.write_text("".join(json.dumps({"id": f"q{i}", "prompt": "1+1", "answer": "2", "grader": "number"}) + "\n"
                             for i in range(n)))
        return p

    def test_failed_requests_are_counted_reported_and_exit_3(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = evalh.main(["run", "--url", "http://127.0.0.1:9", "--suite", str(self.suite(d)), "--out", str(out)])
            res = json.loads(out.read_text())
        self.assertEqual(rc, 3)
        self.assertEqual((res["errors"], res["correct"]), (3, 0))
        self.assertTrue(all(i["error"].startswith("URLError") for i in res["items"]))
        self.assertIn("3 of 3 requests failed", err.getvalue())

    def test_answered_run_still_exits_0(self):
        s = _Server(_handler(lambda h: {"choices": [{"message": {"content": "Answer: 2"}}], "usage": {"completion_tokens": 3}}))
        try:
            with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
                rc = evalh.main(["run", "--url", s.url, "--suite", str(self.suite(d))])
        finally:
            s.close()
        self.assertEqual(rc, 0)

    def test_absurd_usage_count_does_not_crash_after_grading(self):
        s = _Server(_handler(lambda h: b'{"choices": [{"message": {"content": "Answer: 2"}}], "usage": '
                                       b'{"completion_tokens": 1' + b"0" * 400 + b"}}"))
        try:
            with tempfile.TemporaryDirectory() as d:
                res = evalh.run_suite(s.url, self.suite(d, 2), None, None, None, 8, None)
        finally:
            s.close()
        self.assertEqual((res["correct"], res["completion_tokens"], res["errors"]), (2, 0, 0))
        for v in (evalh.MAX_USAGE_TOKENS + 1, -1, float("inf"), 1e300):
            self.assertEqual(evalh._usage_tokens({"completion_tokens": v}), 0, v)

    def test_limit_zero_is_not_all(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("0", "-2"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    evalh.main(["run", "--url", "http://127.0.0.1:9", "--suite", str(self.suite(d)), "--limit", bad])
                self.assertEqual(cm.exception.code, 2)
            with mock.patch.object(evalh, "ask", side_effect=AssertionError("no request expected")):
                self.assertEqual(evalh.run_suite("http://x", self.suite(d), None, None, 0, 8, None)["n"], 0)

    def test_unset_key_env_is_an_error_not_an_unauthenticated_run(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("NF_TEST_UNSET_KEY", None)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                evalh.main(["run", "--url", "http://127.0.0.1:9", "--suite", str(self.suite(d)),
                            "--key-env", "NF_TEST_UNSET_KEY"])
        self.assertEqual(cm.exception.code, 2)


class SmallCliGaps(unittest.TestCase):
    def test_compare_prints_rows_with_wrong_field_types(self):
        with tempfile.TemporaryDirectory() as d:
            lb = Path(d) / "lb.jsonl"
            lb.write_text('{"date":"d","model_name":null}\n{"date":20261218,"model_name":"m","backend":["x"]}\n'
                          '{"model_name":"a|b\\nc"}\n')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(trycmd.compare(lb), 0)
        self.assertIn("| 20261218 | m | ['x'] |", buf.getvalue())
        self.assertIn("|  | a/b c |", buf.getvalue())

    def test_fit_sweep_validation_is_an_error_not_a_traceback(self):
        for args in (["--sweep", "--vram", "nan"], ["--sweep", "--gpus", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                fit.main(args)
            self.assertEqual(cm.exception.code, 2, args)


class DuplicateNames(unittest.TestCase):
    """validate() collected instance names but never checked them: two instances called 'gen' (or 'gen a' and
    'gen_a', which map to the same log file name) shared one run log, and wait_ready() waited for only one of them."""

    @staticmethod
    def preset(a, b, backends=("x",)):
        inst = [{"name": n, "kind": "llama.cpp", "port": p, "model": "m.gguf"} for n, p in ((a, 18080), (b, 18081))]
        return {"name": "p", "instances": inst, "backends": [{"name": n, "url": "http://127.0.0.1:18080"} for n in backends]}

    def test_instance_names_must_differ_also_as_log_names(self):
        for a, b in (("gen", "gen"), ("gen a", "gen_a"), ("..", "_")):
            self.assertTrue(any("must differ" in e for e in serve.validate(self.preset(a, b))), (a, b))
        self.assertEqual(serve.validate(self.preset("gen", "judge")), [])

    def test_backend_names_must_differ(self):
        self.assertTrue(any("duplicate backend name" in e for e in serve.validate(self.preset("a", "b", ("x", "x")))))
        from naviforge import router
        with self.assertRaisesRegex(ValueError, "backend names must differ"):
            router.Router({"backends": [{"name": "x", "url": "http://127.0.0.1:1"}, {"name": "x", "url": "http://127.0.0.1:2"}]})


if __name__ == "__main__":
    unittest.main()
