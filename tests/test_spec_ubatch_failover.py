"""Speculative decoding and batch sizes for llama.cpp instances (serve, fit, phase0, bench table), the MTP A/B
helper (bench/spec_ab.py) against a fake llama-server, and router failover to another backend."""
import contextlib
import http.client
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from naviforge import bench, fit, router as R, serve
from naviforge.util import REPO_ROOT
from tests.helpers import fake_sysfs, serve_in_thread

LLAMA = {"name": "l", "kind": "llama.cpp", "port": 18081, "model": "/m.gguf"}


class LlamaOptions(unittest.TestCase):
    def errs(self, **kw):
        return serve.llama_option_errors({**LLAMA, **kw})

    def test_valid_options_build_the_flags(self):
        inst = {**LLAMA, "spec": "draft-mtp", "spec_draft_max": 2, "spec_draft_p_min": 0.75, "batch": 4096,
                "ubatch": 2048, "extra_args": ["--threads", "8"]}
        self.assertEqual(serve.llama_option_errors(inst), [])
        cmd, _ = serve.backend_cmd(inst, "/lab")
        tail = cmd[cmd.index("-ctv") + 2:]
        self.assertEqual(tail, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.75",
                                "-b", "4096", "-ub", "2048", "--threads", "8"])   # extra_args still come last
        self.assertNotIn("--spec-type", serve.backend_cmd(dict(LLAMA), "/lab")[0])   # nothing added by default

    def test_spec_lists_and_drafters(self):
        self.assertEqual(self.errs(spec=["draft-mtp", "ngram-mod"]), [])
        self.assertEqual(serve.backend_cmd({**LLAMA, "spec": "draft-mtp, ngram-mod"}, "/lab")[0][-2:],
                         ["--spec-type", "draft-mtp,ngram-mod"])
        self.assertIn("unknown spec 'mtp'", self.errs(spec="mtp")[0])   # renamed upstream to draft-mtp
        self.assertIn("needs a drafter file", self.errs(spec="draft-dflash2")[0])
        self.assertEqual(self.errs(spec="draft-dflash2", draft="/d.gguf"), [])
        self.assertIn("must be a speculative decoding type", self.errs(spec=[])[0])

    def test_ranges(self):
        self.assertIn("only apply with spec or draft", self.errs(spec_draft_max=2)[0])
        for kw in ({"spec_draft_max": 0}, {"spec_draft_max": True}, {"spec_draft_p_min": 1.5},
                   {"spec_draft_p_min": float("nan")}):
            self.assertTrue(self.errs(spec="draft-mtp", **kw), kw)
        self.assertIn("ubatch 4096 is larger than batch 2048", self.errs(ubatch=4096)[0])
        self.assertEqual(self.errs(batch=8192, ubatch=4096), [])
        self.assertIn("must be an integer from 1 to 1048576", self.errs(batch="2048")[0])
        self.assertTrue(self.errs(ubatch=1 << 21))
        self.assertEqual(serve.llama_option_errors({"name": "c", "kind": "citron", "ubatch": 1024}),
                         ["c: ubatch only applies to llama.cpp instances"])

    def test_validate_reports_them(self):
        preset = {"name": "p", "instances": [{**LLAMA, "spec": "draft-dflash2"}],
                  "backends": [{"name": "l", "url": "http://127.0.0.1:18081"}]}
        self.assertTrue(any("needs a drafter file" in e for e in serve.validate(preset)), serve.validate(preset))


class FitUbatch(unittest.TestCase):
    def scratch(self, ub):
        r = fit.fit("gsq-rco-iq3_xxs", "llama.cpp", 2, 19.98, 31.0, 65536, mode="split", ubatch=ub)
        return r.cards[0].scratch, r.estimated

    def test_compute_buffer_scales_with_ubatch(self):
        self.assertAlmostEqual(self.scratch(512)[0], 0.60)
        s, est = self.scratch(2048)
        self.assertAlmostEqual(s, 2.40)
        self.assertTrue(any("scaled to 2048" in e for e in est), est)

    def test_bad_values(self):
        for ub in (0, 1.5, True):
            with self.assertRaises(ValueError):
                fit.fit("gsq-rco-iq3_xxs", "llama.cpp", ubatch=ub)
        with self.assertRaises(ValueError):
            fit.fit("gsq-rco-iq3_xxs", "citron", ubatch=1024)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = fit.main(["--model", "gsq-rco-iq3_xxs", "--backend", "llama.cpp", "--gpus", "2", "--vram", "19.98",
                           "--ram", "31", "--mode", "split", "--ubatch", "1024"])
        self.assertEqual(rc, 0)
        self.assertIn("scratch 1.20", out.getvalue())


def phase0_plan(free_gib, *args):
    lab = tempfile.mkdtemp(prefix="tbx-lab-")
    q = os.path.join(lab, "models", "unsloth", "UD-Q4_K_XL")
    os.makedirs(q)
    open(os.path.join(q, "m-00001-of-00002.gguf"), "w").close()
    used = int(20464 - free_gib * 1024)
    env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
    env.update({"TBX_SYSFS": fake_sysfs(cards=(("card0", 20464, used), ("card1", 20464, used))), "TBX_LAB": lab})
    r = subprocess.run(["bash", str(REPO_ROOT / "bench" / "phase0-run.sh"), "--dry-run", *args], capture_output=True,
                       text=True, env=env, timeout=60)
    return [ln.strip() for ln in r.stdout.splitlines() if ln.startswith("    ")], r.stdout


class Phase0SweepAndMtp(unittest.TestCase):
    NEW = ["llamabench-q4kxl-2card-layer-ub1024", "llamabench-q4kxl-2card-layer-ub2048",
           "llamaserver-q4kxl-2card-layer-mtp"]

    def test_planned_with_room(self):
        plan, _ = phase0_plan(19.5)
        for s in self.NEW:
            self.assertIn(s, plan)

    def test_quick_and_one_card_skip_them(self):
        self.assertFalse(set(self.NEW) & set(phase0_plan(19.5, "--quick")[0]))
        self.assertFalse(set(self.NEW) & set(phase0_plan(19.5, "--gpu", "1")[0]))

    def test_vram_guards(self):
        plan, out = phase0_plan(14.0)
        self.assertIn("llamabench-q4kxl-2card-layer-ub1024", plan)
        self.assertNotIn("llamabench-q4kxl-2card-layer-ub2048", plan)
        self.assertIn("skip ubatch 2048 sweep: both cards need >= 14.8 GiB free", out)
        plan, out = phase0_plan(13.2)
        self.assertEqual(plan, ["llamabench-q4kxl-2card-layer"])
        self.assertIn("skip MTP A/B", out)


SUMMARY = {"label": "llamaserver-q4kxl-2card-layer-mtp", "ctx": 65536, "spec": "draft-mtp", "configs": {
    "plain": [{"prompt_tokens": 530, "pp_tok_s": 900.0, "tg_tok_s": 50.0}],
    "spec": [{"prompt_tokens": 530, "pp_tok_s": 880.0, "tg_tok_s": 80.0, "draft_n": 60, "draft_accepted": 36,
              "tokens_per_round": 1.6}, {"error": "boom"}]}}


class BenchRows(unittest.TestCase):
    def test_ubatch_in_the_prompt_column(self):
        out = json.dumps([{"n_prompt": 4096, "n_gen": 0, "n_ubatch": 2048, "avg_ts": 3100.0},
                          {"n_prompt": 4096, "n_gen": 0, "n_ubatch": 512, "avg_ts": 2800.0}])
        rows = bench.parse_llamabench_out("llamabench-q4kxl-2card-layer-ub2048", out)
        self.assertEqual([r["prompt"] for r in rows], ["pp4096 ub2048", "pp4096"])
        self.assertEqual(rows[0]["gpus"], "2 (layer split)")

    def test_spec_ab_rows(self):
        text = "[spec_ab] plain: starting\nnot json {\n" + json.dumps(SUMMARY) + "\n"
        rows = bench.parse_spec_ab_out(SUMMARY["label"], text)
        self.assertEqual([(r["backend"], r["prompt"], r["tg_tok_s"], r["tokens_per_round"]) for r in rows],
                         [("llama-server plain", "chat 530 tok", 50.0, None),
                          ("llama-server spec draft-mtp", "chat 530 tok", 80.0, 1.6)])   # the error entry is left out
        self.assertEqual(rows[0]["gpus"], "2 (layer split)")
        self.assertEqual(bench.parse_spec_ab_out("x", "no summary here"), [])

    def test_table_and_summarize(self):
        d = Path(tempfile.mkdtemp())
        (d / f"{SUMMARY['label']}.out").write_text(json.dumps(SUMMARY) + "\n")
        self.assertIn("| llama-server spec draft-mtp |", bench.table(str(d)))
        written = bench.summarize(str(d))
        self.assertEqual([p.name for p in written], [f"{SUMMARY['label']}.json"])
        self.assertEqual(len(json.loads(written[0].read_text())), 2)


FAKE_SERVER = r'''#!{exe}
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
spec = "--spec-type" in args
mode = os.environ.get("FAKE_MODE", "")
with open(os.path.join(os.environ["FAKE_DIR"], ("spec" if spec else "plain") + ".json"), "w") as fh:
    json.dump({{"pid": os.getpid(), "args": args}}, fh)
if mode == "spec_exits" and spec:
    sys.exit(7)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{{}}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if mode == "slow":
            time.sleep(60)
        t = {{"prompt_n": len(body["messages"][0]["content"]) // 4, "prompt_per_second": 1000.0,
             "predicted_n": body["max_tokens"], "predicted_per_second": 80.0 if spec else 50.0}}
        if spec and mode != "spec_no_draft":
            t.update(draft_n=10, draft_n_accepted=6)
        out = json.dumps({{"choices": [{{"index": 0, "message": {{"role": "assistant", "content": "ok"}}}}],
                          "timings": t}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
        self.wfile.write(out)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:   # a zombie still answers kill(0): count it as gone
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


class SpecAB(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tbx-specab-")
        self.bin = os.path.join(self.dir, "llama-server")
        Path(self.bin).write_text(FAKE_SERVER.format(exe=sys.executable))
        os.chmod(self.bin, 0o755)

    def run_ab(self, mode="", wait=True):
        env = {**os.environ, "FAKE_MODE": mode, "FAKE_DIR": self.dir}
        cmd = [sys.executable, str(REPO_ROOT / "bench" / "spec_ab.py"), "--bin", self.bin, "--model", "/m.gguf",
               "--label", "t", "--ctx", "4096", "--prompts", "300,600", "--max-tokens", "16", "--runs", "2",
               "--ready-timeout", "20", "--log-dir", self.dir]
        if not wait:
            return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)

    def started(self, name):
        return json.loads(Path(self.dir, name + ".json").read_text())

    def test_ab_summary(self):
        r = self.run_ab()
        self.assertEqual(r.returncode, 0, r.stderr)
        s = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(s["spec_active"])
        self.assertEqual([x["ratio"] for x in s["tg_speedup"]], [1.6, 1.6])
        spec = s["configs"]["spec"][0]
        self.assertEqual((spec["draft_n"], spec["draft_accepted"], spec["tokens_per_round"]), (20, 12, 1.6))
        args = self.started("spec")["args"]
        self.assertEqual(args[args.index("--spec-type") + 1:args.index("--spec-type") + 4],
                         ["draft-mtp", "--spec-draft-n-max", "2"])
        self.assertNotIn("--spec-type", self.started("plain")["args"])
        for name in ("plain", "spec"):
            self.assertFalse(alive(self.started(name)["pid"]), name)   # both servers stopped
            self.assertTrue(Path(self.dir, f"t-{name}.llama-server.log").exists())
        self.assertEqual(len(bench.parse_spec_ab_out("llamaserver-t", r.stdout)), 4)

    def test_no_draft_and_failed_spec_start(self):
        s = json.loads(self.run_ab("spec_no_draft").stdout.strip().splitlines()[-1])
        self.assertFalse(s["spec_active"])
        r = self.run_ab("spec_exits")
        self.assertEqual(r.returncode, 0, r.stderr)   # a speculative run that cannot start is a result too
        s = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertIn("exited with code 7", s["configs"]["spec"][0]["error"])
        self.assertFalse(s["spec_active"])

    def test_missing_binary(self):
        os.unlink(self.bin)
        self.assertEqual(self.run_ab().returncode, 2)

    def test_term_stops_the_server(self):
        p = self.run_ab("slow", wait=False)
        try:
            end = time.time() + 30
            while not Path(self.dir, "plain.json").exists() and time.time() < end:
                time.sleep(0.1)
            time.sleep(1.5)   # ready, and the first request is waiting on the slow server
            p.send_signal(signal.SIGTERM)
            self.assertEqual(p.wait(timeout=60), 128 + signal.SIGTERM)
        finally:
            if p.poll() is None:
                p.kill()
            p.communicate()
        end = time.time() + 10
        while alive(self.started("plain")["pid"]) and time.time() < end:
            time.sleep(0.1)
        self.assertFalse(alive(self.started("plain")["pid"]))


def stub(post):
    """A backend whose /health is fine; post(handler) answers each POST (or drops the connection)."""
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
            post(self)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    serve_in_thread(srv)
    return srv


def reply(text, status=200, stream=False):
    def post(h):
        if stream:
            out = (b'data: {"choices": [{"index": 0, "delta": {"content": "' + text.encode() + b'"}}]}\n\n'
                   b"data: [DONE]\n\n")
            ctype = "text/event-stream"
        else:
            out = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                           "finish_reason": "stop"}]}).encode()
            ctype = "application/json"
        h.send_response(status)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(out)))
        h.end_headers()
        h.wfile.write(out)
    return post


def drop(h):
    h.close_connection = True   # no status line at all: the client sees the connection close


class Failover(unittest.TestCase):
    def start(self, a_post, cfg=None, b_post=None):
        self.servers = [stub(a_post)] + ([stub(b_post)] if b_post else [])
        backends = [{"name": n, "url": f"http://127.0.0.1:{s.server_address[1]}"} for n, s in zip("AB", self.servers)]
        self.httpd = R.serve({"router": {"health_interval": 3600, **(cfg or {})}, "backends": backends}, "127.0.0.1", 0)
        serve_in_thread(self.httpd)
        end = time.time() + 10
        while not all(b.healthy for b in self.httpd.router.backends) and time.time() < end:
            time.sleep(0.05)
        self.addCleanup(self.stop)

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.router.stop()
        for s in self.servers:
            s.shutdown()
            s.server_close()

    def post(self, body, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json",
                                                                          **(headers or {})})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def post_with(self, headers, **extra):
        return self.post({"messages": [{"role": "user", "content": "hi"}], **extra}, headers)

    def chat(self, **extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.post({"messages": [{"role": "user", "content": "hi"}], **extra})

    def test_dropped_connection_goes_to_the_other_backend(self):
        self.start(drop, b_post=reply("from B"))
        status, _, raw = self.chat()
        out = json.loads(raw)
        self.assertEqual(status, 200, raw)
        self.assertEqual(out["choices"][0]["message"]["content"], "from B")
        self.assertEqual(out["tbx"]["backend"], "B")
        self.assertEqual(out["tbx"]["failover"], {"from": "A", "reason": "RemoteDisconnected"})
        self.assertIn('naviforge_router_failovers_total{backend="A"} 1', self.httpd.router.prometheus_metrics())

    def test_503_fails_over_but_500_does_not(self):
        self.start(reply("busy", 503), b_post=reply("from B"))
        self.assertEqual(json.loads(self.chat()[2])["tbx"]["failover"]["reason"], "HTTP 503")
        self.stop()
        self.start(reply("model exploded", 500), b_post=reply("from B"))
        status, _, raw = self.chat()
        self.assertEqual(status, 502, raw)   # an answer from the backend is passed on, not retried elsewhere

    def test_off_and_single_backend(self):
        self.start(drop, {"failover": False}, b_post=reply("from B"))
        self.assertEqual(self.chat()[0], 502)
        self.stop()
        self.start(drop)   # nothing to fail over to: the client gets the backend's error, not "no healthy backend"
        status, _, raw = self.chat()
        self.assertEqual(status, 502, raw)
        self.assertIn(b"backend connection failed: RemoteDisconnected", raw)   # was a 500 "router error"

    def test_stream_fails_over_and_is_unbuffered(self):
        self.start(drop, {"allowed_origins": ["http://ui.example"]}, b_post=reply("from B", stream=True))
        status, headers, raw = self.chat(stream=True)
        self.assertEqual(status, 200, raw)
        self.assertIn(b"from B", raw)
        self.assertEqual((headers.get("X-TBX-Failover"), headers.get("X-Accel-Buffering")), ("A", "no"))
        self.assertIn('naviforge_router_failovers_total{backend="A"} 1', self.httpd.router.prometheus_metrics())
        with contextlib.redirect_stdout(io.StringIO()):   # a browser UI on an allowed origin may read the header
            _, headers, _ = self.post_with({"Origin": "http://ui.example"}, stream=True)
        self.assertIn("X-TBX-Failover", headers.get("Access-Control-Expose-Headers", ""))

    def test_bad_setting(self):
        with self.assertRaises(ValueError):
            R.Router({"router": {"failover": "false"}, "backends": [{"name": "a", "url": "http://127.0.0.1:1"}]})

    def test_reasons(self):
        cases = [(urllib.error.URLError(ConnectionRefusedError()), "ConnectionRefusedError"),
                 (http.client.RemoteDisconnected("x"), "RemoteDisconnected"),
                 (http.client.IncompleteRead(b""), "IncompleteRead"),
                 (urllib.error.HTTPError("u", 503, "busy", {}, None), "HTTP 503"),
                 (urllib.error.HTTPError("u", 500, "bad", {}, None), None), (TimeoutError(), None),
                 (urllib.error.URLError(TimeoutError()), None), (R.UpstreamError("bad json"), None)]
        for e, want in cases:
            self.assertEqual(R.failover_reason(e), want, repr(e))
        for e in (http.client.RemoteDisconnected("x"), http.client.IncompleteRead(b"ab", 10), ConnectionResetError()):
            self.assertEqual(R.error_status(e)[0], 502, repr(e))   # a dropped connection is the backend's failure


class SseHeader(unittest.TestCase):
    def test_single_event_replies_are_unbuffered_too(self):
        f = Failover()
        f.start(reply("ok"))
        try:
            status, headers, _ = f.chat(stream=True, model="tbx-retry")   # not passed through: one SSE event
            self.assertEqual((status, headers.get("X-Accel-Buffering")), (200, "no"))
        finally:
            f.stop()


if __name__ == "__main__":
    unittest.main()
