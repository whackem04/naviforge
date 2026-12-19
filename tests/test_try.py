import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from toolbox import gguf, trycmd  # noqa: E402


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, arch="llama", extra_tensor="blk.0.weight"):
    kvs = [("general.architecture", 8, s(arch)), (f"{arch}.block_count", 4, struct.pack("<I", 32)),
           (f"{arch}.expert_count", 4, struct.pack("<I", 8)), ("tokenizer.ggml.tokens", 9, struct.pack("<I", 8) + struct.pack("<Q", 2) + s("a") + s("b"))]
    body = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs))
    for k, t, v in kvs:
        body += s(k) + struct.pack("<I", t) + v
    body += s(extra_tensor) + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    Path(path).write_bytes(body)


class TryTest(unittest.TestCase):
    def test_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            make_gguf(p, "qwen4exp")
            sm = gguf.summarize(p)
            self.assertEqual(sm["architecture"], "qwen4exp")
            self.assertEqual(sm["layers"], 32)
            self.assertEqual(sm["experts"], 8)
            self.assertEqual(trycmd.pick_backend(sm)[0], "citron")

    def test_unknown_arch_falls_back(self):
        self.assertEqual(trycmd.pick_backend({"architecture": "weird"})[0], "llama.cpp")

    def test_not_gguf_graceful(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.gguf"
            p.write_text("hello")
            r = subprocess.run([sys.executable, "-m", "toolbox.cli", "try", str(p), "--plan"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("not a GGUF", r.stderr)

    def test_truncated_graceful(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.gguf"
            make_gguf(p)
            p.write_bytes(p.read_bytes()[:20])
            r = subprocess.run([sys.executable, "-m", "toolbox.cli", "try", str(p), "--plan"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)

    def test_huge_scalar_array_is_skipped_in_one_seek(self):
        from toolbox import gguf
        n = 5_000_001

        def build(count, elem=struct.pack("<I", 7), et=4, tail=True):
            kvs = 2 if tail else 1
            b = b"GGUF" + struct.pack("<IQQ", 3, 0, kvs)
            b += struct.pack("<Q", 4) + b"big0" + struct.pack("<I", 9) + struct.pack("<I", et) + struct.pack("<Q", count)
            b += elem * count
            if tail:
                b += struct.pack("<Q", 5) + b"after" + struct.pack("<I", 4) + struct.pack("<I", 42)
            return b

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "big.gguf"
            p.write_bytes(build(n))
            h = gguf.read_header(p)
            self.assertEqual(h["metadata"]["big0"], {"array_length": n})
            self.assertEqual(h["metadata"]["after"], 42)      # seek landed exactly after the array
            # float64 and bool arrays too
            for et, elem in ((12, struct.pack("<d", 1.5)), (7, b"\x01")):
                p.write_bytes(build(n, elem, et))
                self.assertEqual(gguf.read_header(p)["metadata"]["after"], 42)
            # truncated inside the array is still an error
            p.write_bytes(build(n, tail=False)[:-8])
            with self.assertRaises(gguf.GGUFError):
                gguf.read_header(p)
            # string arrays still go through the loop
            p.write_bytes(build(n, struct.pack("<Q", 1) + b"x", 8))
            self.assertEqual(gguf.read_header(p)["metadata"]["after"], 42)

    def test_crafted_header_cannot_blow_up_memory(self):
        """Every element of an array under the old 5M skip limit became a Python object: a 95 MiB header of uint32
        arrays took the parser to 969 MiB. Long arrays and strings are now skipped and recorded as lengths, and a
        header-wide budget stops many arrays that are each under the per-array limit."""
        import tracemalloc
        from toolbox import gguf

        def kv(key, t, payload):
            k = key.encode()
            return struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + payload

        def arr(et, n, elem):
            return struct.pack("<IQ", et, n) + elem * n

        n = gguf.KEEP_ARRAY_MAX + 1
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "crafted.gguf"
            body = [kv("general.architecture", 8, s("llama")), kv("llama.head_count_kv", 9, arr(4, 48, struct.pack("<I", 8))),
                    kv("tokenizer.chat_template", 8, s("x" * 50_000)), kv("big.u32", 9, arr(4, n, struct.pack("<I", 70000))),
                    kv("big.str", 8, s("y" * (gguf.KEEP_STRING_MAX + 1))),
                    kv("nested", 9, struct.pack("<IQ", 9, 2) + arr(4, 3, struct.pack("<I", 1)) + arr(4, 3, struct.pack("<I", 2))),
                    kv("after", 4, struct.pack("<I", 42))]
            p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(body)) + b"".join(body))
            tracemalloc.start()
            h = gguf.read_header(p)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            m = h["metadata"]
            self.assertEqual(m["llama.head_count_kv"], [8] * 48)               # per-layer arrays are kept
            self.assertEqual(len(m["tokenizer.chat_template"]), 50_000)        # so are templates
            self.assertEqual(m["big.u32"], {"array_length": n})
            self.assertEqual(m["big.str"], {"string_length": gguf.KEEP_STRING_MAX + 1})
            self.assertEqual(m["nested"], [{"array_length": 3}, {"array_length": 3}])
            self.assertEqual(m["after"], 42)                                    # every skip landed exactly
            self.assertLess(peak, 8 << 20)
            # many arrays, each under the per-array limit, over the header-wide budget
            per = 60_000
            many = [kv("a%d" % i, 9, arr(4, per, struct.pack("<I", 70000)))
                    for i in range(gguf.KEEP_TOTAL_ELEMENTS // per + 1)]
            p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(many)) + b"".join(many))
            with self.assertRaises(gguf.GGUFError):
                gguf.read_header(p)

    def test_tensor_table_limits(self):
        from toolbox import gguf
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.gguf"
            for name, nd in (("x" * (gguf.NAME_MAX + 1), 1), ("blk.0.weight", gguf.DIMS_MAX + 1)):
                body = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + s(name) + struct.pack("<I", nd)
                body += struct.pack("<Q", 4) * nd + struct.pack("<I", 0) + struct.pack("<Q", 0)
                p.write_bytes(body)
                with self.assertRaises(gguf.GGUFError):
                    gguf.read_header(p)

    def test_pick_files(self):
        files = [{"path": "a-Q8_0.gguf", "size": 9}, {"path": "q/b-Q4-00001-of-00002.gguf", "size": 3},
                 {"path": "q/b-Q4-00002-of-00002.gguf", "size": 2}, {"path": "mmproj-F16.gguf", "size": 1}]
        self.assertEqual(trycmd.pick_files(files, None), ["q/b-Q4-00001-of-00002.gguf", "q/b-Q4-00002-of-00002.gguf"])
        self.assertEqual(trycmd.pick_files(files, "q8"), ["a-Q8_0.gguf"])

    def test_pick_files_ambiguous_quant_is_an_error(self):
        files = [{"path": "m-Q4_0.gguf", "size": 10}, {"path": "m-Q4_K_M.gguf", "size": 20},
                 {"path": "s/m-Q4_K_S-00001-of-00002.gguf", "size": 5}, {"path": "s/m-Q4_K_S-00002-of-00002.gguf", "size": 5}]
        with self.assertRaises(SystemExit) as cm:
            trycmd.pick_files(files, "q4")
        msg = str(cm.exception)
        for name in ("m-Q4_0.gguf", "m-Q4_K_M.gguf", "s/m-Q4_K_S.gguf"):
            self.assertIn(name, msg)
        self.assertIn("ambiguous", msg)
        # exact matches still work, case-insensitively
        self.assertEqual(trycmd.pick_files(files, "Q4_0"), ["m-Q4_0.gguf"])
        self.assertEqual(trycmd.pick_files(files, "q4_k_m"), ["m-Q4_K_M.gguf"])
        self.assertEqual(trycmd.pick_files(files, "Q4_K_S"),
                         ["s/m-Q4_K_S-00001-of-00002.gguf", "s/m-Q4_K_S-00002-of-00002.gguf"])
        self.assertEqual(trycmd.pick_files(files, "m-Q4_K_M.gguf"), ["m-Q4_K_M.gguf"])
        # an unambiguous substring still works
        self.assertEqual(trycmd.pick_files(files, "k_m"), ["m-Q4_K_M.gguf"])

    def test_plan_fetches_headers_only(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.gguf"
            make_gguf(src)
            blob = src.read_bytes() + b"\0" * 4096   # header followed by "weights"
            calls = []

            def fake_range_get(url, n):
                calls.append(n)
                return blob[:n]
            orig = trycmd.range_get
            trycmd.range_get = fake_range_get
            try:
                out = trycmd.fetch_headers("o/r", ["m-Q4.gguf"], {"m-Q4.gguf": 5 << 30}, Path(d), start=16)
            finally:
                trycmd.range_get = orig
            self.assertGreater(len(calls), 1)                  # grew the range until the header parsed
            self.assertEqual(out.stat().st_size, 5 << 30)       # real size for fit math, sparse on disk
            self.assertIn(".plan-headers", str(out))           # never where a real download resumes
            self.assertEqual(gguf.summarize(out)["architecture"], "llama")
            self.assertFalse(list(Path(d).rglob("*.part")))

    def test_compare_table(self):
        with tempfile.TemporaryDirectory() as d:
            lb = Path(d) / "lb.jsonl"
            rows = [{"date": "2026-12-14 20:00", "model_name": "m1.gguf", "backend": "citron", "cards": 2, "ctx": 4096,
                     "bench": [{"decode_tps": 81.5, "prefill_tps": 900.0}], "eval": {"correct": 9, "n": 10}},
                    {"date": "2026-12-14 21:00", "model_name": "m2.gguf", "backend": "llama.cpp", "cards": 1, "ctx": 8192,
                     "bench": []}]
            lb.write_text("".join(json.dumps(x) + "\n" for x in rows))
            r = subprocess.run([sys.executable, "-m", "toolbox.cli", "compare", "--leaderboard", str(lb)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.strip().splitlines()
            self.assertEqual(lines[0], "| date | model | backend | cards | ctx | decode_tps | prefill_tps | eval |")
            self.assertEqual(lines[2], "| 2026-12-14 20:00 | m1.gguf | citron | 2 | 4096 | 81.5 | 900.0 | 9/10 |")
            self.assertEqual(lines[3], "| 2026-12-14 21:00 | m2.gguf | llama.cpp | 1 | 8192 |  |  | - |")
            self.assertEqual(len(lines), 4)

    def test_compare_dispatch_without_cli(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            missing = Path(d) / "none.jsonl"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(trycmd.main(["compare", "--leaderboard", str(missing)]), 1)
            self.assertIn("no leaderboard", buf.getvalue())
        src = Path(trycmd.__file__).read_text() + (ROOT / "toolbox" / "cli.py").read_text()
        self.assertNotIn("inspect.stack", src)
        self.assertNotIn("_CALLED_AS", src)

    def test_plan_header_errors_are_clear(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.gguf"
            make_gguf(src)
            blob = src.read_bytes()
            orig = trycmd.range_get
            try:
                trycmd.range_get = lambda url, n: blob[:10]          # file ends inside the header
                with self.assertRaisesRegex(gguf.GGUFError, "ends after 10 bytes"):
                    trycmd.fetch_headers("o/r", ["m.gguf"], {}, Path(d), start=16)
                trycmd.range_get = lambda url, n: blob[:n][:-1] if n >= len(blob) else blob[:n]
                with self.assertRaisesRegex(gguf.GGUFError, "larger than the 0 MiB"):
                    trycmd.fetch_headers("o/r", ["m.gguf"], {}, Path(d), start=16, limit=64)
            finally:
                trycmd.range_get = orig

    def test_citron_split_not_wired_is_explicit(self):
        self.assertIn("Not supported by tbx try: the Citron layer split", trycmd.__doc__)


if __name__ == "__main__":
    unittest.main()
