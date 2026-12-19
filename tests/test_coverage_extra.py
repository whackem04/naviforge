"""Extra coverage: split classifier edge cases, exact backend command lines, fit host detection and CLI output."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from toolbox import fit as F
from toolbox import router as R
from toolbox import serve


def chat(text, **kw):
    return {"messages": [{"role": "user", "content": text}], **kw}


class ClassifyEdgeCases(unittest.TestCase):
    def setUp(self):
        self.sc = R.SplitConfig({})

    def test_empty_and_missing_messages_use_default_route(self):
        for body in ({}, {"messages": []}, chat(""), {"messages": [{"role": "user", "content": None}]}):
            info = R.classify(body, self.sc)
            self.assertEqual((info["route"], info["source"]), ("logic", "default"), body)
        sc = R.SplitConfig({"router": {"split": {"default_route": "code"}}})
        self.assertEqual(R.classify(chat("hello there"), sc)["route"], "code")

    def test_code_weight_beats_one_logic_word_and_ties_go_to_code(self):
        info = R.classify(chat("write a function to solve this"), self.sc)
        self.assertEqual(info["route"], "code")
        sc = R.SplitConfig({"router": {"split": {"code_weight": 1, "code_patterns": [r"\bfoo\b"], "logic_patterns": [r"\bbar\b"]}}})
        self.assertEqual(R.classify(chat("foo bar"), sc)["source"], "heuristic_tie")
        self.assertEqual(R.classify(chat("foo bar"), sc)["route"], "code")
        self.assertEqual(R.classify(chat("bar"), sc)["route"], "logic")

    def test_tool_signals_and_switch(self):
        body = chat("what is the weather", tools=[{"type": "function"}])
        self.assertEqual(R.classify(body, self.sc)["route"], "code")
        self.assertIn("tools/json_schema", R.classify(body, self.sc)["signals"]["code"])
        js = chat("summarise", response_format={"type": "json_schema"})
        self.assertEqual(R.classify(js, self.sc)["route"], "code")
        self.assertEqual(R.classify(chat("summarise", response_format={"type": "text"}), self.sc)["source"], "default")
        off = R.SplitConfig({"router": {"split": {"tool_signals": False}}})
        self.assertEqual(R.classify(body, off)["source"], "default")

    def test_no_trading_words_in_default_logic(self):
        # trading vocabulary moved to configs/rigs/example.toml (extra_logic_patterns)
        self.assertEqual(R.classify(chat("ticker AAPL catalyst"), self.sc)["source"], "default")

    def test_traceback_and_error_names_are_code(self):
        info = R.classify(chat("Traceback (most recent call last):\n  ValueError: bad"), self.sc)
        self.assertEqual(info["route"], "code")


class BackendCommands(unittest.TestCase):
    def test_citron_full_command(self):
        inst = {"kind": "citron", "port": 18080, "model": "{lab}/m.gguf", "draft": "/d.gguf", "ctx": 262144,
                "gpu": 1, "reasoning": "high", "cache_ram_mib": 4096, "split_at": 20}
        cmd, env = serve.backend_cmd(inst, "/lab")
        self.assertEqual(cmd, ["/lab/citron/src/bin/citron", "--listen", "127.0.0.1:18080", "--model", "/lab/m.gguf",
                               "--context-size", "262144", "--cache-ram", "4096", "--gpu", "1",
                               "--draft", "/d.gguf", "--reasoning", "high"])
        self.assertEqual(env, {"CITRON_GPU": "1", "CITRON_SPLIT_AT": "20", "CITRON_SPLIT_GPU": "1", "CITRON_SPLIT_SEMA": "0"})

    def test_llamacpp_full_command(self):
        inst = {"kind": "llama.cpp", "port": 18081, "host": "127.0.0.1", "model": "/m.gguf", "bin": "/b/llama-server",
                "ctx": 32768, "devices": ["Vulkan0", "Vulkan1"], "split_mode": "layer", "tensor_split": "1,1",
                "kv": "f16", "draft": "/d.gguf", "extra_args": ["--jinja", 4]}
        cmd, env = serve.backend_cmd(inst, "/lab")
        self.assertEqual(cmd, ["/b/llama-server", "-m", "/m.gguf", "--host", "127.0.0.1", "--port", "18081", "-c", "32768",
                               "-ngl", "99", "-fa", "on", "--device", "Vulkan0,Vulkan1", "--split-mode", "layer",
                               "--tensor-split", "1,1", "-ctk", "f16", "-ctv", "f16", "-md", "/d.gguf", "-ngld", "99",
                               "--jinja", "4"])
        self.assertEqual(env, {})

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            serve.backend_cmd({"kind": "vllm", "port": 1, "model": "m"}, "/lab")


class FitHostAndCli(unittest.TestCase):
    def test_detect_host_ignores_igpu_and_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            for i, val in enumerate(["21458059264", "536870912", "garbage"]):
                os.makedirs(f"{d}/card{i}/device")
                with open(f"{d}/card{i}/device/mem_info_vram_total", "w") as fh:
                    fh.write(val)
            self.assertEqual(F.detect_host(d, f"{d}/missing-meminfo"), (1, 19.98, None))
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(F.detect_host(d, f"{d}/nope"), (0, None, None))

    def run_main(self, argv, host=(0, None, None)):
        buf = io.StringIO()
        with mock.patch.object(F, "detect_host", return_value=host), contextlib.redirect_stdout(buf):
            rc = F.main(argv)
        return rc, buf.getvalue()

    def test_json_single(self):
        rc, out = self.run_main(["--model", "gsq-rco-iq3_xxs", "--ctx", "262144", "--json"], host=(1, 19.98, 31.0))
        d = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual((d["model"], d["ctx"], d["mode"]), ("gsq-rco-iq3_xxs", 262144, "single"))
        self.assertTrue(d["fits"])

    def test_detected_host_feeds_defaults(self):
        _, out = self.run_main(["--model", "gsq-rco-iq3_xxs", "--ctx", "65536", "--json", "--mode", "dual"], host=(2, 19.98, 62.5))
        d = json.loads(out)
        self.assertEqual(len(d["cards"]), 2)
        self.assertEqual(d["host_ram_total"], 62.5)

    def test_sweep_json_modes_follow_gpu_count(self):
        rc, out = self.run_main(["--sweep", "--json", "--gpus", "1"])
        rows = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual({r["mode"] for r in rows}, {"single"})
        self.assertEqual({r["ctx"] for r in rows}, {65536, 131072, 262144})
        rc, out = self.run_main(["--sweep", "--json", "--gpus", "2"])
        self.assertEqual({r["mode"] for r in json.loads(out)}, {"dual", "split"})

    def test_sweep_table(self):
        rc, out = self.run_main(["--sweep", "--gpus", "1"])
        self.assertEqual(rc, 0)
        self.assertTrue(out.splitlines()[0].startswith("model"))
        self.assertGreater(len(out.splitlines()), 3)
