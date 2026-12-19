import os
import glob
import tomllib
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from toolbox import evalh, rig, serve, timeguard
from toolbox.util import REPO_ROOT, load_catalog

TZ = ZoneInfo("UTC")   # the example rig's timezone


RIG_FILE = str(REPO_ROOT / "configs" / "rigs" / "example.toml")


class TimeGuard(unittest.TestCase):
    def test_no_rig_no_guard(self):
        self.assertTrue(timeguard.gpu_work_allowed(None, datetime(2026, 12, 14, 9, 0, tzinfo=TZ))[0])

    def test_rig_block(self):
        r = rig.load(RIG_FILE)
        self.assertFalse(timeguard.gpu_work_allowed(r, datetime(2026, 12, 14, 9, 0, tzinfo=TZ))[0])
        self.assertFalse(timeguard.gpu_work_allowed(r, datetime(2026, 12, 14, 8, 0, tzinfo=TZ))[0])
        self.assertTrue(timeguard.gpu_work_allowed(r, datetime(2026, 12, 14, 16, 0, tzinfo=TZ))[0])
        self.assertTrue(timeguard.gpu_work_allowed(r, datetime(2026, 12, 14, 7, 59, tzinfo=TZ))[0])
        self.assertTrue(timeguard.gpu_work_allowed(r, datetime(2026, 12, 12, 12, 0, tzinfo=TZ))[0])  # Saturday
        self.assertFalse(timeguard.gpu_work_allowed(r, datetime(2026, 12, 14, 7, 0, tzinfo=TZ), "phase0_block")[0])

    def overnight(self, **over):
        import tempfile
        text = ('[rig]\nname = "night"\ntimezone = "UTC"\nweekdays = [1, 2, 3, 4, 5]\n'
                'gpu_block = ["22:00", "06:00"]\n')
        for k, v in over.items():
            text = text.replace(f"{k} = ", f"_old_{k} = ") + f"{k} = {v}\n" if k in text else text + f"{k} = {v}\n"
        fd, path = tempfile.mkstemp(suffix=".toml")
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        self.addCleanup(os.unlink, path)
        return path

    def test_window_that_crosses_midnight_blocks_overnight(self):
        """["22:00", "06:00"] was compared as 22:00 <= t < 06:00, which no time satisfies: never blocked."""
        r = rig.load(self.overnight())
        utc = ZoneInfo("UTC")
        blocked = [datetime(2026, 12, 16, 23, 0, tzinfo=utc),   # Wed 23:00
                   datetime(2026, 12, 17, 3, 0, tzinfo=utc),    # Thu 03:00 (Wednesday's window)
                   datetime(2026, 12, 19, 3, 0, tzinfo=utc)]    # Sat 03:00 (Friday's window)
        allowed = [datetime(2026, 12, 17, 12, 0, tzinfo=utc),   # Thu noon
                   datetime(2026, 12, 19, 23, 0, tzinfo=utc),   # Sat 23:00 (no Saturday window)
                   datetime(2026, 12, 21, 3, 0, tzinfo=utc),    # Mon 03:00 (no Sunday window)
                   datetime(2026, 12, 17, 6, 0, tzinfo=utc)]    # end is exclusive
        for when in blocked:
            self.assertFalse(timeguard.gpu_work_allowed(r, when)[0], when)
        for when in allowed:
            self.assertTrue(timeguard.gpu_work_allowed(r, when)[0], when)

    def test_bad_rig_values_fail_at_load(self):
        for over in ({"gpu_block": '["08:00", "08:00"]'}, {"gpu_block": '["25:00", "06:00"]'},
                     {"gpu_block": '["8", "16:00"]'}, {"gpu_block": '["08:00"]'}, {"timezone": '"Mars/Base"'},
                     {"weekdays": "[0, 8]"}, {"watchdog": '"7:5"'}):
            with self.assertRaises(ValueError, msg=over):
                rig.load(self.overnight(**over))

    def test_utc_input_converted(self):
        r = rig.load(RIG_FILE)
        self.assertFalse(timeguard.gpu_work_allowed(r, datetime(2026, 12, 14, 10, 0, tzinfo=ZoneInfo("Europe/Berlin")))[0])

    def test_rig_merges_trading_patterns_only_when_loaded(self):
        from toolbox import router as R
        q = {"messages": [{"role": "user", "content": "ZQAW ticker: bullish breakout?"}]}
        plain = R.SplitConfig({})
        self.assertFalse(any("ticker" in p.pattern for p in plain.logic))
        cfg = rig.merge_router({"router": {"split": {"extra_logic_patterns": ["x"]}}}, rig.load(RIG_FILE))
        withrig = R.SplitConfig(cfg)
        self.assertTrue(any("ticker" in p.pattern for p in withrig.logic))
        self.assertEqual(cfg["router"]["split"]["extra_logic_patterns"][0], "x")   # appended, not replaced
        self.assertGreater(len(R.classify(q, withrig)["signals"]["logic"]), len(R.classify(q, plain)["signals"]["logic"]))

    def test_serve_rig_guards(self):
        import contextlib
        import io
        from unittest import mock
        preset = str(REPO_ROOT / "configs" / "presets" / "1x-llamacpp-iq4xs.toml")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("TBX_RIG", None)
            self.assertEqual(serve.main([preset, "--rig-guards", "--run"]), 2)     # guards need a rig
            with mock.patch.object(serve, "gpu_work_allowed", return_value=(False, "window")):
                self.assertEqual(serve.main([preset, "--rig", RIG_FILE, "--rig-guards", "--run"]), 4)
            self.assertEqual(serve.main([preset, "--rig", RIG_FILE]), 0)           # plan only
        self.assertIn("--rig", buf.getvalue())


class Catalog(unittest.TestCase):
    def test_entries(self):
        c = load_catalog()
        ids = [m["id"] for m in c["models"]]
        self.assertEqual(len(ids), len(set(ids)))
        for m in c["models"]:
            self.assertGreater(m["target"]["bytes"], 5 * 2**30)
            self.assertRegex(m["target"].get("sha256", ""), r"^[0-9a-f]{64}$")
        self.assertTrue(c["drafters"])


class Presets(unittest.TestCase):
    def test_all_presets_valid(self):
        files = sorted(glob.glob(str(REPO_ROOT / "configs" / "presets" / "*.toml")))
        self.assertGreaterEqual(len(files), 5)
        rigged = [f for f in files if "shared-card1" in f]
        self.assertEqual(len(rigged), 1)
        for f in files:
            with open(f, "rb") as fh:
                p = tomllib.load(fh)
            self.assertEqual(serve.validate(p), [], f)
            names = {b["name"] for b in p["backends"]}
            self.assertTrue(names <= {i["name"] for i in p["instances"]}, f)
            variables = serve.resolve_vars(p, env={})
            self.assertIn("model", variables, f)
            for inst in p["instances"]:
                cmd, env = serve.backend_cmd(inst, "/lab", variables)
                self.assertTrue(cmd[0].startswith("/lab/"), cmd)
                self.assertFalse(any("{" in c for c in cmd), cmd)              # every placeholder resolved
                model = cmd[cmd.index("--model" if inst["kind"] == "citron" else "-m") + 1]
                self.assertRegex(model, r"^/lab/models/.*Qwen4-35B-A3B.*.gguf$")  # documented defaults
                if inst["kind"] == "citron":
                    self.assertIn("--gpu", cmd)
                if inst["kind"] == "citron" and "split_at" in inst:
                    self.assertEqual(env.get("CITRON_SPLIT_SEMA"), "0", f)  # fence handoff is the default

    def test_validate_rejects_bad_port_and_bind(self):
        p = {"name": "t", "backends": [],
             "instances": [{"name": "x", "kind": "citron", "port": 8000, "host": "0.0.0.0", "model": "m"}]}
        errs = serve.validate(p)
        self.assertEqual(len(errs), 2, errs)
        self.assertIn("8000", next(e for e in errs if "outside" in e))
        self.assertIn("0.0.0.0", next(e for e in errs if "loopback" in e))


class Graders(unittest.TestCase):
    def test_number(self):
        self.assertTrue(evalh.grade({"grader": "number", "answer": "391"}, "<think>x=1</think>so... Answer: 391"))
        self.assertTrue(evalh.grade({"grader": "number", "answer": "1200"}, "Answer: 1,200."))
        self.assertFalse(evalh.grade({"grader": "number", "answer": "391"}, "Answer: 390"))

    def test_choice_regex_contains(self):
        self.assertTrue(evalh.grade({"grader": "choice", "answer": "B"}, "Navi 31... Answer: (B)"))
        self.assertFalse(evalh.grade({"grader": "choice", "answer": "B"}, "Answer: C"))
        self.assertTrue(evalh.grade({"grader": "regex", "answer": r"sum\(.*\*\*\s*2"}, "sum(x**2 for x in xs)"))
        self.assertTrue(evalh.grade({"grader": "contains", "answer": "df -h"}, "Use DF -h"))

    def test_sample_suite_parses(self):
        import json
        lines = (REPO_ROOT / "evals" / "sample.jsonl").read_text().splitlines()
        items = [json.loads(x) for x in lines if x.strip()]
        self.assertGreaterEqual(len(items), 5)
        self.assertTrue(all({"id", "prompt", "answer", "grader"} <= set(i) for i in items))


if __name__ == "__main__":
    unittest.main()

class SplitHandoff(unittest.TestCase):
    def test_fence_default_and_sema_opt_in(self):
        base = {"kind": "citron", "port": 18080, "model": "m.gguf", "split_at": 4}
        self.assertEqual(serve.backend_cmd(base, "/lab")[1]["CITRON_SPLIT_SEMA"], "0")
        self.assertEqual(serve.backend_cmd({**base, "split_sema": True}, "/lab")[1]["CITRON_SPLIT_SEMA"], "1")
        self.assertNotIn("CITRON_SPLIT_SEMA", serve.backend_cmd({"kind": "citron", "port": 1, "model": "m"}, "/lab")[1])


class DualPreset(unittest.TestCase):
    def test_public_dual_preset_is_256k_on_both_cards(self):
        for name, card1 in (("2x-dual-citron", 262144), ("2x-dual-citron-shared-card1", 131072)):
            with open(REPO_ROOT / "configs" / "presets" / f"{name}.toml", "rb") as fh:
                p = tomllib.load(fh)
            self.assertEqual([i["ctx"] for i in p["instances"]], [262144, card1], name)


class PresetVars(unittest.TestCase):
    def test_precedence_and_cli(self):
        import contextlib
        import io
        import os
        from unittest import mock
        p = {"vars": {"model": "{models}/a.gguf", "draft": "{models}/d.gguf"}}
        self.assertEqual(serve.resolve_vars(p, env={})["model"], "{models}/a.gguf")
        self.assertEqual(serve.resolve_vars(p, env={"TBX_VAR_MODEL": "/env.gguf"})["model"], "/env.gguf")
        self.assertEqual(serve.resolve_vars(p, {"model": "/cli.gguf"}, env={"TBX_VAR_MODEL": "/env.gguf"})["model"], "/cli.gguf")
        preset = str(REPO_ROOT / "configs" / "presets" / "1x-citron-iq3-256k.toml")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TBX_VAR_", "TBX_MODELS_DIR", "TBX_LAB"))}
        buf = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(buf):
            self.assertEqual(serve.main([preset, "--lab", "/L", "--models", "/M", "--draft", "/d2.gguf"]), 0)
            self.assertEqual(serve.main([preset, "--lab", "/L", "--var", "oops"]), 2)
        out = buf.getvalue()
        self.assertIn("--model /M/iq3/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", out)
        self.assertIn("--draft /d2.gguf", out)

    def test_unresolved_variable_is_an_error(self):
        import contextlib
        import io
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as fh:
            fh.write('name = "t"\n[[instances]]\nname = "a"\nkind = "citron"\nport = 18080\nmodel = "{nope}"\n'
                     '[[backends]]\nname = "a"\nurl = "http://127.0.0.1:18080"\n')
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(serve.main([fh.name, "--lab", "/L"]), 2)
        self.assertIn("unresolved preset variable", buf.getvalue())


class ValidatePresets(unittest.TestCase):
    BASE = {"name": "t", "instances": [{"name": "a", "kind": "citron", "port": 18080, "model": "m"}],
            "backends": [{"name": "a", "url": "http://127.0.0.1:18080"}]}

    def errs(self, **changes):
        import copy
        p = copy.deepcopy(self.BASE)
        p.update(changes)
        return serve.validate(p)

    def test_good(self):
        self.assertEqual(self.errs(), [])

    def test_listen_parsing(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TBX_ROUTER_TOKEN", None)
            self.assertEqual(self.errs(router={"listen": "[::1]:18099"}), [])
            self.assertEqual(self.errs(router={"listen": "localhost:18099"}), [])
            for bad in ("127.0.0.1:abc", "127.0.0.1", "::1:18099", "127.0.0.1:99999", "h:1/x"):
                errs = self.errs(router={"listen": bad})
                self.assertTrue(any("listen" in e for e in errs), (bad, errs))
            self.assertTrue(any("router listens on 0.0.0.0" in e for e in self.errs(router={"listen": "0.0.0.0:18099"})))
        errs = self.errs(instances=[{"name": "a", "kind": "citron", "port": "x", "model": "m"}])
        self.assertTrue(any("not an integer" in e for e in errs), errs)

    def test_parse_listen(self):
        from toolbox import router as R
        self.assertEqual(R.parse_listen("[::1]:8080"), ("::1", 8080))
        self.assertEqual(R.parse_listen("127.0.0.1:8080"), ("127.0.0.1", 8080))
        self.assertEqual(R.parse_listen(":8080"), ("127.0.0.1", 8080))
        with self.assertRaises(ValueError):
            R.parse_listen("[::1]")

    def test_code_exec_needs_token(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TBX_ROUTER_TOKEN", None)
            self.assertTrue(any("allow_code_exec needs a bearer token" in e for e in self.errs(router={"allow_code_exec": True})))
            self.assertEqual(self.errs(router={"allow_code_exec": True, "auth_token": "t"}), [])
            self.assertEqual(self.errs(router={"allow_code_exec": True, "allow_code_exec_without_token": True}), [])

    def test_required_keys(self):
        for key in ("name", "instances", "backends"):
            p = dict(self.BASE)
            p.pop(key)
            self.assertTrue(any(key in e for e in serve.validate(p)), key)

    def test_unknown_kind_and_missing_fields(self):
        self.assertTrue(any("unknown kind" in e for e in self.errs(instances=[{"name": "a", "kind": "vllm", "port": 18080, "model": "m"}])))
        self.assertTrue(any("missing" in e for e in self.errs(instances=[{"name": "a", "kind": "citron"}])))
        self.assertTrue(any("needs name and url" in e for e in self.errs(backends=[{"name": "a"}])))

    def test_router_modes_and_split(self):
        self.assertTrue(any("default_mode" in e for e in self.errs(router={"default_mode": "fast"})))
        self.assertTrue(any("router.split" in e for e in self.errs(router={"split": {"code": {"mode": "split"}}})))
        self.assertTrue(any("router.split" in e for e in self.errs(router={"split": {"default_route": "math"}})))
        self.assertTrue(any("router.split" in e for e in self.errs(router={"split": {"extra_code_patterns": ["(["]}})))

    def test_non_loopback_needs_token(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"TBX_ROUTER_TOKEN": ""}):
            self.assertTrue(any("bearer token" in e for e in self.errs(allow_non_loopback=True)))
            self.assertTrue(any("bearer token" in e for e in self.errs(allow_non_loopback=True, router={"listen": "0.0.0.0:18099"})))
            self.assertEqual(self.errs(allow_non_loopback=True, router={"auth_token": "x"}), [])
