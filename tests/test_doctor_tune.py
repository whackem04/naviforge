import io
from pathlib import Path
import contextlib
import unittest

from toolbox import doctor, tune
from tests.helpers import fake_proc, fake_sysfs


class Doctor(unittest.TestCase):
    def test_gpus_from_sysfs(self):
        g = doctor.gpus(fake_sysfs())
        self.assertEqual([x["card"] for x in g], ["card0", "card1"])
        self.assertTrue(all(x["rebar"] for x in g))
        self.assertAlmostEqual(g[0]["vram_free_gib"], (20464 - 14459) / 1024, places=1)
        self.assertEqual(g[0]["power_cap_default_w"], 257.0)

    def test_rebar_off_detected(self):
        g = doctor.gpus(fake_sysfs(rebar=False))
        self.assertFalse(g[0]["rebar"])

    def test_verdict_flags_low_vram(self):
        rep = doctor.collect(fake_sysfs(), fake_proc())
        notes = doctor.verdict(rep)
        self.assertTrue(any("dual-card" in n for n in notes))
        self.assertTrue(any("VRAM free" in n for n in notes))

    def test_missing_packages(self):
        t = {"citron": {"ruby": False, "rake": False, "spirv-as": False, "spirv-dis": False, "cmake": True},
             "ruby_headers": False, "vulkan_headers": True}
        pk = doctor.missing_packages(t, "citron")
        self.assertEqual(pk, sorted({"ruby", "ruby-dev", "rake", "spirv-tools", "ruby-webrick"}))

    def test_cli_runs(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = doctor.main(["--sysfs", fake_sysfs(), "--proc", fake_proc()])
        self.assertEqual(rc, 0)
        self.assertIn("== verdict", buf.getvalue())


class Tune(unittest.TestCase):
    def test_refuses_cap_above_default(self):
        cards = doctor.gpus(fake_sysfs())
        with self.assertRaises(tune.UnsafeTuning):
            tune.plan("stock", cards, cap_watts=300)

    def test_quiet_lowers_cap(self):
        cards = doctor.gpus(fake_sysfs())
        w = dict(tune.plan("quiet", cards))
        caps = [int(v) for k, v in w.items() if k.endswith("power1_cap")]
        self.assertTrue(all(c <= 257_000_000 for c in caps))

    def test_refuses_voltage_writes(self):
        for path in ("/sys/class/drm/card0/device/pp_od_clk_voltage", "/sys/x/undervolt", "/sys/x/fan"):
            with self.assertRaises(tune.UnsafeTuning):
                tune.check_write(path, "vo -50")

    def test_no_voltage_code_path(self):
        import inspect
        src = inspect.getsource(tune).lower()
        self.assertNotIn("open(\"pp_od", src)


class TuneCapRange(unittest.TestCase):
    """tbx tune never read power1_cap_min. Rig values: min 231 W, max 333 W, default 257 W."""

    def sysfs(self, with_min=True):
        root = Path(fake_sysfs())
        for hw in root.glob("class/drm/card*/device/hwmon/hwmon*"):
            if with_min:
                (hw / "power1_cap_min").write_text("231000000")
                (hw / "power1_cap_max").write_text("333000000")
        return str(root)

    def caps(self, writes):
        return [int(v) for k, v in writes if k.endswith("power1_cap")]

    def test_quiet_is_clamped_to_min_with_a_message(self):
        sysfs = self.sysfs()
        notes = []
        w = tune.plan("quiet", doctor.gpus(sysfs), sysfs, notes=notes)
        self.assertEqual(self.caps(w), [231_000_000, 231_000_000])
        self.assertEqual(len(notes), 2)
        self.assertIn("power1_cap_min", notes[0])

    def test_cap_below_min_is_clamped(self):
        sysfs = self.sysfs()
        notes = []
        w = tune.plan("stock", doctor.gpus(sysfs), sysfs, 200, notes)
        self.assertEqual(self.caps(w), [231_000_000, 231_000_000])
        self.assertTrue(notes)

    def test_cap_within_range_unchanged(self):
        sysfs = self.sysfs()
        notes = []
        w = tune.plan("stock", doctor.gpus(sysfs), sysfs, 240, notes)
        self.assertEqual(self.caps(w), [240_000_000, 240_000_000])
        self.assertEqual(notes, [])

    def test_without_min_files_behaviour_unchanged(self):
        sysfs = self.sysfs(with_min=False)
        w = tune.plan("quiet", doctor.gpus(sysfs), sysfs)
        self.assertEqual(self.caps(w), [218_000_000, 218_000_000])

    def test_validate_rejects_out_of_range_before_any_write(self):
        sysfs = self.sysfs()
        dev = Path(sysfs) / "class/drm/card0/device"
        perf = dev / "power_dpm_force_performance_level"
        cap = dev / "hwmon/hwmon3/power1_cap"
        before = (perf.read_text(), cap.read_text())
        with self.assertRaises(tune.UnsafeTuning):
            tune.apply_writes([(str(perf), "high"), (str(cap), "200000000")])
        self.assertEqual((perf.read_text(), cap.read_text()), before)   # perf level not written either

    def test_readback_mismatch_rolls_back(self):
        from unittest import mock
        sysfs = self.sysfs()
        dev0 = Path(sysfs) / "class/drm/card0/device"
        perf0, cap0 = dev0 / "power_dpm_force_performance_level", dev0 / "hwmon/hwmon3/power1_cap"
        writes = tune.plan("bench", doctor.gpus(sysfs), sysfs, 240)
        real_write = Path.write_text

        def stubborn(self_p, data, *a, **k):          # the cap file ignores writes (driver kept the old value)
            if str(self_p) == str(cap0):
                return len(data)
            return real_write(self_p, data, *a, **k)
        before = (perf0.read_text(), cap0.read_text())
        with mock.patch.object(Path, "write_text", stubborn):
            with self.assertRaises(tune.UnsafeTuning) as cm:
                tune.apply_writes(writes)
        self.assertIn("readback mismatch", str(cm.exception))
        self.assertEqual((perf0.read_text(), cap0.read_text()), before)

    def test_apply_reads_back_every_write(self):
        sysfs = self.sysfs()
        writes = tune.plan("bench", doctor.gpus(sysfs), sysfs, 240)
        lines = []
        tune.apply_writes(writes, out=lines.append)
        self.assertEqual(len(lines), len(writes))
        self.assertTrue(all("read back" in line for line in lines))


class DoctorGeneric(unittest.TestCase):
    def test_other_rdna_cards_warn_not_fail(self):
        rep = doctor.collect(fake_sysfs(device="0x7550"), fake_proc())
        self.assertEqual(rep["gpus"][0]["family"], "rdna4")
        notes = doctor.verdict(rep)
        self.assertTrue(any("not a tested card" in n for n in notes))
        self.assertTrue(any("0 Navi 31" in n for n in notes))
        rep = doctor.collect(fake_sysfs(device="0x1234"), fake_proc())
        self.assertTrue(any("unknown PCI id 0x1234" in n for n in doctor.verdict(rep)))

    def test_vulkan_headers_found_via_env(self):
        import os
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "include", "vulkan"))
            open(os.path.join(d, "include", "vulkan", "vulkan.h"), "w").close()
            with mock.patch.object(doctor, "which", return_value=None), \
                    mock.patch.object(doctor, "VULKAN_INCLUDE_DIRS", ()), \
                    mock.patch.dict(os.environ, {"VULKAN_SDK": d, "CPATH": ""}):
                self.assertEqual(doctor.vulkan_headers(), os.path.join(d, "include", "vulkan", "vulkan.h"))
            with mock.patch.object(doctor, "which", return_value=None), \
                    mock.patch.object(doctor, "VULKAN_INCLUDE_DIRS", ()), \
                    mock.patch.dict(os.environ, {"VULKAN_SDK": "", "CPATH": "", "C_INCLUDE_PATH": "", "CPLUS_INCLUDE_PATH": ""}):
                self.assertIsNone(doctor.vulkan_headers())


if __name__ == "__main__":
    unittest.main()


class TuneNeverRaises(unittest.TestCase):
    """The live cap is the ceiling. Fake rig: live cap 250 W, default 257 W."""

    def test_bench_and_stock_leave_the_lower_live_cap_alone(self):
        root = fake_sysfs()
        cards = doctor.gpus(root)
        self.assertEqual(cards[0]["power_cap_w"], 250)
        for preset in ("bench", "stock"):
            notes = []
            w = tune.plan(preset, cards, root, notes=notes)
            self.assertEqual([v for k, v in w if k.endswith("power1_cap")], [])
            self.assertTrue(any("never raises a cap" in n for n in notes))
            self.assertTrue(any(k.endswith("power_dpm_force_performance_level") for k, _ in w))

    def test_explicit_cap_between_live_and_default_is_not_written(self):
        root = fake_sysfs()
        w = tune.plan("bench", doctor.gpus(root), root, cap_watts=255, notes=[])
        self.assertEqual([v for k, v in w if k.endswith("power1_cap")], [])

    def test_lowering_still_works(self):
        root = fake_sysfs()
        w = tune.plan("bench", doctor.gpus(root), root, cap_watts=240)
        self.assertEqual({int(v) for k, v in w if k.endswith("power1_cap")}, {240_000_000})
        w = tune.plan("bench", doctor.gpus(root), root, cap_watts=250)   # equal to live: allowed (no raise)
        self.assertEqual({int(v) for k, v in w if k.endswith("power1_cap")}, {250_000_000})

    def test_min_above_live_cap_is_not_written(self):
        root = Path(fake_sysfs())
        for hw in root.glob("class/drm/card*/device/hwmon/hwmon*"):
            (hw / "power1_cap").write_text("231000000")
            (hw / "power1_cap_min").write_text("240000000")
        notes = []
        w = tune.plan("quiet", doctor.gpus(str(root)), str(root), notes=notes)
        self.assertEqual([v for k, v in w if k.endswith("power1_cap")], [])
        self.assertTrue(notes)


class TuneUnknownLiveCap(unittest.TestCase):
    """When the live cap cannot be read, a new cap might raise it: leave it alone unless explicitly allowed."""

    def sysfs_without_live_cap(self):
        root = Path(fake_sysfs())
        for hw in root.glob("class/drm/card*/device/hwmon/hwmon*"):
            (hw / "power1_cap").unlink()
        cards = doctor.gpus(str(root))
        self.assertTrue(all(c["power_cap_w"] is None for c in cards))
        return str(root), cards

    def test_unreadable_live_cap_leaves_the_cap_alone(self):
        root, cards = self.sysfs_without_live_cap()
        for preset in ("bench", "stock", "quiet"):
            notes = []
            w = tune.plan(preset, cards, root, notes=notes)
            self.assertEqual([v for k, v in w if k.endswith("power1_cap")], [], preset)
            self.assertTrue(any("could not be read" in n for n in notes), preset)
            self.assertTrue(any(k.endswith("power_dpm_force_performance_level") for k, _ in w))

    def test_override_allows_the_cap_within_the_default(self):
        root, cards = self.sysfs_without_live_cap()
        w = tune.plan("quiet", cards, root, allow_unknown_live_cap=True)
        caps = [int(v) for k, v in w if k.endswith("power1_cap")]
        self.assertTrue(caps)
        self.assertTrue(all(c <= 257_000_000 for c in caps))
        with self.assertRaises(tune.UnsafeTuning):
            tune.plan("stock", cards, root, cap_watts=300, allow_unknown_live_cap=True)

    def test_cli_flag(self):
        root, _ = self.sysfs_without_live_cap()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(tune.main(["plan", "--preset", "quiet", "--sysfs", root]), 0)
        self.assertNotIn("power1_cap", buf.getvalue())
        self.assertIn("--allow-unknown-live-cap", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(tune.main(["plan", "--preset", "quiet", "--sysfs", root, "--allow-unknown-live-cap"]), 0)
        self.assertIn("power1_cap", buf.getvalue())


class _TuneStateBase(unittest.TestCase):
    """Fake sysfs with the reference card limits (231-333 W, 257 W default, 250 W live) and a temp state file."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.s = fake_sysfs()
        for c in ("card0", "card1"):
            hw = Path(self.s) / "class" / "drm" / c / "device" / "hwmon" / "hwmon3"
            (hw / "power1_cap_min").write_text("231000000")
            (hw / "power1_cap_max").write_text("333000000")
            (hw / "power1_cap").write_text("250000000")
        self.state = Path(tempfile.mkdtemp()) / "tune-saved.json"

    def caps(self):
        from toolbox import doctor
        return [c["power_cap_w"] for c in doctor.gpus(self.s)]

    def apply(self, preset):
        from toolbox import doctor, tune
        w = tune.plan(preset, doctor.gpus(self.s), self.s, notes=[])
        tune.record_previous(w, self.state)
        tune.apply_writes(w, out=lambda *a: None)


class TuneRestore(_TuneStateBase):
    """Once apply lowered a cap, 'stock' could not raise it back (caps only go down), so tbx tune had no
    way to undo itself. apply now records the replaced values and restore puts back exactly those."""

    def test_restore_returns_to_the_values_before_the_first_apply(self):
        from toolbox import tune
        self.apply("quiet")
        self.apply("bench")                     # a second apply must not overwrite the recorded originals
        self.assertEqual(self.caps(), [231.0, 231.0])
        tune.apply_writes(tune.restore_plan(self.state, self.s), out=lambda *a: None)
        self.assertEqual(self.caps(), [250.0, 250.0])

    def test_restore_never_exceeds_the_default(self):
        import json
        from toolbox import tune
        self.apply("quiet")
        saved = json.loads(self.state.read_text())
        cap = next(p for p in saved if p.endswith("power1_cap"))
        saved[cap] = "300000000"                # above the 257 W default of the fake card
        self.state.write_text(json.dumps(saved))
        with self.assertRaises(tune.UnsafeTuning):
            tune.restore_plan(self.state, self.s)

    def test_nothing_recorded(self):
        from toolbox import tune
        with self.assertRaises(tune.UnsafeTuning):
            tune.restore_plan(self.state, self.s)



class TuneStateHardening(_TuneStateBase):
    """The state file is input to a root write: only tbx tune's own sysfs files, well-formed JSON, atomic writes."""

    def test_paths_outside_sysfs_are_refused(self):
        import json
        import tempfile
        from pathlib import Path
        from toolbox import tune
        elsewhere = Path(tempfile.mkdtemp()) / "power1_cap"
        elsewhere.write_text("200000000")
        hw = Path(self.s) / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon3"
        bad_paths = [str(elsewhere),
                     str(hw / ".." / "hwmon3" / "power1_cap"),
                     str(Path(self.s) / "class" / "drm" / "card0" / "device" / "pp_od_clk_voltage"),
                     str(Path(self.s) / "class" / "drm" / "card0-DP-1" / "device" / "power_dpm_force_performance_level")]
        for bad in bad_paths:
            self.state.write_text(json.dumps({bad: "250000000"}))
            with self.assertRaises(tune.UnsafeTuning, msg=bad):
                tune.restore_plan(self.state, self.s)
        self.assertEqual(elsewhere.read_text(), "200000000")

    def test_unknown_performance_level_is_refused(self):
        import json
        from pathlib import Path
        from toolbox import tune
        p = str(Path(self.s) / "class" / "drm" / "card0" / "device" / "power_dpm_force_performance_level")
        self.state.write_text(json.dumps({p: "overdrive"}))
        with self.assertRaises(tune.UnsafeTuning):
            tune.restore_plan(self.state, self.s)

    def test_cap_refused_when_the_default_cannot_be_read(self):
        from pathlib import Path
        from toolbox import tune
        self.apply("quiet")
        (Path(self.s) / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon3" / "power1_cap_default").unlink()
        with self.assertRaises(tune.UnsafeTuning):
            tune.restore_plan(self.state, self.s)

    def test_malformed_state_is_a_clean_refusal(self):
        import contextlib
        import io
        from toolbox import tune
        for text in ("{bad json", "[1, 2]", '"x"', '{"a": 5}', '{"a": null}', "\xff\xfe"):
            self.state.write_text(text)
            with self.assertRaises(tune.UnsafeTuning, msg=text):
                tune.restore_plan(self.state, self.s)
            with self.assertRaises(tune.UnsafeTuning, msg=text):
                tune.record_previous([], self.state)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = tune.main(["restore", "--state", str(self.state), "--sysfs", self.s])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertIn("refusing", buf.getvalue())

    def test_state_write_is_atomic_and_private(self):
        import json
        import os
        from unittest import mock
        from toolbox import tune
        self.apply("quiet")
        before = self.state.read_text()
        self.assertEqual(os.stat(self.state).st_mode & 0o777, 0o600)
        with mock.patch("toolbox.tune.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                tune._write_state(self.state, {"x": "y"})
        self.assertEqual(self.state.read_text(), before)            # the old record is intact
        self.assertEqual(sorted(p.name for p in self.state.parent.iterdir()), [self.state.name])  # no temp left
        tune._write_state(self.state, {"x": "y"})
        self.assertEqual(json.loads(self.state.read_text()), {"x": "y"})
        self.assertEqual(os.stat(self.state).st_mode & 0o777, 0o600)


class CliErrors(unittest.TestCase):
    """A missing preset, a bad TOML file or an unknown model id printed a Python traceback."""

    def run_cli(self, *args):
        import contextlib
        import io
        from toolbox import cli
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                rc = cli.main(list(args))
            except SystemExit as e:
                rc = e.code
        return rc, err.getvalue()

    def test_missing_and_bad_files(self):
        import tempfile
        rc, err = self.run_cli("serve", "/nonexistent/preset.toml")
        self.assertEqual(rc, 2)
        self.assertIn("No such file", err)
        self.assertNotIn("Traceback", err)
        bad = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
        bad.write("name = \"x\"\n[[instances\n")
        bad.close()
        rc, err = self.run_cli("serve", bad.name)
        self.assertEqual(rc, 2)
        self.assertNotIn("Traceback", err)

    def test_unknown_model(self):
        rc, err = self.run_cli("fit", "--model", "no-such-model")
        self.assertEqual(rc, 2)
        self.assertIn("unknown model id", err)

    def test_tbx_debug_parsing(self):
        import os
        from unittest import mock
        from toolbox import cli
        for v, on in (("1", True), ("true", True), ("YES", True), (" on ", True), ("0", False), ("false", False),
                      ("no", False), ("off", False), ("", False)):
            with mock.patch.dict(os.environ, {"TBX_DEBUG": v}):
                self.assertEqual(cli.debug_enabled(), on, v)
        with mock.patch.dict(os.environ, {"TBX_DEBUG": "0"}):
            rc, err = self.run_cli("serve", "/nonexistent/preset.toml")
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", err)
        with mock.patch.dict(os.environ, {"TBX_DEBUG": "1"}):
            with self.assertRaises(FileNotFoundError):
                cli.main(["serve", "/nonexistent/preset.toml"])

