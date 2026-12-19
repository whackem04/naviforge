"""Tests for tbx tune apply --for <duration> (on fake sysfs, never touching real GPUs)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from naviforge import tune


def _fake_sysfs(root: Path) -> str:
    dev = root / "class" / "drm" / "card0" / "device"
    hw = dev / "hwmon" / "hwmon0"
    hw.mkdir(parents=True)
    (dev / "vendor").write_text("0x1002\n")
    (dev / "mem_info_vram_total").write_text("21458059264\n")
    (dev / "mem_info_vram_used").write_text("1048576\n")
    (dev / "power_dpm_force_performance_level").write_text("auto\n")
    (dev / "gpu_busy_percent").write_text("0\n")
    (hw / "power1_cap").write_text("300000000\n")
    (hw / "power1_cap_default").write_text("300000000\n")
    (hw / "power1_cap_min").write_text("200000000\n")
    (hw / "power1_cap_max").write_text("345000000\n")
    return str(root)


class TuneDurationTests(unittest.TestCase):
    def test_parse_duration_valid_and_bounds(self):
        self.assertEqual(tune.parse_duration("10s"), 10)
        self.assertEqual(tune.parse_duration("90s"), 90)
        self.assertEqual(tune.parse_duration("30m"), 1800)
        self.assertEqual(tune.parse_duration("2h"), 7200)
        self.assertEqual(tune.parse_duration("1h30m"), 5400)
        self.assertEqual(tune.parse_duration("24h"), 86400)
        for bad in ("", "0s", "5s", "25h", "-10m", "abc", "1.5x", "nan"):
            with self.assertRaises(Exception, msg=bad):
                tune.parse_duration(bad)

    def test_apply_for_dry_run_writes_nothing_and_schedules_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            sysfs = _fake_sysfs(Path(td) / "sys")
            st = Path(td) / "tune-saved.json"
            with mock.patch("os.geteuid", return_value=0):
                rc = tune.main(["apply", "--preset", "quiet", "--for", "30m", "--dry-run",
                                "--sysfs", sysfs, "--state", str(st)])
            self.assertEqual(rc, 0)
            self.assertFalse(st.exists())
            self.assertFalse(tune.timer_file(st).exists())

    def test_schedule_fallback_and_cancel_on_restore(self):
        with tempfile.TemporaryDirectory() as td:
            sysfs = _fake_sysfs(Path(td) / "sys")
            st = Path(td) / "tune-saved.json"
            info = tune.schedule_restore(60, st, sysfs, use_systemd=False)
            self.assertEqual(info["kind"], "pid")
            pid = info["pid"]
            self.assertTrue(tune.timer_file(st).is_file())
            saved_timer = json.loads(tune.timer_file(st).read_text())
            self.assertEqual(saved_timer["pid"], pid)
            try:
                os.kill(pid, 0)  # alive
            except OSError as e:
                self.fail(f"background restore helper not alive: {e}")
            cancelled = tune.cancel_scheduled_restore(st)
            self.assertTrue(cancelled)
            self.assertFalse(tune.timer_file(st).exists())

    def test_apply_for_and_manual_restore_cancels_timer(self):
        with tempfile.TemporaryDirectory() as td:
            sysfs = _fake_sysfs(Path(td) / "sys")
            st = Path(td) / "tune-saved.json"
            with mock.patch("os.geteuid", return_value=0), \
                 mock.patch.object(tune, "_has_systemd", return_value=False):
                rc = tune.main(["apply", "--preset", "quiet", "--for", "10m",
                                "--sysfs", sysfs, "--state", str(st)])
                self.assertEqual(rc, 0)
                self.assertTrue(st.is_file())
                self.assertTrue(tune.timer_file(st).is_file())
                rc2 = tune.main(["restore", "--sysfs", sysfs, "--state", str(st)])
                self.assertEqual(rc2, 0)
                self.assertFalse(st.exists())
                self.assertFalse(tune.timer_file(st).exists())

    def test_systemd_unit_command_runs_without_the_callers_environment(self):
        """systemd starts the unit with a clean environment in /: the command needs PYTHONPATH and absolute paths."""
        seen = {}

        def fake_run(argv, **kw):
            seen["argv"] = argv
            return subprocess.CompletedProcess(argv, 0, "", "")
        with tempfile.TemporaryDirectory() as td:
            sysfs = _fake_sysfs(Path(td) / "sys")
            old = os.getcwd()
            os.chdir(td)
            try:
                with mock.patch.object(tune.subprocess, "run", fake_run):
                    tune.schedule_restore(60, Path("rel-state.json"), "sys", use_systemd=True)
            finally:
                os.chdir(old)
            argv = seen["argv"]
            cmd = argv[argv.index("--") + 1:]
            self.assertTrue(Path(cmd[cmd.index("--state") + 1]).is_absolute())
            self.assertTrue(Path(cmd[cmd.index("--sysfs") + 1]).is_absolute())
            self.assertIn("--scheduled", cmd)
            env = {"PATH": "/usr/bin:/bin"}
            for a in argv[:argv.index("--")]:
                if a.startswith("--setenv="):
                    k, v = a[len("--setenv="):].split("=", 1)
                    env[k] = v
            r = subprocess.run(cmd + ["--dry-run"], cwd="/", env=env, capture_output=True, text=True, timeout=30)
            self.assertNotIn("No module named", r.stderr)
            self.assertIn("nothing to restore", r.stdout)     # it ran: only the state file is missing here
            self.assertIn(sysfs, cmd[cmd.index("--sysfs") + 1])

    def test_restore_dry_run_changes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            sysfs = _fake_sysfs(Path(td) / "sys")
            st = Path(td) / "tune-saved.json"
            cap = Path(sysfs) / "class/drm/card0/device/hwmon/hwmon0/power1_cap"
            with mock.patch("os.geteuid", return_value=0):
                self.assertEqual(tune.main(["apply", "--preset", "quiet", "--sysfs", sysfs, "--state", str(st)]), 0)
                lowered = cap.read_text()
                self.assertEqual(tune.main(["restore", "--dry-run", "--sysfs", sysfs, "--state", str(st)]), 0)
            self.assertEqual(cap.read_text(), lowered)
            self.assertTrue(st.is_file())

    def test_cancel_never_signals_a_process_that_is_not_our_helper(self):
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "tune-saved.json"
            victim = subprocess.Popen(["sleep", "30"])
            try:
                for info in ({"kind": "pid", "pid": victim.pid},
                             {"kind": "pid", "pid": victim.pid, "starttime": tune._proc_starttime(victim.pid)}):
                    tune.timer_file(st).write_text(json.dumps(info))
                    self.assertTrue(tune.cancel_scheduled_restore(st))
                    self.assertIsNone(victim.poll(), info)          # no marker on its command line: left alone
            finally:
                victim.kill()
                victim.wait()

    def test_cancel_stops_only_our_units_and_the_timer_never_stops_itself(self):
        seen = []
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "tune-saved.json"
            with mock.patch.object(tune.subprocess, "run", lambda argv, **k: seen.append(argv)), \
                 mock.patch.object(tune.shutil, "which", lambda n: "/usr/bin/" + n):
                for unit in ("ssh", "naviforge-tune-restore-1; reboot", "../x"):
                    tune.timer_file(st).write_text(json.dumps({"kind": "systemd", "unit": unit}))
                    tune.cancel_scheduled_restore(st)
                self.assertEqual(seen, [])
                tune.timer_file(st).write_text(json.dumps({"kind": "systemd", "unit": "naviforge-tune-restore-42"}))
                tune.cancel_scheduled_restore(st, scheduled=True)
                self.assertEqual(seen, [])
                self.assertFalse(tune.timer_file(st).exists())
                tune.timer_file(st).write_text(json.dumps({"kind": "systemd", "unit": "naviforge-tune-restore-42"}))
                tune.cancel_scheduled_restore(st)
            self.assertEqual(seen, [["systemctl", "stop", "naviforge-tune-restore-42.timer",
                                     "naviforge-tune-restore-42.service"]])

    def test_invalid_for_cli_exits_nonzero(self):
        r = subprocess.run([sys.executable, "-m", "naviforge.tune", "apply", "--for", "5s"],
                           capture_output=True, text=True, timeout=15)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
