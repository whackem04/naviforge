"""Fixes after the live smoke test on the reference rig: install.sh --prefix reaches doctor, install.sh option errors on stderr,
doctor disk usage on the lab directory, doctor reports optional sandbox readiness."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from naviforge import doctor
from naviforge.util import REPO_ROOT
from tests.helpers import fake_proc, fake_sysfs

HAVE_PM = any(shutil.which(pm) for pm in ("apt-get", "dnf", "pacman"))


def run_install(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("TBX_LAB",)}
    e.update(env or {})
    return subprocess.run(["bash", str(REPO_ROOT / "install.sh"), *args], capture_output=True, text=True, timeout=120,
                          env=e)


class InstallShDoctorPrefix(unittest.TestCase):
    @unittest.skipUnless(HAVE_PM, "install.sh needs apt-get, dnf or pacman to reach the doctor step")
    def test_dry_run_doctor_reports_the_requested_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            prefix = os.path.join(d, "mylab")
            r = run_install("--prefix", prefix, env={"HOME": d})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"== backends (lab {prefix})", r.stdout)
            self.assertNotIn(os.path.join(d, ".local", "share", "rx7900-toolbox"), r.stdout)
            self.assertFalse(os.path.exists(prefix))

    def test_both_doctor_calls_use_the_prefix(self):
        text = (REPO_ROOT / "install.sh").read_text()
        self.assertEqual(text.count('TBX_LAB="$PREFIX" ./tbx doctor'), 2)   # dry run and --apply
        self.assertNotIn("; ./tbx doctor", text)


class InstallShErrorsOnStderr(unittest.TestCase):
    def test_unknown_option_goes_to_stderr(self):
        r = run_install("--bogus")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown option --bogus", r.stderr)
        self.assertEqual(r.stdout, "")


class DoctorDiskOnLab(unittest.TestCase):
    def test_missing_lab_uses_nearest_existing_parent(self):
        with tempfile.TemporaryDirectory() as d:
            lab = os.path.join(d, "a", "b", "lab")
            self.assertEqual(str(doctor.disk_target(lab)), os.path.realpath(d) if os.path.realpath(d) == d else d)
            rep = doctor.collect(fake_sysfs(), fake_proc(), lab=lab)
            self.assertEqual(rep["disk"]["path"], str(doctor.disk_target(lab)))
            self.assertEqual(rep["lab"], lab)
            self.assertTrue(rep["binaries"]["citron"]["path"].startswith(lab + "/"))
            self.assertFalse(os.path.exists(os.path.join(d, "a")))   # read-only: nothing created

    def test_default_is_not_the_current_directory(self):
        with tempfile.TemporaryDirectory() as d:
            lab = os.path.join(d, "lab")
            os.mkdir(lab)
            with mock.patch.dict(os.environ, {"TBX_LAB": lab}):
                rep = doctor.collect(fake_sysfs(), fake_proc())
            self.assertEqual(rep["disk"]["path"], lab)

    def test_explicit_disk_still_honoured(self):
        rep = doctor.collect(fake_sysfs(), fake_proc(), disk_path="/")
        self.assertEqual(rep["disk"]["path"], "/")

    def test_cli_json_and_text(self):
        with tempfile.TemporaryDirectory() as d:
            lab = os.path.join(d, "x", "lab")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = doctor.main(["--sysfs", fake_sysfs(), "--proc", fake_proc(), "--json", "--prefix", lab])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["disk"]["path"], d)
            self.assertEqual(rep["lab"], lab)
            for k in ("path", "free_gib", "used_pct"):
                self.assertIn(k, rep["disk"])


class DoctorSandboxReadiness(unittest.TestCase):
    def test_report_has_optional_sandbox_section(self):
        rep = doctor.collect(fake_sysfs(), fake_proc())
        sb = rep["sandbox"]
        self.assertTrue(sb["optional"])
        self.assertIsInstance(sb["bwrap"]["found"], bool)
        self.assertIsInstance(sb["systemd_user_cgroup"]["available"], bool)

    def test_missing_pieces_are_reported_and_never_fail(self):
        with mock.patch("naviforge.sandbox.bwrap_path", return_value=None), \
                mock.patch("shutil.which", return_value=None), \
                mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/nonexistent-runtime"}):
            sb = doctor.sandbox_readiness()
        self.assertFalse(sb["bwrap"]["found"])
        self.assertIsNone(sb["bwrap"]["path"])
        self.assertFalse(sb["systemd_user_cgroup"]["available"])
        self.assertFalse(sb["systemd_user_cgroup"]["systemd_run"])
        rep = doctor.collect(fake_sysfs(), fake_proc())
        rep["sandbox"] = sb
        buf = io.StringIO()
        with mock.patch.object(doctor, "collect", return_value=rep), contextlib.redirect_stdout(buf):
            rc = doctor.main([])
        self.assertEqual(rc, 0)
        self.assertIn("bwrap: not found (optional)", buf.getvalue())
        self.assertIn("systemd user cgroup: not available", buf.getvalue())

    def test_does_not_start_scopes_or_bwrap(self):
        with mock.patch("subprocess.run", wraps=subprocess.run) as run:
            doctor.sandbox_readiness()
        started = [c.args[0][0] for c in run.call_args_list if c.args and c.args[0]]
        self.assertFalse([s for s in started if "systemd-run" in str(s) or "bwrap" in os.path.basename(str(s))])


if __name__ == "__main__":
    unittest.main()
