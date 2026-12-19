
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from toolbox import sandbox

USERNS_ERR = "bwrap: No permissions to create a new namespace, likely because the kernel does not allow non-privileged user namespaces.\n"
OTHER_ERR = "bwrap: execvp /usr/bin/python3: Input/output error\n"


class UsernsHint(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.sysctl = os.path.join(self.d.name, "restrict")

    def write(self, value):
        with open(self.sysctl, "w") as fh:
            fh.write(value + "\n")

    def test_sysctl_on_but_probe_failed_for_another_reason_gives_no_hint(self):
        self.write("1")
        self.assertEqual(sandbox.userns_hint(self.sysctl, error=OTHER_ERR), "")
        self.assertEqual(sandbox.userns_hint(self.sysctl, error="TimeoutExpired: timed out"), "")

    def test_no_probe_failure_gives_no_hint_even_if_sysctl_is_on(self):
        self.write("1")
        self.assertEqual(sandbox.userns_hint(self.sysctl, error=""), "")
        with mock.patch.object(sandbox, "probe_error", return_value=None):
            self.assertEqual(sandbox.userns_hint(self.sysctl), "")

    def test_userns_error_with_sysctl_on_names_apparmor(self):
        self.write("1")
        for err in (USERNS_ERR, "bwrap: setting up uid map: Permission denied\n",
                    "bwrap: Creating new namespace failed: Operation not permitted\n"):
            with self.subTest(err=err):
                self.assertIn("apparmor_restrict_unprivileged_userns", sandbox.userns_hint(self.sysctl, error=err))

    def test_userns_error_without_apparmor_restriction_gives_generic_hint(self):
        self.write("0")
        self.assertIn("user namespace", sandbox.userns_hint(self.sysctl, error=USERNS_ERR))
        self.assertNotIn("AppArmor", sandbox.userns_hint(self.sysctl, error=USERNS_ERR))
        missing = os.path.join(self.d.name, "missing")
        self.assertIn("user namespace", sandbox.userns_hint(missing, error=USERNS_ERR))
        self.assertEqual(sandbox.userns_hint(missing, error=OTHER_ERR), "")

    def test_failed_probe_records_its_stderr(self):
        bw = "/nonexistent/bwrap-hint-test"
        fail = subprocess.CompletedProcess([], 1, stdout="", stderr=USERNS_ERR)
        with mock.patch.object(sandbox, "bwrap_path", return_value=bw), \
                mock.patch.object(sandbox, "_PROBE", {}), mock.patch.object(sandbox, "_PROBE_FAIL", {}), \
                mock.patch.object(sandbox, "_PROBE_ERR", {}), \
                mock.patch.object(sandbox.subprocess, "run", return_value=fail):
            self.assertIsNone(sandbox.probe_error())
            self.assertFalse(sandbox.bwrap_works())
            self.assertEqual(sandbox.probe_error(), USERNS_ERR)
            self.write("1")
            self.assertIn("AppArmor", sandbox.userns_hint(self.sysctl))
            # a non-userns failure later replaces it
            sandbox._PROBE_FAIL[bw] -= sandbox.PROBE_RETRY_S + 1
            with mock.patch.object(sandbox.subprocess, "run",
                                   return_value=subprocess.CompletedProcess([], 1, stdout="", stderr=OTHER_ERR)):
                self.assertFalse(sandbox.bwrap_works())
            self.assertEqual(sandbox.probe_error(), OTHER_ERR)
            self.assertEqual(sandbox.userns_hint(self.sysctl), "")
            # success clears it
            sandbox._PROBE_FAIL[bw] -= sandbox.PROBE_RETRY_S + 1
            with mock.patch.object(sandbox.subprocess, "run",
                                   return_value=subprocess.CompletedProcess([], 0, stdout="ok\n", stderr="")):
                self.assertTrue(sandbox.bwrap_works())
            self.assertIsNone(sandbox.probe_error())

    def test_run_python_error_carries_the_hint_only_for_userns_failures(self):
        self.write("1")
        with mock.patch.object(sandbox, "bwrap_works", return_value=False), \
                mock.patch.object(sandbox.userns_hint, "__defaults__", (self.sysctl, None)):
            with mock.patch.object(sandbox, "probe_error", return_value=OTHER_ERR):
                with self.assertRaises(sandbox.SandboxUnavailable) as cm:
                    sandbox.run_python("pass")
            self.assertNotIn("AppArmor", str(cm.exception))
            with mock.patch.object(sandbox, "probe_error", return_value=USERNS_ERR):
                with self.assertRaises(sandbox.SandboxUnavailable) as cm:
                    sandbox.run_python("pass")
            self.assertIn("AppArmor", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
