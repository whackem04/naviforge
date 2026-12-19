import importlib.util
import subprocess
import unittest
from unittest import mock

from naviforge.util import REPO_ROOT

_spec = importlib.util.spec_from_file_location("run_tests", REPO_ROOT / "tools" / "run_tests.py")
run_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_tests)


def fake(stdout, rc=0):
    return lambda *a, **k: subprocess.CompletedProcess(a[0], rc, stdout, "")


class RunnerCounts(unittest.TestCase):
    """A target is OK only if unittest reported running at least the tests it defines."""

    def test_exit_zero_without_ran_line_fails(self):
        with mock.patch.object(run_tests.subprocess, "run", fake("")):
            self.assertEqual(run_tests._run_one("tests.x", 2)["rc"], 1)

    def test_fewer_tests_than_defined_fails(self):
        with mock.patch.object(run_tests.subprocess, "run", fake("Ran 1 test in 0.01s\n\nOK\n")):
            r = run_tests._run_one("tests.x.C", 2)
        self.assertEqual(r["rc"], 1)
        self.assertIn("ran 1 of the 2", r["output"])

    def test_full_count_passes(self):
        with mock.patch.object(run_tests.subprocess, "run", fake("Ran 2 tests in 0.01s\n\nOK (skipped=1)\n")):
            r = run_tests._run_one("tests.x.C", 2)
        self.assertEqual((r["rc"], r["ran"], r["skipped"]), (0, 2, 1))

    def test_timeout_fails(self):
        def boom(*a, **k):
            raise subprocess.TimeoutExpired(a[0], 1, output=b"partial")
        with mock.patch.object(run_tests.subprocess, "run", boom):
            r = run_tests._run_one("tests.x", 1, timeout=1)
        self.assertEqual(r["rc"], 124)
        self.assertIn("timed out", r["output"])

    def test_expected_counts_cover_every_target(self):
        want = run_tests.expected_counts()
        targets = [t for _, t in run_tests.discover_targets()]
        self.assertTrue(targets)
        self.assertEqual([t for t in targets if t not in want], [])
        self.assertGreaterEqual(want["tests.test_run_tests"], 5)


if __name__ == "__main__":
    unittest.main()
