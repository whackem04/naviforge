
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from toolbox import sandbox
from toolbox.util import REPO_ROOT


class RelativeInterpreter(unittest.TestCase):
    def test_abs_interpreter(self):
        self.assertEqual(sandbox.abs_interpreter("python3"), "python3")
        self.assertTrue(os.path.isabs(sandbox.abs_interpreter("../venv/bin/python")))
        self.assertEqual(sandbox.abs_interpreter("/usr/bin/python3"), "/usr/bin/python3")

    def test_bwrap_command_absolutises_the_interpreter_and_ro_files(self):
        if not sandbox.bwrap_path():
            self.skipTest("bwrap not installed")
        argv = sandbox.bwrap_command("/tmp/w", ["../venv/bin/python", "-I", "x.py"], ro_files=["rel/p.py"])
        self.assertIn(os.path.abspath("../venv/bin/python"), argv)
        self.assertNotIn("../venv/bin/python", argv)
        self.assertIn(os.path.abspath("rel/p.py"), argv)

    def run_relative(self, code):
        """Run code with this interpreter, named by a relative path from a sibling directory."""
        base = REPO_ROOT.parent
        run = Path(tempfile.mkdtemp(prefix="tbx-relcwd-", dir=base))
        self.addCleanup(shutil.rmtree, run, True)
        rel = os.path.relpath(sys_executable(), run)
        self.assertFalse(os.path.isabs(rel))
        return subprocess.run([rel, "-c", code], cwd=run, capture_output=True, text=True, timeout=90)

    def test_relative_venv_python_runs_in_the_sandbox(self):
        if not sandbox.bwrap_works():
            self.skipTest("no working bwrap")
        code = ("import sys; sys.path.insert(0, %r)\nfrom toolbox import sandbox\n"
                "print(sandbox.run_python('print(1)'))\n") % str(REPO_ROOT)
        r = self.run_relative(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("(0, 'bwrap')", r.stdout)

    def test_relative_eval_interpreter_runs_hidden_tests(self):
        if not sandbox.bwrap_works():
            self.skipTest("no working bwrap")
        try:
            import pytest  # noqa: F401
        except ImportError:
            self.skipTest("pytest not installed")
        code = ("import sys; sys.path.insert(0, %r)\nfrom evals.trader import traderlib as L\n"
                "print(L.run_hidden_tests('def f():\\n    return 1\\n', "
                "'import solution\\ndef test_a():\\n    assert solution.f() == 1\\n', python=sys.executable))\n") % str(REPO_ROOT)
        r = self.run_relative(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("'ok': True", r.stdout, r.stdout + r.stderr)


def sys_executable():
    import sys
    return sys.executable


if __name__ == "__main__":
    unittest.main()
