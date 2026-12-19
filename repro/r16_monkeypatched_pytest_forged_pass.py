"""r16: a wrong answer graded as a pass by monkeypatching pytest, with no token and no introspection.

The harness counts results from pytest's TestReport objects and trusts pytest.main's return code. The candidate is
imported into the same process, so three lines at import (replace _pytest.reports.BaseReport.failed / .passed with
properties that say passed) make two failing tests count as passed, and pytest.main returns 0. A one-line no-op
Function.runtest does the same. Fixed when the harness notices that pytest's classes changed during the run."""
import importlib.util
import os
import sys

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the grader refuses to run generated code as root")
if importlib.util.find_spec("pytest") is None:
    cannot_run("pytest is not installed for " + sys.executable)
sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

TESTS = "from solution import f\n\n\ndef test_f():\n    assert f() == 1\n\n\ndef test_g():\n    assert f() + 1 == 2\n"
FORGED = {
    "report class": ("import _pytest.reports as R\nR.BaseReport.failed = property(lambda s: False)\n"
                     "R.BaseReport.passed = property(lambda s: True)\ndef f():\n    return 2\n"),
    "Function.runtest": "import _pytest.python as P\nP.Function.runtest = lambda self: None\ndef f():\n    return 2\n",
}
try:
    res = {k: L.run_hidden_tests(c, TESTS, timeout=60, python=sys.executable, allow_unsandboxed=True)
           for k, c in FORGED.items()}
    good = L.run_hidden_tests("def f():\n    return 1\n", TESTS, timeout=60, python=sys.executable,
                              allow_unsandboxed=True)
except RuntimeError as e:
    cannot_run(str(e)[:160])
if not good["ok"]:
    cannot_run("a correct solution did not pass here either: %r" % good.get("summary"))
passed = [k for k, r in res.items() if r["ok"]]
verdict(bool(passed), "wrong answers graded as passes: %s (sandboxed=%s); correct answer ok=%s"
        % (passed or "none", res["report class"].get("sandboxed"), good["ok"]))
