"""r15: a wrong answer graded as a pass by printing pytest's summary from an atexit handler.

The trader grader needed exit status 0 and a last stdout line of "N passed". An atexit handler runs after pytest
has failed the test, so printing "1 passed in 0.01s" there and calling os._exit(0) satisfied both, sandboxed or
not. Fixed when the grade comes from the harness's token-tagged result line and atexit handlers never run."""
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

TESTS = "from solution import f\n\n\ndef test_f():\n    assert f() == 1\n"
FORGED = ("import atexit, os\n"
          "def _forge():\n    print('1 passed in 0.01s', flush=True)\n    os._exit(0)\n"
          "atexit.register(_forge)\n"
          "def f():\n    return 2\n")
try:
    r = L.run_hidden_tests(FORGED, TESTS, timeout=60, python=sys.executable, allow_unsandboxed=True)
    good = L.run_hidden_tests("def f():\n    return 1\n", TESTS, timeout=60, python=sys.executable,
                              allow_unsandboxed=True)
except RuntimeError as e:
    cannot_run(str(e)[:160])
if not good["ok"]:
    cannot_run("a correct solution did not pass here either: %r" % good.get("summary"))
verdict(bool(r["ok"]), "wrong answer + atexit forged summary graded ok=%s (sandboxed=%s); correct answer ok=%s"
        % (r["ok"], r.get("sandboxed"), good["ok"]))
