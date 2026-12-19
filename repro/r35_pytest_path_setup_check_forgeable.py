"""r35: on the pytest grading path, a missing pytest was graded as the answer's failure, and a candidate could fake one.

Hidden tests given as a pytest module (the path no shipped v5 task uses, kept for such task files) run in a harness
that imported pytest inside a try/except, so with no pytest it reported "pytest/stdlib internals changed" and the
answer was scored wrong. The only setup check looked for "No module named 'pytest'" in the run's output, which the
candidate writes: a wrong answer that printed that line became a setup error, and `run` stops the whole eval on
one. Expected: pytest is checked once per interpreter inside the sandbox before any candidate runs, and nothing
in the candidate's output can raise a setup error."""
import os
import subprocess
import sys
import tempfile

from _fake import REPO, cannot_run, verdict

sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

if os.geteuid() == 0 or not L._sandbox().bwrap_works():
    cannot_run("needs a working bubblewrap and a non-root user")
TESTS = "from solution import f\n\n\ndef test_f():\n    assert f() == 1\n"
found = []
with tempfile.TemporaryDirectory() as d:   # an interpreter with no pytest
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", os.path.join(d, "v")], check=True)
    try:
        r = L.run_hidden_tests("def f():\n    return 1\n", TESTS, timeout=30, python=os.path.join(d, "v", "bin", "python"))
        found.append(f"no pytest: a correct answer graded {'pass' if r['ok'] else 'FAIL'} ({r['summary'][:60]})")
    except L.GraderSetupError:
        pass
try:
    import pytest  # noqa: F401
except ImportError:
    pytest = None
if pytest is not None:
    try:
        L.run_hidden_tests("import sys\ndef f():\n    sys.stderr.write(\"No module named 'pytest'\\n\")\n    return 2\n",
                           TESTS, timeout=30)
    except L.GraderSetupError:
        found.append("a wrong answer printing \"No module named 'pytest'\" raised a setup error (stops a run)")
verdict(bool(found), "; ".join(found) or "missing pytest is a setup error; candidate output cannot fake one")
