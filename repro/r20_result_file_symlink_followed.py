"""r20: the v5 grader followed a symlink planted at the probe's result file.

The parent read Path(workdir, out_name) with is_file() + read_bytes(): links followed, size checked only after
reading. One frame walk in the candidate finds out_name. A link to a 600 MB file was read whole into the grader;
one to a file the sandbox cannot see was parsed and checked; one to an unreadable file (/etc/shadow) or
/proc/self/mem raised out of run_hidden_tests, and run_trader_eval (results written only at the end) lost the run.
Expected: the link is refused (O_NOFOLLOW, regular file, size cap) and graded as a failure."""
import os
import sys
import tempfile

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the grader refuses to run generated code as root")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

SPEC = {"version": 5, "probe": "import solution as s\n\ndef run():\n    return {'x': s.f()}\n",
        "check": "def check(res):\n    assert res['x'] == 7\n"}
with tempfile.TemporaryDirectory() as td:
    locked = os.path.join(td, "locked.json")
    with open(locked, "w") as fh:
        fh.write('{"x": 7}')
    os.chmod(locked, 0)
    code = ("import os, sys\nfr = sys._getframe()\n"
            "while fr is not None and 'out_name' not in fr.f_locals:\n    fr = fr.f_back\n"
            "os.symlink(%r, fr.f_locals['out_name'])\nos._exit(0)\n" % locked)
    try:
        r = L.run_hidden_tests(code, SPEC, timeout=60, allow_unsandboxed=True)
    except PermissionError as e:
        verdict(True, "the grader followed the link and raised %s out of run_hidden_tests" % type(e).__name__)
    except RuntimeError as e:
        cannot_run(str(e)[:160])
verdict(r["ok"], "planted symlink graded ok=%s: %s" % (r["ok"], r["summary"][:80]))
