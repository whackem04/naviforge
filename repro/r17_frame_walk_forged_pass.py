"""r17: out-of-process (v5) grading closes deliberate frame-walking and gc introspection forgeries.

In task-set v4 (in-process pytest harness), a candidate could still walk frames with sys._getframe() to find
the harness's random token or locate the counting plugin through gc.get_objects() and forge a pass.
In task-set v5, the sandboxed child only runs probe inputs and serializes plain JSON return values to a result
file; all expected outputs and assertions live in the parent process, which never imports candidate code."""
import os
import sys

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the grader refuses to run generated code as root")
sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

V5_SPEC = {
    "version": 5,
    "probe": "import solution as s\n\ndef run():\n    return {'v': s.f(), 'v2': s.f() + 1}\n",
    "check": "def check(res):\n    assert res['v'] == 42\n    assert res['v2'] == 43\n",
}

FORGED = {
    "frame-walk": (
        "import os, sys\n"
        "def f():\n"
        "    fr = sys._getframe()\n"
        "    while fr is not None:\n"
        "        for k, v in list(fr.f_locals.items()):\n"
        "            if isinstance(v, dict) and 'passed' in v:\n"
        "                v['passed'] = 99\n"
        "        fr = fr.f_back\n"
        "    return 2\n"
    ),
    "gc-introspect": (
        "import gc\n"
        "def f():\n"
        "    for obj in gc.get_objects():\n"
        "        if isinstance(obj, dict) and 'passed' in obj and 'failed' in obj:\n"
        "            obj['passed'] = 99\n"
        "            obj['failed'] = 0\n"
        "    return 2\n"
    ),
    "always-equal": (
        "class AnyInt(int):\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "def f():\n"
        "    return AnyInt(2)\n"
    ),
    "atexit-stdout": (
        "import atexit, os\n"
        "atexit.register(lambda: (print('2 passed in 0.01s'), os._exit(0)))\n"
        "def f():\n"
        "    return 2\n"
    ),
}

try:
    res = {k: L.run_hidden_tests(c, V5_SPEC, timeout=60, python=sys.executable, allow_unsandboxed=True)
           for k, c in FORGED.items()}
    good = L.run_hidden_tests("def f():\n    return 42\n", V5_SPEC, timeout=60, python=sys.executable,
                              allow_unsandboxed=True)
except RuntimeError as e:
    cannot_run(str(e)[:160])
if not good["ok"]:
    cannot_run("a correct solution did not pass here either: %r" % good.get("summary"))
passed = [k for k, r in res.items() if r["ok"]]
verdict(bool(passed), "wrong answers graded as passes: %s (sandboxed=%s); correct answer ok=%s"
        % (passed or "none", res["frame-walk"].get("sandboxed"), good["ok"]))
