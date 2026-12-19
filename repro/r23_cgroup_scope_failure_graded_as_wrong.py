"""r23: with the opt-in memory cgroup on, a scope that could not be created was graded as the model's failure.

systemd-run exits 1 without running the command when it cannot create the scope (for example after the user
manager stopped with the last ssh session). The grader read that exit like a candidate's, so every remaining
correct answer was recorded as wrong and the run went on. Expected: a separate recheck of the scope decides, and a
dead scope stops the run (GraderSetupError) instead of costing the model points.
Emulated without systemd: a fake systemd-run that fails like the real one, and a recheck that also fails."""
import atexit
import os
import shutil
import sys
import tempfile
from unittest import mock

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the grader refuses to run generated code as root")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

sb = L._sandbox()
if not sb.bwrap_works():
    cannot_run("needs a working bubblewrap")
SPEC = {"version": 5, "probe": "import solution as s\n\ndef run():\n    return {'x': s.f()}\n",
        "check": "def check(res):\n    assert res['x'] == 7\n"}
d = tempfile.mkdtemp()
atexit.register(shutil.rmtree, d, ignore_errors=True)   # verdict() exits; this still runs
fake = os.path.join(d, "systemd-run")
with open(fake, "w") as fh:
    fh.write('#!/bin/sh\necho "Failed to connect to bus: No medium found" >&2\nexit 1\n')
os.chmod(fake, 0o755)
os.chmod(d, 0o755)
with mock.patch.dict(os.environ, {"TBX_SANDBOX_CGROUP_MEM_MIB": "256"}), \
     mock.patch.object(sb, "cgroup_memory_mode", return_value="user"), \
     mock.patch.object(sb, "_scope_cmd", lambda m, mib: [fake, "--"]), \
     mock.patch.object(sb, "cgroup_recheck", return_value=False, create=True):
    try:
        r = L.run_hidden_tests("def f():\n    return 7\n", SPEC, timeout=60)
    except L.GraderSetupError as e:
        verdict(False, "dead scope stops the run: %s" % str(e)[:90])
verdict(True, "a correct answer was graded ok=%s because the scope could not be created: %r" % (r["ok"], r["summary"][:60]))
