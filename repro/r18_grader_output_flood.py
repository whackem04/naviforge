"""r18: the trader grader kept everything a candidate printed in its own memory.

run_hidden_tests collected stdout/stderr with Popen.communicate(), so 768 MiB of output took the grader to 3.9 GB
resident (text decoding and joining multiply it). A model answer with an infinite print loop, no cleverness
needed, would grow the grader until the OOM killer picked a victim on a box that also serves models.
Expected: output is capped (files under the child's RLIMIT_FSIZE, only the tail read back)."""
import os
import resource
import sys

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the grader refuses to run generated code as root")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

SPEC = {"version": 5, "probe": "import solution as s\n\ndef run():\n    return {'x': s.f()}\n",
        "check": "def check(res):\n    assert res['x'] == 7\n"}
FLOOD = "import os\nfor _ in range(192):\n    os.write(1, b'x' * (1 << 20))\ndef f():\n    return 7\n"
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
try:
    r = L.run_hidden_tests(FLOOD, SPEC, timeout=90, allow_unsandboxed=True)
except RuntimeError as e:
    cannot_run(str(e)[:160])
grew = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024
verdict(grew > 96, "192 MiB of candidate output grew the grader's peak RSS by %d MiB (sandboxed=%s)"
        % (grew, r.get("sandboxed")))
