"""r32: TBX_SANDBOX_REQUIRE_CGROUP=1 did not make the trader eval's default memory cgroup mandatory.

Round 12 turned the 1 GiB cgroup on by default where a scope works and fell back silently where none does. The
require switch only applied once a size was set, so a box meant to grade only inside the cgroup (REQUIRE=1, size
left at the default) graded every answer with no cgroup and no message when the scope was missing, e.g. from
cron with no user manager. Expected: REQUIRE=1 turns the default into a requirement, so that is a setup error."""
import os
import sys
from unittest import mock

from _fake import REPO, verdict

sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

sb = L._sandbox()
env = {k: v for k, v in os.environ.items() if k != sb.CGROUP_ENV}
env[sb.CGROUP_REQUIRE_ENV] = "1"
with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sb, "cgroup_memory_mode", return_value=None):
    try:
        argv, _ = L._cgroup(["python3", "-c", "pass"], {})
        outcome = "graded in a cgroup" if sb.is_cgroup_wrapped(argv) else "graded with NO cgroup, silently"
        bug = not sb.is_cgroup_wrapped(argv)
    except L.GraderSetupError as e:
        outcome, bug = f"setup error ({str(e)[:60]}...)", False
verdict(bug, f"TBX_SANDBOX_REQUIRE_CGROUP=1, size unset, no working scope: {outcome}")
