"""r27: a malformed TBX_SANDBOX_CGROUP_MEM_MIB turned every code-checking request into "400 bad request".

The value is read per sandboxed run, not at startup, and the ValueError it raised reached the router's error
mapping as a client error. Expected: the router refuses to start with it, and a run that still meets it reports a
sandbox error (503), never the caller's fault."""
import os
import sys

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the sandbox refuses to run generated code as root")
sys.path.insert(0, str(REPO))
from naviforge import router as R  # noqa: E402
from naviforge import sandbox  # noqa: E402

os.environ[sandbox.CGROUP_ENV] = "abc"
cfg = {"router": {"allow_code_exec": True, "allow_code_exec_without_token": True},
       "backends": [{"name": "a", "url": "http://127.0.0.1:9"}]}
try:
    httpd = R.serve(cfg, "127.0.0.1", 0)
    started = True
    httpd.router.stop()
    httpd.server_close()
except ValueError:
    started = False
try:
    sandbox.run_python("pass\n", sandbox.Limits(), allow_unsandboxed=True)
    raised = "nothing"
except sandbox.SandboxUnavailable:
    raised = "SandboxUnavailable (503)"
except ValueError:
    raised = "ValueError (mapped to 400)"
verdict(started or raised.startswith("ValueError"),
        "router with TBX_SANDBOX_CGROUP_MEM_MIB=abc: %s; a run raises %s" % ("started" if started else "refused to start", raised))
