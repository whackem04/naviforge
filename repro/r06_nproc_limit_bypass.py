"""r06: the sandbox's process-count limit (Limits.nproc) is not enforced in two cases.

sandbox.py promises "rlimits on top, sandboxed or not: ... process count", but on f193bb8:
  (a) unsandboxed path (allow_unsandboxed / TBX_ALLOW_UNSANDBOXED=1, or no bwrap): RLIMIT_NPROC is never set;
      nproc_prelude is only added when bwrap is used.
  (b) bwrap path when the router or grader runs as root (e.g. a root container): the prelude sets RLIMIT_NPROC,
      but the kernel does not apply RLIMIT_NPROC to uid 0, so the limit has no effect.
The probe program asks for 4 x nproc child processes; with the limit enforced, fork() fails early.
(b) needs root and a working bwrap; run this script as root to check it. Not a fork bomb: 64 short sleepers."""
import os

from _fake import cannot_run, verdict
from toolbox import sandbox

NPROC = 16
PROBE = f"""
import os, time
try:
    for _ in range({4 * NPROC}):
        if os.fork() == 0:
            time.sleep(2)
            os._exit(0)
except OSError:
    raise SystemExit(7)      # limit enforced
raise SystemExit(0)          # every fork succeeded: no limit
"""
lim = sandbox.Limits(nproc=NPROC, timeout_s=15)
results = {}


def run(**kw):
    """7 = limit enforced, 0 = every fork succeeded. A fix that refuses to run code at all (e.g. as root)
    counts as enforced."""
    try:
        return sandbox.run_python(PROBE, lim, **kw)[0]
    except sandbox.SandboxUnavailable as e:
        print(f"note: refused to run: {e}")
        return 7

# (a) unsandboxed path: hide bwrap so run_python takes the explicit opt-out branch
os.environ["TBX_BWRAP"] = "/nonexistent/bwrap"
sandbox._PROBE.clear()
results["unsandboxed"] = run(allow_unsandboxed=True)
del os.environ["TBX_BWRAP"]
sandbox._PROBE.clear()

# (b) bwrap as root
if os.geteuid() == 0 and sandbox.bwrap_works():
    results["bwrap as root"] = run()
elif os.geteuid() != 0:
    print("note: (b) needs root; skipped (running as uid %d)" % os.geteuid())
else:
    print("note: (b) needs a working bwrap; skipped")

if not results:
    cannot_run("no case could run")
bypassed = [k for k, v in results.items() if v == 0]
verdict(bool(bypassed), "; ".join(f"{k}: {4 * NPROC} forks with nproc={NPROC} -> "
                                  f"{'all succeeded (limit not enforced)' if v == 0 else 'refused' if v == 7 else f'rc={v}'}"
                                  for k, v in results.items()))
