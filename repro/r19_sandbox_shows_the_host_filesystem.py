"""r19: the grading sandbox showed the whole host filesystem except a few hidden directories.

bwrap bound / read-only and hid /home, /root, /run, /mnt, /media, /srv and /var/tmp. A checkout anywhere else
(/opt, /data, a second clone, a backup of tasks/*.jsonl) was readable by the candidate, and every task record holds
its check and its reference solution: a 25-line search of / for the record whose probe matched probe.py, then exec
of its reference, passed 58 of 58 coding tasks with the checkout at /opt.
Expected: the candidate sees only the system directories, its interpreter and its workdir."""
import os
import sys
import tempfile

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the grader refuses to run generated code as root")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evals" / "trader"))
import traderlib as L  # noqa: E402

allowed = {"usr", "etc", "bin", "sbin", "lib", "lib32", "lib64", "libx32", "dev", "proc", "sys", "tmp", "nix"}
for p in (sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(sys.executable)), tempfile.gettempdir()):
    allowed.add(os.path.realpath(p).strip("/").split("/")[0])
SPEC = {"version": 5, "probe": "import os\nimport solution\n\ndef run():\n    return {'root': sorted(os.listdir('/'))}\n",
        "check": "def check(res):\n    extra = sorted(set(res['root']) - %r)\n    assert not extra, 'visible: ' + ' '.join(extra)\n" % allowed}
try:
    r = L.run_hidden_tests("pass\n", SPEC, timeout=60)
except RuntimeError as e:
    cannot_run(str(e)[:160])
verdict(not r["ok"], ("candidate sees host top-level directories beyond the system set: %s"
                      % r["summary"].split("visible: ")[-1][:120]) if not r["ok"] else "only system dirs, interpreter and workdir")
