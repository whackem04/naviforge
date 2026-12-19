"""r22: tbx tune apply --for scheduled a restore that could not run, and its cancel trusted the timer file.

(a) systemd starts the transient unit with a clean environment in /, but the command was python3 -m naviforge.tune
without ./tbx's PYTHONPATH: "No module named naviforge", caps never restored (the rig only ran --dry-run).
(b) tbx tune restore --dry-run ran the real restore. (c) cancel sent SIGTERM, as root, to whatever pid the timer
file named (stale after a failed restore or a reboot) and ran systemctl stop on any unit name in it.
Expected: the unit command runs without the caller's environment, --dry-run writes nothing, only our helper or
our naviforge-tune-restore-N unit is ever signalled or stopped."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from naviforge import tune  # noqa: E402
from test_tune_timer import _fake_sysfs  # noqa: E402

bugs = []
with tempfile.TemporaryDirectory() as td:
    sysfs = _fake_sysfs(Path(td) / "sys")
    st = Path(td) / "state.json"
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, "", "")
    with mock.patch.object(tune.subprocess, "run", fake_run):
        tune.schedule_restore(60, st, sysfs, use_systemd=True)
    argv = seen["argv"]
    env = {"PATH": "/usr/bin:/bin"}
    for a in argv[:argv.index("--")]:
        if a.startswith("--setenv="):
            k, v = a[len("--setenv="):].split("=", 1)
            env[k] = v
    r = subprocess.run(argv[argv.index("--") + 1:] + ["--dry-run"], cwd="/", env=env, capture_output=True, text=True)
    if "No module named" in r.stderr or "Error while finding module" in r.stderr:
        bugs.append("(a) the unit cannot import naviforge")
    cap = Path(sysfs) / "class/drm/card0/device/hwmon/hwmon0/power1_cap"
    with mock.patch("os.geteuid", return_value=0):
        tune.main(["apply", "--preset", "quiet", "--sysfs", sysfs, "--state", str(st)])
        lowered = cap.read_text()
        tune.main(["restore", "--dry-run", "--sysfs", sysfs, "--state", str(st)])
    if cap.read_text() != lowered:
        bugs.append("(b) restore --dry-run restored the cap")
    victim = subprocess.Popen(["sleep", "30"])
    try:
        tune.timer_file(st).write_text(json.dumps({"kind": "pid", "pid": victim.pid}))
        tune.cancel_scheduled_restore(st)
        try:
            victim.wait(timeout=1)
            bugs.append("(c) cancel killed an unrelated process")
        except subprocess.TimeoutExpired:
            pass
    finally:
        victim.kill()
        victim.wait()
verdict(bool(bugs), "; ".join(bugs) if bugs else "unit runs without the caller's env, dry run writes nothing, cancel checks identity")
