"""r25: a rig time window that crosses midnight never blocked anything.

Both guards compared start <= now < end: rig.in_block (tbx serve --rig-guards) and phase0-run.sh's in_window and
watchdog. With an overnight production schedule (gpu_block = ["22:00", "06:00"]) no time satisfies that, so GPU work
was allowed all night, and nothing rejected such a window when the rig file was loaded.
Expected: an end before the start crosses midnight (the window belongs to the weekday it starts on)."""
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import rig, timeguard  # noqa: E402

text = ('[rig]\nname = "night"\nguards = true\ntimezone = "UTC"\nweekdays = [1, 2, 3, 4, 5]\n'
        'gpu_block = ["22:00", "06:00"]\nphase0_block = ["21:00", "06:00"]\n')
with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as fh:
    fh.write(text)
try:
    r = rig.load(fh.name)
    when = datetime(2026, 12, 16, 23, 0, tzinfo=timezone.utc)          # a Wednesday, inside both windows
    serve_ok = timeguard.gpu_work_allowed(r, when)[0]
    env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
    env.update({"TBX_NOW": "2026-12-16 23:00", "TBX_LAB": "/nonexistent-lab"})
    out = subprocess.run(["bash", str(REPO / "bench" / "phase0-run.sh"), "--rig", fh.name, "--rig-guards", "--dry-run"],
                         capture_output=True, text=True, env=env, timeout=120).stdout
    phase0_ok = "time guard OK" in out
finally:
    os.unlink(fh.name)
verdict(serve_ok or phase0_ok, "Wed 23:00 inside a 22:00-06:00 window: tbx serve guard %s, phase0 guard %s"
        % ("ALLOWED" if serve_ok else "blocked", "ALLOWED" if phase0_ok else "refused"))
