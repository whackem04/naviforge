"""r41: `tbx tune apply --cap N` also switched the DPM level, so manual clock limits were lost.

With no --preset, tbx tune used the stock preset, whose DPM level is "auto": a request to lower the power cap also
wrote "auto" to power_dpm_force_performance_level on every card (the round 16 live check: "both DPM levels
manual -> auto (the default preset)"). On amdgpu, leaving "manual" resets clock limits set in manual mode
(pp_dpm_sclk / pp_dpm_mclk); restore writes "manual" back but records nothing else, so those limits did not come
back. This plans `--cap 240` on a fake two-card sysfs whose cards are in "manual". Expected: only power1_cap writes."""
import contextlib
import io
import shutil
import sys

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from tests.helpers import fake_sysfs  # noqa: E402
from toolbox import tune  # noqa: E402

root = fake_sysfs()   # both cards: power_dpm_force_performance_level "manual", live cap 250 W, default 257 W
try:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = tune.main(["plan", "--cap", "240", "--sysfs", root])
    perf = [ln for ln in buf.getvalue().splitlines() if ln.endswith("power_dpm_force_performance_level")]
finally:
    shutil.rmtree(root, ignore_errors=True)
verdict(rc != 0 or bool(perf),
        f"--cap 240 also plans {len(perf)} DPM write(s): {perf[0].split(' |')[0] if perf else ''} (cards were manual)"
        if perf else f"--cap 240 plans only power1_cap writes (rc={rc}); the manual DPM level is left alone")
