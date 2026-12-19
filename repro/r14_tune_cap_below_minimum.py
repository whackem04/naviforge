"""r14: `tbx tune` never reads power1_cap_min, so it plans power caps the driver refuses.

On the reference rig both RX 7900 XT cards report power1_cap_min = 231 W. Card0's base cap is 250 W and card1's is
231 W. `tbx tune --preset quiet` plans 85% of the 257 W default (218 W), and `--cap 200` is accepted, although the
kernel rejects anything below 231 W ("New power limit ... is out of range [231,333]"). On apply, the performance
level is written first and the cap write then fails, with no readback and no rollback.

The test builds a fake sysfs with the rig's values and checks the plan. Expected: every planned power1_cap is within
[power1_cap_min, power1_cap_max], and a --cap below the minimum is refused or raised to the minimum with a message."""
import atexit
import contextlib
import io
import shutil
import tempfile
from pathlib import Path

from _fake import verdict

from toolbox import doctor, tune

RIG = {"card0": (250, 257), "card1": (231, 257)}     # (base cap W, default W); min 231 W, max 333 W on both
MIN_W, MAX_W = 231, 333


def fake_sysfs() -> str:
    root = Path(tempfile.mkdtemp(prefix="r14-sysfs-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)   # verdict() exits; this still runs
    for i, (name, (base, default)) in enumerate(RIG.items()):
        dev = root / "class" / "drm" / name / "device"
        hw = dev / "hwmon" / "hwmon3"
        hw.mkdir(parents=True)
        vals = {"mem_info_vram_total": 20464 * 2**20, "mem_info_vram_used": 1000 * 2**20,
                "mem_info_vis_vram_total": 20464 * 2**20, "device": "0x744c",
                "power_dpm_force_performance_level": "auto", "gpu_busy_percent": "3",
                "uevent": f"DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0{i + 1}:00.0\n"}
        for k, v in vals.items():
            (dev / k).write_text(str(v))
        for k, v in {"power1_cap": base * 10**6, "power1_cap_default": default * 10**6,
                     "power1_cap_min": MIN_W * 10**6, "power1_cap_max": MAX_W * 10**6}.items():
            (hw / k).write_text(str(v))
    return str(root)


def caps_of(writes):
    return {p.split("/drm/")[1].split("/")[0]: int(v) / 1e6 for p, v in writes if p.endswith("power1_cap")}


problems = []
sysfs = fake_sysfs()
cards = doctor.gpus(sysfs)
try:
    q = caps_of(tune.plan("quiet", cards, sysfs))
    low = {c: w for c, w in q.items() if w < MIN_W or w > MAX_W}
    if low:
        problems.append(f"quiet plans caps outside [{MIN_W}, {MAX_W}] W: {low}")
except tune.UnsafeTuning as e:
    problems.append(f"quiet refused instead of clamping: {e}")
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        c = caps_of(tune.plan("stock", cards, sysfs, 200))
    low = {k: w for k, w in c.items() if w < MIN_W}
    if low:
        problems.append(f"--cap 200 accepted: planned {low}")
except tune.UnsafeTuning:
    pass                                   # refusing a below-minimum --cap is acceptable
except TypeError as e:
    problems.append(f"plan() signature: {e}")

verdict(bool(problems), "; ".join(problems) if problems else
        f"quiet and --cap 200 stay within [{MIN_W}, {MAX_W}] W")
