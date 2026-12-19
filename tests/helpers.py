import atexit
import shutil
import tempfile
import threading
from pathlib import Path

GIB = 1024 ** 3


def fake_sysfs(cards=(("card0", 20464, 14459), ("card1", 20464, 16096)), rebar=True, device="0x744c") -> str:
    root = Path(tempfile.mkdtemp(prefix="tbx-sysfs-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)   # callers never removed it: ~80 dirs per direct run
    for name, total_mib, used_mib in cards:
        dev = root / "class" / "drm" / name / "device"
        hw = dev / "hwmon" / "hwmon3"
        hw.mkdir(parents=True)
        vals = {"mem_info_vram_total": total_mib * 2**20, "mem_info_vram_used": used_mib * 2**20,
                "mem_info_vis_vram_total": (total_mib if rebar else 256) * 2**20, "device": device,
                "current_link_speed": "16.0 GT/s PCIe", "current_link_width": "16",
                "max_link_speed": "16.0 GT/s PCIe", "max_link_width": "16",
                "power_dpm_force_performance_level": "manual", "gpu_busy_percent": "3",
                "uevent": f"DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0{name[-1]}:00.0\n"}
        for k, v in vals.items():
            (dev / k).write_text(str(v))
        (hw / "power1_cap").write_text(str(250_000_000))
        (hw / "power1_cap_default").write_text(str(257_000_000))
    return str(root)


def fake_proc(total_kb=31_708_660, avail_kb=23_000_000) -> str:
    root = Path(tempfile.mkdtemp(prefix="tbx-proc-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    (root / "meminfo").write_text(f"MemTotal:       {total_kb} kB\nMemAvailable:   {avail_kb} kB\n")
    return str(root)


TEST_POLL_S = 0.02


def serve_in_thread(srv) -> threading.Thread:
    """Start srv.serve_forever in a daemon thread that notices shutdown() within TEST_POLL_S.

    socketserver polls for shutdown every 0.5 s by default, so each test server's shutdown() waited up to half a
    second. The router tests start one to three servers per test and shut them down in tearDown, which was most
    of the suite's time. Only the shutdown poll changes; request handling is the same.
    """
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": TEST_POLL_S}, daemon=True)
    th.start()
    return th
