"""Read-only hardware/driver/tooling checks. Never writes anything, never loads a GPU."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import paths, util
from .util import GIB, read_text, which

# PCI device ids of AMD RDNA GPUs. Only Navi 31 is tested; the others are reported with a warning.
RDNA_IDS = {
    "0x744c": ("Navi 31 (RX 7900 XT/XTX/GRE)", "rdna3", True),
    "0x7448": ("Navi 31 (Radeon Pro W7900)", "rdna3", False),
    "0x747e": ("Navi 32 (RX 7800 XT / 7700 XT)", "rdna3", False),
    "0x7480": ("Navi 33 (RX 7600 / 7600 XT)", "rdna3", False),
    "0x73bf": ("Navi 21 (RX 6800 / 6900 / 6950)", "rdna2", False),
    "0x73df": ("Navi 22 (RX 6700 / 6750)", "rdna2", False),
    "0x73ff": ("Navi 23 (RX 6600 / 6650)", "rdna2", False),
    "0x7550": ("Navi 48 (RX 9070 / 9070 XT)", "rdna4", False),
    "0x7590": ("Navi 44 (RX 9060 XT)", "rdna4", False),
}
NAVI31_IDS = {k: v[0] for k, v in RDNA_IDS.items() if k in ("0x744c",)}   # kept for older callers
VULKAN_INCLUDE_DIRS = ("/usr/include", "/usr/local/include")
TOOLS = {
    "citron": ["ruby", "rake", "cmake", "make", "cc", "c++", "glslc", "spirv-as", "spirv-dis", "git", "unzip"],
    "llama.cpp-vulkan": ["cmake", "make", "c++", "glslc", "git"],
    "rocm": ["hipcc", "rocminfo"],
    "optional": ["vulkaninfo", "git-lfs", "hf", "amd-smi", "rocm-smi", "numactl", "python3"],
}
APT_HINT = {"ruby": "ruby ruby-dev", "rake": "rake", "spirv-as": "spirv-tools", "spirv-dis": "spirv-tools",
            "glslc": "glslc", "cmake": "cmake", "c++": "build-essential", "cc": "build-essential",
            "make": "build-essential", "git": "git", "unzip": "unzip", "vulkaninfo": "vulkan-tools",
            "git-lfs": "git-lfs", "numactl": "numactl", "hf": "(pip) huggingface_hub[cli]",
            "_ruby_headers": "ruby-dev", "_vulkan_headers": "libvulkan-dev", "_webrick": "ruby-webrick"}
DNF_HINT = {**APT_HINT, "ruby": "ruby ruby-devel", "rake": "rubygem-rake", "c++": "gcc-c++", "cc": "gcc",
            "make": "make", "_ruby_headers": "ruby-devel", "_vulkan_headers": "vulkan-headers vulkan-loader-devel",
            "_webrick": "rubygem-webrick"}
PACMAN_HINT = {**APT_HINT, "ruby": "ruby", "rake": "ruby-rake", "glslc": "shaderc", "c++": "base-devel",
               "cc": "base-devel", "make": "base-devel", "_ruby_headers": "ruby", "_vulkan_headers": "vulkan-headers",
               "_webrick": "ruby-webrick"}
HINTS = {"apt": APT_HINT, "dnf": DNF_HINT, "pacman": PACMAN_HINT}
INSTALL_CMD = {"apt": "apt install", "dnf": "dnf install", "pacman": "pacman -S"}


def _int(text: str | None) -> int | None:
    try:
        return int(text, 0) if text is not None else None
    except ValueError:
        return None


def gpus(sysfs: str = "/sys") -> list[dict]:
    """AMD GPUs from sysfs: card name, PCI slot, device id, VRAM, ReBAR, PCIe link, power caps, busy percent."""
    out = []
    drm = Path(sysfs) / "class" / "drm"
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        total = _int(read_text(dev / "mem_info_vram_total"))
        if total is None:
            continue
        used = _int(read_text(dev / "mem_info_vram_used")) or 0
        vis = _int(read_text(dev / "mem_info_vis_vram_total"))
        hw = next(iter(sorted((dev / "hwmon").glob("hwmon*"))), None)
        cap = _int(read_text(hw / "power1_cap")) if hw else None
        cap_def = _int(read_text(hw / "power1_cap_default")) if hw else None
        uevent = read_text(dev / "uevent", "") or ""
        slot = re.search(r"PCI_SLOT_NAME=(\S+)", uevent)
        device_id = read_text(dev / "device")
        out.append({
            "card": card.name,
            "pci": slot.group(1) if slot else None,
            "device_id": device_id,
            "name": RDNA_IDS.get(device_id or "", ("unknown",))[0],
            "family": RDNA_IDS.get(device_id or "", (None, "unknown"))[1],
            "tested": RDNA_IDS.get(device_id or "", (None, None, False))[2],
            "vram_total_gib": round(total / GIB, 2),
            "vram_used_gib": round(used / GIB, 2),
            "vram_free_gib": round((total - used) / GIB, 2),
            "rebar": bool(vis and vis >= total * 0.95),
            "link": f"{read_text(dev / 'current_link_speed')} x{read_text(dev / 'current_link_width')}",
            "link_max": f"{read_text(dev / 'max_link_speed')} x{read_text(dev / 'max_link_width')}",
            "perf_level": read_text(dev / "power_dpm_force_performance_level"),
            "power_cap_w": cap / 1e6 if cap else None,
            "power_cap_default_w": cap_def / 1e6 if cap_def else None,
            "busy_pct": _int(read_text(dev / "gpu_busy_percent")),
        })
    return out


def meminfo(proc: str = "/proc") -> dict:
    """Host memory figures from proc/meminfo, in GiB."""
    vals = {}
    for line in (read_text(Path(proc) / "meminfo", "") or "").splitlines():
        k, _, v = line.partition(":")
        num = v.strip().split(" ")[0]
        if num.isdigit():
            vals[k] = int(num) * 1024
    return {"ram_total_gib": round(vals.get("MemTotal", 0) / GIB, 2),
            "ram_available_gib": round(vals.get("MemAvailable", 0) / GIB, 2)}


def vulkan_summary() -> list[dict]:
    """Where the Vulkan headers/loader were found, if at all."""
    if not which("vulkaninfo"):
        return []
    try:
        text = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    devs, cur = [], None
    for line in text.splitlines():
        if re.match(r"^GPU\d+:", line.strip()):
            cur = {"index": int(line.strip()[3:].split(":")[0])}
            devs.append(cur)
        elif cur is not None and "=" in line:
            k, _, v = line.partition("=")
            if k.strip() in ("deviceName", "driverName", "driverInfo", "apiVersion", "deviceType"):
                cur[k.strip()] = v.strip()
    return devs


def tools() -> dict:
    """Which build and runtime tools are on PATH."""
    res = {}
    for group, names in TOOLS.items():
        res[group] = {n: bool(which(n)) for n in names}
    if not res["optional"]["hf"] and os.path.exists(os.path.expanduser("~/.local/bin/hf")):
        res["optional"]["hf"] = True  # present in ~/.local/bin (not on PATH)
    res["vulkan_headers"] = vulkan_headers() is not None
    rb = which("ruby")
    res["ruby_headers"] = False
    if rb:
        try:
            hdr = subprocess.run([rb, "-e", "print RbConfig::CONFIG['rubyhdrdir']"], capture_output=True,
                                 text=True, timeout=10).stdout
            res["ruby_headers"] = bool(hdr) and os.path.exists(os.path.join(hdr, "ruby.h"))
        except (OSError, subprocess.TimeoutExpired):
            pass
    return res


def vulkan_headers() -> str | None:
    """Path of vulkan/vulkan.h: pkg-config's includedir, $VULKAN_SDK, $CPATH / $C_INCLUDE_PATH, then the usual dirs."""
    dirs: list[str] = []
    if which("pkg-config"):
        try:
            inc = subprocess.run(["pkg-config", "--variable=includedir", "vulkan"], capture_output=True,
                                 text=True, timeout=10).stdout.strip()
            if inc:
                dirs.append(inc)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if os.environ.get("VULKAN_SDK"):
        dirs.append(os.path.join(os.environ["VULKAN_SDK"], "include"))
    for var in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        dirs += [d for d in os.environ.get(var, "").split(":") if d]
    dirs += list(VULKAN_INCLUDE_DIRS)
    for d in dirs:
        p = os.path.join(d, "vulkan", "vulkan.h")
        if os.path.exists(p):
            return p
    return None


def missing_packages(t: dict, group: str, pm: str = "apt") -> list[str]:
    """Packages to install for a tool group with the given package manager."""
    hint = HINTS.get(pm, APT_HINT)
    pkgs = []
    for name, ok in t.get(group, {}).items():
        if not ok:
            pkgs.append(hint.get(name, name))
    if group == "citron":
        if not t.get("ruby_headers"):
            pkgs.append(hint["_ruby_headers"])
        if not t.get("vulkan_headers"):
            pkgs.append(hint["_vulkan_headers"])
        if not t.get("citron", {}).get("ruby"):
            pkgs.append(hint["_webrick"])  # bin/citron --listen serves HTTP with WEBrick
    return sorted(set(" ".join(pkgs).split(" ")) - {""}) if pkgs else []


def health(urls: list[str]) -> dict:
    """GET each health URL and report its status code."""
    out = {}
    for u in urls:
        try:
            with util.urlopen(u, timeout=5) as r:
                out[u] = r.status
        except Exception as e:  # noqa: BLE001 - report any failure
            out[u] = f"error: {type(e).__name__}"
    return out


def disk_target(lab: str | os.PathLike) -> Path:
    """The lab directory, or its nearest existing ancestor when it does not exist yet (e.g. a new --prefix in an
    install.sh dry run). Free space there is what a build into the lab will have."""
    p = Path(os.path.abspath(os.path.expanduser(str(lab))))
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def sandbox_readiness(cgroup_root: str = "/sys/fs/cgroup") -> dict:
    """Readiness of the optional sandbox for model-written code (the router's tbx_tests with allow_code_exec,
    bench/eval_hard.py, bench/eval_modes.py and the trader eval), from read-only checks only (nothing is started or
    written).

    bwrap: whether a bubblewrap binary is found ($TBX_BWRAP or PATH). Whether it can create user namespaces is only
    known by running it, which the sandbox itself probes when it is used.
    systemd user cgroup (the memory limit: on by default for the trader eval, opt-in for the router): whether
    systemd-run is present, the cgroup v2 memory controller is available to the systemd user manager
    (user@<uid>.service; the cgroup root when that cgroup is not visible), and a user manager socket exists
    ($XDG_RUNTIME_DIR/bus or /run/user/<uid>/bus). A memory controller the user manager cannot delegate lets
    systemd-run accept MemoryMax= without enforcing it. This is availability, not a live probe: doctor never starts
    a scope, and the sandbox probes one before relying on it."""
    from .sandbox import bwrap_path
    bw = bwrap_path()
    bwrap_found = bool(bw) and os.path.isfile(bw) and os.access(bw, os.X_OK)
    uid = os.getuid()
    mgr = Path(cgroup_root) / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service" / "cgroup.controllers"
    mgr_text = read_text(mgr)
    controllers = (mgr_text if mgr_text is not None else read_text(Path(cgroup_root) / "cgroup.controllers", "") or "")
    memory = "memory" in controllers.split()
    run = shutil.which("systemd-run")
    rt = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    bus = os.path.exists(os.path.join(rt, "bus"))
    return {
        "optional": True,
        "bwrap": {"found": bwrap_found, "path": bw if bwrap_found else None},
        "systemd_user_cgroup": {"available": bool(run) and memory and bus, "systemd_run": bool(run),
                                 "memory_controller": memory, "user_bus": bus,
                                 "memory_checked_on": "user manager" if mgr_text is not None else "cgroup root"},
    }


def collect(sysfs: str = "/sys", proc: str = "/proc", health_urls: list[str] | None = None,
            disk_path: str | None = None, lab: str | os.PathLike | None = None) -> dict:
    """Gather the full doctor report. Disk usage is reported for disk_path, else for the lab directory (or its
    nearest existing ancestor). The lab is lab, else $TBX_LAB, else ~/.local/share/rx7900-toolbox."""
    labdir = paths.lab_dir(lab)
    target = disk_target(disk_path if disk_path is not None else labdir)
    try:
        du = shutil.disk_usage(target)
    except OSError:
        du = None
    t = tools()
    from .install import detect_pm
    pm = detect_pm() or "apt"
    report = {
        "gpus": gpus(sysfs),
        "vulkan": vulkan_summary(),
        "memory": meminfo(proc),
        "disk": {"path": str(target), "free_gib": round(du.free / GIB, 1) if du else None,
                 "used_pct": round(100 * du.used / du.total, 1) if du and du.total else None},
        "cpu": {"logical": os.cpu_count()},
        "tools": t,
        "package_manager": pm,
        "missing_for": {g: missing_packages(t, g, pm) for g in ("citron", "llama.cpp-vulkan")},
        "lab": str(labdir),
        "binaries": paths.binaries(lab),
        "sandbox": sandbox_readiness(),
    }
    if health_urls:
        report["health"] = health(health_urls)
    return report


def verdict(report: dict) -> list[str]:
    """Human-readable notes and warnings derived from a doctor report."""
    notes = []
    g = report["gpus"]
    navi = [x for x in g if x["device_id"] == "0x744c"]
    rdna = [x for x in g if x.get("family") in ("rdna2", "rdna3", "rdna4")]
    notes.append(f"{len(navi)} Navi 31 card(s) found" + (" -> dual-card presets available" if len(navi) >= 2 else ""))
    for x in rdna:
        if not x.get("tested"):
            notes.append(f"{x['card']}: {x['name']} ({x['family']}) is not a tested card; presets assume RX 7900 "
                         "XT VRAM (20 GiB): check 'tbx fit --vram' and expect different speeds")
    for x in g:
        if x.get("family") == "unknown":
            notes.append(f"{x['card']}: unknown PCI id {x['device_id']}; treated as an untested AMD GPU")
    for x in g:
        if x["vram_free_gib"] < 17.5:
            notes.append(f"{x['card']}: only {x['vram_free_gib']} GiB VRAM free (Citron IQ3 256K needs ~17.4 + reserve)")
        if not x["rebar"]:
            notes.append(f"{x['card']}: Resizable BAR appears off (mapped arenas fall back to host memory)")
        if x["link"] != x["link_max"]:
            notes.append(f"{x['card']}: PCIe link {x['link']} below max {x['link_max']}")
    if report["memory"]["ram_total_gib"] < 30:
        notes.append("host RAM < 30 GiB: the 20.27 GiB PLE table will not stay cached alongside other workloads")
    for grp, pk in report["missing_for"].items():
        if pk:
            cmd = INSTALL_CMD.get(report.get("package_manager", "apt"), "apt install")
            notes.append(f"missing for {grp}: {cmd} {' '.join(pk)}")
    if (report["disk"]["used_pct"] or 0) > 85:
        notes.append("disk above 85% used")
    return notes


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx doctor."""
    p = argparse.ArgumentParser(prog="tbx doctor", description="read-only checks")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--sysfs", default="/sys", help="sysfs root (default /sys; tests use a fake tree)")
    p.add_argument("--proc", default="/proc", help="proc root (default /proc)")
    p.add_argument("--disk", default=None,
                   help="path whose filesystem usage is reported (default: the lab directory, or its nearest "
                        "existing parent)")
    p.add_argument("--lab", "--prefix", dest="lab", default=None,
                   help="lab directory to report (default: $TBX_LAB, else ~/.local/share/rx7900-toolbox)")
    p.add_argument("--health", action="append", default=[], help="URL to GET (repeatable), e.g. http://host:8080/health")
    a = p.parse_args(argv)
    rep = collect(a.sysfs, a.proc, a.health, a.disk, a.lab)
    rep["verdict"] = verdict(rep)
    if a.json:
        print(json.dumps(rep, indent=1))
        return 0
    print("== GPUs")
    if not rep["gpus"]:
        print("  no amdgpu cards found in sysfs")
    for x in rep["gpus"]:
        print(f"  {x['card']} {x['pci']} {x['name']}: VRAM {x['vram_used_gib']}/{x['vram_total_gib']} GiB used "
              f"(free {x['vram_free_gib']}), link {x['link']} (max {x['link_max']}), ReBAR {'on' if x['rebar'] else 'off'}, "
              f"perf {x['perf_level']}, cap {x['power_cap_w']} W (default {x['power_cap_default_w']} W)")
    for v in rep["vulkan"]:
        print(f"  vulkan GPU{v['index']}: {v.get('deviceName')} / {v.get('driverName')} {v.get('driverInfo')}")
    m = rep["memory"]
    dk = rep["disk"]
    disk_txt = (f"disk {dk['free_gib']} GiB free ({dk['used_pct']}% used) on {dk['path']}" if dk["free_gib"] is not None
                else f"disk usage unknown ({dk['path']})")
    print(f"== RAM {m['ram_available_gib']} GiB available of {m['ram_total_gib']}; {disk_txt}; CPUs {rep['cpu']['logical']}")
    print("== tools")
    for grp, d in rep["tools"].items():
        if isinstance(d, dict):
            print(f"  {grp}: " + " ".join(f"{k}{'' if ok else '(MISSING)'}" for k, ok in d.items()))
    print(f"  vulkan headers: {rep['tools']['vulkan_headers']}, ruby headers: {rep['tools']['ruby_headers']}")
    print(f"== backends (lab {rep['lab']})")
    for k, v in rep["binaries"].items():
        print(f"  {k}: {v['path']} {'ok' if v['exists'] else '(not built: tbx build ... --run)'}")
    sb = rep["sandbox"]
    cg = sb["systemd_user_cgroup"]
    print("== sandbox (optional; runs model-written code: router tbx_tests, bench/eval_*.py, trader eval)")
    print("  bwrap: " + (f"found ({sb['bwrap']['path']})" if sb["bwrap"]["found"] else "not found (optional)"))
    mem_name = "cgroup v2 memory controller" + (" for the user manager" if cg.get("memory_checked_on") == "user manager" else "")
    missing = [n for n, ok in (("systemd-run", cg["systemd_run"]), (mem_name, cg["memory_controller"]),
                               ("systemd user manager socket", cg["user_bus"])) if not ok]
    print("  systemd user cgroup: " + ("available" if cg["available"] else "not available (" + ", ".join(missing)
                                                                        + " missing; optional)"))
    if "health" in rep:
        print("== health: " + ", ".join(f"{u} -> {s}" for u, s in rep["health"].items()))
    print("== verdict")
    for n in rep["verdict"]:
        print("  - " + n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
