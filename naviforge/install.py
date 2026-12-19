"""Driver / dependency installer. Dry-run by default: prints exactly what it would run.

Knows apt (Debian/Ubuntu), dnf (Fedora/RHEL) and pacman (Arch); the package manager is detected, or forced
with --pm.
"""
from __future__ import annotations

import argparse

from .util import read_text, run, which

PMS = ("apt", "dnf", "pacman")
PROFILES = {
    "radv": {
        "apt": ["mesa-vulkan-drivers", "vulkan-tools", "libvulkan-dev"],
        "dnf": ["mesa-vulkan-drivers", "vulkan-tools", "vulkan-loader-devel", "vulkan-headers"],
        "pacman": ["vulkan-radeon", "vulkan-tools", "vulkan-icd-loader", "vulkan-headers"],
        "note": "Mesa RADV is AMD's supported Linux Vulkan driver (AMDVLK was discontinued in 2025)."},
    "citron": {
        "apt": ["ruby", "ruby-dev", "rake", "ruby-webrick", "spirv-tools", "glslc", "libvulkan-dev",
                "cmake", "build-essential", "git", "git-lfs", "unzip", "libgomp1", "bubblewrap"],
        "dnf": ["ruby", "ruby-devel", "rubygem-rake", "rubygem-webrick", "spirv-tools", "glslc", "vulkan-loader-devel",
                "vulkan-headers", "cmake", "gcc", "gcc-c++", "make", "git", "git-lfs", "unzip", "libgomp", "bubblewrap"],
        "pacman": ["ruby", "ruby-rake", "ruby-webrick", "spirv-tools", "shaderc", "vulkan-icd-loader", "vulkan-headers",
                   "cmake", "base-devel", "git", "git-lfs", "unzip", "bubblewrap"],
        "note": "Citron = Ruby + C + GLSL; spirv-as/spirv-dis come from spirv-tools; WEBrick serves --listen."},
    "llama.cpp-vulkan": {
        "apt": ["cmake", "build-essential", "git", "glslc", "libvulkan-dev", "spirv-headers"],
        "dnf": ["cmake", "gcc-c++", "make", "git", "glslc", "vulkan-loader-devel", "vulkan-headers", "spirv-headers-devel"],
        "pacman": ["cmake", "base-devel", "git", "shaderc", "vulkan-icd-loader", "vulkan-headers", "spirv-headers"],
        "note": "Vulkan build of llama.cpp."},
    "rocm": {
        "apt": [], "dnf": [], "pacman": [],
        "note": ("ROCm is optional (Vulkan profiles do not need it). Ubuntu/Debian: AMD's amdgpu-install "
                 "(sudo amdgpu-install --usecase=rocm --no-dkms, installer .deb from repo.radeon.com); "
                 "Fedora: dnf install rocm; Arch: pacman -S rocm-hip-sdk.")},
}
COMMANDS = {
    "apt": (["sudo", "apt-get", "update"], ["sudo", "apt-get", "install", "-y"]),
    "dnf": (None, ["sudo", "dnf", "install", "-y"]),
    "pacman": (None, ["sudo", "pacman", "-S", "--needed", "--noconfirm"]),
}


def detect_pm() -> str | None:
    """The system package manager: apt, dnf or pacman."""
    for pm, tool in (("apt", "apt-get"), ("dnf", "dnf"), ("pacman", "pacman")):
        if which(tool):
            return pm
    return None


def distro() -> str:
    """Distribution id and version from /etc/os-release."""
    text = read_text("/etc/os-release", "") or ""
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip('"')
    return "unknown"


def packages(profiles: list[str], pm: str) -> list[str]:
    """Package names for the requested install profiles and package manager."""
    return sorted({p for prof in profiles for p in PROFILES[prof][pm]})


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx install."""
    ap = argparse.ArgumentParser(prog="tbx install", description=__doc__)
    ap.add_argument("profiles", nargs="+", choices=sorted(PROFILES), help="what to install")
    ap.add_argument("--pm", choices=PMS, help="package manager (default: detected)")
    ap.add_argument("--apply", action="store_true", help="actually run the package manager (needs sudo)")
    a = ap.parse_args(argv)
    pm = a.pm or detect_pm()
    print(f"distro: {distro()}, package manager: {pm or 'none found'}")
    if pm is None:
        print("error: no supported package manager (apt-get, dnf, pacman); pass --pm to print a plan anyway")
        return 2
    for p in a.profiles:
        print(f"[{p}] {PROFILES[p]['note']}")
    pkgs = packages(a.profiles, pm)
    if not pkgs:
        return 0
    refresh, install = COMMANDS[pm]
    rc = run(refresh, dry_run=not a.apply) if refresh else 0
    rc = rc or run([*install, *pkgs], dry_run=not a.apply)
    if not a.apply:
        print("(dry run; re-run with --apply to install)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
