"""Single source of truth for on-disk locations (lab prefix, sources, build outputs, binaries).

Everything that builds, serves, tries or checks a backend resolves paths here, so the path a build writes is
the path serve/try/doctor read.

Lab prefix: --prefix/--lab argument > $TBX_LAB > ~/.local/share/rx7900-toolbox
Models:     {models} = $TBX_MODELS_DIR (deprecated alias $TBX_MODELS), else {lab}/models (tbx serve --models DIR;
            tbx try downloads here too)
Overrides:  $TBX_CITRON (Citron checkout root), $TBX_LLAMA_SERVER (llama-server binary)
"""
from __future__ import annotations

import os
import sys
from typing import IO
from pathlib import Path

DEFAULT_LAB = Path.home() / ".local" / "share" / "rx7900-toolbox"
LLAMA_FLAVORS = ("llama.cpp-vulkan", "llama.cpp-rocm")


def lab_dir(override: str | os.PathLike | None = None) -> Path:
    """Lab prefix: override, else $TBX_LAB, else ~/.local/share/rx7900-toolbox."""
    if override:
        return Path(os.path.expanduser(str(override)))
    env = os.environ.get("TBX_LAB")
    return Path(os.path.expanduser(env)) if env else DEFAULT_LAB


def src_dir(name: str, lab: str | os.PathLike | None = None) -> Path:
    """Source checkout of a backend recipe (tbx build clones here)."""
    return lab_dir(lab) / name / "src"


def build_dir(name: str, lab: str | os.PathLike | None = None) -> Path:
    """CMake build directory of a llama.cpp flavour (tbx build -B)."""
    return src_dir(name, lab) / "build"


def citron_root(lab: str | os.PathLike | None = None) -> Path:
    """Citron checkout directory under the lab."""
    env = os.environ.get("TBX_CITRON")
    return Path(os.path.expanduser(env)) if env else src_dir("citron", lab)


def citron_bin(lab: str | os.PathLike | None = None) -> Path:
    """Citron bin/ directory under the lab."""
    return citron_root(lab) / "bin" / "citron"


def citron_llama_bin_dir(lab: str | os.PathLike | None = None) -> Path:
    """Citron's bundled llama.cpp build (llama-bench / llama-quantize / llama-perplexity; its llama-server, built by
    rake reference, is not the one tbx serves)."""
    return citron_root(lab) / "build" / "llama-vulkan" / "bin"


def llama_server(lab: str | os.PathLike | None = None, flavor: str = "llama.cpp-vulkan") -> Path:
    """llama-server built by 'tbx build <flavor>' (or $TBX_LLAMA_SERVER)."""
    env = os.environ.get("TBX_LLAMA_SERVER")
    if env:
        return Path(os.path.expanduser(env))
    if flavor not in LLAMA_FLAVORS:
        raise ValueError(f"unknown llama.cpp flavour {flavor}")
    return build_dir(flavor, lab) / "bin" / "llama-server"


_WARNED_TBX_MODELS = False


def models_dir(lab: str | os.PathLike | None = None) -> Path:
    """$TBX_MODELS_DIR, else the deprecated $TBX_MODELS (what tbx try used to read; still honoured, with a
    warning), else {lab}/models. tbx try, tbx serve and every preset's {models} all come through here."""
    global _WARNED_TBX_MODELS
    env = os.environ.get("TBX_MODELS_DIR")
    if not env and os.environ.get("TBX_MODELS"):
        env = os.environ["TBX_MODELS"]
        if not _WARNED_TBX_MODELS:
            _WARNED_TBX_MODELS = True
            print("warning: TBX_MODELS is deprecated; set TBX_MODELS_DIR instead", file=sys.stderr)
    return Path(os.path.expanduser(env)) if env else lab_dir(lab) / "models"


def logs_dir(lab: str | os.PathLike | None = None) -> Path:
    """Log directory under the lab."""
    return lab_dir(lab) / "logs"


def expand(p: str, lab: str | os.PathLike | None = None, extra: dict | None = None) -> str:
    """Expand preset variables ({model}, {draft}, ... from extra; may themselves use {models}/{lab}), then
    {models} and {lab}, then ~."""
    out = p
    for _ in range(3):   # variables may refer to other variables
        for k, v in (extra or {}).items():
            out = out.replace("{" + k + "}", str(v))
    out = out.replace("{models}", str(models_dir(lab))).replace("{lab}", str(lab_dir(lab)))
    return os.path.expanduser(out)


def binaries(lab: str | os.PathLike | None = None) -> dict:
    """Where each backend binary is expected and whether it exists (for doctor)."""
    out = {"citron": citron_bin(lab)}
    for f in LLAMA_FLAVORS:
        out[f + " llama-server"] = llama_server(lab, f)
    return {k: {"path": str(v), "exists": v.exists()} for k, v in out.items()}


def private_dir(p: str | os.PathLike) -> Path:
    """mkdir -p with mode 0700 for the leaf (caches, headers, logs may name private models or prompts)."""
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass
    return p


def private_open(p: str | os.PathLike, mode: str = "wb") -> IO:
    """open() that creates the file 0600 (respects append/write modes; never widens an existing file)."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if "a" in mode else os.O_TRUNC)
    return open(os.open(str(p), flags, 0o600), mode)
