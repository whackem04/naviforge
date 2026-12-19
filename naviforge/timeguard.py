"""Time guard for rigs that share GPUs with a scheduled production server (optional, off by default).

The window comes from a rig file (naviforge/rig.py, e.g. configs/rigs/example.toml); without one nothing is blocked.
"""
from __future__ import annotations

from datetime import datetime

from . import rig as rigmod


def gpu_work_allowed(rig: dict | None, when: datetime | None = None, block: str = "gpu_block") -> tuple[bool, str]:
    """Whether GPU work may start now under a rig profile's time window; returns (ok, reason)."""
    if not rig:
        return True, "no rig profile (no time guard)"
    blocked, why = rigmod.in_block(rig, block, when)
    return (False, why) if blocked else (True, why)
