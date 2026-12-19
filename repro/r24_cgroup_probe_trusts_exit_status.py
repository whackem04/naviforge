"""r24: cgroup_memory_works() reported a memory cgroup the kernel was not enforcing.

The probe ran `systemd-run --scope -p MemoryMax=64M true` and trusted exit status 0, but systemd accepts MemoryMax
even where it cannot apply it (memory controller not delegated to the user manager, or disabled at boot with
cgroup_disable=memory), so require_cgroup could pass with memfd and SysV shm still unbounded. Expected: the probe
reads memory.max (and memory.swap.max) in its own scope and only accepts the limit it asked for.
Emulated without systemd: systemd-run exits 0 and the scope's memory.max reads "max"."""
import subprocess
import sys
from unittest import mock

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import sandbox  # noqa: E402

sandbox._CGROUP.clear()
with mock.patch.object(sandbox.shutil, "which", return_value="/usr/bin/systemd-run"), \
     mock.patch.object(sandbox, "Path", lambda p: mock.Mock(is_file=lambda: True)), \
     mock.patch.object(sandbox.subprocess, "run",
                       lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "max\nmax\n", "")):
    works = sandbox.cgroup_memory_works()
verdict(works, "probe with MemoryMax accepted but not enforced (memory.max = max): cgroup_memory_works() = %s" % works)
