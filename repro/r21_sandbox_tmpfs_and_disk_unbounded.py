"""r21: generated code could fill host RAM through the sandbox's tmpfs mounts and the host disk through its workdir.

bwrap's /tmp, /dev, /sys and hidden-directory tmpfs mounts were writable; each defaults to half of RAM and no rlimit
counts tmpfs pages (256 MiB into each of eight took 2 GiB of host RAM). RLIMIT_FSIZE capped each file, not their
number, so the host workdir took 64 files of 16 MiB (1 GiB) from one run. Both apply to the router's opt-in code
execution on the serving box too.
Expected: the tmpfs mounts are read-only, /tmp and /dev/shm live in the workdir, and a quota kills the run."""
import os
import sys

from _fake import REPO, cannot_run, verdict

if os.geteuid() == 0:
    cannot_run("the sandbox refuses to run generated code as root")
sys.path.insert(0, str(REPO))
from naviforge import sandbox  # noqa: E402

if not sandbox.bwrap_works():
    cannot_run("needs a working bubblewrap")
lim = sandbox.Limits(timeout_s=30, cpu_s=30)
home = "open('/home/fill', 'wb').write(b'x' * (8 << 20))\n"
disk = "for i in range(8):\n    open('f%d' % i, 'wb').write(b'x' * (15 << 20))\n"
home_ok = sandbox.passes(home, lim)
disk_ok = sandbox.passes(disk, lim)
verdict(home_ok or disk_ok, "write 8 MiB into the /home tmpfs: %s; 120 MiB in 8 workdir files: %s"
        % ("allowed" if home_ok else "refused", "allowed" if disk_ok else "stopped"))
