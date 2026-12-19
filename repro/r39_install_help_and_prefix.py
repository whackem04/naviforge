"""r39: install.sh --help failed outside the checkout, and a custom --prefix did not reach the next commands.

install.sh cd's into its own directory and then ran `sed -n 2,5p "$0"`, so `bash navi-forge/install.sh --help` from
the parent directory printed "sed: can't read navi-forge/install.sh" and exited 2 (set -e) with no help. And with
`--prefix DIR` it built into DIR but ended with "done. Next: ./tbx try ...", while tbx try / serve / doctor look in
$TBX_LAB or ~/.local/share/rx7900-toolbox: the next command did not find the build it had just made. Expected:
--help works from any directory, and a prefix other than that lab is passed on (export TBX_LAB=...)."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from _fake import REPO, cannot_run, verdict

if not any(shutil.which(pm) for pm in ("apt-get", "dnf", "pacman")):
    cannot_run("install.sh needs apt-get, dnf or pacman to reach its plan")
env = {k: v for k, v in os.environ.items() if k != "TBX_LAB"}
problems = []
rel = os.path.relpath(Path(REPO) / "install.sh", Path(REPO).parent)
r = subprocess.run(["bash", rel, "--help"], cwd=Path(REPO).parent, capture_output=True, text=True, env=env, timeout=60)
if r.returncode != 0 or "One-command setup" not in r.stdout:
    problems.append(f"--help from the parent directory: exit {r.returncode}, {(r.stderr or r.stdout).strip()[:60]!r}")
with tempfile.TemporaryDirectory() as home:
    prefix = os.path.join(home, "lab2")
    r = subprocess.run(["bash", str(Path(REPO) / "install.sh"), "--prefix", prefix], capture_output=True, text=True,
                       env={**env, "HOME": home}, timeout=120)
    if f"export TBX_LAB={prefix}" not in r.stdout:
        problems.append("a dry run with --prefix never says that later tbx commands need TBX_LAB set to it")
verdict(bool(problems), "; ".join(problems) if problems else
        "--help works from any directory; a custom --prefix is passed on as export TBX_LAB=<prefix>")
