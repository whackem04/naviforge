"""Run every repro script and print one line each. Exit 1 if any bug reproduces.

  python3 repro/run_all.py                 # against this checkout
  NF_REPO=/path/to/checkout python3 repro/run_all.py"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {0: "fixed", 1: "BUG", 2: "skip"}
# Every repro runs with a private TMPDIR, removed at the end, as tools/run_tests.py does for the tests: a repro that
# crashes, or one that never cleaned up (r14, r23), left its temporary files in /tmp on every check.sh run.
TMP = tempfile.mkdtemp(prefix="tbx-repros-")
ENV = {**os.environ, "TMPDIR": TMP}
worst = 0
for script in sorted(HERE.glob("r[0-9][0-9]_*.py")):
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, cwd=HERE,
                           env=ENV)
        rc, out = r.returncode, (r.stdout.strip().splitlines() or [r.stderr.strip()[-200:]])[-1]
    except subprocess.TimeoutExpired:
        rc, out = 1, "timed out"
    if rc == 1 and not out.startswith("BUG REPRODUCED"):
        label = "ERROR"   # the script itself crashed: not evidence either way
    else:
        label = LABEL.get(rc, f"rc={rc}")
    print(f"{label:6} {script.stem}: {out}")
    worst = max(worst, 1 if rc not in (0, 2) else 0)
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(worst)
