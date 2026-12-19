"""r11: builds and model downloads are not pinned or verified.

  (a) build.RECIPES pins Citron by the short hash "1dae5ce" (ambiguous as the repo grows; a full 40-hex commit is
      needed for a reproducible, tamper-evident build).
  (b) trycmd.download fetches huggingface.co/.../resolve/main/... (a moving branch) ...
  (c) ... and never checks the sha256 that toolbox/data/catalog.json already lists, so a corrupted or swapped
      file is accepted.
Network is not used: curl is replaced by a stub that writes wrong bytes. Expected: (a) a 40-hex rev, (b) a URL
pinned to a commit, (c) download raises on a sha256 mismatch for a catalog file."""
import re
import subprocess
import tempfile
from pathlib import Path

from _fake import verdict
from toolbox import build, trycmd
from toolbox.util import load_catalog

problems = []
rev = build.RECIPES["citron"]["rev"]
if not re.fullmatch(r"[0-9a-f]{40}", rev):
    problems.append(f"Citron pinned by {rev!r}, not a full commit")

model = next(m for m in load_catalog()["models"] if m["id"] == "gsq-rco-iq3_xxs")
urls = []


def fake_curl(cmd, *a, **k):
    if cmd and cmd[0] == "curl":
        urls.append(cmd[-1])
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"not the model you pinned")
        return subprocess.CompletedProcess(cmd, 0)
    return subprocess.run(cmd, *a, **k)


trycmd.subprocess.run, real_run = fake_curl, trycmd.subprocess.run
trycmd.shutil.which, real_which = (lambda name: "/usr/bin/" + name), trycmd.shutil.which
try:
    with tempfile.TemporaryDirectory() as d:
        try:
            trycmd.download(model["hf_repo"], [model["target"]["path"]], Path(d))
            problems.append("corrupted download accepted (sha256 in catalog.json not checked)")
        except (SystemExit, ValueError, OSError) as e:
            print(f"download refused: {e}")
finally:
    trycmd.subprocess.run, trycmd.shutil.which = real_run, real_which
if any("/resolve/main/" in u for u in urls):
    problems.append("download URL uses the moving 'main' branch")
verdict(bool(problems), "; ".join(problems) or "pinned and verified")
