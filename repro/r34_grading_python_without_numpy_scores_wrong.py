"""r34: a grading Python without numpy/pandas scored correct answers as wrong, with exit status 0.

The trader eval grades with --python, default the interpreter running it. The reference rig's system Python 3.14
has neither numpy nor pandas, and grade-reference there reported 23 problems, all ModuleNotFoundError. In a real
run nothing checked this: a "perfect model" whose every answer is the reference scored 35/58 coding, exit 0, with
no request errors, so a setup problem read as the model's mistakes. Expected: the run imports numpy and pandas
inside the grading sandbox first and stops with a setup error before any request."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from _fake import REPO, cannot_run, verdict

sys.path.insert(0, str(REPO / "evals" / "trader"))
import run_trader_eval as R  # noqa: E402

L = R.L
if os.geteuid() == 0 or not L._sandbox().bwrap_works():
    cannot_run("needs a working bubblewrap and a non-root user")
tasks = [t for t in R.load_suite("coding", False) if "numpy" in t["reference"] or "pandas" in t["reference"]]
refs = {t["id"]: t["reference"] for t in tasks}
R.load_suite = lambda *a, **k: tasks
R.build_body = lambda task, *a, **k: {"task_id": task["id"]}
R.post = lambda url, body, timeout: {"choices": [{"message": {"content": L.FENCE + "python\n" + refs[body["task_id"]]
                                                              + "\n" + L.FENCE}, "finish_reason": "stop"}],
                                     "usage": {"completion_tokens": 1}}
with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", os.path.join(d, "v")], check=True)
    out = os.path.join(d, "run")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        rc = R.main(["run", "--base-url", "http://unused", "--suite", "coding", "--retries", "0",
                     "--python", os.path.join(d, "v", "bin", "python"), "--out", out])
    if os.path.exists(out + ".results.json"):
        res = json.loads(Path(out + ".results.json").read_text())["results"]
        verdict(rc == 0, f"every answer is the reference, graded without numpy/pandas: exit {rc}, "
                f"{sum(r['ok'] for r in res)}/{len(res)} scored correct, request errors {sum(bool(r['error']) for r in res)}")
verdict(False, f"grading Python without numpy/pandas: exit {rc} before any request ({err.getvalue().strip()[:90]}...)")
