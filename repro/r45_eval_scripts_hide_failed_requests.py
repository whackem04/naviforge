"""r45: bench/eval_modes.py and bench/eval_hard.py exited 0 when requests failed.

A failed request is graded as an empty, wrong answer. eval_hard counted them ("errors") but still exited 0;
eval_modes did not count them at all and, in speed mode, dropped the error from the item too, so a run against a
router that was down looked exactly like a model that answered everything wrong (accuracy 0.0, exit 0). tbx eval run
was fixed for the same thing in round 11 (exit 3). Expected: both scripts count failed requests and exit 3."""
import json
import os
import socket
import subprocess
import sys
import tempfile

from _fake import REPO, verdict

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    dead = f"http://127.0.0.1:{s.getsockname()[1]}"   # closed again below: connections are refused
problems = []
with tempfile.TemporaryDirectory() as d:
    data = os.path.join(d, "q.jsonl")
    with open(data, "w") as fh:
        fh.write('{"id": "a", "prompt": "What is 2+2?", "answer": "4"}\n{"id": "b", "prompt": "3+3?", "answer": "6"}\n')
    for script, suite in (("eval_modes.py", "gsm8k"), ("eval_hard.py", "gsmhard")):
        out = os.path.join(d, script + ".json")
        r = subprocess.run([sys.executable, str(REPO / "bench" / script), "run", dead, suite, data, "speed", out],
                           capture_output=True, text=True, timeout=120)
        try:
            errors = json.load(open(out)).get("errors")
        except (OSError, ValueError):
            errors = "no result file"
        if r.returncode != 3 or errors != 2:
            problems.append(f"{script}: exit {r.returncode}, errors={errors}")
verdict(bool(problems), "router down, 2 of 2 requests failed -> " + "; ".join(problems) if problems
        else "router down: both scripts report errors=2 and exit 3")
