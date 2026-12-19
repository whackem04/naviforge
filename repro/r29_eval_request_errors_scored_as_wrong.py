"""r29: tbx eval run scored failed requests as wrong answers and exited 0.

Against a dead, unauthorised or misconfigured endpoint every item failed, and the run reported "0/N = 0.0%" with
exit status 0 and nothing in the results file to show that no request was answered, so a broken setup read as a
model that got everything wrong. The trader eval already keeps these apart (r23). Expected: failed requests are
counted and listed with their error, a warning says the accuracy is not the model's, and the exit status is 3."""
import contextlib
import io
import json
import socket
import sys
import tempfile
from pathlib import Path

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import evalh  # noqa: E402

with socket.socket() as s:   # a port nothing listens on
    s.bind(("127.0.0.1", 0))
    dead = f"http://127.0.0.1:{s.getsockname()[1]}"
with tempfile.TemporaryDirectory() as d:
    suite, out = Path(d) / "s.jsonl", Path(d) / "r.json"
    suite.write_text("".join(json.dumps({"id": f"q{i}", "prompt": "1+1", "answer": "2", "grader": "number"}) + "\n"
                             for i in range(3)))
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        rc = evalh.main(["run", "--url", dead, "--suite", str(suite), "--out", str(out)])
    res = json.loads(out.read_text())
recorded = res.get("errors", 0)
verdict(rc == 0 or not recorded,
        f"3 requests to a dead endpoint: exit {rc}, {res['correct']}/{res['n']} correct, errors recorded: {recorded}"
        + (", warned" if "failed" in err.getvalue() else ", no warning"))
