"""r30: one absurd usage count still crashed tbx eval run after every item was graded.

Round 11 made non-numeric completion_tokens count as 0, but a numeric one too large for a float (a 400-digit JSON
integer from a broken or hostile server) was summed as-is, and the tokens/s division raised OverflowError at the end
of the run, so the whole run's results were lost. Expected: counts outside 0..2^31 count as 0."""
import json
import sys
import tempfile
from pathlib import Path

from _fake import REPO, backend, verdict

sys.path.insert(0, str(REPO))
from naviforge import evalh  # noqa: E402

reply = json.dumps({"choices": [{"message": {"content": "Answer: 2"}}], "usage": {"completion_tokens": 10 ** 400}})
url, httpd = backend(lambda body: (200, reply.encode()))
try:
    with tempfile.TemporaryDirectory() as d:
        suite = Path(d) / "s.jsonl"
        suite.write_text(json.dumps({"id": "q", "prompt": "1+1", "answer": "2", "grader": "number"}) + "\n")
        try:
            res = evalh.run_suite(url, suite, None, None, None, 8, None)
            detail = f"run finished: {res['correct']}/1 correct, {res['completion_tokens']} tokens counted"
            crashed = False
        except OverflowError as e:
            detail, crashed = f"OverflowError after grading ({e})", True
finally:
    httpd.shutdown()
verdict(crashed, "completion_tokens = 10**400: " + detail)
