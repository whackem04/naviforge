"""evals/trader/build/scrub.py --check: exit 2 without the private table, 0 when clean, 1 when tasks would change."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRUB = ROOT / "evals" / "trader" / "build" / "scrub.py"
TASKS = ROOT / "evals" / "trader" / "tasks"


def _digest():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(TASKS.glob("*.jsonl"))}


class ScrubCheck(unittest.TestCase):
    def run_check(self, table):
        d = tempfile.mkdtemp(prefix="tbx-scrub-")
        path = Path(d, "trader_scrub.json")
        if table is not None:
            path.write_text(json.dumps(table))
        self.addCleanup(lambda: (path.unlink(missing_ok=True), os.rmdir(d)))
        before = _digest()
        r = subprocess.run([sys.executable, str(SCRUB), "--check"], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "TBX_TRADER_SCRUB": str(path)})
        self.assertEqual(_digest(), before, "--check must never write the task files")
        return r

    def test_missing_table_exits_2(self):
        r = self.run_check(None)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("cannot check; nothing was written", r.stderr)

    def test_clean_exits_0(self):
        r = self.run_check({"text": [["no such private string \u2603", "x"]], "tickers": [], "restore": []})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 of", r.stdout)

    def test_dirty_exits_1(self):
        r = self.run_check({"text": [["import ", "IMPORT "]], "tickers": [], "restore": []})
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("would change", r.stdout)


if __name__ == "__main__":
    unittest.main()
