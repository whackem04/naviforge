"""CI pins its actions by full commit SHA and its pip packages by exact version (they were tags / unpinned)."""
import re
import unittest

from toolbox.util import REPO_ROOT

WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))


class CiPins(unittest.TestCase):
    def test_actions_are_pinned_by_sha(self):
        self.assertTrue(WORKFLOWS)
        for wf in WORKFLOWS:
            for ln in wf.read_text().splitlines():
                m = re.match(r"\s*-?\s*uses:\s*(\S+)", ln)
                if m:
                    self.assertRegex(m.group(1), r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$", (wf.name, ln))
                    self.assertRegex(ln, r"#\s*v\d", (wf.name, "keep the tag in a comment", ln))

    def test_pip_installs_are_pinned(self):
        for wf in WORKFLOWS:
            for ln in wf.read_text().splitlines():
                if "pip install" in ln:
                    self.assertRegex(ln, r"pip install -r tools/ci-requirements\.txt", (wf.name, ln))
        reqs = [ln.strip() for ln in (REPO_ROOT / "tools" / "ci-requirements.txt").read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
        self.assertEqual({r.split("==")[0] for r in reqs}, {"pytest", "numpy", "pandas"})
        for r in reqs:
            self.assertRegex(r, r"^[A-Za-z0-9_.-]+==\d+(\.\d+)+$", r)


if __name__ == "__main__":
    unittest.main()
