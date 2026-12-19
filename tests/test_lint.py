"""tools/lint.py: unused-import check honors '# noqa' / '# noqa: F401'."""
import ast
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("nf_lint", ROOT / "tools" / "lint.py")
lint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint)


def unused(src):
    return sorted(msg for _, msg in lint.unused_imports(ast.parse(src), src))


class NoqaF401(unittest.TestCase):
    def test_noqa_suppresses_unused_import(self):
        self.assertEqual(unused("import os  # noqa: F401\n"), [])
        self.assertEqual(unused("import os  # noqa\n"), [])
        self.assertEqual(unused("import os  # noqa: E402, F401\n"), [])
        self.assertEqual(unused("from math import floor  # NOQA: f401\n"), [])

    def test_other_codes_do_not_suppress(self):
        self.assertEqual(unused("import json  # noqa: E501\n"), ["unused import json"])
        self.assertEqual(unused("import re\n"), ["unused import re"])

    def test_multiline_import(self):
        src = "from math import (\n    floor,  # noqa: F401\n    ceil,\n)\n"
        self.assertEqual(unused(src), [])
        src = "from math import (\n    floor,\n    ceil,\n)\n"
        self.assertEqual(unused(src), ["unused import ceil", "unused import floor"])


if __name__ == "__main__":
    unittest.main()
