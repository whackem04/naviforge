"""toolbox/grading.py: the published scores must not move when grading code changes.

StoredGrades re-grades every stored per-item result of the published GSM-Hard / MATH runs (922 items in
tests/data/stored_grades.jsonl: the run label, gold answer, the stored last 300 characters of the model output,
and the ok flag the run recorded) and fails listing every disagreement. MBPP / HumanEval runs are not in
the fixture: the stored text is truncated to 300 characters, so their code cannot be re-executed from it.
"""
import collections
import json
import os
import unittest

from toolbox import grading, mathgrade, router

DATA = os.path.join(os.path.dirname(__file__), "data", "stored_grades.jsonl")
CODE = grading.FENCE + "python\ndef f(x):\n    return x + 1\n" + grading.FENCE


def load():
    with open(DATA, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def regrade(row):
    if row["suite"] == "math":
        return grading.grade_math(row["answer"], row["text"])
    if row["suite"] == "gsmhard":
        return grading.grade_num_hard(row["answer"], row["text"])
    raise AssertionError(row["suite"])


class StoredGrades(unittest.TestCase):
    # correct / n exactly as the runs reported them (and as the docs quote them)
    PUBLISHED = {
        "modes-thinking-off/gsmhard-best_of_n": (84, 100), "modes-thinking-off/gsmhard-speed": (83, 100),
        "modes-thinking-off/gsmhard-verifier": (88, 100), "modes-thinking-off/math-best_of_n": (101, 120),
        "modes-thinking-off/math-speed": (101, 120), "modes-thinking-off/math-verifier": (105, 120),
        "thinking-on/math-speed": (243, 262),
    }

    def test_fixture_matches_published_totals(self):
        tally = collections.defaultdict(lambda: [0, 0])
        for row in load():
            tally[row["run"]][0] += row["ok"]
            tally[row["run"]][1] += 1
        self.assertEqual({k: tuple(v) for k, v in tally.items()}, self.PUBLISHED)

    def test_regrade_agrees_with_every_stored_item(self):
        rows = load()
        self.assertEqual(len(rows), 922)
        bad = [(r["run"], r["id"], r["ok"]) for r in rows if regrade(r) != r["ok"]]
        self.assertEqual(bad, [], f"{len(bad)} stored items now grade differently: {bad[:20]}")


class Variants(unittest.TestCase):
    """The two historical numeric graders really differ; keep both, documented, rather than merging."""

    def test_hard_vs_gsm8k_numeric(self):
        # relative tolerance (hard) vs absolute (gsm8k) on a large answer
        self.assertTrue(grading.grade_num_hard("1e9", "Answer: 1000000000.5"))
        self.assertFalse(grading.grade_num_gsm8k("1e9", "Answer: 1000000000.5"))
        # 'answer is 12' counts for hard, gsm8k needs ':' or '=' (it then falls back to the last number)
        self.assertTrue(grading.grade_num_hard("12", "the answer is 12, not 13"))
        self.assertFalse(grading.grade_num_gsm8k("12", "the answer is 12, not 13"))
        # boxed fallback only in the hard grader
        self.assertTrue(grading.grade_num_hard("7", "so \\boxed{7}. Check: 3+4 holds"))
        self.assertFalse(grading.grade_num_gsm8k("7", "so \\boxed{7}. Check: 3+4 holds"))

    def test_extract_code_first_vs_last(self):
        two = CODE + "\nthen\n" + grading.FENCE + "python\ndef f(x):\n    return x + 2\n" + grading.FENCE
        self.assertIn("x + 1", grading.extract_code(two, "first"))
        self.assertIn("x + 2", grading.extract_code(two, "last"))
        self.assertEqual(grading.extract_code("<think>a</think>no code"), "no code")
        with self.assertRaises(ValueError):
            grading.extract_code(CODE, "middle")

    def test_think_stripping(self):
        self.assertEqual(grading.strip_think("<think>x\ny</think> 42 "), "42")
        self.assertEqual(grading.strip_think("<think>x</think> 42 ", strip=False), " 42 ")
        self.assertEqual(grading.strip_think(None), "")

    def test_programs(self):
        self.assertEqual(grading.code_program(CODE, ["assert f(1) == 2"]),
                         "def f(x):\n    return x + 1\n\n\nassert f(1) == 2\n")
        mb = grading.mbpp_program({"tests": ["assert f(1) == 2"], "setup": "import math"}, CODE)
        self.assertTrue(mb.startswith("import math\ndef f(x):"))
        he = grading.humaneval_program({"entry_point": "g", "prompt": "def g():\n", "test": "def check(c): pass"}, "    return 1")
        self.assertTrue(he.startswith("def g():\n    return 1"))
        self.assertTrue(he.rstrip().endswith("check(g)"))


class SharedImplementations(unittest.TestCase):
    def test_router_and_evalh_use_grading(self):
        from toolbox import evalh
        self.assertIs(router.strip_think, grading.strip_think)
        self.assertIs(router.extract_answer, grading.extract_answer)
        self.assertIs(router.normalise, grading.normalise)
        self.assertIs(router.extract_code, grading.extract_code)
        self.assertIs(evalh.grade, grading.grade_item)

    def test_bench_scripts_use_grading(self):
        import importlib.util
        from toolbox.util import REPO_ROOT
        for name in ("eval_hard", "eval_modes"):
            spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "bench" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertIs(mod.grading, grading)
        self.assertTrue(mathgrade.grade("\\frac{1}{2}", "so \\boxed{\\frac12}"))


class SharedHelpers(unittest.TestCase):
    """strip_think / extract_code / wilson had copies in traderlib.py and bench/eval_hard.py; there is one
    implementation of each now (toolbox/grading.py, toolbox/stats.py) and the old names re-export it."""

    def test_one_implementation(self):
        import ast
        import sys
        from pathlib import Path

        from toolbox import grading, stats
        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root / "evals" / "trader"))
        import traderlib
        self.assertIs(traderlib.extract_code, grading.extract_code_largest)
        self.assertIs(traderlib.strip_think, grading.strip_think_last)
        self.assertIs(traderlib.wilson, stats.wilson)
        defs = {}
        for p in list((root / "naviforge").glob("*.py")) + list((root / "evals").rglob("*.py")) + list((root / "bench").glob("*.py")):
            for node in ast.walk(ast.parse(p.read_text())):
                if isinstance(node, ast.FunctionDef) and node.name in ("wilson", "strip_think", "strip_think_last",
                                                                       "extract_code", "extract_code_largest"):
                    defs.setdefault(node.name, []).append(p.relative_to(root).as_posix())
        # bench/ keeps thin named wrappers (published call sites); the logic lives in toolbox only
        for name, files in defs.items():
            impl = [f for f in files if not f.startswith("bench/")]
            self.assertEqual(len(impl), 1, (name, files))
            self.assertTrue(impl[0].startswith("naviforge/"), (name, files))

    def test_wilson_values(self):
        from toolbox import stats
        self.assertEqual(stats.wilson(0, 0), (0.0, 0.0))
        lo, hi = stats.wilson(72, 80)
        self.assertAlmostEqual(lo, 0.8146, places=3)
        self.assertLess(hi, 1.0)

