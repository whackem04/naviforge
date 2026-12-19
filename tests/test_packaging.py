"""pyproject.toml: PEP 621 metadata, naviforge package, toolbox compatibility shim, and installed layout."""
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

import naviforge
import toolbox
from naviforge.util import REPO_ROOT


class Pyproject(unittest.TestCase):
    def setUp(self):
        self.p = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())

    def test_metadata(self):
        proj = self.p["project"]
        self.assertEqual(proj["name"], "naviforge")
        self.assertEqual(proj["requires-python"], ">=3.11")
        self.assertEqual(proj["license"], "MIT")
        self.assertEqual(proj["authors"], [{"name": "Navi Forge contributors"}])
        self.assertEqual(proj["dynamic"], ["version"])
        self.assertEqual(self.p["tool"]["setuptools"]["dynamic"]["version"], {"attr": "naviforge.__version__"})
        self.assertRegex(naviforge.__version__, r"^\d+\.\d+\.\d+")
        self.assertEqual(toolbox.__version__, naviforge.__version__)
        self.assertEqual(self.p["tool"]["setuptools"]["packages"], ["naviforge", "toolbox"])

    def test_console_script_resolves(self):
        mod, func = self.p["project"]["scripts"]["tbx"].split(":")
        self.assertEqual(mod, "naviforge.cli")
        self.assertTrue(callable(getattr(importlib.import_module(mod), func)))

    def test_package_data_is_listed(self):
        globs = self.p["tool"]["setuptools"]["package-data"]["naviforge"]
        for f in (REPO_ROOT / "naviforge").rglob("*"):
            if f.is_file() and f.suffix not in (".py", ".pyc") and "__pycache__" not in f.parts:
                rel = f.relative_to(REPO_ROOT / "naviforge")
                self.assertTrue(any(rel.match(g) for g in globs), rel)

    def test_toolbox_shim_preserves_module_identity(self):
        from naviforge import bench as nf_bench, router as nf_router
        from toolbox import bench as tb_bench, router as tb_router
        self.assertIs(tb_router, nf_router)
        self.assertIs(tb_bench, nf_bench)


class InstalledWithoutCheckout(unittest.TestCase):
    """A non-editable pip install copies only naviforge/ and toolbox/; REPO_ROOT is then site-packages.
    Commands that need checkout files must say so instead of failing inside bash."""

    def run_installed(self, *args):
        site = tempfile.mkdtemp(prefix="tbx-site-")
        self.addCleanup(shutil.rmtree, site, True)
        for pkg in ("naviforge", "toolbox"):
            shutil.copytree(REPO_ROOT / pkg, os.path.join(site, pkg),
                            ignore=shutil.ignore_patterns("__pycache__"))
        env = {**os.environ, "PYTHONPATH": site, "XDG_DATA_HOME": os.path.join(site, "xdg")}
        cmd = [sys.executable, *(args if args[0] == "-c" else ("-m", "naviforge.cli", *args))]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=tempfile.gettempdir(), env=env), site

    def test_phase0_needs_the_checkout(self):
        r, _ = self.run_installed("bench", "phase0", "--dry-run")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("needs the source checkout", r.stderr + r.stdout)
        self.assertNotIn("No such file or directory", r.stderr)

    def test_eval_data_does_not_default_into_site_packages(self):
        r, site = self.run_installed("-c", "from naviforge import util; print(util.IN_CHECKOUT, util.EVAL_DATA_DIR)")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["False", os.path.join(site, "xdg", "naviforge", "evals")])

    def test_both_naviforge_and_toolbox_work_installed(self):
        r, _ = self.run_installed(
            "-c",
            "import naviforge, toolbox; from naviforge import router as nr; from toolbox import router as tr; "
            "assert nr is tr; print(naviforge.__version__, toolbox.__version__)"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(r.stdout.split()), 2)


class GitIgnore(unittest.TestCase):
    def test_no_source_directory_is_ignored(self):
        """build/ once matched evals/trader/build/, which then vanished from fresh git add -A imports."""
        import fnmatch
        pats = [ln.strip() for ln in (REPO_ROOT / ".gitignore").read_text().splitlines()
                if ln.strip() and not ln.startswith("#")]
        for rel in ("evals/trader/build/build_logic.py", "evals/trader/build/scrub.py"):
            self.assertTrue((REPO_ROOT / rel).is_file(), rel)
            parts = rel.split("/")
            for pat in pats:
                if pat.startswith("/"):
                    continue    # anchored to the repo root
                name = pat.rstrip("/")
                for part in parts[:-1] if pat.endswith("/") else parts:
                    self.assertFalse(fnmatch.fnmatch(part, name), (pat, rel))


if __name__ == "__main__":
    unittest.main()
