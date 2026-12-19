"""Every command module runs as 'python3 -m toolbox.<module>' (bench had main() but no __main__ guard, so
'python3 -m toolbox.bench summarize' exited 0 without doing anything; seven other modules had the same gap)."""
import subprocess
import sys
import unittest

from toolbox import cli
from toolbox.util import REPO_ROOT


class ModuleEntryPoints(unittest.TestCase):
    def test_help_through_python_dash_m(self):
        mods = sorted({m for m, _ in cli.COMMANDS.values()} | {"naviforge.thermal", "toolbox.thermal"})
        for mod in mods:
            with self.subTest(mod):
                r = subprocess.run([sys.executable, "-m", mod, "--help"], cwd=REPO_ROOT, capture_output=True,
                                   text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr[-500:])
                self.assertTrue(r.stdout.startswith("usage:"), (mod, r.stdout[:120]))


class RouterSplit(unittest.TestCase):
    """router.py was 1,319 lines; it is split by concern and still re-exports every public name."""

    def test_router_reexports_and_size(self):
        from toolbox import router, router_backend, router_http, router_split
        for mod in (router_backend, router_split, router_http):
            for name in dir(mod):
                obj = getattr(mod, name)
                if getattr(obj, "__module__", None) == mod.__name__:
                    self.assertIs(getattr(router, name), obj, name)
        for mod in (router, router_backend, router_split, router_http):
            n = len(open(mod.__file__).read().splitlines())
            self.assertLess(n, 700, mod.__name__)


if __name__ == "__main__":
    unittest.main()
