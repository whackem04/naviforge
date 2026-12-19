"""tbx build recipes (GPU validation, Dec 15)."""
import unittest
from pathlib import Path

from toolbox import build


def cmds(name="citron"):
    return [c for c, _ in build.plan(name, Path("/opt/lab"), 4)]


class CitronRecipe(unittest.TestCase):
    def test_chat_ui_is_built(self):
        """bin/citron --listen refuses to start without the bundled chat UI ('Build the llama.cpp chat UI with rake
        chat_ui'); rake compile alone does not build it, so a fresh tbx build could not be served."""
        flat = [" ".join(c) for c in cmds()]
        i_compile = next(i for i, c in enumerate(flat) if c.endswith("rake compile"))
        i_ui = next(i for i, c in enumerate(flat) if c.endswith("rake chat_ui"))
        self.assertGreater(i_ui, i_compile)


class PatchStack(unittest.TestCase):
    """Re-running tbx build after the patches are applied must be a no-op (the per-patch reverse check failed
    once 0002 had edited lines that 0001 added, so 0001 was re-applied and the build stopped)."""

    def setUp(self):
        import shutil
        import subprocess
        import tempfile
        if not shutil.which("git") or not shutil.which("bash"):
            self.skipTest("needs git and bash")
        self.run_ = lambda *a, **k: subprocess.run(*a, capture_output=True, text=True, **k)
        self.tmp = Path(tempfile.mkdtemp(prefix="tbx build "))          # a space in every path on purpose
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)    # there was no tearDown: 4 dirs left per run
        self.src = self.tmp / "src"
        self.src.mkdir()
        # commit.gpgsign=false: a developer who signs commits by default got 5 errors here (or a signing prompt)
        g = ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "-C", str(self.src)]
        self.run_(["git", "init", "-q", str(self.src)], check=True)
        (self.src / "f.c").write_text("one\ntwo\nthree\n")
        self.run_(g + ["add", "f.c"], check=True)
        self.run_(g + ["commit", "-qm", "base"], check=True)
        pdir = self.tmp / "my patches"
        pdir.mkdir()
        (self.src / "f.c").write_text("one\ntwo patched by 0001\nthree\n")
        (pdir / "0001.patch").write_text(self.run_(g + ["diff"], check=True).stdout)
        self.run_(g + ["commit", "-qam", "p1"], check=True)
        (self.src / "f.c").write_text("one\ntwo patched by 0001 and 0002\nthree\n")   # 0002 edits 0001's line
        (pdir / "0002.patch").write_text(self.run_(g + ["diff"], check=True).stdout)
        self.run_(g + ["reset", "-q", "--hard", "HEAD~1"], check=True)
        self.patches = [str(pdir / "0001.patch"), str(pdir / "0002.patch")]

    def apply(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = build.apply_patch_stack(self.src, self.patches)
        return type("R", (), {"returncode": rc, "stdout": buf.getvalue(), "stderr": buf.getvalue()})()

    def test_apply_then_rerun_is_a_noop(self):
        r1 = self.apply()
        self.assertEqual(r1.returncode, 0, r1.stderr)
        want = "one\ntwo patched by 0001 and 0002\nthree\n"
        self.assertEqual((self.src / "f.c").read_text(), want)
        r2 = self.apply()
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("already applied", r2.stdout)
        self.assertEqual((self.src / "f.c").read_text(), want)

    def test_old_per_patch_check_failed_on_rerun(self):
        """The bug itself: after both patches, 0001 alone neither reverses nor applies."""
        self.assertEqual(self.apply().returncode, 0)
        rev = self.run_(["git", "-C", str(self.src), "apply", "--reverse", "--check", self.patches[0]])
        fwd = self.run_(["git", "-C", str(self.src), "apply", "--check", self.patches[0]])
        self.assertNotEqual(rev.returncode, 0)
        self.assertNotEqual(fwd.returncode, 0)

    def test_partly_applied_tree_fails_with_a_hint(self):
        self.run_(["git", "-C", str(self.src), "apply", self.patches[0]], check=True)
        r = self.apply()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("checkout -- .", r.stderr)

    def test_plan_uses_one_stack_step(self):
        steps = [c for c in cmds() if "--apply-patches" in c]
        self.assertEqual(len(steps), 1)
        self.assertTrue(steps[0][-2].endswith("0001-navi31-xt-gre-and-CITRON_GPU.patch"))
        self.assertTrue(steps[0][-1].endswith("0002-layer-split.patch"))

    def test_cli_entry_point(self):
        """The plan runs it as python -m toolbox.build --apply-patches SRC PATCH...; a re-run exits 0."""
        import sys
        cmd = [sys.executable, "-m", "toolbox.build", "--apply-patches", str(self.src), *self.patches]
        from toolbox.util import REPO_ROOT
        for _ in range(2):
            r = self.run_(cmd, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("already applied", r.stdout)


if __name__ == "__main__":
    unittest.main()


class PinnedDownloads(unittest.TestCase):
    """At the pinned llama.cpp, LLAMA_USE_PREBUILT_UI defaults to ON: building llama-server downloads its chat page from
    the Hugging Face bucket ggml-org/llama-ui ("latest" if the build number has none), checked only against a hash from
    the same bucket. The README said every step but Citron's rake chat_ui was pinned."""

    def test_llama_cpp_recipes_do_not_download_the_chat_page(self):
        for name in ("llama.cpp-vulkan", "llama.cpp-rocm"):
            configure = next(c for c in cmds(name) if "-S" in c)
            self.assertIn("-DLLAMA_USE_PREBUILT_UI=OFF", configure, name)

    def test_readme_names_every_step_that_downloads(self):
        text = (Path(build.__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        for step in ("rake chat_ui", "rake reference", "-DLLAMA_USE_PREBUILT_UI=OFF"):
            self.assertIn(step, text)
        self.assertNotIn("One build step is not pinned", text)

    def test_jobs_must_be_positive(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            build.main(["llama.cpp-vulkan", "--jobs", "0"])
        self.assertEqual(cm.exception.code, 2)
