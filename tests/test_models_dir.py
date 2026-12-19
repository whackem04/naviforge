import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolbox import paths, trycmd


class ModelsDirSingleSource(unittest.TestCase):
    def env(self, **kv):
        base = {k: v for k, v in os.environ.items() if k not in ("TBX_MODELS", "TBX_MODELS_DIR", "TBX_LAB")}
        return mock.patch.dict(os.environ, {**base, **kv}, clear=True)

    def test_precedence_and_deprecated_alias(self):
        with tempfile.TemporaryDirectory() as lab:
            with self.env(TBX_LAB=lab):
                self.assertEqual(paths.models_dir(), Path(lab) / "models")
            with self.env(TBX_LAB=lab, TBX_MODELS="/old"), mock.patch.object(paths, "_WARNED_TBX_MODELS", False):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(paths.models_dir(), Path("/old"))
                    paths.models_dir()
                self.assertEqual(err.getvalue().count("TBX_MODELS is deprecated"), 1)
            with self.env(TBX_LAB=lab, TBX_MODELS="/old", TBX_MODELS_DIR="/new"):
                self.assertEqual(paths.models_dir(), Path("/new"))

    def run_resolve(self, lab, legacy=None):
        seen = {}

        def fake_download(repo, files, dest, **kw):
            seen["dest"] = dest
            return dest / "x"
        with self.env(TBX_LAB=lab), \
                mock.patch.object(trycmd, "hf_files", lambda repo, *a, **k: [{"type": "file", "path": "m-Q4.gguf", "size": 4}]), \
                mock.patch.object(trycmd, "hf_revision", lambda repo: "a" * 40, create=True), \
                mock.patch.object(trycmd, "download", fake_download), \
                mock.patch.object(trycmd, "LEGACY_MODELS", Path(legacy or "/nonexistent")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            got = trycmd.resolve("o/r:Q4", None)
        return seen.get("dest"), got

    def test_try_downloads_where_presets_read(self):
        with tempfile.TemporaryDirectory() as lab:
            dest, _ = self.run_resolve(lab)
            self.assertEqual(dest, Path(lab) / "models")

    def test_model_in_old_cache_is_still_found(self):
        with tempfile.TemporaryDirectory() as lab, tempfile.TemporaryDirectory() as old:
            f = Path(old) / "o__r" / "m-Q4.gguf"
            f.parent.mkdir()
            f.write_bytes(b"GGUF")
            dest, got = self.run_resolve(lab, legacy=old)
            self.assertIsNone(dest)          # no new download
            self.assertEqual(got, f)


if __name__ == "__main__":
    unittest.main()
