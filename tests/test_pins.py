import contextlib
import hashlib
import io
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolbox import build, trycmd
from toolbox.util import load_catalog

HEX40 = re.compile(r"[0-9a-f]{40}")


class Pins(unittest.TestCase):
    def test_citron_and_catalog_are_pinned_to_full_commits(self):
        self.assertRegex(build.RECIPES["citron"]["rev"], HEX40)
        cat = load_catalog()
        for m in cat["models"]:
            self.assertRegex(m["hf_revision"], HEX40, m["id"])
        for d in cat["drafters"]:
            self.assertRegex(d["source_revision"], HEX40, d["id"])

    def test_hf_revision_prefers_catalog_and_rejects_non_commits(self):
        m = load_catalog()["models"][0]
        self.assertEqual(trycmd.hf_revision(m["hf_repo"]), m["hf_revision"])

        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        with mock.patch.object(trycmd.urllib.request, "urlopen", lambda *a, **k: R(b'{"sha": "main"}')):
            with self.assertRaises(SystemExit):
                trycmd.hf_revision("someone/not-in-catalog")
        with mock.patch.object(trycmd.urllib.request, "urlopen", lambda *a, **k: R(b'{"sha": "' + b"b" * 40 + b'"}')):
            self.assertEqual(trycmd.hf_revision("someone/not-in-catalog"), "b" * 40)


class VerifiedDownload(unittest.TestCase):
    def fake(self, payload, urls):
        def run(cmd, *a, **k):
            urls.append(cmd[-1])
            Path(cmd[cmd.index("-o") + 1]).write_bytes(payload)
            return subprocess.CompletedProcess(cmd, 0)
        return mock.patch.multiple(trycmd, subprocess=mock.Mock(run=run),
                                   shutil=mock.Mock(which=lambda n: "/usr/bin/" + n))

    def test_catalog_file_mismatch_is_refused_and_kept_aside(self):
        m = next(x for x in load_catalog()["models"] if x["id"] == "gsq-rco-iq3_xxs")
        urls = []
        with tempfile.TemporaryDirectory() as d, self.fake(b"wrong bytes", urls):
            with self.assertRaises(SystemExit) as cm:
                trycmd.download(m["hf_repo"], [m["target"]["path"]], Path(d))
            self.assertIn("sha256 mismatch", str(cm.exception))
            base = Path(d) / m["hf_repo"].replace("/", "__")
            self.assertTrue((base / (m["target"]["path"] + ".bad")).exists())
            self.assertFalse((base / m["target"]["path"]).exists())
        self.assertIn(f"/resolve/{m['hf_revision']}/", urls[0])

    def test_matching_file_and_no_verify(self):
        data = b"a small gguf"
        good = hashlib.sha256(data).hexdigest()
        rev = "c" * 40
        urls = []
        with tempfile.TemporaryDirectory() as d, self.fake(data, urls):
            out = trycmd.download("o/r", ["m.gguf"], Path(d), revision=rev, expected={"m.gguf": good})
            self.assertEqual(out.read_bytes(), data)
            with self.assertRaises(SystemExit):
                trycmd.download("o/r", ["m.gguf"], Path(d), revision=rev, expected={"m.gguf": "0" * 64})
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                trycmd.download("o/r", ["m.gguf"], Path(d), revision=rev, expected={"m.gguf": "0" * 64}, verify=False)
                trycmd.download("o/r", ["n.gguf"], Path(d), revision=rev)
            self.assertIn("--no-verify", err.getvalue())
            self.assertIn("no sha256 known for n.gguf", err.getvalue())
        self.assertTrue(all(f"/resolve/{rev}/" in u for u in urls))

    def test_resolve_pins_listing_and_passes_lfs_oids(self):
        rev = "d" * 40
        seen = {}

        def files(repo, revision="main"):
            seen["tree_rev"] = revision
            return [{"type": "file", "path": "m-Q4.gguf", "size": 4, "lfs": {"oid": "e" * 64}}]

        def dl(repo, fl, dest, revision=None, expected=None, verify=True):
            seen.update(rev=revision, expected=expected, verify=verify)
            return dest / fl[0]
        with mock.patch.object(trycmd, "hf_revision", lambda r: rev), mock.patch.object(trycmd, "hf_files", files), \
                mock.patch.object(trycmd, "download", dl), contextlib.redirect_stdout(io.StringIO()), \
                tempfile.TemporaryDirectory() as lab, mock.patch.dict("os.environ", {"TBX_MODELS_DIR": lab}):
            trycmd.resolve("o/r:Q4", None, verify=False)
        self.assertEqual((seen["tree_rev"], seen["rev"], seen["verify"]), (rev, rev, False))
        self.assertEqual(seen["expected"], {"m-Q4.gguf": "e" * 64})


if __name__ == "__main__":
    unittest.main()
