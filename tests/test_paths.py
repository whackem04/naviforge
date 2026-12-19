"""build, serve, try and doctor must agree on where backends live (toolbox/paths.py)."""
import contextlib
import glob
import io
import os
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import fake_proc, fake_sysfs
from toolbox import build, doctor, paths, serve, trycmd
from toolbox.util import REPO_ROOT

CLEAN = {k: v for k, v in os.environ.items() if k not in ("TBX_LAB", "TBX_LLAMA_SERVER", "TBX_CITRON")}


def build_output_server(prefix: Path) -> Path:
    steps = build.plan("llama.cpp-vulkan", prefix, 4)
    cmd = next(c for c, _ in steps if "-B" in c)
    return Path(cmd[cmd.index("-B") + 1]) / "bin" / "llama-server"   # llama.cpp CMake puts binaries in <build>/bin


class PathsAgree(unittest.TestCase):
    def test_llama_server_build_equals_serve_and_try(self):
        with mock.patch.dict(os.environ, CLEAN, clear=True):
            lab = Path("/opt/lab")
            built = build_output_server(lab)
            self.assertEqual(built, Path("/opt/lab/llama.cpp-vulkan/src/build/bin/llama-server"))
            served = serve.backend_cmd({"kind": "llama.cpp", "port": 18081, "model": "m.gguf"}, str(lab))[0][0]
            os.environ["TBX_LAB"] = str(lab)
            tried = trycmd.server_cmd("llama.cpp", Path("m.gguf"), 18090, 4096, None, 0)[0][0]
            self.assertEqual({str(built), served, tried, str(paths.llama_server())}, {str(built)})

    def test_citron_clone_equals_serve_and_try(self):
        with mock.patch.dict(os.environ, {**CLEAN, "TBX_LAB": "/opt/lab"}, clear=True):
            clone = next(c for c, _ in build.plan("citron", Path("/opt/lab"), 4) if c[:2] == ["git", "clone"])
            src = Path(clone[-1])
            served = serve.backend_cmd({"kind": "citron", "port": 18080, "model": "m.gguf"}, "/opt/lab")[0][0]
            tried = trycmd.server_cmd("citron", Path("m.gguf"), 18090, 4096, None, 0)[0][0]
            self.assertEqual({served, tried}, {str(src / "bin" / "citron")})

    def test_tbx_lab_is_the_default_everywhere(self):
        with mock.patch.dict(os.environ, {**CLEAN, "TBX_LAB": "/srv/tbx"}, clear=True):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                build.main(["llama.cpp-vulkan"])
            self.assertIn("/srv/tbx/llama.cpp-vulkan/src/build", buf.getvalue())
            buf = io.StringIO()
            preset = str(REPO_ROOT / "configs" / "presets" / "1x-llamacpp-iq4xs.toml")
            with contextlib.redirect_stdout(buf):
                serve.main([preset])
            self.assertIn("/srv/tbx/llama.cpp-vulkan/src/build/bin/llama-server", buf.getvalue())
            self.assertIn("/srv/tbx/models/", buf.getvalue())

    def test_every_llamacpp_preset_resolves_to_the_built_binary(self):
        with mock.patch.dict(os.environ, CLEAN, clear=True):
            built = str(build_output_server(Path("/lab")))
            n = 0
            for f in glob.glob(str(REPO_ROOT / "configs" / "presets" / "*.toml")):
                with open(f, "rb") as fh:
                    p = tomllib.load(fh)
                for inst in p["instances"]:
                    if inst["kind"] == "llama.cpp" and "bin" not in inst:
                        self.assertEqual(serve.backend_cmd(inst, "/lab")[0][0], built, f)
                        n += 1
            self.assertGreaterEqual(n, 3)

    def test_overrides(self):
        with mock.patch.dict(os.environ, {**CLEAN, "TBX_LLAMA_SERVER": "/x/llama-server", "TBX_CITRON": "/c"}, clear=True):
            self.assertEqual(str(paths.llama_server("/lab")), "/x/llama-server")
            self.assertEqual(str(paths.citron_bin("/lab")), "/c/bin/citron")
            self.assertEqual(serve.backend_cmd({"kind": "llama.cpp", "port": 1, "model": "m", "bin": "{lab}/b"}, "/lab")[0][0], "/lab/b")

    def test_doctor_reports_binaries(self):
        with mock.patch.dict(os.environ, {**CLEAN, "TBX_LAB": "/nonexistent-lab"}, clear=True):
            b = paths.binaries()
            rep = doctor.collect(fake_sysfs(), fake_proc())
        self.assertEqual(b["llama.cpp-vulkan llama-server"]["path"], "/nonexistent-lab/llama.cpp-vulkan/src/build/bin/llama-server")
        self.assertFalse(any(v["exists"] for v in b.values()))
        self.assertEqual(rep["lab"], "/nonexistent-lab")
        self.assertEqual(rep["binaries"], b)


if __name__ == "__main__":
    unittest.main()
