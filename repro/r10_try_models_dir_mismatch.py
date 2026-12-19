"""r10: `tbx try` downloads models to a different folder than presets and paths.py read.

paths.py ("single source of truth") puts models in $TBX_MODELS_DIR, else {lab}/models, and every preset's
{models} variable uses that. trycmd.DEFAULT_MODELS is $TBX_MODELS, else ~/.cache/rx7900-toolbox/models, so a
model fetched with `tbx try owner/repo:QUANT` is not where `tbx serve` presets look.
Expected: tbx try downloads into paths.models_dir()."""
import os
import tempfile

with tempfile.TemporaryDirectory() as lab:
    os.environ["TBX_LAB"] = lab
    for k in ("TBX_MODELS", "TBX_MODELS_DIR"):
        os.environ.pop(k, None)
    from _fake import verdict   # import after the env is set: trycmd reads it at import time
    from toolbox import paths, trycmd

    seen = {}

    class Stop(Exception):
        pass

    def fake_download(repo, files, dest, **kw):
        seen["dest"] = dest
        raise Stop

    trycmd.hf_files = lambda repo, *a, **k: [{"type": "file", "path": "m-Q4_K_M.gguf", "size": 10}]
    trycmd.hf_revision = lambda repo: "0" * 40   # resolve() pins a commit first (r11 fix); keep this offline
    trycmd.download = fake_download
    try:
        trycmd.resolve("owner/repo:Q4_K_M", None, plan=False)
    except Stop:
        pass
    want = paths.models_dir()
verdict(seen["dest"] != want, f"tbx try downloads to {seen['dest']}; presets read {want}")
