"""r36: `tbx build llama.cpp-vulkan` downloaded unpinned content, though the README said only Citron's chat_ui did.

At the pinned llama.cpp (7258196b), LLAMA_USE_PREBUILT_UI defaults to ON, and llama-server depends on the
llama-ui-assets target, which downloads dist.tar.gz from the Hugging Face bucket ggml-org/llama-ui (for the build
number, else "latest"), checked only against a .sha256 from the same bucket, and embeds it in the binary tbx serves.
Configuring that commit and building only llama-ui-assets showed it: the default fetched "latest" and embedded 301
assets; with -DLLAMA_USE_PREBUILT_UI=OFF nothing was fetched and the build went on with 0. tbx only uses the
server's API. Expected: the llama.cpp recipes pass -DLLAMA_USE_PREBUILT_UI=OFF. (This checks the recipe; the
download itself needs the llama.cpp source and network.)"""
import sys
from pathlib import Path

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import build  # noqa: E402

missing = []
for name in ("llama.cpp-vulkan", "llama.cpp-rocm"):
    configure = next(c for c, _ in build.plan(name, Path("/opt/lab"), 4) if "-S" in c)
    if "-DLLAMA_USE_PREBUILT_UI=OFF" not in configure:
        missing.append(name)
verdict(bool(missing), f"recipes that let llama-server download its chat page unpinned: {', '.join(missing)}"
        if missing else "both llama.cpp recipes pass -DLLAMA_USE_PREBUILT_UI=OFF (no build-time download)")
