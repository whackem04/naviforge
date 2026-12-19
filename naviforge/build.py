"""Pinned, reproducible backend builds. Dry-run by default."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from . import paths
from .util import REPO_ROOT, checkout_file, niced, positive_int, run, which

RECIPES = {
    "citron": {
        "repo": "https://github.com/kazuho/citron",
        "rev": "1dae5ce55c21ef3165d47774005605222fc0f6f6",   # full commit: unambiguous, tamper-evident
        "patches": ["backends/citron/patches/0001-navi31-xt-gre-and-CITRON_GPU.patch", "backends/citron/patches/0002-layer-split.patch"],
        "needs": ["ruby", "rake", "cmake", "glslc", "spirv-as", "spirv-dis", "c++"],
        # rake compile builds the native code + shaders only; bin/citron --listen (tbx serve) also needs the bundled
        # llama.cpp chat UI (Citron's default rake task = compile + chat_ui), otherwise it refuses to start.
        # UNPINNED UPSTREAM STEPS: rake chat_ui runs llama.cpp's scripts/ui-assets.cmake with HF_ENABLED=ON and no
        # HF_VERSION, and rake reference builds the bundled llama-server, whose llama-ui-assets target does the same
        # (LLAMA_USE_PREBUILT_UI defaults to ON at the pinned llama.cpp). Each downloads the UI archive from the
        # Hugging Face bucket ggml-org/llama-ui for the llama.cpp build number, falling back to "latest", checked
        # only against a .sha256 from the same bucket. To pin it, vendor the archive: verify a recorded SHA-256 and
        # extract it into deps/llama.cpp/ui/apps/chat/dist/ before these steps; both then use those pre-built assets
        # with no download (see README, "Chat UI downloads").
        "steps": [["git", "submodule", "update", "--init"], ["rake", "compile"], ["rake", "chat_ui"], ["rake", "reference"]],
        "extra_llama_targets": ["llama-quantize", "llama-bench", "llama-perplexity"],
    },
    "llama.cpp-vulkan": {
        "repo": "https://github.com/ggml-org/llama.cpp",
        "rev": "7258196bf3df9cd7d78e8a00111f5412cf8c55da",
        "patches": [],
        "needs": ["cmake", "glslc", "c++"],
        # LLAMA_USE_PREBUILT_UI=OFF: building llama-server would otherwise download its chat page from a Hugging Face
        # bucket, unpinned (README, "Chat UI downloads"); tbx only uses the server's API
        "cmake": ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"],
        "targets": ["llama-server", "llama-cli", "llama-bench", "llama-quantize", "llama-perplexity", "llama-imatrix"],
    },
    "llama.cpp-rocm": {
        "repo": "https://github.com/ggml-org/llama.cpp",
        "rev": "7258196bf3df9cd7d78e8a00111f5412cf8c55da",
        "patches": [],
        "needs": ["cmake", "hipcc", "c++"],
        "cmake": ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_HIP=ON", "-DAMDGPU_TARGETS=gfx1100", "-DLLAMA_BUILD_TESTS=OFF",
                  "-DLLAMA_USE_PREBUILT_UI=OFF"],
        "targets": ["llama-server", "llama-bench"],
    },
}


def missing(recipe: dict) -> list[str]:
    """Required tools of a build recipe that are not on PATH."""
    return [t for t in recipe["needs"] if not which(t)]


def _patch_paths(patch: Path) -> list[str]:
    """Paths a unified git diff touches (a/ and b/ sides; /dev/null for added or deleted files is skipped)."""
    out = []
    for line in patch.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("--- ", "+++ ")):
            p = line[4:].split("\t")[0].strip()
            if p != "/dev/null" and p[:2] in ("a/", "b/") and p[2:] not in out:
                out.append(p[2:])
    return out


def apply_patch_stack(src: Path, patches: list[str], out: Callable[..., object] = print) -> int:
    """Apply a patch stack idempotently, as a whole.

    The old step checked each patch on its own ("reverse --check, else apply"). That broke on a re-run: 0002 edits
    lines that 0001 added in src/compute.c, so once both were applied 0001 no longer reversed on its own, was applied
    again and failed. git apply cannot check several patches to one file in a single call either. So:
    replay the stack on the HEAD versions of the touched files in a scratch directory, then compare with the tree.
    Tree == patched result -> already applied (no-op). Tree == HEAD -> apply the patches in order. Anything else
    (partly applied, local edits) -> refuse with a reset hint."""
    import subprocess
    import tempfile
    src = Path(src)
    pp = [Path(p).resolve() for p in patches]
    files = []
    for p in pp:
        files += [f for f in _patch_paths(p) if f not in files]

    def head(f: str) -> bytes | None:
        r = subprocess.run(["git", "-C", str(src), "show", f"HEAD:{f}"], capture_output=True)
        return r.stdout if r.returncode == 0 else None

    def tree(root: Path, f: str) -> bytes | None:
        q = root / f
        return q.read_bytes() if q.is_file() else None

    base = {f: head(f) for f in files}
    with tempfile.TemporaryDirectory(prefix="tbx-patch-") as d:
        scratch = Path(d)
        for f, data in base.items():
            if data is not None:
                (scratch / f).parent.mkdir(parents=True, exist_ok=True)
                (scratch / f).write_bytes(data)
        for p in pp:
            r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(p)], cwd=d, capture_output=True, text=True,
                               env={**os.environ, "GIT_DIR": str(scratch / ".nogit"), "GIT_CEILING_DIRECTORIES": d})
            if r.returncode:
                out(f"error: {p.name} does not apply on top of HEAD (+ the earlier patches): {r.stderr.strip()}")
                return 1
        want = {f: tree(scratch, f) for f in files}
    have = {f: tree(src, f) for f in files}
    if have == want:
        out(f"patch stack already applied ({len(pp)} patches): nothing to do")
        return 0
    if have == base:
        for p in pp:
            r = subprocess.run(["git", "-C", str(src), "apply", "--whitespace=nowarn", str(p)], capture_output=True, text=True)
            if r.returncode:
                out(f"error: applying {p.name} failed: {r.stderr.strip()}")
                return 1
            out(f"applied {p.name}")
        return 0
    odd = [f for f in files if have[f] not in (base[f], want[f])] or files
    out(f"error: the patch stack is neither fully applied nor cleanly applicable in {src} (partly applied or local "
        f"edits in: {', '.join(odd)}); reset it with: git -C {src} checkout -- . and re-run tbx build")
    return 1


def patch_step(src: Path, patches: list[str]) -> tuple[list[str], str | None]:
    """The build step that applies the recipe's patches (see apply_patch_stack)."""
    return ([sys.executable, "-m", "naviforge.build", "--apply-patches", str(src), *patches], str(REPO_ROOT))


def plan(name: str, prefix: Path, jobs: int) -> list[tuple[list[str], str | None]]:
    """The exact commands (cmd, cwd) a build runs; paths come from toolbox.paths."""
    r = RECIPES[name]
    src = paths.src_dir(name, prefix)
    steps: list[tuple[list[str], str | None]] = []
    if not (src / ".git").exists():
        steps.append((["git", "clone", r["repo"], str(src)], None))
    steps.append((["git", "-C", str(src), "fetch", "--all", "--quiet"], None))
    steps.append((["git", "-C", str(src), "checkout", r["rev"]], None))
    if r["patches"]:
        steps.append(patch_step(src, [str(checkout_file(p, "tbx build " + name)) for p in r["patches"]]))
    if name == "citron":
        for s in r["steps"]:
            steps.append((niced(s), str(src)))
        steps.append((niced(["cmake", "--build", "build/llama-vulkan", "--parallel", str(jobs), "--target",
                             *r["extra_llama_targets"]]), str(src)))
    else:
        bdir = str(paths.build_dir(name, prefix))
        steps.append((niced(["cmake", "-S", str(src), "-B", bdir, *r["cmake"]]), str(src)))
        steps.append((niced(["cmake", "--build", bdir, "--parallel", str(jobs), "--target", *r["targets"]]), str(src)))
    return steps


def build(name: str, prefix: Path, jobs: int, dry_run: bool) -> int:
    """Print (or with dry_run=False run) the build steps of one backend."""
    miss = missing(RECIPES[name])
    if miss:
        print(f"[{name}] missing tools: {' '.join(miss)} -> see 'tbx install citron' / 'tbx doctor'")
        if not dry_run:
            return 3
    env = {"JOBS": str(jobs)}
    for cmd, cwd in plan(name, prefix, jobs):
        rc = run(cmd, dry_run, env=env, cwd=cwd)
        if rc:
            print(f"[{name}] step failed ({rc}): {' '.join(cmd)}")
            return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx build (and the internal --apply-patches step)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--apply-patches"]:          # internal: the patch step of a build plan
        return apply_patch_stack(Path(argv[1]), argv[2:])
    ap = argparse.ArgumentParser(prog="tbx build", description=__doc__)
    ap.add_argument("backends", nargs="+", choices=sorted(RECIPES), help="backend(s) to build")
    ap.add_argument("--prefix", default=None, help="where sources/builds live (default: $TBX_LAB, else ~/.local/share/rx7900-toolbox)")
    ap.add_argument("--jobs", type=positive_int, default=os.cpu_count() or 4, help="parallel build jobs (default: CPU count)")
    ap.add_argument("--run", action="store_true", help="execute (default: print plan)")
    a = ap.parse_args(argv)
    rc = 0
    for b in a.backends:
        rc = rc or build(b, paths.lab_dir(a.prefix), a.jobs, dry_run=not a.run)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
