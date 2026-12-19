"""tbx try: plug-and-play model test. Resolve a model, inspect its GGUF header, pick a backend,
check fit for 1/2/N cards, optionally run a short bench + eval subset, and write a scorecard.

usage:
  tbx try MODEL [--quant Q] [--plan] [--ctx N] [--port P] [--leaderboard FILE] [--draft FILE] [--eval-n N]
  tbx compare [--leaderboard FILE]

MODEL is a local .gguf path or a Hugging Face repo id, optionally repo:QUANT (e.g. unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL).
--plan does everything except start a server (no GPU load); for Hugging Face models it reads only the GGUF headers.
Servers are started on 127.0.0.1 only and stopped afterwards; the server log is kept in {lab}/logs/try-PORT.log.

Not supported by tbx try: the Citron layer split across two cards (split_at / split_gpu). It needs a per-model
split point (4 for UD-Q4_K_XL, 5 for UD-Q5_K_XL on 2x 20 GiB), so use a preset such as 2x-split-q4-256k with
tbx serve. llama.cpp models that do not fit one card are split automatically (-sm layer).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import hashlib

from . import doctor, gguf, kvcache, paths, util
from .paths import private_dir, private_open
from .util import EVAL_DATA_DIR, GIB, load_catalog, positive_int

CITRON_ARCHS = {"qwen4exp"}          # architectures the Citron graph supports today
DEFAULT_LB = Path(os.environ.get("TBX_LEADERBOARD", Path.home() / ".cache" / "rx7900-toolbox" / "leaderboard.jsonl"))
# where tbx try downloaded before it used paths.models_dir(); only read, to find models fetched back then
LEGACY_MODELS = Path.home() / ".cache" / "rx7900-toolbox" / "models"


def lab_dir() -> Path:
    """Lab prefix used by tbx try."""
    return paths.lab_dir()


# ---------------------------------------------------------------- resolve / download
_SHA1 = re.compile(r"[0-9a-f]{40}")


def catalog_pins(repo: str) -> tuple[str | None, dict[str, str]]:
    """(pinned HF commit, {file path: sha256}) for a repo listed in toolbox/data/catalog.json."""
    cat = load_catalog()
    rev, sums = None, {}
    for m in cat.get("models", []):
        if m.get("hf_repo") == repo:
            rev = rev or m.get("hf_revision")
            for k in ("target", "host_table"):
                if m.get(k) and m[k].get("sha256"):
                    sums[m[k]["path"]] = m[k]["sha256"]
    for d in cat.get("drafters", []):
        if d.get("hf_repo") == repo:
            rev = rev or d.get("source_revision")
            if d.get("source", {}).get("sha256"):
                sums[d["source"]["path"]] = d["source"]["sha256"]
    return rev, sums


def hf_revision(repo: str) -> str:
    """The commit to download from: the catalog's pin, else the commit main points to right now (resolved once,
    so the listing and every shard come from the same commit)."""
    rev, _ = catalog_pins(repo)
    if not rev:
        url = f"https://huggingface.co/api/models/{repo}/revision/main"
        req = urllib.request.Request(url, headers={"User-Agent": "rx7900-toolbox"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rev = json.load(r).get("sha")
    if not rev or not _SHA1.fullmatch(rev):
        raise SystemExit(f"could not pin {repo} to a commit (got {rev!r})")
    return rev


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


MAX_API_BYTES = 64 << 20


def safe_repo_path(p) -> bool:
    """Whether a path from a Hugging Face repo listing is a plain relative path that stays inside the download
    folder: no absolute path, no '..' or empty component, no backslash or NUL. The listing comes from the
    server, so a hostile or compromised repo could otherwise write outside the models folder."""
    if not isinstance(p, str) or not p or p.startswith("/") or "\\" in p or "\x00" in p:
        return False
    return all(part not in ("", ".", "..") for part in p.split("/"))


def hf_files(repo: str, revision: str = "main") -> list[dict]:
    """Files of a Hugging Face repo revision (entries with unsafe paths are dropped with a warning)."""
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "rx7900-toolbox"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(MAX_API_BYTES + 1)
    if len(data) > MAX_API_BYTES:
        raise SystemExit(f"repo listing of {repo} is larger than {MAX_API_BYTES >> 20} MiB")
    listing = json.loads(data)
    if not isinstance(listing, list):
        raise SystemExit(f"unexpected repo listing for {repo}")
    out = []
    for x in listing:
        if not isinstance(x, dict) or x.get("type") != "file":
            continue
        if not safe_repo_path(x.get("path")):
            print(f"warning: ignoring repo file with an unsafe path: {str(x.get('path'))[:120]!r}", file=sys.stderr)
            continue
        out.append(x)
    return out


def pick_files(files: list[dict], quant: str | None) -> list[str]:
    """Pick the GGUF file(s) of one quant from a repo file list."""
    gg = [f["path"] for f in files if f["path"].endswith(".gguf") and "mmproj" not in f["path"].lower()]
    if not gg:
        raise SystemExit("no .gguf files in that repo")
    if quant:
        sel = [p for p in gg if quant.lower() in p.lower()]
        if not sel:
            raise SystemExit(f"quant {quant!r} not found. Available: " + ", ".join(sorted({Path(p).parent.as_posix() + '/' + Path(p).name for p in gg})[:40]))
        gg = sel
    # group shards; choose the first-shard group with the smallest total size if no quant given
    groups: dict[str, list[str]] = {}
    for p in gg:
        key = re.sub(r"-\d{5}-of-\d{5}", "", p)
        groups.setdefault(key, []).append(p)
    sizes = {f["path"]: f.get("size", 0) for f in files}
    if not quant:
        return sorted(min(groups.values(), key=lambda g: sum(sizes.get(p, 0) for p in g)))
    if len(groups) > 1:
        # An exact quant match wins: the quant is the file's own quant label (model-Q4_0.gguf -> Q4_0),
        # or the whole file name / path. Otherwise an ambiguous substring is an error, not a silent pick.
        def labels(key: str) -> set[str]:
            name = Path(key).name
            stem = name[:-len(".gguf")] if name.lower().endswith(".gguf") else name
            out = {key.lower(), name.lower(), stem.lower()}
            m = re.search(r"[-.]((?:UD-)?(?:I?Q\d[\w]*|BF16|F16|F32|MXFP4[\w]*))$", stem, re.I)
            if m:
                out.add(m.group(1).lower())
            if "/" in key:
                out.add(key.split("/")[0].lower())   # quants stored one folder per quant
            return out
        exact = [k for k in groups if quant.lower() in labels(k)]
        if len(exact) == 1:
            return sorted(groups[exact[0]])
        raise SystemExit(f"quant {quant!r} is ambiguous; it matches: " + ", ".join(sorted(groups))
                         + ". Give the exact quant (e.g. Q4_K_M) or a file name.")
    return sorted(next(iter(groups.values())))


def download(repo: str, paths: list[str], dest: Path, revision: str | None = None,
             expected: dict[str, str] | None = None, verify: bool = True) -> Path:
    """Download paths from repo at a pinned commit and check each file's sha256: from catalog.json, else from
    expected (the HF tree's LFS oid). A mismatch keeps the file as NAME.bad and stops (--no-verify skips the
    check). A file with no known sha256 is reported as unverified."""
    rev = revision or hf_revision(repo)
    sums = {**(expected or {}), **catalog_pins(repo)[1]}   # the catalog wins
    private_dir(dest)
    for p in paths:
        if not safe_repo_path(p):
            raise SystemExit(f"refusing unsafe repo file path {p!r}")
        out = dest / repo.replace("/", "__") / p
        if out.is_symlink():
            raise SystemExit(f"refusing to download onto a symlink: {out}")
        private_dir(out.parent)
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{p}"
        cmd = ["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(out), url]
        if shutil.which("curl"):
            rc = subprocess.run(cmd).returncode
            if rc:
                raise SystemExit(f"download failed ({rc}): {url}")
        else:
            with urllib.request.urlopen(url, timeout=120) as r, private_open(out, "ab") as fh:
                shutil.copyfileobj(r, fh)
        want = sums.get(p)
        if not verify:
            print(f"warning: --no-verify: {p} not checked", file=sys.stderr)
        elif not want:
            print(f"warning: no sha256 known for {p}; not verified", file=sys.stderr)
        else:
            got = sha256_file(out)
            if got != want:
                bad = out.with_name(out.name + ".bad")
                out.replace(bad)
                raise SystemExit(f"sha256 mismatch for {p}: got {got}, expected {want} (kept as {bad}; "
                                 "re-run to download again, or --no-verify to accept it)")
    first = dest / repo.replace("/", "__") / paths[0]
    return first


_RANGE_WARNED: set[str] = set()


def range_get(url: str, nbytes: int) -> bytes:
    """First nbytes of url (HTTP Range). A server that ignores Range answers 200 with the whole file; then only
    the first nbytes are read and the connection is closed (said once per host, since it is slower)."""
    req = urllib.request.Request(url, headers={"User-Agent": "rx7900-toolbox", "Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status == 200:
            host = urllib.request.urlparse(url).netloc
            if host not in _RANGE_WARNED:
                _RANGE_WARNED.add(host)
                print(f"note: {host} ignored the HTTP Range header; reading only the first {nbytes} bytes of the full "
                      "response for each try", file=sys.stderr)
        elif r.status != 206:
            raise gguf.GGUFError(f"unexpected HTTP {r.status} for a ranged request to {url}")
        return r.read(nbytes)


def fetch_headers(repo: str, paths: list[str], sizes: dict, dest: Path, start: int = 16 << 20, limit: int = 512 << 20,
                  revision: str = "main") -> Path:
    """--plan for a Hugging Face model: fetch only each shard's GGUF header (no multi-GiB download).

    Each shard becomes a sparse file of its real size under dest/.plan-headers, so size and shard
    detection work, but nothing past the header is on disk. Kept apart from real downloads so a later
    resumable download never mistakes a sparse header file for a finished one."""
    base = dest / ".plan-headers" / repo.replace("/", "__")
    for p in paths:
        if not safe_repo_path(p):
            raise SystemExit(f"refusing unsafe repo file path {p!r}")
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{p}"
        out = base / p
        private_dir(out.parent)
        n = start
        while True:
            data = range_get(url, n)
            tmp = out.with_name(out.name + ".part")
            with private_open(tmp, "wb") as fh:
                fh.write(data)
            try:
                gguf.read_header(tmp)
                break
            except gguf.GGUFError as e:
                tmp.unlink(missing_ok=True)
                if "unexpected end" not in str(e):
                    raise
                if len(data) < n:
                    raise gguf.GGUFError(f"{p}: the file ends after {len(data)} bytes, before its GGUF header does "
                                         "(truncated upload or not a GGUF)") from None
                if n >= limit:
                    raise gguf.GGUFError(f"{p}: GGUF header is larger than the {limit >> 20} MiB --plan limit "
                                         "(huge tokenizer or metadata); download the model and run tbx try on the "
                                         "local file instead") from None
                n = min(n * 4, limit)
        with private_open(out, "wb") as fh:
            fh.write(data)
            fh.truncate(max(int(sizes.get(p) or 0), len(data)))
        tmp.unlink(missing_ok=True)
    return base / paths[0]


def resolve(model: str, quant: str | None, plan: bool = False, verify: bool = True) -> Path:
    """Resolve a model spec to local GGUF files (download if needed)."""
    p = Path(model).expanduser()
    if p.is_file():
        return p
    if model.endswith(".gguf") or model.startswith(("/", ".", "~")):
        raise SystemExit(f"file not found: {model}")
    repo, _, q = model.partition(":")
    quant = quant or (q or None)
    if "/" not in repo:
        raise SystemExit(f"{model!r} is neither a local .gguf nor a Hugging Face repo id (owner/name[:quant])")
    rev = hf_revision(repo)
    listing = hf_files(repo, rev)
    files = pick_files(listing, quant)
    oids = {f["path"]: f["lfs"]["oid"] for f in listing if isinstance(f.get("lfs"), dict) and f["lfs"].get("oid")}
    sizes = {f["path"]: f.get("size", 0) for f in listing}
    models = paths.models_dir()
    full = models / repo.replace("/", "__") / files[0]
    old = LEGACY_MODELS / repo.replace("/", "__") / files[0]
    if (not full.is_file() and old.is_file() and old.stat().st_size == sizes.get(files[0])
            and all((LEGACY_MODELS / repo.replace("/", "__") / f).is_file() for f in files)):
        print(f"note: using {old} from the old tbx try download folder; move it under {models} "
              "(TBX_MODELS_DIR) so presets find it too", file=sys.stderr)
        return old
    if plan and not (full.is_file() and full.stat().st_size == sizes.get(files[0])):
        print(f"--plan: reading GGUF headers only from {repo}: " + ", ".join(files)
              + f" ({sum(sizes.get(f, 0) for f in files) / GIB:.2f} GiB not downloaded)")
        return fetch_headers(repo, files, sizes, models, revision=rev)
    print(f"downloading {len(files)} file(s) from {repo}@{rev[:12]} to {models}: " + ", ".join(files))
    return download(repo, files, models, revision=rev, expected=oids, verify=verify)


# ---------------------------------------------------------------- backend / fit
def pick_backend(summary: dict) -> tuple[str, str]:
    """Choose citron or llama.cpp for a GGUF header summary."""
    arch = summary["architecture"]
    if arch in CITRON_ARCHS:
        return "citron", f"architecture {arch} is supported by the Citron graph"
    return "llama.cpp", f"architecture {arch} is not supported by Citron (supported: {', '.join(sorted(CITRON_ARCHS))}); using llama.cpp Vulkan"


def cards() -> list[dict]:
    """Detect AMD GPUs; name them from vulkaninfo when available (XT / XTX / GRE), warn on untested RDNA."""
    g = doctor.gpus()
    try:
        vk = [d for d in doctor.vulkan_summary() if "AMD" in d.get("deviceName", "") or "Radeon" in d.get("deviceName", "")]
    except Exception:  # noqa: BLE001
        vk = []
    for i, c in enumerate(g):
        if i < len(vk) and vk[i].get("deviceName"):
            c["name"] = vk[i]["deviceName"]
        n = c["name"]
        if not re.search(r"7900 (XTX|XT|GRE)\b", n):
            c["warning"] = f"{n}: not one of the tested cards (RX 7900 XTX/XT/GRE); continuing, results may differ"
    return g


CITRON_INDEX_KEYS_GIB_PER_TOKEN = 0.15625 / 262_144   # Citron pooled index keys (upstream measurement)
FIXED_OVERHEAD_GIB = 1.5                               # compute buffers + scratch, rough


def kv_estimate_gib(summary: dict, backend: str, ctx: int, kv_type: str = "f16") -> float:
    """KV cache from the GGUF header layout (naviforge/kvcache.py). Citron always caches K/V as q8_0."""
    lay = summary.get("kv_layout") or {}
    if not lay:
        return 0.0
    if backend == "citron":
        return kvcache.kv_gib(lay, ctx, "q8_0") + CITRON_INDEX_KEYS_GIB_PER_TOKEN * ctx
    return kvcache.kv_gib(lay, ctx, kv_type)


def fit_table(summary: dict, backend: str, gpus: list[dict], ctx: int, kv_type: str = "f16") -> list[dict]:
    """Rough fit from the real file size + header-derived KV cache. Labelled as an estimate."""
    # host-side tables (Citron PLE n-gram tables) are separate shards and are not counted as GPU weights
    weights = summary.get("gpu_bytes", summary["total_bytes"]) / GIB
    kv = kv_estimate_gib(summary, backend, ctx, kv_type)
    rows = []
    caps = [g["vram_total_gib"] for g in gpus]
    n = len(caps)
    def row(mode, per_card):
        ok = all(per_card[i] + 0.5 <= caps[i] for i in range(len(per_card)))
        rows.append({"mode": mode, "per_card_gib": [round(x, 2) for x in per_card], "capacity_gib": caps[:len(per_card)], "fits": ok})
    if n >= 1:
        row("single (1 card)", [weights + kv + FIXED_OVERHEAD_GIB])
    if n >= 2:
        row(f"one-per-card ({n} independent instances)", [weights + kv + FIXED_OVERHEAD_GIB] * n)
        row(f"split (across {n} cards)", [(weights + kv + FIXED_OVERHEAD_GIB) / n + 0.3] * n)
    return rows


def choose_preset(backend: str, fits: list[dict], n: int) -> str:
    """Suggest a serve preset for a backend and card count."""
    ok = {f["mode"].split(" ")[0]: f["fits"] for f in fits}
    if backend == "citron":
        if n >= 2 and ok.get("one-per-card"):
            return "2x-dual-citron (one instance per card behind the router)"
        if ok.get("single"):
            return "1x-citron"
        if n >= 2 and ok.get("split"):
            return "2x-split (Citron layer split, experimental)"
        return "none fits: try a smaller quant or context"
    if ok.get("single"):
        return "1x llama.cpp Vulkan"
    if n >= 2 and ok.get("split"):
        return "2x llama.cpp Vulkan layer split"
    return "none fits: try a smaller quant or context"


# ---------------------------------------------------------------- bench
def http_json(url, body=None, timeout=600):
    """POST JSON and return the decoded response."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with util.urlopen(req, timeout=timeout) as r:   # tbx try's own llama-server on loopback: no proxy
        return json.loads(r.read())


def wait_health(base: str, proc, secs=900) -> bool:
    """Wait until a server answers /health or exits."""
    end = time.time() + secs
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with util.urlopen(base + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def server_cmd(backend: str, model: Path, port: int, ctx: int, draft: str | None, gpu: int, split_layers: bool = False,
               kv_type: str = "f16") -> tuple[list[str], dict]:
    """Command line for the temporary tbx try server."""
    lab = lab_dir()
    env = dict(os.environ)
    if backend == "citron":
        cmd = [str(paths.citron_bin(lab)), "--listen", f"127.0.0.1:{port}", "--model", str(model),
               "--context-size", str(ctx), "--cache-ram", "2048", "--gpu", str(gpu), "--reasoning", "off"]
        if draft:
            cmd += ["--draft", draft]
        env["CITRON_GPU"] = str(gpu)
    else:
        cmd = [str(paths.llama_server(lab)), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-ngl", "99", "-fa", "on"]
        if split_layers:
            cmd += ["-sm", "layer"]
        if kv_type != "f16":
            cmd += ["-ctk", kv_type, "-ctv", kv_type]
    return cmd, env


def bench(base: str, ctx_points: list[int]) -> list[dict]:
    """Short speed benchmark of a running server."""
    rows = []
    for target in ctx_points:
        words = max(1, int(target / 1.3))
        prompt = ("The quick brown fox jumps over the lazy dog. " * (words // 9 + 1))[: words * 6]
        body = {"messages": [{"role": "user", "content": prompt + "\nSummarize the text above."}],
                "max_tokens": 128, "temperature": 0}
        t0 = time.time()
        try:
            out = http_json(base + "/v1/chat/completions", body)
        except Exception as e:  # noqa: BLE001
            rows.append({"target_prompt_tokens": target, "error": str(e)[:200]})
            continue
        wall = time.time() - t0
        u = out.get("usage", {})
        pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
        tm = out.get("timings") or {}
        rows.append({"target_prompt_tokens": target, "prompt_tokens": pt, "completion_tokens": ct, "wall_s": round(wall, 2),
                     "prefill_tps": tm.get("prompt_per_second"), "decode_tps": tm.get("predicted_per_second")})
    return rows


def quick_eval(base: str, n: int) -> dict:
    """Short accuracy eval of a running server."""
    data = EVAL_DATA_DIR / "gsm8k.jsonl"
    if not data.exists() or n <= 0:
        return {"skipped": "evals/data not present (fetch eval data first)" if n > 0 else "disabled"}
    items = [json.loads(l) for l in data.read_text().splitlines() if l.strip()][:n]
    ok, lat = 0, []
    for it in items:
        q = it.get("question") or it.get("prompt")
        gold = str(it.get("answer", "")).split("####")[-1].strip().replace(",", "")
        t0 = time.time()
        try:
            out = http_json(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": q + "\nEnd with 'Answer: <number>'."}],
                                                           "max_tokens": 512, "temperature": 0})
            text = out["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            text = ""
        lat.append(time.time() - t0)
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        ok += bool(nums) and nums[-1] == gold
    lat.sort()
    return {"suite": "gsm8k", "n": len(items), "correct": ok, "median_latency_s": round(lat[len(lat) // 2], 2) if lat else None}


# ---------------------------------------------------------------- leaderboard
def append_lb(path: Path, card: dict) -> None:
    """Append a scorecard to the leaderboard (0600)."""
    private_dir(path.parent)
    with private_open(path, "a") as fh:
        fh.write(json.dumps(card) + "\n")


def _cell(v) -> str:
    """One Markdown table cell: any JSON value (a hand-edited row may hold null, a number or a list), on one line,
    with no column separator in it."""
    return "" if v is None else " ".join(str(v).split()).replace("|", "/")


def compare(path: Path) -> int:
    """Print the leaderboard as a Markdown table."""
    if not path.exists():
        print(f"no leaderboard at {path}")
        return 1
    rows, skipped = [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if not isinstance(r, dict):
            skipped += 1
            continue
        rows.append(r)
    cols = ["date", "model", "backend", "cards", "ctx", "decode_tps", "prefill_tps", "eval"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        b = r.get("bench")
        first = b[0] if isinstance(b, list) and b and isinstance(b[0], dict) else {}
        ev = r.get("eval") if isinstance(r.get("eval"), dict) else {}
        vals = [r.get("date"), r.get("model_name"), r.get("backend"), r.get("cards"), r.get("ctx"),
                first.get("decode_tps"), first.get("prefill_tps"),
                f"{ev.get('correct')}/{ev.get('n')}" if ev.get("n") else "-"]
        print("| " + " | ".join(_cell(v) for v in vals) + " |")
    if skipped:
        print(f"({skipped} unreadable leaderboard line(s) skipped)")
    return 0


def main(argv=None) -> int:
    """CLI entry point for tbx try and tbx compare."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "compare":   # tbx compare (cli.py passes "compare" through) or trycmd.main(["compare"])
        ap = argparse.ArgumentParser(prog="tbx compare")
        ap.add_argument("--leaderboard", type=Path, default=DEFAULT_LB,
                        help=f"leaderboard JSONL written by tbx try (default {DEFAULT_LB})")
        return compare(ap.parse_args(argv[1:]).leaderboard)
    ap = argparse.ArgumentParser(prog="tbx try", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="local .gguf path, or Hugging Face repo id optionally as repo:QUANT")
    ap.add_argument("--quant", help="quant label to pick from a Hugging Face repo")
    ap.add_argument("--plan", action="store_true", help="inspect + fit only; do not start a server")
    ap.add_argument("--ctx", type=positive_int, default=32768, help="context size (default 32768)")
    ap.add_argument("--port", type=int, default=18090, help="loopback port for the temporary server (default 18090)")
    ap.add_argument("--gpu", type=int, default=0, help="Vulkan GPU index (default 0)")
    ap.add_argument("--kv", default="f16", choices=sorted(kvcache.KV_ELEM_BYTES),
                    help="llama.cpp KV cache type for the fit estimate and the server (Citron always uses q8_0)")
    ap.add_argument("--draft", help="drafter GGUF for speculative decoding")
    ap.add_argument("--eval-n", type=int, default=10, help="quick-eval items (default 10)")
    ap.add_argument("--bench-ctx", default="128,2048", help="comma-separated prompt sizes")
    ap.add_argument("--leaderboard", type=Path, default=DEFAULT_LB,
                    help=f"leaderboard JSONL to append to (default {DEFAULT_LB})")
    ap.add_argument("--json", action="store_true", help="print the scorecard as JSON")
    ap.add_argument("--no-verify", action="store_true", help="skip the sha256 check of downloaded files")
    a = ap.parse_args(argv)
    try:
        path = resolve(a.model, a.quant, plan=a.plan, verify=not a.no_verify)
        summary = gguf.summarize(path)
    except gguf.GGUFError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"error: could not read model: {e}", file=sys.stderr)
        return 2
    if summary.get("host_table_only"):
        print(f"{path} is a host-side table shard (per-layer n-gram embeddings), not a runnable model; "
              "pass the first shard of the main model instead.")
        return 2
    backend, why = pick_backend(summary)
    if summary["architecture"] == "unknown":
        print("warning: the GGUF header has no general.architecture; treating it as unknown and falling back to llama.cpp")
    gpus = cards()
    fits = fit_table(summary, backend, gpus, a.ctx, a.kv) if gpus else []
    kvl = summary.get("kv_layout") or {}
    preset = choose_preset(backend, fits, len(gpus)) if gpus else "no AMD GPU detected"
    report = {"model": str(path), "summary": {k: v for k, v in summary.items() if k != "shards"},
              "backend": backend, "backend_reason": why, "cards": [{k: g[k] for k in ("card", "name", "vram_total_gib")} for g in gpus],
              "fit_estimate": fits, "preset": preset}
    print(f"model: {path}")
    print(f"  arch {summary['architecture']}, name {summary['name']}, layers {summary['layers']}, experts {summary['experts']}, "
          f"trained ctx {summary['context_length']}, size {summary['total_bytes'] / GIB:.2f} GiB"
          + (f" (GPU weights {summary['gpu_bytes'] / GIB:.2f} GiB + host table {summary['host_table_bytes'] / GIB:.2f} GiB)" if summary.get("host_table_bytes") else "")
          + f", tensors {summary['tensor_types']}")
    print(f"backend: {backend} ({why})")
    print(f"cards detected: {len(gpus)} " + ", ".join(f"{g['card']}={g['name']} {g['vram_total_gib']} GiB" for g in gpus))
    for g in gpus:
        if g.get("warning"):
            print("  warning: " + g["warning"])
    if kvl:
        print(f"  KV cache at ctx {a.ctx}: {kv_estimate_gib(summary, backend, a.ctx, a.kv):.2f} GiB "
              f"({'q8_0' if backend == 'citron' else a.kv}; {kvl['attention_layers']} attention layers"
              + (f", {kvl['recurrent_layers']} recurrent" if kvl.get("recurrent_layers") else "")
              + (f"; {'; '.join(kvl['notes'])}" if kvl.get("notes") else "") + ")")
    for f in fits:
        print(f"  fit {f['mode']}: per card {f['per_card_gib']} of {f['capacity_gib']} GiB -> {'fits' if f['fits'] else 'does not fit'} (estimate)")
    print(f"preset suggestion: {preset}")
    if a.plan:
        if a.json:
            print(json.dumps(report, indent=1))
        return 0
    if not gpus:
        print("no GPU detected; stopping after the plan (use --plan to silence this)")
        return 0
    port = a.port
    single_ok = any(f["fits"] for f in fits if f["mode"].startswith("single"))
    split_ok = any(f["fits"] for f in fits if f["mode"].startswith("split"))
    use_split = backend == "llama.cpp" and len(gpus) >= 2 and not single_ok and split_ok
    if backend == "citron" and not single_ok:
        print("this model does not fit one card with Citron; the Citron layer split is not wired into tbx try yet. "
              "Use preset 2x-split-q4-256k via tbx serve, or --plan to inspect.")
        return 3
    if use_split:
        print("model does not fit one card; running llama.cpp with a layer split across the detected cards")
    cmd, env = server_cmd(backend, path, port, a.ctx, a.draft, a.gpu, use_split, a.kv)
    if not Path(cmd[0]).exists():
        print(f"backend binary not found: {cmd[0]} (build it with 'tbx build {backend if backend == 'citron' else 'llama.cpp-vulkan'} --run')")
        return 3
    base = f"http://127.0.0.1:{port}"
    logfile = private_dir(paths.logs_dir()) / f"try-{port}.log"
    print(f"server log: {logfile}")
    with private_open(logfile, "ab") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_health(base, proc):
            print("server did not become healthy")
            return 4
        report["bench"] = bench(base, [int(x) for x in a.bench_ctx.split(",") if x])
        report["eval"] = quick_eval(base, a.eval_n)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    report.update({"date": time.strftime("%Y-%m-%d %H:%M"), "model_name": Path(path).name, "cards": len(gpus), "ctx": a.ctx})
    append_lb(a.leaderboard, report)
    md = a.leaderboard.with_suffix(".md")
    with private_open(md, "a") as fh:
        b = (report.get("bench") or [{}])[0]
        ev = report.get("eval") or {}
        fh.write(f"| {report['date']} | {report['model_name']} | {backend} | {len(gpus)} | {b.get('decode_tps')} | "
                 f"{ev.get('correct', '-')}/{ev.get('n', '-')} |\n")
    print(json.dumps({k: report.get(k) for k in ("bench", "eval")}, indent=1))
    print(f"scorecard appended to {a.leaderboard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
