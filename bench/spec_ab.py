#!/usr/bin/env python3
"""A/B of llama-server speculative decoding (default: the model's own MTP heads) against plain decoding.

Starts llama-server twice on a loopback port, first without and then with --spec-type, sends the same chat requests
to both and prints one JSON summary as its last line (phase0's llamaserver-*-mtp step runs this, tbx bench table
reads it): decode tok/s from llama-server's own timings (median of --runs), prompt tok/s of the first request at
each prompt size, and for the speculative run the drafted and accepted tokens. A speculative run in which
llama-server drafted nothing is reported as such ("spec_active": false): the GGUF has no MTP heads, or llama-server
could not set up the draft context (its log, written to --log-dir, says which).

usage: spec_ab.py --bin LLAMA_SERVER --model GGUF [--label NAME] [--ctx 65536] [--device Vulkan0,Vulkan1]
                  [--split-mode layer] [--tensor-split 1,1] [--kv q8_0] [--spec draft-mtp] [--draft-max 2]
                  [--prompts 512,32768] [--max-tokens 256] [--runs 3] [--ready-timeout 900] [--log-dir DIR]
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from naviforge import util  # noqa: E402

TASK = ("Using the notes above only as background, write a Python function that parses an ISO-8601 duration "
        "string like 'P3DT4H5M' into seconds, with a docstring and three unit tests.")
WORDS = ("cache", "kernel", "shader", "buffer", "queue", "layer", "token", "expert", "router", "batch", "fence",
         "vector", "matrix", "stream", "budget", "window", "prompt", "decode", "prefill", "sample")


def filler(tokens: int) -> str:
    """About `tokens` tokens of varied, deterministic notes (roughly 4 characters per token)."""
    out, i = [], 0
    while sum(len(s) for s in out) < 4 * tokens:
        a, b, c = WORDS[i % len(WORDS)], WORDS[(i * 7 + 3) % len(WORDS)], WORDS[(i * 13 + 5) % len(WORDS)]
        out.append(f"Note {i}: the {a} for step {i * 37 % 1000} waits on the {b} and frees {i % 9 + 1} {c} slots. ")
        i += 1
    return "".join(out)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(cmd: list[str], log_path: str) -> subprocess.Popen:
    log = open(log_path, "wb")
    try:   # same process group as this script: phase0's timeout(1) signals the whole group (TERM, then KILL after
        # --kill-after), so llama-server goes down with this script even if the script itself is stuck
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    finally:
        log.close()


def stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)   # less than phase0's --kill-after=30, so this script still reaps it
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def wait_ready(url: str, proc: subprocess.Popen, timeout: float, log_path: str) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"llama-server exited with code {rc} before it was ready (log: {log_path})")
        try:
            with util.urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except (OSError, urllib.error.URLError):   # still loading (503) or not listening yet
            pass
        time.sleep(1.0)
    raise RuntimeError(f"llama-server not ready after {timeout:g} s (log: {log_path})")


def chat(url: str, prompt: str, max_tokens: int, timeout: float) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "seed": 1, "stream": False}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with util.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    t = out.get("timings") if isinstance(out, dict) else None
    if not isinstance(t, dict):
        raise RuntimeError("llama-server returned no timings")
    return t


def measure(url: str, sizes: list[int], max_tokens: int, runs: int, timeout: float) -> list[dict]:
    rows = []
    for n in sizes:
        prompt = (filler(n) + "\n\n" if n > 256 else "") + TASK
        ts = [chat(url, prompt, max_tokens, timeout) for _ in range(runs)]   # later runs reuse the prompt cache
        first = ts[0]
        predicted = statistics.median(int(t.get("predicted_n") or 0) for t in ts)
        row = {"prompt_tokens": int(first.get("prompt_n") or 0), "pp_tok_s": first.get("prompt_per_second"),
               "tg_tok_s": statistics.median(float(t.get("predicted_per_second") or 0) for t in ts),
               "predicted_n": predicted}
        drafted = sum(int(t.get("draft_n") or 0) for t in ts)
        if drafted:
            accepted = sum(int(t.get("draft_n_accepted") or 0) for t in ts)
            gen = sum(int(t.get("predicted_n") or 0) for t in ts)
            row.update(draft_n=drafted, draft_accepted=accepted, acceptance=round(accepted / drafted, 3),
                       # each verification round yields its accepted draft tokens plus one token of its own
                       tokens_per_round=round(gen / (gen - accepted), 3) if gen > accepted else None)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bin", required=True, help="llama-server binary")
    ap.add_argument("--model", required=True, help="GGUF file (first shard)")
    ap.add_argument("--label", default="llamaserver-spec-ab", help="name in the summary (phase0: the step name)")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--device", help="llama-server --device, e.g. Vulkan0 or Vulkan0,Vulkan1")
    ap.add_argument("--split-mode", help="llama-server --split-mode (layer for two cards)")
    ap.add_argument("--tensor-split", help="llama-server --tensor-split, e.g. 1,1")
    ap.add_argument("--kv", default="q8_0", help="KV cache type (default q8_0)")
    ap.add_argument("--spec", default="draft-mtp", help="--spec-type for the speculative run (default draft-mtp)")
    ap.add_argument("--draft-max", type=int, default=2, help="--spec-draft-n-max (default 2)")
    ap.add_argument("--prompts", default="512,32768", help="approximate prompt sizes in tokens (default 512,32768)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=3, help="requests per prompt size and run (default 3)")
    ap.add_argument("--ready-timeout", type=float, default=900, help="seconds to wait for the model to load")
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--log-dir", default=".", help="where the two llama-server logs go")
    a = ap.parse_args(argv)
    try:
        sizes = [int(x) for x in a.prompts.split(",") if x.strip()]
    except ValueError:
        ap.error(f"--prompts must be comma-separated integers, got {a.prompts!r}")
    if not sizes or min(sizes) < 1 or a.runs < 1 or a.max_tokens < 1 or a.draft_max < 1 or a.ctx < max(sizes) + a.max_tokens:
        ap.error("--prompts, --runs, --max-tokens and --draft-max must be >= 1, and --ctx must hold the largest prompt "
                 "plus --max-tokens")
    if not os.access(a.bin, os.X_OK):
        print(f"error: llama-server not found or not executable: {a.bin}", file=sys.stderr)
        return 2

    def on_signal(signum, _frame):   # phase0's watchdog and timeout send TERM: stop the server on the way out
        for sig in (signal.SIGTERM, signal.SIGINT):   # timeout(1) sends TERM twice (child, then group): a second
            signal.signal(sig, signal.SIG_IGN)        # one must not cut the stop() below short
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    base = [a.bin, "-m", a.model, "--host", "127.0.0.1", "-c", str(a.ctx), "-ngl", "99", "-fa", "on",
            "-ctk", a.kv, "-ctv", a.kv, "--no-webui"]
    for flag, val in (("--device", a.device), ("--split-mode", a.split_mode), ("--tensor-split", a.tensor_split)):
        if val:
            base += [flag, val]
    configs = {"plain": [], "spec": ["--spec-type", a.spec, "--spec-draft-n-max", str(a.draft_max)]}
    summary = {"label": a.label, "model": os.path.basename(a.model), "ctx": a.ctx, "spec": a.spec,
               "draft_max": a.draft_max, "runs": a.runs, "max_tokens": a.max_tokens, "configs": {}}
    for name, extra in configs.items():
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        log_path = os.path.join(a.log_dir, f"{a.label}-{name}.llama-server.log")
        proc = None
        print(f"[spec_ab] {name}: starting llama-server on :{port} (log {log_path})", file=sys.stderr, flush=True)
        try:
            proc = start(base + ["--port", str(port)] + extra, log_path)
            wait_ready(url, proc, a.ready_timeout, log_path)
            summary["configs"][name] = measure(url, sizes, a.max_tokens, a.runs, a.request_timeout)
        except (RuntimeError, OSError, http.client.HTTPException, ValueError) as e:   # OSError covers URLError
            summary["configs"][name] = [{"error": str(e)}]
            print(f"[spec_ab] {name}: {e}", file=sys.stderr, flush=True)
            if name == "plain":   # without the baseline there is nothing to compare against
                print(json.dumps(summary))
                return 3
        finally:
            stop(proc)
    plain, spec = summary["configs"].get("plain", []), summary["configs"].get("spec", [])
    summary["spec_active"] = any(r.get("draft_n") for r in spec)
    summary["tg_speedup"] = [{"prompt_tokens": p["prompt_tokens"], "ratio": round(s["tg_tok_s"] / p["tg_tok_s"], 3)}
                             for p, s in zip(plain, spec) if p.get("tg_tok_s") and s.get("tg_tok_s")]
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
