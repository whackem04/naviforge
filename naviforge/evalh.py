"""Accuracy evals against any OpenAI-compatible endpoint (stdlib only).

Suites are JSONL files: {"id", "prompt", "answer", "grader": "number|choice|regex|contains"}.
  tbx eval fetch gsm8k --limit 200        -> evals/data/gsm8k.jsonl (HF datasets-server API, public)
  tbx eval run --url URL --suite evals/data/gsm8k.jsonl [--mode best_of_n] [--reasoning off]
The router modes are selected with the request field tbx_mode, so the same suite measures
speed / quality / best_of_n / verifier configurations side by side with wall time.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .grading import grade_item as grade  # noqa: F401 - tbx eval suites
from .util import EVAL_DATA_DIR, SafeRedirects, is_loopback_url, positive_int

MAX_RESPONSE_BYTES = 64 << 20   # a completion or a dataset page is far smaller; bounds a runaway or hostile server

_OPENER = urllib.request.build_opener(SafeRedirects)   # drops the API key on a redirect to another origin
# a loopback endpoint (the router, a local llama-server) never goes through an http_proxy from the environment
_OPENER_DIRECT = urllib.request.build_opener(SafeRedirects, urllib.request.ProxyHandler({}))


def _get_json(url_or_req, timeout: float):
    url = url_or_req.full_url if isinstance(url_or_req, urllib.request.Request) else str(url_or_req)
    with (_OPENER_DIRECT if is_loopback_url(url) else _OPENER).open(url_or_req, timeout=timeout) as r:
        data = r.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError(f"response larger than {MAX_RESPONSE_BYTES >> 20} MiB")
    return json.loads(data)


# far above any real response; a larger count is garbage (summing a 400-digit int made run_suite's tokens/s
# division raise OverflowError after every item had been graded)
MAX_USAGE_TOKENS = 1 << 31


def _usage_tokens(usage) -> int:
    """completion_tokens as an int in 0..MAX_USAGE_TOKENS; anything else (missing, string, nan, inf, bool, negative,
    absurdly large) counts 0."""
    v = usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0
    try:
        n = int(v)   # a float truncates; nan raises ValueError, inf OverflowError
    except (OverflowError, ValueError):
        return 0
    return n if 0 <= n <= MAX_USAGE_TOKENS else 0


DATASETS = {
    "gsm8k": {"dataset": "openai/gsm8k", "config": "main", "split": "test", "grader": "number",
              "prompt": lambda r: r["question"] + "\nThink step by step, then end with 'Answer: <number>'.",
              "answer": lambda r: r["answer"].split("####")[-1].strip()},
    "mmlu-pro": {"dataset": "TIGER-Lab/MMLU-Pro", "config": "default", "split": "test", "grader": "choice",
                 "prompt": lambda r: r["question"] + "\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"]))
                 + "\nEnd with 'Answer: <letter>'.",
                 "answer": lambda r: r["answer"]},
}


def fetch(name: str, limit: int, out_dir: Path) -> Path:
    """Download a public dataset (GSM8K / MMLU-Pro) from the HF datasets-server into a suite JSONL."""
    spec = DATASETS[name]
    rows, offset = [], 0
    while len(rows) < limit:
        q = urllib.parse.urlencode({"dataset": spec["dataset"], "config": spec["config"], "split": spec["split"],
                                    "offset": offset, "length": min(100, limit - len(rows))})
        page = _get_json("https://datasets-server.huggingface.co/rows?" + q, timeout=60)
        batch = page.get("rows") if isinstance(page, dict) else None
        if not isinstance(batch, list):
            raise SystemExit(f"unexpected response from the datasets server for {name}: no 'rows' list")
        if not batch:
            break
        rows += [b["row"] for b in batch if isinstance(b, dict) and isinstance(b.get("row"), dict)]
        offset += len(batch)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows[:limit]):
            fh.write(json.dumps({"id": f"{name}-{i}", "prompt": spec["prompt"](r), "answer": spec["answer"](r),
                                 "grader": spec["grader"]}) + "\n")
    return path


def ask(url: str, prompt: str, mode: str | None, reasoning: str | None, max_tokens: int, key: str | None) -> tuple[str, dict]:
    """Send one eval prompt to an OpenAI-compatible endpoint and return the response text."""
    body = {"model": f"tbx-{mode}" if mode else "default", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    if mode:
        body["tbx_mode"] = mode
    if reasoning:
        body["reasoning_effort"] = reasoning
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    out = _get_json(req, timeout=1800)
    if not isinstance(out, dict) or not isinstance(out.get("choices"), list) or not out["choices"]:
        raise ValueError("response has no choices list")
    ch = out["choices"][0]
    if not isinstance(ch, dict):
        raise ValueError("response choice is not an object")
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    text = msg.get("content") or ch.get("text") or ""
    if not isinstance(text, str):   # e.g. content parts
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict)) if isinstance(text, list) else str(text)
    usage = out.get("usage")
    return text, usage if isinstance(usage, dict) else {}


def run_suite(url: str, suite: Path, mode: str | None, reasoning: str | None, limit: int | None,
              max_tokens: int, key_env: str | None) -> dict:
    """Evaluate a suite JSONL against an endpoint, optionally in a router mode, and return the summary."""
    key = os.environ.get(key_env) if key_env else None
    items = [json.loads(line) for line in suite.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = items if limit is None else items[:max(0, limit)]   # 0 means none, not all
    correct, toks, errors, t0, detail = 0, 0, 0, time.time(), []
    for it in items:
        row = {"id": it["id"]}
        try:
            text, usage = ask(url, it["prompt"], mode, reasoning, max_tokens, key)
            ok = grade(it, text)
        except Exception as e:  # noqa: BLE001 - one failed request must not end the run, but it is not a wrong answer
            usage, ok = {}, False
            errors += 1
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        correct += ok
        toks += _usage_tokens(usage)
        detail.append({**row, "ok": ok})
    wall = time.time() - t0
    return {"suite": suite.stem, "mode": mode, "reasoning": reasoning, "n": len(items), "correct": correct,
            "errors": errors, "accuracy": round(correct / max(len(items), 1), 4), "wall_s": round(wall, 1),
            "completion_tokens": toks, "tok_per_s_wall": round(toks / wall, 2) if wall else None, "items": detail}


def failed_requests_warning(errors: int, n: int, first: str | None) -> str:
    """The warning printed (with exit status 3) by tbx eval run and bench/eval_*.py when requests failed: a failed
    request is graded as a wrong answer, so the accuracy above it is not the model's."""
    return (f"warning: {errors} of {n} requests failed and count as wrong above, so the accuracy is not the model's"
            + (f" (first: {first})" if first else "") + "; exit status 3")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx eval."""
    ap = argparse.ArgumentParser(prog="tbx eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("name", choices=sorted(DATASETS), help="dataset to fetch")
    f.add_argument("--limit", type=positive_int, default=200, help="number of items to fetch (default 200)")
    f.add_argument("--out", default=str(EVAL_DATA_DIR),
                   help="output directory (default evals/data in a checkout, else ~/.local/share/naviforge/evals)")
    r = sub.add_parser("run")
    r.add_argument("--url", required=True, help="OpenAI-compatible base URL")
    r.add_argument("--suite", required=True, help="suite JSONL file")
    r.add_argument("--mode", choices=["speed", "quality", "best_of_n", "verifier"], help="router mode (sent as tbx_mode)")
    r.add_argument("--reasoning", choices=["off", "low", "high", "xhigh"], help="reasoning_effort sent with each request")
    r.add_argument("--limit", type=positive_int, help="evaluate only the first N items")
    r.add_argument("--max-tokens", type=positive_int, default=4096, help="max_tokens per request (default 4096)")
    r.add_argument("--key-env", help="env var holding an API key (value never printed)")
    r.add_argument("--out", help="write the results JSON here")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(fetch(a.name, a.limit, Path(a.out)))
        return 0
    if a.key_env and not os.environ.get(a.key_env):
        ap.error(f"--key-env {a.key_env}: that environment variable is not set (or empty)")
    res = run_suite(a.url, Path(a.suite), a.mode, a.reasoning, a.limit, a.max_tokens, a.key_env)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{res['suite']} mode={res['mode']} reasoning={res['reasoning']}: {res['correct']}/{res['n']} = {res['accuracy']:.1%} "
          f"in {res['wall_s']} s ({res['tok_per_s_wall']} tok/s wall)")
    if res["errors"]:
        first = next(i["error"] for i in res["items"] if "error" in i)
        print(failed_requests_warning(res["errors"], res["n"], first), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
