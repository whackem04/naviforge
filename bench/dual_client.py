#!/usr/bin/env python3
"""HTTP client for Phase 1/2 dual-card measurements (stdlib)."""
import json, os, sys, time, threading, urllib.request, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from naviforge.util import urlopen  # noqa: E402 - loopback backends never go through an http_proxy

def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def chat(base, prompt, max_tokens=256, temperature=0.0, seed=None, extra=None):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature,
            "reasoning_effort": "off"}
    if seed is not None: body["seed"] = seed
    if extra: body.update(extra)
    t0 = time.perf_counter()
    out = post(base.rstrip("/") + "/v1/chat/completions", body)
    dt = time.perf_counter() - t0
    ch = out["choices"][0]["message"]
    text = ch.get("content") or ""
    usage = out.get("usage", {})
    return {"latency_s": dt, "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "text": text, "tbx": out.get("tbx"), "timings": out.get("timings")}

PROMPTS = [
 "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into seconds. Include tests.",
 "Explain how HTTP/2 flow control works, including connection and stream windows, in about 300 words.",
 "Implement a thread-safe LRU cache in Python with get and put methods, plus unit tests.",
 "Describe the causes and consequences of the 1973 oil crisis in about 300 words.",
]

def concurrent(base, n_streams, per_stream, max_tokens, prompts=None):
    prompts = prompts or PROMPTS
    results = [[] for _ in range(n_streams)]
    def worker(i):
        for k in range(per_stream):
            try:
                results[i].append(chat(base, prompts[(i + k) % len(prompts)], max_tokens))
            except Exception as e:
                results[i].append({"error": repr(e), "latency_s": 0, "completion_tokens": 0})
    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(n_streams)]
    for t in ths: t.start()
    for t in ths: t.join()
    wall = time.perf_counter() - t0
    flat = [r for rs in results for r in rs]
    errs = [r for r in flat if "error" in r]
    ok = [r for r in flat if "error" not in r]
    toks = sum(r["completion_tokens"] or 0 for r in ok)
    lat = sorted(r["latency_s"] for r in ok) or [0]
    return {"streams": n_streams, "requests": len(flat), "errors": len(errs), "error_examples": [e["error"][:200] for e in errs[:2]],
            "wall_s": round(wall, 2), "completion_tokens": toks,
            "aggregate_tok_s": round(toks / wall, 2), "latency_median_s": round(statistics.median(lat), 2),
            "latency_p90_s": round(lat[int(0.9 * (len(lat) - 1))], 2), "latency_max_s": round(lat[-1], 2),
            "per_request_tok_s_median": round(statistics.median([(r["completion_tokens"] or 0) / r["latency_s"] for r in ok]), 2) if ok else None}

def long_prompt(target_tokens):
    # ~1.3 tokens/word of plain prose; build a long document then ask a question.
    para = ("The warehouse ledger records every pallet that enters and leaves the building, with a timestamp, "
            "a shelf code, and the name of the clerk who signed for it. Auditors compare the ledger against the physical count. ")
    words_needed = int(target_tokens / 1.3)
    reps = max(1, words_needed // len(para.split()))
    return (para * reps) + "\n\nSummarize the passage above in three sentences."

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "conc":
        base, n, per, mt = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        print(json.dumps(concurrent(base, n, per, mt)))
    elif cmd == "one":
        r = chat(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 256)
        r["text"] = r["text"][:200]
        print(json.dumps(r))
    elif cmd == "long":
        p = long_prompt(int(sys.argv[3]))
        try:
            r = chat(sys.argv[2], p, 64)
            r["text"] = r["text"][:160]
        except Exception as e:
            body = getattr(e, "read", lambda: b"")()
            r = {"error": repr(e), "body": body[:300].decode("utf-8", "replace")}
        print(json.dumps(r))
