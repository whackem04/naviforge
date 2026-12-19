#!/usr/bin/env python3
"""Accuracy/latency eval of router modes (single, best_of_2, verifier) on GSM8K + HumanEval (stdlib only).

HumanEval solutions run in the bubblewrap sandbox from toolbox/sandbox.py (no network, read-only root, rlimits,
timeout); without a working bwrap grading refuses unless --unsandboxed (or TBX_ALLOW_UNSANDBOXED=1) is given.
"""
import json, os, sys, time, urllib.request, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from naviforge import evalh, grading, sandbox, util  # noqa: E402

ALLOW_UNSANDBOXED = os.environ.get("TBX_ALLOW_UNSANDBOXED") == "1"
if "--unsandboxed" in sys.argv:   # explicit opt-out: run generated code without bwrap (rlimits + timeout only)
    sys.argv.remove("--unsandboxed")
    ALLOW_UNSANDBOXED = True

FENCE = chr(96) * 3

def post(url, body, timeout=1800):
    headers = {"Content-Type": "application/json"}
    if os.environ.get("TBX_ROUTER_TOKEN"):   # needed when the router preset sets allow_code_exec
        headers["Authorization"] = "Bearer " + os.environ["TBX_ROUTER_TOKEN"]
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with util.urlopen(req, timeout=timeout) as r:   # a loopback router never through an http_proxy
        return json.loads(r.read())

def strip_think(t):
    return grading.strip_think(t, strip=False)

def grade_gsm(answer, text):
    return grading.grade_num_gsm8k(answer, text)

def extract_code(text):
    return grading.extract_code(text, "first", strip=False)

def grade_humaneval(item, text):
    return sandbox.passes(grading.humaneval_program(item, text), sandbox.Limits(timeout_s=10), ALLOW_UNSANDBOXED)

def fetch_humaneval(limit, path):
    import urllib.parse
    rows, off = [], 0
    while len(rows) < limit:
        q = urllib.parse.urlencode({"dataset": "openai/openai_humaneval", "config": "openai_humaneval", "split": "test",
                                    "offset": off, "length": min(100, limit - len(rows))})
        with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60) as r:
            b = json.loads(r.read())["rows"]
        if not b:
            break
        rows += [x["row"] for x in b]
        off += len(b)
    with open(path, "w") as fh:
        for r in rows[:limit]:
            fh.write(json.dumps(r) + "\n")

def run(url, suite, items, mode, max_tokens, temperature):
    res, t0 = [], time.perf_counter()
    lat = []
    for it in items:
        if suite == "gsm8k":
            prompt = it["prompt"]
        else:
            prompt = ("Complete the following Python function. Reply with the full function in one " + FENCE + "python code block.\n\n" + FENCE + "python\n"
                      + it["prompt"] + FENCE)
        body = {"model": f"tbx-{mode}", "tbx_mode": mode, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "off"}
        if mode == "best_of_n":
            body["tbx_n"] = 2
            body["temperature"] = 0.7
        s = time.perf_counter()
        err = None
        try:
            out = post(url.rstrip("/") + "/v1/chat/completions", body)
            text = out["choices"][0]["message"].get("content") or ""
            tbx = out.get("tbx")
            toks = out.get("usage", {}).get("completion_tokens")
        except Exception as e:   # graded as an empty (wrong) answer, and counted in "errors"
            err = repr(e)
            text, tbx, toks = "", {"error": err}, 0
        dt = time.perf_counter() - s
        lat.append(dt)
        ok = grade_gsm(it["answer"], text) if suite == "gsm8k" else grade_humaneval(it, text)
        item = {"id": it.get("id", it.get("task_id")), "ok": ok, "latency_s": round(dt, 2), "completion_tokens": toks,
                "tbx": tbx if mode != "speed" else None, "text": text[-300:]}
        if err:   # recorded in every mode: speed mode does not keep "tbx"
            item["error"] = err
        res.append(item)
    wall = time.perf_counter() - t0
    c = sum(r["ok"] for r in res)
    return {"suite": suite, "mode": mode, "n": len(res), "correct": c, "accuracy": round(c / max(1, len(res)), 4),
            "errors": sum(1 for r in res if "error" in r),
            "wall_s": round(wall, 1), "latency_median_s": round(statistics.median(lat), 2),
            "latency_mean_s": round(statistics.mean(lat), 2), "items": res}

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch-humaneval":
        fetch_humaneval(int(sys.argv[2]), sys.argv[3])
        print(sys.argv[3])
        sys.exit(0)
    url, suite, path, mode, outp = sys.argv[2:7]
    limit = int(sys.argv[7]) if len(sys.argv) > 7 else None
    items = [json.loads(l) for l in open(path) if l.strip()][:limit]
    r = run(url, suite, items, mode, 1024 if suite == "gsm8k" else 768, 0.0)
    with open(outp, "w") as fh:
        json.dump(r, fh, indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "items"}))
    if r["errors"]:   # as tbx eval run does
        first = next((it["error"] for it in r["items"] if "error" in it), None)
        print(evalh.failed_requests_warning(r["errors"], r["n"], first), file=sys.stderr)
        sys.exit(3)
