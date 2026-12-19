#!/usr/bin/env python3
"""Harder accuracy eval of router modes: MATH-500 levels 4-5, GSM-Hard, MBPP (stdlib only).

usage: eval_hard.py run URL SUITE FILE MODE OUT [LIMIT] [WORKERS]
  SUITE: math | gsmhard | mbpp
  MODE:  speed | best_of_n | verifier | retry | retry_verifier (any router mode name)
MBPP: the public test asserts are included in the prompt (as in the MBPP 3-shot convention) and, for
best_of_n, passed to the router as tbx_tests so it can select the candidate that passes them (the router preset
must set allow_code_exec = true for that).

Selection leak: with TBX_EVAL_SELECT=graded (the default, as in the published runs) best_of_n picks the candidate
with the same asserts it is graded on, so best_of_n MBPP scores are inflated. TBX_EVAL_SELECT=heldout sends only
the first assert for selection and also reports correct_heldout, graded on the remaining asserts only;
TBX_EVAL_SELECT=none sends no tests (the router falls back to code majority / judge).

Generated code runs in the bubblewrap sandbox from naviforge/sandbox.py (no network, read-only root, rlimits,
timeout). Without a working bwrap the run stops unless --unsandboxed (or TBX_ALLOW_UNSANDBOXED=1) is given.
"""
import json, os, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from naviforge import evalh, grading, mathgrade, sandbox, stats, util  # noqa: E402

ALLOW_UNSANDBOXED = os.environ.get("TBX_ALLOW_UNSANDBOXED") == "1"
if "--unsandboxed" in sys.argv:   # explicit opt-out: run generated code without bwrap (rlimits + timeout only)
    sys.argv.remove("--unsandboxed")
    ALLOW_UNSANDBOXED = True
SELECT = os.environ.get("TBX_EVAL_SELECT", "graded")   # graded | heldout | none
if SELECT not in ("graded", "heldout", "none"):
    raise SystemExit("TBX_EVAL_SELECT must be graded, heldout or none")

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


def grade_num(answer, text):
    return grading.grade_num_hard(answer, text)


def extract_code(text):
    return grading.extract_code(text, "last", strip=False)


def grade_mbpp(item, text, tests=None):
    return sandbox.passes(grading.mbpp_program(item, text, tests), sandbox.Limits(timeout_s=10), ALLOW_UNSANDBOXED)


def selection_tests(item, select=None):
    """Asserts sent to the router as tbx_tests (setup lines first; tbx_test_setup no longer exists)."""
    select = select or SELECT
    if select == "none":
        return None
    setup = [ln for ln in (item.get("setup") or "").splitlines() if ln.strip()]
    tests = item["tests"][:1] if select == "heldout" else item["tests"]
    return setup + list(tests)


def build_prompt(suite, it):
    if suite == "math":
        return ("Solve the following math problem. Reason step by step, then write the final answer on the last line "
                "in the form \\boxed{answer}.\n\n" + it["prompt"])
    if suite == "gsmhard":
        return it["prompt"] + "\n\nSolve the problem step by step, then write the final numeric answer on the last line as 'Answer: <number>'."
    tests = "\n".join(it["tests"])
    return ("Write a Python function for the following task.\n\n" + it["prompt"] + "\n\nYour code should pass these tests:\n"
            + tests + "\n\nReply with the full function in one " + FENCE + "python code block.")


REASONING = os.environ.get("TBX_EVAL_REASONING", "")  # "" = off (as before); on | low | high | xhigh
MAXTOK_OVERRIDE = int(os.environ.get("TBX_EVAL_MAXTOK", "0") or 0)
MAXTOK = {"math": 3072, "gsmhard": 1536, "mbpp": 1024}


def one(url, suite, it, mode):
    body = {"model": f"tbx-{mode}", "tbx_mode": mode, "messages": [{"role": "user", "content": build_prompt(suite, it)}],
            "max_tokens": MAXTOK[suite], "temperature": 0.0, "reasoning_effort": "off"}
    if mode == "best_of_n":
        body["tbx_n"] = 2
        body["temperature"] = 0.7
        if suite == "mbpp" and selection_tests(it) is not None:
            body["tbx_tests"] = selection_tests(it)
    if REASONING:  # thinking on: drop reasoning_effort=off, let the server default (Citron: high) apply
        body.pop("reasoning_effort", None)
        if REASONING != "on":
            body["reasoning_effort"] = REASONING
        body["max_tokens"] = MAXTOK_OVERRIDE or max(MAXTOK[suite], 16384)
    s = time.perf_counter()
    err = None
    try:
        out = post(url.rstrip("/") + "/v1/chat/completions", body)
        text = out["choices"][0]["message"].get("content") or ""
        tbx = out.get("tbx")
        ch = out["choices"][0]
        finish = ch.get("finish_reason")
        toks = out.get("usage", {}).get("completion_tokens")
    except Exception as e:  # noqa: BLE001 - graded as an empty (wrong) answer, and counted in "errors"
        err = repr(e)
        text, tbx, toks, finish = "", {"error": err}, 0, "error"
    dt = time.perf_counter() - s
    if suite == "math":
        ok = mathgrade.grade(it["answer"], text)
    elif suite == "gsmhard":
        ok = grade_num(it["answer"], text)
    else:
        ok = grade_mbpp(it, text)
    extra = {"error": err} if err else {}
    if suite == "mbpp" and SELECT == "heldout":
        extra["ok_heldout"] = grade_mbpp(it, text, it["tests"][1:]) if len(it["tests"]) > 1 else None
    return {**extra, "id": it["id"], "ok": ok, "latency_s": round(dt, 2), "completion_tokens": toks, "finish": finish,
            "tbx": tbx, "text": text[-300:]}


def wilson(k, n, z=1.96):
    """naviforge.stats.wilson rounded to 4 dp, the format of the published result files."""
    lo, hi = stats.wilson(k, n, z)
    return (round(lo, 4), round(hi, 4))


def run(url, suite, items, mode, workers):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda it: one(url, suite, it, mode), items))
    wall = time.perf_counter() - t0
    lat = sorted(r["latency_s"] for r in res)
    c = sum(r["ok"] for r in res)
    return {"suite": suite, "mode": mode, "workers": workers, "n": len(res), "correct": c,
            "accuracy": round(c / max(1, len(res)), 4), "ci95_wilson": wilson(c, len(res)),
            "wall_s": round(wall, 1), "latency_median_s": statistics.median(lat),
            "latency_p90_s": lat[min(len(lat) - 1, int(0.9 * len(lat)))], "latency_mean_s": round(statistics.mean(lat), 2),
            "errors": sum(1 for r in res if r["finish"] == "error"),
            "truncated": sum(1 for r in res if r["finish"] == "length"),
            "reasoning": REASONING or "off",
            "select": SELECT if suite == "mbpp" and mode == "best_of_n" else None,
            "correct_heldout": (sum(1 for r in res if r.get("ok_heldout")) if SELECT == "heldout" else None),
            "mean_completion_tokens": round(statistics.mean([r["completion_tokens"] or 0 for r in res]), 1),
            "items": res}


if __name__ == "__main__":
    url, suite, path, mode, outp = sys.argv[2:7]
    limit = int(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else None
    workers = int(sys.argv[8]) if len(sys.argv) > 8 else 1
    items = [json.loads(l) for l in open(path) if l.strip()]
    if suite == "mbpp" and not ALLOW_UNSANDBOXED and not sandbox.bwrap_works():
        raise SystemExit("MBPP grading runs model code: install bubblewrap (bwrap) or set TBX_ALLOW_UNSANDBOXED=1")
    if limit:
        items = items[:limit]
    r = run(url, suite, items, mode, workers)
    with open(outp, "w") as fh:
        json.dump(r, fh, indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "items"}))
    if r["errors"]:   # as tbx eval run does
        first = next((it["error"] for it in r["items"] if "error" in it), None)
        print(evalh.failed_requests_warning(r["errors"], r["n"], first), file=sys.stderr)
        sys.exit(3)
