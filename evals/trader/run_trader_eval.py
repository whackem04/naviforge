#!/usr/bin/env python3
"""Trader eval runner: DemoScreener coding-fix tasks + DemoScreener trading-logic tasks (stdlib only; grading the
coding tasks needs a Python with numpy and pandas, checked before any request).

  run_trader_eval.py run --base-url URL [--suite all|coding|logic] [--mode speed|retry_verifier|split|...]
                         [--reasoning default|off|on|low|high|xhigh] [--max-tokens N] [--workers N]
                         [--limit N] [--ids PREFIX] [--include-extra] [--route auto|logic|code] [--out PREFIX]
  run_trader_eval.py compare A.results.json B.results.json [--out FILE]
  run_trader_eval.py grade-reference [--suite ...]

run writes PREFIX.results.json (per-task) and PREFIX.summary.json. compare does a paired exact McNemar test
(overall, coding, logic) on the tasks both runs share. Endpoint may be the tbx router or a plain
OpenAI-compatible server; --mode is sent as tbx_mode and model tbx-<mode> (ignored by plain servers).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import traderlib as L  # noqa: E402
from naviforge.util import nonnegative_int, positive_int, urlopen  # noqa: E402 - traderlib put the repo on sys.path

# logic 8192 (was 4096): on the split logic route (thinking on) logic_rsi_01..03 and logic_schema_s1_10 used the whole
# 4096-token budget on reasoning and returned no answer (Dec 15).
DEFAULT_MAXTOK = {"coding": 8192, "logic": 8192}
THINKING_MIN = 16384


def load_suite(suite: str, include_extra: bool = False) -> list:
    tasks = L.load_tasks(suite)
    if include_extra and suite in ("all", "logic"):
        p = HERE / "tasks" / "logic_extra.jsonl"
        if p.exists():
            tasks += [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return tasks


def build_body(task: dict, mode: str | None, reasoning: str, max_tokens: int | None, route: str) -> dict:
    body = {"messages": [{"role": "user", "content": task["prompt"]}], "temperature": 0.0,
            "max_tokens": max_tokens or DEFAULT_MAXTOK[task["type"]]}
    if mode:
        body["tbx_mode"] = mode
        body["model"] = "tbx-" + mode
    else:
        body["model"] = "default"
    if reasoning == "off":
        body["reasoning_effort"] = "off"
    elif reasoning in ("on", "low", "high", "xhigh"):
        if reasoning != "on":
            body["reasoning_effort"] = reasoning
        if not max_tokens:
            body["max_tokens"] = max(body["max_tokens"], THINKING_MIN)
    # reasoning == "default": send nothing, so the router/server (e.g. split mode) decides
    if route in ("logic", "code"):
        body["tbx_route"] = route
    elif route == "auto":
        body["tbx_route"] = "code" if task["type"] == "coding" else "logic"  # coding tasks -> code route, logic tasks -> logic route (split mode)
    return body


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as r:   # a loopback router never through an http_proxy
        return json.loads(r.read())


def grade(task: dict, text: str, python: str | None, test_timeout: float) -> dict:
    if task["type"] == "coding":
        code = L.extract_code(text)
        if not code.strip():
            return {"ok": False, "reason": "no code"}
        try:
            r = L.run_hidden_tests(code, task["tests"], timeout=test_timeout, python=python)
        except L.GraderSetupError:
            raise                      # no sandbox, root, a required cgroup missing: nothing can be graded, stop the run
        except Exception as e:  # noqa: BLE001 - one answer must never end the run (results are written at the end)
            return {"ok": False, "reason": "grader error: %s: %s" % (type(e).__name__, str(e)[:160])}
        return {"ok": bool(r["ok"]), "reason": "" if r["ok"] else r["summary"]}
    g = L.grade_logic(task, text)
    return {"ok": bool(g["ok"]), "reason": g["reason"]}


def run_one(task, args) -> dict:
    body = build_body(task, args.mode, args.reasoning, args.max_tokens, args.route)
    t0 = time.perf_counter()
    text, finish, toks, tbx, err = "", None, None, None, None
    for attempt in range(args.retries + 1):
        try:
            out = post(args.base_url, body, args.timeout)
            ch = out["choices"][0]
            msg = ch.get("message") or {}
            text = msg.get("content") or ""
            finish = ch.get("finish_reason")
            toks = (out.get("usage") or {}).get("completion_tokens")
            tbx = out.get("tbx")
            err = None
            break
        except Exception as e:  # noqa: BLE001 - record and continue
            err = repr(e)[:300]
            finish = "error"
            if attempt < args.retries:
                time.sleep(2.0)
    dt = time.perf_counter() - t0
    g = grade(task, text, args.python, args.test_timeout) if err is None else {"ok": False, "reason": "request error"}
    split = (tbx or {}).get("split") if isinstance(tbx, dict) else None
    return {"id": task["id"], "type": task["type"], "category": task.get("category") or task.get("origin"),
            "ok": g["ok"], "reason": g["reason"], "latency_s": round(dt, 2), "completion_tokens": toks,
            "finish": finish, "error": err, "split_route": (split or {}).get("route") if isinstance(split, dict) else None,
            "response": text}


def summarize(results: list, meta: dict) -> dict:
    def block(rows):
        n = len(rows)
        k = sum(r["ok"] for r in rows)
        lat = sorted(r["latency_s"] for r in rows) or [0.0]
        return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0, "ci95_wilson": L.wilson(k, n),
                "errors": sum(r["finish"] == "error" for r in rows),
                "truncated": sum(r["finish"] == "length" for r in rows),
                "latency_median_s": statistics.median(lat),
                "latency_p90_s": lat[min(len(lat) - 1, int(0.9 * len(lat)))],
                "mean_completion_tokens": round(statistics.mean([r["completion_tokens"] or 0 for r in rows]), 1) if rows else 0}
    out = dict(meta)
    out["overall"] = block(results)
    for typ in ("coding", "logic"):
        rows = [r for r in results if r["type"] == typ]
        if rows:
            out[typ] = block(rows)
    cats = {}
    for r in results:
        cats.setdefault("%s/%s" % (r["type"], r["category"]), []).append(r)
    out["by_category"] = {k: {"n": len(v), "correct": sum(x["ok"] for x in v)} for k, v in sorted(cats.items())}
    routes = {}
    for r in results:
        if r.get("split_route"):
            routes.setdefault(r["type"], {}).setdefault(r["split_route"], 0)
            routes[r["type"]][r["split_route"]] += 1
    if routes:
        out["split_routes"] = routes
    return out


def cmd_run(args) -> int:
    tasks = load_suite(args.suite, args.include_extra)
    if args.ids:
        tasks = [t for t in tasks if t["id"].startswith(args.ids)]
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        print("no tasks selected", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cgroup = grader = "not used (no coding tasks)"
    if any(t["type"] == "coding" for t in tasks):
        # before any request, and recorded: the cgroup depends on the host by default, and a grading Python without
        # numpy/pandas would score the answers that use them as wrong
        cgroup = L.cgroup_state()
        try:
            grader = L.grading_environment(args.python, args.test_timeout)
        except L.GraderSetupError as e:
            print("error: " + str(e), file=sys.stderr)
            return 3
    t0 = time.perf_counter()
    results = []
    aborted = None
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        try:
            for i, r in enumerate(ex.map(lambda t: run_one(t, args), tasks), 1):
                results.append(r)
                print("[%3d/%d] %-40s %s %6.1fs %s" % (i, len(tasks), r["id"], "PASS" if r["ok"] else "fail",
                                                   r["latency_s"], r["reason"][:80]), flush=True)
        except L.GraderSetupError as e:
            # the grader cannot go on (e.g. its memory cgroup stopped working mid-run): keep what was graded,
            # clearly marked partial, instead of losing the whole run (results were only written at the end)
            aborted = str(e)
            ex.shutdown(wait=False, cancel_futures=True)
    if aborted and not results:
        print("error: " + aborted, file=sys.stderr)
        return 3
    meta = {"base_url": args.base_url, "suite": args.suite, "mode": args.mode, "reasoning": args.reasoning,
            "max_tokens": args.max_tokens, "route": args.route, "workers": args.workers,
            "wall_s": round(time.perf_counter() - t0, 1), "include_extra": args.include_extra,
            "task_set_version": L.TASK_SET_VERSION, "grader_memory_cgroup": cgroup, "grader_python": grader}
    if aborted:
        meta.update({"aborted": aborted, "tasks_planned": len(tasks), "tasks_graded": len(results)})
    Path(str(out) + ".results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1), encoding="utf-8")
    summ = summarize(results, meta)
    Path(str(out) + ".summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("overall", "coding", "logic") if k in summ}, indent=1))
    if aborted:
        print("error: run aborted after %d of %d tasks (results above are partial, marked in the files): %s"
              % (len(results), len(tasks), aborted), file=sys.stderr)
        return 3
    return 0


def _load_results(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["id"]: r for r in d["results"]}


def compare(path_a: str, path_b: str) -> dict:
    a, b = _load_results(path_a), _load_results(path_b)
    out = {"a": path_a, "b": path_b}
    out["overall"] = L.paired({i: r["ok"] for i, r in a.items()}, {i: r["ok"] for i, r in b.items()})
    for typ in ("coding", "logic"):
        out[typ] = L.paired({i: r["ok"] for i, r in a.items() if r["type"] == typ},
                            {i: r["ok"] for i, r in b.items() if r["type"] == typ})
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        out["unpaired"] = {"only_in_a": only_a, "only_in_b": only_b}
    partial = {}
    for key, path in (("a", path_a), ("b", path_b)):
        meta = json.loads(Path(path).read_text(encoding="utf-8")).get("meta") or {}
        if meta.get("aborted"):
            partial[key] = meta["aborted"]
    if partial:
        out["partial_runs"] = partial   # an aborted run: compare only the tasks both runs graded
    return out


def cmd_compare(args) -> int:
    res = compare(args.a, args.b)
    txt = json.dumps(res, indent=1)
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


def cmd_grade_reference(args) -> int:
    bad = 0
    tasks = load_suite(args.suite, args.include_extra)
    try:
        if any(t["type"] == "coding" for t in tasks):
            print("grading Python:", L.grading_environment(args.python, args.test_timeout))
        for t in tasks:
            if t["type"] == "coding":
                g = grade(t, L.FENCE + "python\n" + t["reference"] + "\n" + L.FENCE, args.python, args.test_timeout)
            else:
                g = grade(t, t["reference_response"], None, 0)
            bad += not g["ok"]
            if not g["ok"]:
                print("FAIL", t["id"], g["reason"])
    except L.GraderSetupError as e:   # root, no sandbox, a required cgroup missing: nothing can be graded (as run)
        print("error: " + str(e), file=sys.stderr)
        return 3
    print("reference grading problems:", bad)
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080")
    r.add_argument("--suite", default="all", choices=["all", "coding", "logic"])
    r.add_argument("--mode", default=None, help="router mode: speed, retry_verifier, split, ... (omit for plain servers)")
    r.add_argument("--reasoning", default="off", choices=["default", "off", "on", "low", "high", "xhigh"])
    r.add_argument("--max-tokens", type=int, default=None)
    r.add_argument("--route", default="none", choices=["none", "auto", "logic", "code"],
                   help="split-mode route override: auto = coding->code, logic->logic")
    r.add_argument("--workers", type=positive_int, default=2)
    r.add_argument("--limit", type=nonnegative_int, default=0, help="first N tasks only (default 0 = all)")
    r.add_argument("--ids", default="")
    r.add_argument("--include-extra", action="store_true", help="also run tasks/logic_extra.jsonl")
    r.add_argument("--timeout", type=float, default=1800.0)
    r.add_argument("--retries", type=nonnegative_int, default=1, help="extra attempts after a failed request (default 1)")
    r.add_argument("--test-timeout", type=float, default=60.0)
    r.add_argument("--python", default=None,
                   help="Python with numpy and pandas for grading coding tasks (default: this one; checked inside the sandbox)")
    r.add_argument("--out", default="results/trader/run")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out")
    g = sub.add_parser("grade-reference")
    g.add_argument("--suite", default="all", choices=["all", "coding", "logic"])
    g.add_argument("--include-extra", action="store_true")
    g.add_argument("--python", default=None)
    g.add_argument("--test-timeout", type=float, default=60.0)
    args = ap.parse_args(argv)
    return {"run": cmd_run, "compare": cmd_compare, "grade-reference": cmd_grade_reference}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
