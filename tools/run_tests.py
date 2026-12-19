#!/usr/bin/env python3
"""Stdlib-only parallel unittest runner for Navi Forge.

Runs test targets across worker subprocesses (splitting large modules into TestCase classes, and
splitting heavy standalone classes without setUpClass/tearDownClass into per-method targets) so the
full suite finishes well under 20 seconds with full process isolation.

  python3 tools/run_tests.py             # auto worker count
  python3 tools/run_tests.py --jobs 8    # explicit worker count
  python3 tools/run_tests.py --serial    # single-process fallback
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"
RAN_RE = re.compile(r"^Ran (\d+) tests? in ([0-9.]+)s$", re.M)
SKIP_RE = re.compile(r"^OK \(skipped=(\d+)\)$", re.M)

# Modules whose standalone TestCase classes spawn subprocesses/sleeps and benefit from per-method parallelism.
SPLIT_METHOD_MODULES = {"test_ext_evals", "test_trader_eval", "test_router_security"}


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _concrete_test_classes(tree: ast.Module) -> list[tuple[int, str, list[str], bool]]:
    """Return (weight, ClassName, own_test_methods, has_class_hooks) for every concrete TestCase subclass."""
    class_nodes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    bases_map = {name: [_base_name(b) for b in node.bases] for name, node in class_nodes.items()}
    own_methods = {
        name: [item.name for item in node.body if isinstance(item, ast.FunctionDef) and item.name.startswith("test_")]
        for name, node in class_nodes.items()
    }
    class_hooks = {
        name: any(isinstance(item, ast.FunctionDef) and item.name in ("setUpClass", "tearDownClass")
                  for item in node.body)
        for name, node in class_nodes.items()
    }

    def is_tc(name: str, seen: set[str] | None = None) -> bool:
        seen = seen or set()
        if name in seen:
            return False
        seen.add(name)
        for b in bases_map.get(name, ()):
            if b == "TestCase":
                return True
            if b in class_nodes and is_tc(b, seen):
                return True
        return False

    def inherited_tests(name: str, seen: set[str] | None = None) -> list[str]:
        seen = seen or set()
        if name in seen:
            return []
        seen.add(name)
        out = list(own_methods.get(name, ()))
        for b in bases_map.get(name, ()):
            if b in class_nodes:
                for m in inherited_tests(b, seen):
                    if m not in out:
                        out.append(m)
        return out

    out: list[tuple[int, str, list[str], bool]] = []
    for name, node in class_nodes.items():
        methods = inherited_tests(name) if is_tc(name) else []
        if methods:
            span = (getattr(node, "end_lineno", node.lineno) - node.lineno + 1) * 50
            out.append((span, name, methods, class_hooks[name]))
    return out


def expected_counts() -> dict[str, int]:
    """Test methods per target name (module, module.Class, module.Class.method), from the AST.

    A target whose process exits 0 after running fewer tests than this (os._exit(0) in code under test, a forked
    child falling through, a module that stops importing half way) used to count as OK with its tests silently
    missing from the total."""
    out: dict[str, int] = {}
    for p in sorted(TESTS_DIR.glob("test_*.py")):
        mod = f"tests.{p.stem}"
        tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
        total = 0
        for _, cname, methods, _ in _concrete_test_classes(tree):
            out[f"{mod}.{cname}"] = len(methods)
            for m in methods:
                out[f"{mod}.{cname}.{m}"] = 1
            total += len(methods)
        out[mod] = total
    return out


def discover_targets(split_classes: bool = True) -> list[tuple[int, str]]:
    """Return (weight, dotted_target) pairs sorted heaviest-first to minimize tail latency."""
    targets: list[tuple[int, str]] = []
    for p in sorted(TESTS_DIR.glob("test_*.py")):
        mod = f"tests.{p.stem}"
        size = p.stat().st_size
        if split_classes and (size > 10_000 or p.stem in SPLIT_METHOD_MODULES):
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src, str(p))
            has_mod_hooks = any(
                isinstance(n, ast.FunctionDef) and n.name in ("setUpModule", "tearDownModule")
                for n in tree.body
            )
            classes = _concrete_test_classes(tree)
            if not has_mod_hooks and classes:
                if p.stem in SPLIT_METHOD_MODULES:
                    for weight, cname, methods, has_hooks in classes:
                        if not has_hooks and len(methods) > 1:
                            for meth in methods:
                                targets.append((max(weight, 50_000), f"{mod}.{cname}.{meth}"))
                        else:
                            targets.append((weight, f"{mod}.{cname}"))
                    continue
                if len(classes) > 1:
                    for weight, cname, _, _ in classes:
                        targets.append((weight, f"{mod}.{cname}"))
                    continue
        targets.append((size, mod))
    targets.sort(key=lambda x: x[0], reverse=True)
    return targets


def _run_one(target: str, expected: int | None = None, timeout: float = 900.0, env: dict | None = None) -> dict:
    t0 = time.monotonic()
    cmd = [sys.executable, "-W", "ignore::ResourceWarning", "-m", "unittest", target]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env)
        rc, combined = r.returncode, (r.stdout or "") + "\n" + (r.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        rc, combined = 124, out + f"\nrun_tests: {target} timed out after {timeout:g} s"
    elapsed = time.monotonic() - t0
    m = RAN_RE.search(combined)
    ran = int(m.group(1)) if m else 0
    sm = SKIP_RE.search(combined)
    skipped = int(sm.group(1)) if sm else 0
    if rc == 0 and not m:
        rc, combined = 1, combined + f"\nrun_tests: {target} exited 0 without unittest's 'Ran N tests' line"
    elif rc == 0 and expected and ran < expected:
        rc, combined = 1, combined + f"\nrun_tests: {target} ran {ran} of the {expected} tests it defines"
    return {
        "target": target,
        "rc": rc,
        "ran": ran,
        "skipped": skipped,
        "elapsed": elapsed,
        "output": combined,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-j", "--jobs", type=int, default=0, help="worker processes (default: auto)")
    ap.add_argument("--serial", action="store_true", help="run sequentially in one process")
    ap.add_argument("-v", "--verbose", action="store_true", help="print per-target timings")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per target before it counts as failed")
    a = ap.parse_args(argv)
    # Tests create temporary trees (fake sysfs/proc, labs, presets) and not all of them remove theirs: every run left
    # about 160 entries in /tmp. They all go under one private TMPDIR per run, removed at the end.
    tmp_root = tempfile.mkdtemp(prefix="tbx-tests-")
    try:
        return _run(a, {**os.environ, "TMPDIR": tmp_root})
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _run(a: argparse.Namespace, env: dict) -> int:
    t0 = time.monotonic()
    if a.serial or a.jobs == 1:
        r = subprocess.run(
            [sys.executable, "-W", "ignore::ResourceWarning", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
            cwd=ROOT, env=env,
        )
        return r.returncode

    jobs = a.jobs if a.jobs > 0 else min(max((os.cpu_count() or 4) * 2, 4), 8)
    targets = discover_targets(split_classes=True)
    want = expected_counts()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_run_one, tgt, want.get(tgt), a.timeout, env) for _, tgt in targets]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            if a.verbose or res["rc"] != 0:
                status = "OK" if res["rc"] == 0 else "FAIL"
                print(f"[{status:4}] {res['target']} ({res['ran']} tests, {res['elapsed']:.2f}s)", flush=True)

    wall = time.monotonic() - t0
    total_ran = sum(r["ran"] for r in results)
    total_skipped = sum(r["skipped"] for r in results)
    failed = [r for r in results if r["rc"] != 0]
    for f in failed:
        print(f"\n=== FAILURE: {f['target']} (rc={f['rc']}) ===", file=sys.stderr)
        lines = [ln for ln in f["output"].splitlines() if not ln.startswith("[router]")]
        print("\n".join(lines[-80:]), file=sys.stderr)

    skip_note = f" (skipped={total_skipped})" if total_skipped else ""
    if failed:
        print(f"FAILED: {len(failed)}/{len(results)} target(s), {total_ran} tests in {wall:.2f}s{skip_note}",
              file=sys.stderr)
        return 1
    print(f"Ran {total_ran} tests in {wall:.2f}s across {jobs} workers ({len(results)} targets) — OK{skip_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
