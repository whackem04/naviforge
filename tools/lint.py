#!/usr/bin/env python3
"""Stdlib-only lint: unused imports, bare except, long lines, trailing whitespace, tabs, secrets-looking literals."""
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAXLEN = 200
SECRET = re.compile(r"(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})")


def unused_imports(tree: ast.AST, src: str):
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names[(a.asname or a.name).split(".")[0]] = node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for a in node.names:
                names[a.asname or a.name] = node.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
           {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    allx = re.search(r"__all__\s*=", src)
    lines = src.splitlines()
    for name, line in names.items():
        if name not in used and not allx and name != "__version__":
            if _noqa_f401(lines, line):
                continue
            yield line, f"unused import {name}"


NOQA = re.compile(r"#\s*noqa\b(?::\s*([A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*))?", re.I)


def _noqa_f401(lines: list[str], lineno: int) -> bool:
    """True if the import's line (any line of a parenthesized multi-line import) has '# noqa' or '# noqa: F401'."""
    i = lineno - 1
    depth = 0
    while 0 <= i < len(lines):
        m = NOQA.search(lines[i])
        if m and (m.group(1) is None or "F401" in re.split(r"[,\s]+", m.group(1).upper())):
            return True
        depth += lines[i].count("(") - lines[i].count(")")
        if depth <= 0:
            break
        i += 1
    return False


def main() -> int:
    problems = 0
    files = sorted(p for p in ROOT.rglob("*.py") if ".git" not in p.parts)
    for p in files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, str(p))
        out = list(unused_imports(tree, src))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                out.append((node.lineno, "bare except"))
        for i, line in enumerate(src.splitlines(), 1):
            if len(line) > MAXLEN:
                out.append((i, f"line too long ({len(line)})"))
            if line.rstrip() != line:
                out.append((i, "trailing whitespace"))
            if "\t" in line:
                out.append((i, "tab"))
            if SECRET.search(line):
                out.append((i, "possible secret literal"))
        for line, msg in sorted(out):
            print(f"{p.relative_to(ROOT)}:{line}: {msg}")
        problems += len(out)
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.suffix in (".sh", ".toml", ".md", ".jsonl", ".json") and ".git" not in p.parts:
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if SECRET.search(line):
                    print(f"{p.relative_to(ROOT)}:{i}: possible secret literal")
                    problems += 1
    print(f"lint: {len(files)} python files, {problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
