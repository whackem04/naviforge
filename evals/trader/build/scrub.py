#!/usr/bin/env python3
"""Neutralise private names in the trader eval tasks (owner and host names, the pipeline's model names, the
screener's ticker universe) before they are written.

The replacement table is private and not shipped: private/trader_scrub.json at the repo root, or the file named by
$TBX_TRADER_SCRUB. It holds {"text": [[old, new], ...], "words": [[old, new], ...], "tickers": [...],
"restore": [[neutral, private], ...]}. Text pairs are plain substitutions applied in order, then "words" pairs as
whole words (the pipeline's short name, so --check also catches it creeping back in). Text pairs also
neutralise the pipeline's module/file names, its commit hashes, model-name strings and sector wording. Each listed ticker becomes a synthetic ZQxx symbol (as a
whole word). Synthetic symbols keep the alphabetical order of the tickers they replace, so tests that sort tickers
still agree. "restore" maps the neutral module names and commit labels back to the private ones; the builders use
it only to read the private source checkout (private_name()).

build_coding.py and build_logic.py pass every task through scrub_task() and refuse to build without the table, so a
rebuild never writes the private names. Running this file rewrites the existing task files in place (idempotent):

    python3 evals/trader/build/scrub.py            # rewrite tasks/*.jsonl
    python3 evals/trader/build/scrub.py --check    # exit 1 if anything would change, 0 if clean
                                                   # (both exit 2 without the table: nothing was checked or written)
"""
from __future__ import annotations

import json
import os
import re
import string
import sys
from pathlib import Path

TASKS = Path(__file__).resolve().parent.parent / "tasks"
REPO = Path(__file__).resolve().parents[3]


def table_path() -> Path:
    return Path(os.environ.get("TBX_TRADER_SCRUB") or REPO / "private" / "trader_scrub.json")


def load_table(required: bool = True) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """(text pairs, ticker -> synthetic symbol). Without the table: an error if required, else empty."""
    text, tickers, _ = _load(required)
    return text, tickers


def _load(required: bool = True):
    """(text pairs, ticker -> synthetic symbol, restore pairs)."""
    p = table_path()
    if not p.is_file():
        if required:
            raise SystemExit("scrub table %s not found (private, not shipped); refusing to write tasks that could "
                             "carry private names" % p)
        return [], {}, []
    raw = json.loads(p.read_text(encoding="utf-8"))
    text = [(str(a), str(b)) for a, b in raw.get("text", [])]
    # "words": whole-word substitutions (an acronym such as a project's short name, which as a plain substring
    # would also hit longer words); applied after the text pairs, as text pairs with a regex marker
    text += [("\0word:" + str(a), str(b)) for a, b in raw.get("words", [])]
    tickers = sorted(set(raw.get("tickers", [])))
    a = string.ascii_uppercase
    restore = [(str(a), str(b)) for a, b in raw.get("restore", [])]
    return text, {t: "ZQ" + a[i // 26] + a[i % 26] for i, t in enumerate(tickers)}, restore


_RESTORE: list[tuple[str, str]] | None = None


def private_name(s: str) -> str:
    """Map neutral module names / commit labels in s back to the private source names (builders only)."""
    global _RESTORE
    if _RESTORE is None:
        _RESTORE = _load(True)[2]
    for a, b in _RESTORE:   # whole tokens only: "get_sector_regime" must not match "sector_regime"
        s = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(a) + r"(?![A-Za-z0-9_])", lambda _m, b=b: b, s)
    return s


class Scrubber:
    def __init__(self, required: bool = True):
        self.text, self.tickers = load_table(required)
        alts = "|".join(sorted(map(re.escape, self.tickers), key=len, reverse=True))
        self.ticker_re = re.compile(r"(?<![A-Za-z0-9_])(" + alts + r")(?![A-Za-z0-9_])") if alts else None

    def text_(self, s: str) -> str:
        for a, b in self.text:
            if a.startswith("\0word:"):
                s = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(a[6:]) + r"(?![A-Za-z0-9_])", lambda _m, b=b: b, s)
            else:
                s = s.replace(a, b)
        return self.ticker_re.sub(lambda m: self.tickers[m.group(1)], s) if self.ticker_re else s

    def task(self, obj):
        """text_ applied to every string in a task (keys included), recursively."""
        if isinstance(obj, str):
            return self.text_(obj)
        if isinstance(obj, list):
            return [self.task(x) for x in obj]
        if isinstance(obj, dict):
            return {self.text_(k): self.task(v) for k, v in obj.items()}
        return obj


def main(argv: list[str]) -> int:
    check = "--check" in argv
    if not table_path().is_file():
        # Without the private table there is nothing to compare against: exit 2, not the 1 that means "would change".
        print("scrub.py: scrub table %s not found (private, not shipped); cannot %s; nothing was written"
              % (table_path(), "check" if check else "scrub"), file=sys.stderr)
        return 2
    sc = Scrubber()
    changed = 0
    for p in sorted(TASKS.glob("*.jsonl")):
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [json.loads(ln) for ln in lines]
        new = [sc.task(r) for r in rows]
        n = sum(a != b for a, b in zip(rows, new))
        changed += n
        print("%s: %d of %d task(s) %s" % (p.name, n, len(rows), "would change" if check else "changed"))
        if n and not check:
            ascii_only = json.dumps(rows[0]) == lines[0]          # keep each file's existing encoding style
            with p.open("w", encoding="utf-8") as fh:
                for r in new:
                    fh.write(json.dumps(r, ensure_ascii=ascii_only) + "\n")
    return 1 if (check and changed) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
