#!/usr/bin/env python3
"""Export prompt/response pairs from the trader eval reference solutions as SFT seed data (chat JSONL).

Coding: user = task prompt, assistant = reference module in a python fence.
Logic:  user = task prompt, assistant = reference_response.
Output: private/trader_sft.jsonl at the repo root (gitignored, not shipped: it is the answer key) - small seed set;
decontaminate before training a model that will later be scored on these same tasks (hold out a split).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
F = chr(96) * 3


def read(name):
    p = HERE / "tasks" / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def main(out=None):
    """Write the SFT records to out (default private/trader_sft.jsonl; a path argument overrides it)."""
    out = Path(out) if out else HERE.parent.parent / "private" / "trader_sft.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for t in read("coding.jsonl") + read("logic.jsonl") + read("logic_extra.jsonl"):
            if t["type"] == "coding":
                resp = F + "python\n" + t["reference"].rstrip() + "\n" + F
            else:
                resp = t["reference_response"]
            rec = {"id": t["id"], "type": t["type"], "source": t.get("source"),
                   "split": "extra" if t in EXTRA else "core",
                   "messages": [{"role": "user", "content": t["prompt"]}, {"role": "assistant", "content": resp}]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print("wrote %d SFT records to %s" % (n, out))


EXTRA = read("logic_extra.jsonl")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
