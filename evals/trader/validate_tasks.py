#!/usr/bin/env python3
"""Validate the trader eval tasks offline: reference passes, buggy fails (coding); reference answers self-grade (logic)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traderlib as L  # noqa: E402

# interpreter with pytest + numpy + pandas for the hidden tests: $TBX_EVAL_PY, else this one
PY = os.environ.get("TBX_EVAL_PY") or sys.executable


def main():
    bad = 0
    coding = L.load_tasks("coding")
    try:
        print("grading Python:", L.grading_environment(PY))
    except L.GraderSetupError as e:   # e.g. no numpy/pandas: every reference that needs them would be a "PROBLEM"
        print("error: " + str(e), file=sys.stderr)
        return 3
    for t in coding:
        for field in ("reference", "buggy"):
            try:
                compile(t[field], "%s:%s" % (t["id"], field), "exec")
            except SyntaxError as e:
                # a buggy version that does not even parse "fails" its tests for the wrong reason, and the model
                # is shown broken code (code_hist_failed_agents_composite lost a ")" when it was extracted)
                bad += 1
                print("PROBLEM %s: %s does not parse: %s (line %s)" % (t["id"], field, e.msg, e.lineno))
        ref = L.run_hidden_tests(t["reference"], t["tests"], python=PY)
        bug = L.run_hidden_tests(t["buggy"], t["tests"], python=PY)
        ok = ref["ok"] and not bug["ok"]
        bad += not ok
        print("%-42s ref=%-5s buggy=%-5s %s" % (t["id"], ref["ok"], bug["ok"], "OK" if ok else "PROBLEM"))
        if not ref["ok"]:
            print(ref["tail"][-1200:])
    logic = L.load_tasks("logic")
    for t in logic:
        g = L.grade_logic(t, t["reference_response"])
        bad += not g["ok"]
        if not g["ok"]:
            print("PROBLEM", t["id"], g["reason"])
    print("coding=%d logic=%d problems=%d" % (len(coding), len(logic), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
