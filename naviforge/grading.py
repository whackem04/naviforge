"""Answer extraction and graders shared by the router, tbx eval and the bench/ eval scripts (stdlib only).

The graders are kept exactly as they were when the published numbers were produced; where two scripts
historically graded differently, both variants live here under explicit names instead of being merged:

- grade_num_hard  (bench/eval_hard.py, GSM-Hard): last "answer ... <number>" match, else last number in the
  last \boxed{} (or the whole text), relative tolerance 1e-6 * max(1, |gold|).
- grade_num_gsm8k (bench/eval_modes.py, GSM8K): last "answer: <number>" match, else last number, absolute
  tolerance 1e-6.
- grade_item      (tbx eval / naviforge/evalh.py): number | choice | regex | contains on extract_answer().
- extract_code: eval_hard uses the LAST fenced block, the router and eval_modes the FIRST one.
- strip_think_last / extract_code_largest: the trader eval's variants (evals/trader/traderlib.py): drop
  everything up to the last closing think tag that comes before the first code fence, and return the LARGEST
  line-fenced block (its tasks are whole modules whose string literals may contain fences).

tests/test_grading.py re-grades the stored per-item results of the published runs with these functions and
fails on any disagreement, so a grader change can't silently move a published score.
"""
from __future__ import annotations

import re

from . import mathgrade

FENCE = chr(96) * 3
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_ANSWER = re.compile(r"(?:final answer|answer)\s*[:=]\s*(.+)", re.I)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_CODE_BLOCK = re.compile(FENCE + r"(?:python|py)?\s*\n(.*?)" + FENCE, re.S)


def strip_think(text: str | None, strip: bool = True) -> str:
    """Drop <think>...</think> blocks (strip=False keeps surrounding whitespace, as the bench scripts did)."""
    out = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return out.strip() if strip else out


def extract_answer(text: str) -> str:
    """The final answer text of a model response (after 'Answer:' or the last number/choice)."""
    t = strip_think(text)
    m = _BOXED.findall(t)
    if m:
        return m[-1].strip()
    m = _ANSWER.findall(t)
    if m:
        return m[-1].strip().rstrip(".").strip()
    nums = _NUM.findall(t)
    if nums:
        return nums[-1].replace(",", "")
    return t.strip().lower()[:200]


def normalise(ans: str) -> str:
    """Normalise an answer string for comparison.

    "inf", "infinity" or "1e400" parse as an infinite float, and int() of that raised OverflowError: one best_of_n
    sample answering "infinity" made the router answer 500 instead of the vote, and tbx eval counted such an answer
    as a failed request. Those stay text, as NaN already did (int() of NaN raises ValueError)."""
    a = ans.strip().strip("$").replace(",", "").lower()
    try:
        f = float(a)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return re.sub(r"\s+", " ", a)


def extract_code(text: str, which: str = "first", strip: bool = True) -> str:
    """Code from the first (router, eval_modes) or last (eval_hard) fenced python block, else the whole text."""
    if which not in ("first", "last"):
        raise ValueError("which must be 'first' or 'last'")
    t = strip_think(text, strip=strip)
    blocks = _CODE_BLOCK.findall(t)
    if not blocks:
        return t
    return blocks[0] if which == "first" else blocks[-1]


THINK_CLOSE = "</" + "think>"


def strip_think_last(text: str | None) -> str:
    """Drop the model's reasoning block: everything up to and including the LAST closing think tag.
    (Regex removal of <think>...</think> pairs would also eat such literals inside generated code.)"""
    t = text or ""
    k = t.rfind(THINK_CLOSE)
    if k != -1:
        # Only a reasoning block that ends BEFORE the answer's code fence counts; generated code may itself
        # contain the literal closing tag (think-stripping helpers, say).
        f = t.find(FENCE)
        if f == -1 or k < f:
            t = t[k + len(THINK_CLOSE):]
    return t.strip()


def extract_code_largest(text: str) -> str:
    """Code from the reply's fenced block(s).

    A fence is a line starting with ```. Opening fences may carry a language tag. Some modules contain ```
    inside string literals (fence-stripping helpers), so with several blocks the LARGEST block is returned
    (the module), not the last one. If there is no fence, the text after thinking is returned."""
    t = strip_think_last(text)
    lines = t.split(chr(10))
    blocks, cur, opened = [], None, False
    fence_line = re.compile(r"^[  ]*" + FENCE)
    for ln in lines:
        if cur is None:
            if fence_line.match(ln):
                cur, opened = [], True
            continue
        if fence_line.match(ln):
            blocks.append(chr(10).join(cur) + chr(10))
            cur = None
            continue
        cur.append(ln)
    if cur is not None and opened:  # unterminated final block
        blocks.append(chr(10).join(cur) + chr(10))
    if not blocks:
        return t
    return max(blocks, key=len) if len(blocks) > 1 else blocks[0]


def _close(pred: str, gold, rel: bool) -> bool:
    try:
        p, g = float(pred.replace(",", "")), float(gold)
    except ValueError:
        return False
    return abs(p - g) <= 1e-6 * max(1.0, abs(g)) if rel else abs(p - g) < 1e-6


def grade_num_hard(answer, text: str) -> bool:
    """Grade a numeric answer the GSM-Hard way."""
    t = strip_think(text, strip=False)
    m = re.findall(r"answer\s*(?:is)?\s*[:=]?\s*\$?(-?[\d,]*\.?\d+(?:e-?\d+)?)", t, re.I)
    if not m:
        b = mathgrade.strip_boxed(t)
        m = _NUM.findall(b if b is not None else t)
    return bool(m) and _close(m[-1], answer, rel=True)


def grade_num_gsm8k(answer, text: str) -> bool:
    """Grade a numeric answer the GSM8K way."""
    t = strip_think(text, strip=False)
    m = re.findall(r"answer\s*[:=]\s*\$?(-?[\d,]*\.?\d+)", t, re.I)
    if not m:
        m = _NUM.findall(t)
    return bool(m) and _close(m[-1], answer, rel=False)


def grade_math(answer, text: str) -> bool:
    """Grade a MATH answer (symbolic/normalised comparison)."""
    return bool(mathgrade.grade(answer, text))


def grade_item(item: dict, text: str) -> bool:
    """tbx eval suites: {"answer", "grader": number|choice|regex|contains}."""
    g = item.get("grader", "contains")
    clean = strip_think(text)
    if g == "number":
        return normalise(extract_answer(clean)) == normalise(str(item["answer"]))
    if g == "choice":
        m = re.findall(r"answer\s*[:=]?\s*\(?([A-J])\)?", clean, re.I)
        return bool(m) and m[-1].upper() == str(item["answer"]).upper()
    if g == "regex":
        return re.search(item["answer"], clean, re.I | re.S) is not None
    return str(item["answer"]).lower() in clean.lower()


def code_program(text: str, tests: list[str], setup: str | None = None, which: str = "first", strip: bool = True) -> str:
    """Program text for an assert-style code check (router tbx_tests, MBPP)."""
    head = (setup + "\n") if setup is not None else ""
    return head + extract_code(text, which, strip) + "\n\n" + "\n".join(tests) + "\n"


def mbpp_program(item: dict, text: str, tests: list[str] | None = None) -> str:
    """Build the runnable MBPP program from a model response and its tests."""
    tests = item["tests"] if tests is None else tests
    return code_program(text, tests, setup=item.get("setup") or "", which="last", strip=False)


def humaneval_program(item: dict, text: str) -> str:
    """Build the runnable HumanEval program from a model response."""
    code = extract_code(text, "first", strip=False)
    if "def " + item["entry_point"] not in code:
        code = item["prompt"] + code
    return code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"


def code_passes(program: str, limits=None, allow_unsandboxed: bool = False) -> bool:
    """Run a program in naviforge/sandbox.py; True when it exits 0. Raises SandboxUnavailable."""
    from . import sandbox
    return sandbox.passes(program, limits, allow_unsandboxed)
