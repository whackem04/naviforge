"""Mode "split" for the router: per-request choice between the logic and code routes, plus the code helpers used
for votes and test selection (stdlib only). Re-exported by naviforge.router; import from there."""
from __future__ import annotations

import re

from . import grading, sandbox
from .grading import extract_code
from .router_backend import MODES


# ---------- split routing preset ----------
# mode "split": per-request choice between two routes, from the external evals (docs/results/ext-evals.md):
#   logic  -> thinking on  + speed           (MATH L4-5 243/262 thinking on vs 218 off; verifier added 1 task)
#   code   -> thinking off + retry_verifier  (MBPP+ plus 0.791 thinking off vs 0.733 on, p=0.009)
# Only active when the request resolves to mode "split"; every other mode is unchanged.
ROUTES = ("logic", "code")
SPLIT_DEFAULTS = {
    "logic": {"mode": "speed", "reasoning": "high", "max_tokens": 16384, "min_max_tokens": 8192},
    "code": {"mode": "retry_verifier", "reasoning": "off", "max_tokens": 8192, "min_max_tokens": 0},
}
_F3 = chr(96) * 3
DEFAULT_CODE_PATTERNS = [
    re.escape(_F3),                                                        # fenced code block
    r"(?m)^\s*(?:def|class)\s+\w+\s*[\(:]",                              # python def / class
    r"(?m)^\s*(?:import\s+\w|from\s+[\w.]+\s+import\s)",                  # python imports
    r"\bTraceback \(most recent call last\)|\b\w+(?:Error|Exception)\b",
    r"\b(?:fix|debug)\s+(?:this|the|my)\s+(?:bug|code|function|script|error|issue)\b",
    r"\b(?:write|implement|create|complete)\s+(?:a|an|the)?\s*(?:python|javascript|typescript|rust|go|c\+\+|java|sql)"
    r"(?:\s+\w+){0,2}\s+(?:function|class|script|program|code|method|query)\b",
    r"\b(?:write|implement|complete)\s+(?:a|an|the)?\s*(?:function|method|class|program|script)\b",
    r"\b(?:refactor|unit tests?|docstring|stack trace|syntax error|pull request|code review)\b",
    r"\bdef\s+\w+\(",
    r"\byour (?:code|solution|function) (?:should|must)\b|\bthe function should\b",
]
DEFAULT_LOGIC_PATTERNS = [
    r"\b(?:solve|prove|proof|calculate|compute|evaluate|derive|how many|how much|probability|equation)\b",
    r"\\boxed\{|boxed\b",
    r"\b(?:logic|logical|reasoning|puzzle|deduce|infer)\b",
    r"\b(?:should (?:i|we)|which (?:option|one)|is it true|true or false|rank|compare)\b",
    r"\b(?:final answer|answer with|put the answer)\b",
]


def _compile(patterns) -> list:
    return [re.compile(p, re.I) for p in patterns]


class SplitConfig:
    def __init__(self, cfg: dict):
        s = cfg.get("router", {}).get("split", {}) or {}
        self.default_route = s.get("default_route", "logic")
        if self.default_route not in ROUTES:
            raise ValueError(f"router.split.default_route must be one of {ROUTES}")
        self.routes = {}
        for name in ROUTES:
            rc = {**SPLIT_DEFAULTS[name], **(s.get(name, {}) or {})}
            if rc["mode"] not in MODES or rc["mode"] == "split":
                raise ValueError(f"router.split.{name}.mode must be one of {[m for m in MODES if m != 'split']}")
            rc["max_tokens"] = int(rc["max_tokens"] or 0)
            rc["min_max_tokens"] = int(rc["min_max_tokens"] or 0)
            self.routes[name] = rc
        code = list(s["code_patterns"]) if "code_patterns" in s else list(DEFAULT_CODE_PATTERNS)
        logic = list(s["logic_patterns"]) if "logic_patterns" in s else list(DEFAULT_LOGIC_PATTERNS)
        self.code = _compile(code + list(s.get("extra_code_patterns", [])))
        self.logic = _compile(logic + list(s.get("extra_logic_patterns", [])))
        self.code_weight = int(s.get("code_weight", 2))     # a code signal outweighs a logic word ("write a function to solve")
        self.logic_weight = int(s.get("logic_weight", 1))
        self.tool_signals = bool(s.get("tool_signals", True))  # tools / functions / JSON schema => code


def request_text(body: dict) -> str:
    """The text of a request's messages, for route classification.

    Raises ValueError (a 400) when "messages" is present but not a list. A split route reads the messages itself:
    "messages": true answered 400 "bad request: 'bool' object is not iterable", and a string or an object was read
    character by character or key by key, classified as an empty request and sent on to a backend."""
    parts = []
    p = body.get("prompt")
    if isinstance(p, str):
        parts.append(p)
    elif isinstance(p, list):
        parts += [x for x in p if isinstance(x, str)]
    msgs = body.get("messages")
    if msgs is not None and not isinstance(msgs, list):
        raise ValueError("messages must be a list of message objects")
    for m in msgs or []:
        if not isinstance(m, dict) or m.get("role") == "assistant":
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):   # only text parts that hold a string (a non-string "text" was a TypeError)
            parts += [x["text"] for x in c if isinstance(x, dict) and isinstance(x.get("text"), str)]
    return "\n".join(parts)


def has_tool_signal(body: dict) -> bool:
    """Whether a request carries tools, functions or a JSON-schema response_format."""
    if body.get("tools") or body.get("functions"):
        return True
    rf = body.get("response_format")
    return isinstance(rf, dict) and rf.get("type") in ("json_schema", "json_object")


def classify(body: dict, sc: SplitConfig) -> dict:
    """Cheap deterministic classifier (no model call). Returns {route, source, signals}."""
    text = request_text(body)
    code_hits = [p.pattern for p in sc.code if p.search(text)]
    logic_hits = [p.pattern for p in sc.logic if p.search(text)]
    tool = sc.tool_signals and has_tool_signal(body)
    if tool:
        code_hits.append("tools/json_schema")
    cs, ls = sc.code_weight * len(code_hits), sc.logic_weight * len(logic_hits)
    if cs > ls:
        route, source = "code", "heuristic"
    elif ls > cs:
        route, source = "logic", "heuristic"
    elif cs == 0:
        route, source = sc.default_route, "default"
    else:
        route, source = "code", "heuristic_tie"
    return {"route": route, "source": source, "signals": {"code": code_hits, "logic": logic_hits}}


def _reasoning_value(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return "high" if v else "off"
    s = str(v).strip().lower()
    if s in ("on", "true", "1", "yes", "enabled"):
        return "high"
    if s in ("off", "false", "0", "no", "none", "disabled"):
        return "off"
    return s


# ---------- code selection for best_of_n ----------
def looks_like_code(text: str) -> bool:
    """Whether text looks like source code."""
    return bool(re.search(r"^\s*(def |class |import |from \S+ import )", extract_code(text), re.M))


def normalise_code(text: str) -> str:
    """Normalise code for vote comparison."""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in extract_code(text).splitlines()]
    return "\n".join(ln for ln in lines if ln and not ln.startswith("#"))


def code_passes(text: str, tests: list[str], limits: "sandbox.Limits | None" = None,
                allow_unsandboxed: bool = False) -> bool:
    """Run candidate code + assert lines in the sandbox (naviforge/sandbox.py). Raises SandboxUnavailable."""
    return sandbox.passes(grading.code_program(text, tests), limits, allow_unsandboxed)
