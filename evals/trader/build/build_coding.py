"""Build evals/trader/tasks/coding.jsonl from a read-only copy of the DemoScreener git history ($SCREENER_SRC; private, not shipped).

History tasks: a real bug-fix commit is reverted (the fix hunks are undone) to get the buggy code.
Synthetic tasks: a bug is injected into a real, current DemoScreener function.
Each task is a self-contained module (DB / network / yfinance replaced by small stand-ins) plus hidden pytest tests.
"""
import ast
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrub import Scrubber, private_name  # noqa: E402
from v5_suites import suite_for  # noqa: E402

SRC_DIR = Path(os.environ.get("SCREENER_SRC") or "screener-src")   # the DemoScreener checkout to mine; run with SCREENER_SRC=/path/to/copy
OUT = Path(__file__).resolve().parent.parent / "tasks" / "coding.jsonl"
F3 = chr(96) * 3


def git(*args):
    return subprocess.run(["git", "-C", str(SRC_DIR), *args], capture_output=True, text=True, check=True).stdout


def show(rev, path):
    # the shipped builder names modules and commits neutrally; map them back to the private checkout
    return git("show", "%s:%s" % (private_name(rev), private_name(path)))


def cur(path):
    return (SRC_DIR / private_name(path)).read_text()


def toplevel(src, name):
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == private_name(name):
            return ast.get_source_segment(src, n)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == private_name(name) for t in n.targets):
            return ast.get_source_segment(src, n)
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == private_name(name):
            return ast.get_source_segment(src, n)
    raise KeyError(name)


def method(src, cls, name):
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name == private_name(cls):
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and m.name == private_name(name):
                    return ast.get_source_segment(src, m)
    raise KeyError(cls + "." + name)


def revert_hunks(parent_src, child_src, child_start, child_end):
    """Undo the fix hunks overlapping child lines [child_start, child_end] (1-based, inclusive)."""
    a, b = parent_src.splitlines(keepends=True), child_src.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = list(b)
    hits = 0
    for tag, i1, i2, j1, j2 in reversed(sm.get_opcodes()):
        if tag == "equal":
            continue
        lo, hi = j1 + 1, max(j2, j1 + 1)
        if hi >= child_start and lo <= child_end:
            out[j1:j2] = a[i1:i2]
            hits += 1
    if not hits:
        raise RuntimeError("no hunks reverted in %d-%d" % (child_start, child_end))
    return "".join(out)


def span(src, name, cls=None):
    seg = method(src, cls, name) if cls else toplevel(src, name)
    start = src[:src.index(seg)].count("\n") + 1
    return start, start + seg.count("\n")


TASKS = []


def add(tid, origin, source, buggy, reference, tests, prompt, commit=None, file=None, notes=""):
    TASKS.append(dict(id=tid, type="coding", origin=origin, source=source, commit=commit, file=file,
                      prompt=prompt, buggy=buggy, reference=reference, tests=tests, notes=notes))


def fix_prompt(desc, buggy, entry):
    return ("You are fixing a bug in DemoScreener, an advisory-only stock screening pipeline.\n\n"
            + desc.strip() + "\n\nThe module below is self-contained (database, network and market-data access are "
            "replaced by small stand-ins). Entry point under test: " + entry + ".\n\n"
            "Buggy module:\n" + F3 + "python\n" + buggy.rstrip() + "\n" + F3 + "\n\n"
            "Fix the bug. Keep the public names and signatures unchanged and do not add network, file or database "
            "access. Reply with the complete corrected module in one " + F3 + "python code block.")


def replace_once(src, old, new):
    assert old in src, old
    return src.replace(old, new, 1)


def synth(tid, source, ref, bug, tests, desc, entry, file=None):
    assert bug != ref, tid
    add(tid, "synthetic", source, bug, ref, tests, fix_prompt(desc, bug, entry), file=file)


# ═══════════════════════════ HISTORY TASKS ═══════════════════════════
SCREEN_HDR = "import logging\n\nimport numpy as np\nimport pandas as pd\n\nlog = logging.getLogger('stage1')\n\n"
SCREEN_HELPERS = "\n\n\n".join(toplevel(cur("math_screener.py"), n) for n in ("_ema", "_sma", "calc_rsi", "calc_macd", "calc_atr", "calc_adx", "calc_obv", "calc_bollinger", "calc_roc"))


FETCH_STUB = "\n\n\n" + SCREEN_HELPERS + "\n\n# stand-in for math_screener.fetch_ohlcv (no network)\n_DF = None\n\n\ndef fetch_ohlcv(ticker, days=80):\n    return _DF\n"


def hist_rsi():
    p, c = show("fix-02^", "math_screener.py"), show("fix-02", "math_screener.py")
    s, e = span(c, "enrich_signals")
    buggy_file = revert_hunks(p, c, s, e)
    ref = SCREEN_HDR + toplevel(c, "enrich_signals") + FETCH_STUB
    bug = SCREEN_HDR + toplevel(buggy_file, "enrich_signals") + FETCH_STUB
    tests = '''
import numpy as np
import pandas as pd
import solution as s


def frame(closes):
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": pd.Series([1e6] * len(c))})


def run(closes):
    s._DF = frame(closes)
    return s.enrich_signals("TEST", {})


def series(drift, seed):
    rng = np.random.default_rng(seed)
    return list(60 + np.cumsum(rng.normal(drift, 0.6, 80)))


SWEET = series(-0.1, 0)     # RSI about 56
OVERSOLD = series(-0.4, 3)  # RSI about 10


def test_momentum_sweet_spot_beats_oversold():
    sweet, over = run(SWEET), run(OVERSOLD)
    assert 55 <= sweet["rsi"] <= 70, sweet["rsi"]
    assert over["rsi"] < 30, over["rsi"]
    # momentum scoring rewards the 55-70 sweet spot and penalises oversold RSI
    assert sweet["math_score"] > over["math_score"], (sweet["math_score"], over["math_score"])


def test_fields_present():
    r = run(SWEET)
    for k in ("math_score", "math_stop_loss", "math_take_profit", "math_risk_reward", "rsi"):
        assert k in r
'''
    add("code_hist_rsi_momentum", "history", "fix-02 math_screener.enrich_signals", bug, ref, tests, fix_prompt(
        "Bug report: the Stage 1 math screener scores RSI as MEAN REVERSION (low RSI = bullish, high RSI = bearish). "
        "DemoScreener is a momentum strategy: RSI in the 55-70 range is the sweet spot and oversold RSI should be penalised, "
        "not rewarded. As written, falling stocks get high math scores and trending stocks get low ones.",
        bug, "enrich_signals(ticker, base_signals)"), commit="fix-02", file="math_screener.py")


def hist_volume_bb():
    c = show("fix-01", "math_screener.py")
    fixed = toplevel(c, "enrich_signals")
    vol_bug = replace_once(fixed, "vol_avg = val(volume.shift(1).rolling(20, min_periods=15).mean())",
                           "vol_avg = val(volume.rolling(20).mean())")
    i, j = fixed.index("bb_bw_median = val("), fixed.index("vol_surge")
    bb_bug = fixed[:i] + "bb_squeeze = (bb_bw_v or 99) < 5.0\n        " + fixed[j:]
    p = show("fix-01^", "math_screener.py")
    assert "vol_avg = val(volume.rolling(20).mean())" in p and "bb_squeeze = (bb_bw_v or 99) < 5.0" in p
    ref = SCREEN_HDR + fixed + FETCH_STUB
    base_tests = '''
import numpy as np
import pandas as pd
import solution as s


def frame(closes, vols):
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": pd.Series(vols, dtype=float)})
'''
    vol_tests = base_tests + '''

def test_partial_bar_does_not_hide_surge():
    # today's bar already 1.8x the prior-session average
    vols = [1_000_000.0] * 79 + [3_000_000.0]
    s._DF = frame(list(np.linspace(50, 70, 80)), vols)
    r = s.enrich_signals("T", {})
    assert r["volume_ratio"] >= 1.5, r["volume_ratio"]


def test_ratio_uses_prior_bars_only():
    vols = [1_000_000.0] * 79 + [5_000_000.0]
    s._DF = frame(list(np.linspace(50, 55, 80)), vols)
    r = s.enrich_signals("T", {})
    assert abs(r["volume_ratio"] - 5.0) < 0.02, r["volume_ratio"]


def test_normal_volume():
    s._DF = frame(list(np.linspace(50, 55, 80)), [1_000_000.0] * 80)
    assert abs(s.enrich_signals("T", {})["volume_ratio"] - 1.0) < 0.01
'''
    vb = SCREEN_HDR + vol_bug + FETCH_STUB
    add("code_hist_volume_baseline", "history", "fix-01 math_screener.enrich_signals", vb, ref, vol_tests,
        fix_prompt("Bug report: the volume ratio baseline includes TODAY's (possibly partial intraday) bar in the "
                   "20-day average, so today's volume is mixed into its own baseline and volume_ratio is wrong; surge "
                   "signals misfire. The baseline must be the average of the PRIOR 20 sessions (at least 15 prior bars).",
                   vb, "enrich_signals(ticker, base_signals)"), commit="fix-01", file="math_screener.py")
    bb_tests = base_tests + '''

def test_stable_bandwidth_is_not_squeeze():
    closes = [100 + 0.3 * np.sin(i / 3.0) + 0.02 * i for i in range(80)]
    s._DF = frame(closes, [1e6] * 80)
    # bandwidth is stable around its own median -> not a squeeze relative to its own history
    assert s.enrich_signals("T", {})["bb_squeeze"] is False


def test_relative_squeeze_detected_for_high_vol_name():
    rng = np.random.default_rng(1)
    closes = list(100 + np.cumsum(rng.normal(0, 3.0, 60)))
    last = closes[-1]
    closes += [last + 0.05 * (i % 2) for i in range(20)]  # volatility collapses at the end
    s._DF = frame(closes, [1e6] * 80)
    assert s.enrich_signals("T", {})["bb_squeeze"] is True


def test_returns_bool():
    s._DF = frame([100 + 0.1 * i for i in range(80)], [1e6] * 80)
    assert isinstance(s.enrich_signals("T", {})["bb_squeeze"], bool)
'''
    bb = SCREEN_HDR + bb_bug + FETCH_STUB
    add("code_hist_bb_squeeze_relative", "history", "fix-01 math_screener.enrich_signals", bb, ref, bb_tests,
        fix_prompt("Bug report: the Bollinger squeeze flag uses a FIXED bandwidth threshold (< 5.0). That is too loose "
                   "for low-volatility names (always squeezed) and too strict for high-volatility names (never squeezed). "
                   "The squeeze must be RELATIVE to the name's own history: bandwidth below 75% of its own rolling "
                   "20-bar median bandwidth (min 10 bars), and False when bandwidth or the median is unavailable.",
                   bb, "enrich_signals(ticker, base_signals)"), commit="fix-01", file="math_screener.py")


SECTOR_STUB = '''

# stand-ins: per-ETF regimes are injected by the tests, no yfinance
_REGIMES = {}


def _etf_regime(ticker):
    return _REGIMES.get(ticker, "NEUTRAL")
'''


def sector_module(src):
    parts = ["import logging", "from datetime import date", "from typing import Any, Dict", "",
             "log = logging.getLogger('sector_macro')", ""]
    for name in ("SECTOR_ETFS", "ETF_WEIGHTS", "_RANK", "_COMPOSITE_MAP"):
        parts.append(toplevel(src, name))
    if "SECTOR_PROXIES = {" in src:
        parts.append(toplevel(src, "SECTOR_PROXIES"))
    parts.append("_cache: Dict[str, Any] = {}")
    parts.append('_cache_day: str = ""')
    if "_cache_lock" in src:
        parts.append("import threading as _threading")
        parts.append("_cache_lock = _threading.Lock()")
    parts.append(SECTOR_STUB)
    parts.append(toplevel(src, "get_sector_regime"))
    parts.append(toplevel(src, "clear_cache"))
    return "\n".join(parts) + "\n"


def hist_sector_scale():
    bug, ref = sector_module(show("fix-03^", "sector_regime.py")), sector_module(show("fix-03", "sector_regime.py"))
    tests = '''
import solution as s

KEYS = list(s.ETF_WEIGHTS)


def setup(regs):
    s.clear_cache()
    s._REGIMES.clear()
    s._REGIMES.update(dict(zip(KEYS, regs)))


def test_all_bull_is_bull():
    setup(["BULL"] * 4)
    r = s.get_sector_regime()
    assert r["regime"] == "BULL" and r["kelly_multiplier"] == 1.0 and r["should_block"] is False


def test_all_strong_bear_blocks():
    setup(["STRONG_BEAR"] * 4)
    r = s.get_sector_regime()
    assert r["regime"] == "STRONG_BEAR" and r["should_block"] is True


def test_mixed_neutral():
    setup(["NEUTRAL"] * 4)
    r = s.get_sector_regime()
    assert r["regime"] == "NEUTRAL" and abs(r["composite_rank"] - 2.0) < 1e-9


def test_composite_is_weighted_rank():
    setup(["BULL", "BEAR", "NEUTRAL", "STRONG_BEAR"])
    w = list(s.ETF_WEIGHTS.values())
    exp = sum(a * b for a, b in zip([3, 1, 2, 0], w)) / sum(w)
    assert abs(s.get_sector_regime()["composite_rank"] - exp) < 0.011


def test_mostly_bear_not_bull():
    setup(["BEAR", "BEAR", "STRONG_BEAR", "NEUTRAL"])
    assert s.get_sector_regime()["regime"] in ("BEAR", "STRONG_BEAR")
'''
    add("code_hist_sector_scale", "history", "fix-03 sector_regime.get_sector_regime", bug, ref, tests,
        fix_prompt("Bug report: after the sector basket grew from 2 to 4 ETFs, the composite rank is multiplied by 3.0 "
                   "('scale to [0, 3]'). Ranks are already on a 0-3 scale, so the composite is inflated up to 9 and the "
                   "regime thresholds (2.5 BULL, 1.5 NEUTRAL, 0.5 BEAR) classify almost everything as BULL.",
                   bug, "get_sector_regime()"), commit="fix-03", file="sector_regime.py")


def hist_sector_keyerror():
    bug, ref = sector_module(show("fix-09^", "sector_regime.py")), sector_module(show("fix-09", "sector_regime.py"))
    tests = '''
import solution as s


def setup(regs):
    s.clear_cache()
    s._REGIMES.clear()
    s._REGIMES.update(regs)


def test_semis_basket_does_not_raise():
    setup({"SOXX": "BULL"})
    r = s.get_sector_regime("semis")
    assert r["regime"] == "BULL" and r["soxx_regime"] == "BULL"


def test_healthcare_and_default():
    setup({"XLV": "BEAR", "SPY": "NEUTRAL", "QQQ": "NEUTRAL"})
    assert s.get_sector_regime("healthcare")["regime"] == "BEAR"
    assert s.get_sector_regime()["regime"] == "NEUTRAL"


def test_cloud_two_etf_basket():
    setup({"ZQAK": "STRONG_BEAR", "IGV": "BEAR"})
    assert s.get_sector_regime("cloud")["regime"] in ("BEAR", "STRONG_BEAR")
'''
    add("code_hist_sector_keyerror", "history", "fix-09 sector_regime.get_sector_regime", bug, ref, tests,
        fix_prompt("Bug report: after the per-sector regime refactor, /analyze returns HTTP 500 for most tickers with "
                   "KeyError 'SPY'. Baskets are now per sector (e.g. sector='semis' measures only SOXX), but something "
                   "still indexes the measured regimes with the global default basket.",
                   bug, "get_sector_regime(sector=None)"), commit="fix-09", file="sector_regime.py")


GATE_STUB = '''

# stand-ins for requests / gate I/O logging (offline)
class RequestException(Exception):
    pass


class _Requests:
    RequestException = RequestException
    handler = None

    def post(self, *a, **k):
        return self.handler(*a, **k)


requests = _Requests()
requests.handler = None


def _gio(**kw):
    pass


def _model_of(resp):
    return "stub"


def _llama_auth_headers(url=""):
    return {}
'''


def gate_module(src):
    parts = ["import json", "import logging", "import os", "import re", "import time", "from typing import Any, Dict", "",
             "log = logging.getLogger('adv')", 'GPU_NODE_URL = "http://stub"', 'LLM_MODEL = "local"',
             "MIN_SPREAD = 15", "REQUEST_TIMEOUT = 60", "USE_JSON_SCHEMA = False", "_BEAR_SCHEMA = {}",
             'ALLOW_DEGRADED = os.getenv("ADV_GATE_ALLOW_DEGRADED", "false").lower() == "true"',
             GATE_STUB, '_SYSTEM = "bear case"', toplevel(src, "_build_prompt"), toplevel(src, "_strip_think"),
             toplevel(src, "_extract_json"), toplevel(src, private_name("run_bear_review"))]
    return "\n".join(parts) + "\n"


def hist_gate_failclosed():
    bug, ref = gate_module(show("fix-08^", "bear_review.py")), gate_module(show("fix-08", "bear_review.py"))
    tests = '''
import pytest
import solution as s


class Resp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


@pytest.fixture(autouse=True)
def no_degraded(monkeypatch):
    monkeypatch.setattr(s, "ALLOW_DEGRADED", False, raising=False)


def test_parse_error_blocks():
    s.requests.handler = lambda *a, **k: Resp("not json at all")
    assert s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"] is False


def test_unreachable_blocks():
    def boom(*a, **k):
        raise s.RequestException("down")
    s.requests.handler = boom
    assert s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"] is False


def test_normal_clear_and_block():
    s.requests.handler = lambda *a, **k: Resp('{"bear_score": 40}')
    assert s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"] is True
    s.requests.handler = lambda *a, **k: Resp('<think>x</think>{"bear_score": 75}')
    assert s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"] is False
'''
    add("code_hist_bear_review_fail_closed", "history", "fix-08 bear_review.run_bear_review", bug, ref, tests,
        fix_prompt("Bug report: the adversarial (bear-case) risk gate FAILS OPEN. When the bear-case LLM is unreachable "
                   "or returns unparseable JSON, the gate returns cleared=True and the trade goes ahead without any bear "
                   "case. A risk gate must fail CLOSED (block) by default; an explicit degraded mode "
                   "(ALLOW_DEGRADED, from env ADV_GATE_ALLOW_DEGRADED) may allow it through.",
                   bug, "run_bear_review(signal, bull_thesis, bull_score)"),
        commit="fix-08", file="bear_review.py")


def hist_divergence():
    bug, ref = toplevel(show("fix-07^", "api.py"), "_validate_llm_decision"), toplevel(show("fix-07", "api.py"), "_validate_llm_decision")
    tests = '''
import solution as s


def test_divergence_detected_from_enriched():
    ok, why = s._validate_llm_decision({"direction": "LONG", "final_score": 85, "confidence": 80},
                                       {"_composite_score": 60.0})
    assert ok is False and why == "llm_score_diverges_from_agents"


def test_close_scores_pass():
    ok, why = s._validate_llm_decision({"direction": "LONG", "final_score": 70, "confidence": 80},
                                       {"_composite_score": 62.0})
    assert ok is True


def test_other_checks_still_work():
    assert s._validate_llm_decision({"direction": "SHORT", "final_score": 70, "confidence": 80}, {})[0] is False
    assert s._validate_llm_decision({"direction": "LONG", "confidence": 80}, {})[1] == "llm_response_incomplete"
    assert s._validate_llm_decision({"final_score": 70, "confidence": 80}, None)[0] is True
'''
    add("code_hist_divergence_dead_check", "history", "fix-07 api._validate_llm_decision", bug, ref, tests,
        fix_prompt("Bug report: the check that the synthesis LLM's self-reported final_score is within 15 points of the "
                   "agent-weighted composite never fires (dead check). panel_analyst.analyze() stores the "
                   "agent-weighted composite as '_composite_score' on the signal dict it was given, and that dict is the "
                   "second argument of this function ('enriched'). The function reads it from somewhere else, gets None, "
                   "and skips the check.",
                   bug, "_validate_llm_decision(deep, enriched)"), commit="fix-07", file="api.py")


def hist_bullish():
    stub = '''

# stand-ins for the pipeline around the early-exit paths (offline)
_ERR = "__call_error__"
EXECUTE_THRESHOLD = 65
_ENRICHED = {}
RESPONSE_SCHEMA = "{}"


def _is_bull_case(stage1):
    return str(stage1.get("final_verdict", "")).upper() == "EXECUTE"
_STAGE1 = {}


def enrich_signals(ticker, signals):
    return dict(_ENRICHED)


def _vix(signals, default=20.0):
    return default


def _s1_rsi(signals, default=50.0):
    return default


def load_memories():
    return ""


def load_accuracy_context():
    return ""


def _stage1_call(*a, **k):
    return dict(_STAGE1)


def is_error(r):
    return isinstance(r, dict) and _ERR in r


def call_model(*a, **k):
    return {"final_verdict": "WAIT", "composite_score": 50, "confidence": 50}
'''
    hdr = "import json\nimport logging\nfrom datetime import datetime, timezone\n\nlog = logging.getLogger('agentic')\n"
    bug = hdr + stub + "\n\n" + toplevel(show("fix-10^", "analysis_pipeline.py"), "agentic_analysis").replace(
        private_name("        from math_screener import enrich_signals\n"), "") + "\n"
    ref = hdr + stub + "\n\n" + toplevel(show("fix-10", "analysis_pipeline.py"), "agentic_analysis").replace(
        private_name("        from math_screener import enrich_signals\n"), "") + "\n"
    tests = '''
import solution as s


def test_math_gate_marks_non_bull():
    s._ENRICHED = {"math_score": 30.0}
    r = s.agentic_analysis({"ticker": "ZQAW"})
    assert r["final_verdict"] == "WAIT"
    assert r.get("stage1_bullish") is False


def test_missing_math_score_marks_non_bull():
    s._ENRICHED = {"math_score": None}
    assert s.agentic_analysis({"ticker": "ZQAW"}).get("stage1_bullish") is False


def test_stage1_failure_marks_non_bull():
    s._ENRICHED = {"math_score": 70.0}
    s._STAGE1 = {s._ERR: "timeout"}
    r = s.agentic_analysis({"ticker": "ZQAW"})
    assert r["final_verdict"] == "WAIT"
    assert r.get("stage1_bullish") is False
'''
    add("code_hist_stage1_bullish_flag", "history", "fix-10 analysis_pipeline.agentic_analysis", bug, ref, tests,
        fix_prompt("Bug report: early-exit results from agentic_analysis (math screener data unavailable, math gate "
                   "score below 40, Stage 1 LLM failure) omit the 'stage1_bullish' field. Downstream code treats a "
                   "missing stage1_bullish as unknown/bullish, so these rejected names are counted as bullish. Every "
                   "early-exit return must include \"stage1_bullish\": False.",
                   bug, "agentic_analysis(signals)"), commit="fix-10", file="analysis_pipeline.py")


def hist_scanner():
    def block(src):
        key = "_CHUNK = 5" if "_CHUNK = 5" in src else "resp = _req.post("
        i = src.index(key)
        i = src.rfind("\n", 0, i) + 1
        j = src.index("executes = [r for r in", i)
        j = src.index("\n", src.index('"EXECUTE"]', j))
        seg = src[i:j]
        lines = seg.splitlines()
        ind = min(len(ln) - len(ln.lstrip()) for ln in lines if ln.strip())
        return "\n".join("    " + ln[ind:] if ln.strip() else "" for ln in lines)
    tmpl = '''
UNIVERSE_TICKERS = ["ZQBC", "ZQAT", "ZQAD", "ZQBB", "ZQAU", "ZQBF", "ZQBA", "ZQAG", "ZQAQ", "ZQBG"]
BIND_HOST = "127.0.0.1"


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def json(self):
        return self._p


class _Req:
    """stand-in for requests: /batch caps each request at 5 tickers (MAX_BATCH)."""
    calls = []

    @classmethod
    def post(cls, url, json=None, timeout=None):
        cls.calls.append(list(json["tickers"]))
        chunk = json["tickers"][:5]
        return _Resp({"results": [{"ticker": t, "analysis": {"final_verdict": "EXECUTE" if t in ("ZQAQ", "ZQBA") else "WAIT"}}
                                  for t in chunk]})


_req = _Req


def scan_batch(equity=10000.0):
%s
    return all_results, executes
'''
    bp = block(show("fix-04^", "api.py"))
    if "all_results" not in bp:
        bp = bp.replace("data = resp.json()", "data = resp.json()\n    all_results = data.get('results', [])")
        bp = bp.replace('data.get("results", [])', "all_results")
    bc = block(show("fix-04", "api.py"))
    bug, ref = tmpl % bp, tmpl % bc
    tests = '''
import solution as s


def test_every_ticker_scanned():
    results, executes = s.scan_batch()
    assert sorted(r["ticker"] for r in results) == sorted(s.UNIVERSE_TICKERS)


def test_late_executes_found():
    results, executes = s.scan_batch()
    assert sorted(r["ticker"] for r in executes) == ["ZQAQ", "ZQBA"]


def test_chunks_respect_batch_cap():
    s._Req.calls = []
    s.scan_batch()
    assert s._Req.calls and all(len(c) <= 5 for c in s._Req.calls)
'''
    add("code_hist_scanner_batch_chunk", "history", "fix-04 api.py scanner loop", bug, ref, tests,
        fix_prompt("Bug report: the scanner only ever covers the first 5 names of the 10-name universe. The /batch "
                   "endpoint caps each request at 5 tickers (MAX_BATCH) and silently ignores the rest, so the later "
                   "names are never scanned. The universe must be sent in chunks of 5 and the results combined into "
                   "all_results.", bug, "scan_batch(equity)"), commit="fix-04", file="api.py")


def hist_news_key():
    bug = 'TICKER_SECTORS = {"ZQAW": "semis"}\n\n\n' + toplevel(show("fix-03^", "api.py"), "_enrich_signals")
    ref = 'TICKER_SECTORS = {"ZQAW": "semis"}\n\n\n' + toplevel(show("fix-03", "api.py"), "_enrich_signals")
    tests = '''
import solution as s

TICKER_SECTORS = {}
pass


def test_headlines_from_news_sentiment():
    sig = {"news_sentiment": {"headlines": ["ZQAW beats", "HBM demand up"]}, "technical": {}}
    assert s._enrich_signals("ZQAW", sig, 70, "bull")["news_headlines"] == ["ZQAW beats", "HBM demand up"]


def test_missing_news_gives_empty_list():
    assert s._enrich_signals("ZQAW", {"technical": {}}, 70, "bull")["news_headlines"] == []


def test_unrelated_news_key_ignored():
    sig = {"news": ["wrong place"], "news_sentiment": {"headlines": ["right"]}, "technical": {}}
    assert s._enrich_signals("ZQAW", sig, 70, "bull")["news_headlines"] == ["right"]
'''
    add("code_hist_news_field_key", "history", "fix-03 api._enrich_signals", bug, ref, tests,
        fix_prompt("Bug report: the adversarial gate always sees 'RECENT NEWS: None'. The signal collector stores "
                   "headlines under signals['news_sentiment']['headlines'], but the enrichment step reads a top-level "
                   "'news' key that never exists.", bug, "_enrich_signals(ticker, signals, stage1_score, stage1_thesis)"),
        commit="fix-03", file="api.py")


def hist_failed_agents():
    c, p = show("fix-05", "panel_analyst.py"), show("fix-05^", "panel_analyst.py")

    def comp(src):
        fn = toplevel(src, "analyze")
        i = fn.index("# Composite score")
        anchor = "/ total_weight" if "/ total_weight" in fn[i:] else "AGENT_WEIGHTS.items()"
        k = fn.index(")", fn.index(anchor, i) + len(anchor))   # past the anchor: items() has a ")" of its own
        k = fn.index("\n", k)
        seg = fn[i:k].replace(", ticker)", ")")   # ticker belongs to analyze(); here it was a NameError
        return "\n".join("    " + (ln[4:] if ln.startswith("    ") else ln) if ln.strip() else "" for ln in seg.splitlines())
    hdr = ("import logging\nfrom typing import Any, Dict\n\nlog = logging.getLogger('maa')\n" + toplevel(c, "AGENT_WEIGHTS")
           + "\n\n\ndef composite_score(agent_results: Dict[str, Dict]) -> Dict[str, Any]:\n"
           + '    """Returns {"composite": float} or an error dict. agent_results[name] has "score" and "_ok"."""\n')
    bug = hdr + comp(p) + '\n    return {"composite": composite}\n'
    ref = hdr + comp(c) + '\n    return {"composite": composite}\n'
    tests = '''
import solution as s

OK = {"_ok": True}


def test_all_ok_weighted():
    r = {"momentum": {"score": 80, **OK}, "sentiment": {"score": 60, **OK},
         "mean_reversion": {"score": 40, **OK}, "macro_regime": {"score": 50, **OK}}
    w = s.AGENT_WEIGHTS
    exp = sum(r[n]["score"] * w[n] for n in w) / sum(w.values())
    assert abs(s.composite_score(r)["composite"] - exp) < 1e-6


def test_failed_agent_excluded_and_weights_redistributed():
    r = {"momentum": {"score": 90, **OK}, "sentiment": {"score": 50, "_ok": False},
         "mean_reversion": {"score": 80, **OK}, "macro_regime": {"score": 70, **OK}}
    w = s.AGENT_WEIGHTS
    ok = [n for n in w if n != "sentiment"]
    exp = sum(r[n]["score"] * w[n] for n in ok) / sum(w[n] for n in ok)
    assert abs(s.composite_score(r)["composite"] - exp) < 1e-6


def test_all_failed_aborts():
    r = {n: {"score": 50, "_ok": False} for n in s.AGENT_WEIGHTS}
    out = s.composite_score(r)          # the bug report asks for an error dict, not an exception
    assert out.get("error") == "all_agents_failed"
'''
    add("code_hist_failed_agents_composite", "history", "fix-05 panel_analyst.analyze composite", bug, ref, tests,
        fix_prompt("Bug report: when an analyst agent fails, its result carries _ok=False but the composite score still "
                   "counts it with a default score of 50, dragging the composite toward neutral. Failed agents must be "
                   "excluded and the remaining weights renormalised; if ALL agents failed, abort with "
                   "{'error': 'all_agents_failed'}.", bug, "composite_score(agent_results)"),
        commit="fix-05", file="panel_analyst.py")


CIRCUIT_STUB = '''
import logging
from typing import Any, Dict

log = logging.getLogger("dec")
CIRCUIT_DAILY_PCT = -2.5
CIRCUIT_WEEKLY_PCT = -5.0


class _Extras:
    RealDictCursor = None


class psycopg2:
    extras = _Extras


class FakeCursor:
    """Tiny stand-in for the data-node Postgres cursor: evaluates the breaker's SUM over in-memory rows."""

    def __init__(self, rows):
        self.rows, self.result = rows, None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=()):
        q = " ".join(sql.split())
        weighted = "position_size_pct / 100.0" in q
        need_size = "position_size_pct IS NOT NULL" in q
        rows = [r for r in self.rows if r.get("was_correct") is not None]
        if need_size:
            rows = [r for r in rows if r.get("position_size_pct") is not None]
        if "final_verdict = 'EXECUTE'" in q:
            rows = [r for r in rows if r.get("final_verdict") == "EXECUTE"]
        if "AND traded" in q:
            rows = [r for r in rows if r.get("traded")]

        def agg(days):
            tot = 0.0
            for r in rows:
                if r["age_days"] <= days:
                    v = float(r["outcome_pct"])
                    if weighted:
                        v *= float(r["position_size_pct"]) / 100.0
                    tot += v
            return tot
        self.result = {"daily_pnl": agg(1), "weekly_pnl": agg(7)}

    def fetchone(self):
        return self.result


class FakeConn:
    def __init__(self, rows):
        self.rows = rows

    def cursor(self, cursor_factory=None):
        return FakeCursor(self.rows)
'''


def hist_circuit():
    bug = CIRCUIT_STUB + "\n\n" + toplevel(show("fix-06^", "position_sizer.py"), "_circuit_breakers") + "\n"
    ref = CIRCUIT_STUB + "\n\n" + toplevel(show("fix-06", "position_sizer.py"), "_circuit_breakers") + "\n"
    tests = '''
import solution as s


def row(pct, size, age=0.5):
    return {"outcome_pct": pct, "position_size_pct": size, "age_days": age, "was_correct": pct > 0,
            "final_verdict": "EXECUTE", "traded": True}


def test_small_position_loss_does_not_halt():
    # -8% on a 0.5% position = -0.04% of portfolio
    assert s._circuit_breakers(s.FakeConn([row(-8.0, 0.5)]))["halted"] is False


def test_full_position_loss_halts():
    # -70% on a 5% position = -3.5% of portfolio
    assert s._circuit_breakers(s.FakeConn([row(-70.0, 5.0)]))["halted"] is True


def test_null_size_rows_ignored():
    assert s._circuit_breakers(s.FakeConn([row(-50.0, None), row(-1.0, 1.0)]))["halted"] is False


def test_weekly_window():
    assert s._circuit_breakers(s.FakeConn([row(-80.0, 4.0, age=3), row(-80.0, 4.0, age=4)]))["halted"] is True
'''
    add("code_hist_circuit_weighting", "history", "fix-06 position_sizer._circuit_breakers", bug, ref, tests,
        fix_prompt("Bug report: the daily/weekly circuit breaker sums raw outcome_pct across trades without weighting by "
                   "position size, so a -3% move on a 0.5% position halts trading just like a -3% move on a 5% position. "
                   "Portfolio-level P&L must weight each outcome by position_size_pct/100, and rows with NULL "
                   "position_size_pct must be excluded. (The SQL runs against the in-memory stand-in cursor below.)",
                   bug, "_circuit_breakers(db_conn)"), commit="fix-06", file="position_sizer.py")


EARN_STUB = '''
import logging
from datetime import datetime
from typing import Any, Dict

log = logging.getLogger("dec")
EARNINGS_BLACKOUT_DAYS = 5
_earnings_cache: Dict[str, Any] = {}


class _Ticker:
    calendar_value = None
    fail = False

    def __init__(self, t):
        pass

    @property
    def calendar(self):
        if _Ticker.fail:
            raise RuntimeError("rate limited")
        return _Ticker.calendar_value


class yf:
    Ticker = _Ticker
'''


def hist_earnings():
    bug = EARN_STUB + "\n\n" + toplevel(show("fix-11^", "position_sizer.py"), "_earnings_blackout") + "\n"
    ref = EARN_STUB + "\n\n" + toplevel(show("fix-11", "position_sizer.py"), "_earnings_blackout") + "\n"
    tests = '''
from datetime import date, timedelta
import solution as s


def reset():
    s._earnings_cache.clear()
    s._Ticker.fail = False
    s._Ticker.calendar_value = None


def test_failure_blocks_and_is_not_cached():
    reset()
    s._Ticker.fail = True
    assert s._earnings_blackout("ZQAW")["blocked"] is True
    s._Ticker.fail = False
    s._Ticker.calendar_value = {"Earnings Date": [date.today() + timedelta(days=1)]}
    # the earlier failure must not be cached for the day: the real date is checked now
    assert s._earnings_blackout("ZQAW")["blocked"] is True


def test_blackout_window():
    reset()
    s._Ticker.calendar_value = {"Earnings Date": [date.today() + timedelta(days=2)]}
    assert s._earnings_blackout("ZQAA")["blocked"] is True
    reset()
    s._Ticker.calendar_value = {"Earnings Date": [date.today() + timedelta(days=10)]}
    assert s._earnings_blackout("ZQAA")["blocked"] is False


def test_no_date_not_blocked():
    reset()
    s._Ticker.calendar_value = {}
    assert s._earnings_blackout("ZQAZ")["blocked"] is False
'''
    add("code_hist_earnings_fail_closed", "history", "fix-11 position_sizer._earnings_blackout", bug, ref, tests,
        fix_prompt("Bug report: when the earnings-calendar lookup fails (yfinance rate limit), the earnings blackout "
                   "returns blocked=False AND caches that for the whole day, so one 09:35 hiccup disables the blackout "
                   "for that ticker until midnight. An unverifiable earnings date must FAIL CLOSED (blocked=True) and "
                   "the failure must NOT be cached.", bug, "_earnings_blackout(ticker)"),
        commit="fix-11", file="position_sizer.py")


def hist_tf_cache():
    c = cur("timeframe_votes.py")
    fixed = toplevel(c, "check_consensus")
    bug_fn = fixed.replace('''    "data_ok":          bool(daily.get("ok") and weekly.get("ok")),
    }
''', '''    }
''')
    i = bug_fn.index("    # Never cache")
    j = bug_fn.index("    return result", i)
    bug_fn = bug_fn[:i] + "    _tf_cache[ticker] = (result, _today)\n" + bug_fn[j:]
    assert bug_fn != fixed and "data_ok" not in bug_fn
    hdr = 'import logging\nfrom typing import Any, Dict\n\nlog = logging.getLogger("tf")\n\n'
    stub = '''
_tf_cache: dict = {}
_DAILY = {}
_WEEKLY = {}


def _daily_bias(ticker):
    return dict(_DAILY)


def _weekly_bias(ticker):
    return dict(_WEEKLY)

'''
    table = toplevel(c, "_MULT_TABLE")
    bug = hdr + table + "\n" + stub + "\n" + bug_fn + "\n"
    ref = hdr + table + "\n" + stub + "\n" + fixed + "\n"
    tests = '''
import solution as s


def test_failed_download_not_cached():
    s._tf_cache.clear()
    s._DAILY = {"bias": "NEUTRAL", "ok": False}
    s._WEEKLY = {"bias": "NEUTRAL", "ok": False}
    s.check_consensus("ZQAW")
    assert "ZQAW" not in s._tf_cache
    s._DAILY = {"bias": "LONG", "ok": True}
    s._WEEKLY = {"bias": "LONG", "ok": True}
    r = s.check_consensus("ZQAW")
    assert r["daily_bias"] == "LONG" and r["kelly_multiplier"] == 1.0


def test_good_result_cached():
    s._tf_cache.clear()
    s._DAILY = {"bias": "LONG", "ok": True}
    s._WEEKLY = {"bias": "NEUTRAL", "ok": True}
    s.check_consensus("ZQAA")
    s._DAILY = {"bias": "SHORT", "ok": True}
    assert s.check_consensus("ZQAA")["daily_bias"] == "LONG"


def test_reports_data_ok():
    s._tf_cache.clear()
    s._DAILY = {"bias": "NEUTRAL", "ok": False}
    s._WEEKLY = {"bias": "LONG", "ok": True}
    assert s.check_consensus("X")["data_ok"] is False
'''
    add("code_hist_tf_cache_failed", "history", "working tree (uncommitted, post-HEAD) timeframe_votes.check_consensus",
        bug, ref, tests, fix_prompt("Bug report: the timeframe-consensus gate caches its result for the whole calendar "
                                    "day even when the daily or weekly download failed (each failure path returns bias "
                                    "NEUTRAL with ok=False). One 09:35 rate-limit then disables the trend gate until "
                                    "midnight, passing names at NEUTRAL/NEUTRAL 0.60x size. Results derived from failed "
                                    "data must not be cached, and the result must report data_ok = both timeframes "
                                    "computed from real data.",
                                    bug, "check_consensus(ticker)"), commit="working-tree", file="timeframe_votes.py")


# ═══════════════════════════ SYNTHETIC TASKS ═══════════════════════════
def synthetic_indicators():
    src = cur("math_screener.py")
    rsi = SCREEN_HDR + toplevel(src, "calc_rsi") + "\n"
    rsi_tests = '''
import numpy as np
import pandas as pd
import solution as s


def wilder(closes, period=14):
    c = pd.Series(closes, dtype=float)
    d = c.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    al = (-d).clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - 100 / (1 + ag / al)


def test_matches_wilder():
    rng = np.random.default_rng(3)
    closes = list(100 + np.cumsum(rng.normal(0, 1, 80)))
    got = s.calc_rsi(pd.Series(closes))
    assert np.allclose(got.values, wilder(closes).values, equal_nan=True, atol=1e-9)


def test_all_gains_high():
    rng = np.random.default_rng(4)
    up = pd.Series(10 + np.cumsum(rng.normal(1.0, 0.8, 40)))
    assert s.calc_rsi(up).iloc[-1] > 80
'''
    synth("code_syn_rsi_wilder_alpha", "math_screener.calc_rsi", rsi,
          replace_once(rsi, "ag = gain.ewm(alpha=1/period", "ag = gain.ewm(span=period"),
          rsi_tests, "Bug report: calc_rsi should be Wilder's RSI (smoothing alpha = 1/period), but the average gain "
          "is smoothed with span=period (alpha = 2/(period+1)), so RSI values disagree with the rest of the pipeline.",
          "calc_rsi(close, period=14)", "math_screener.py")
    synth("code_syn_rsi_loss_sign", "math_screener.calc_rsi", rsi,
          replace_once(rsi, "loss = (-delta).clip(lower=0)", "loss = (delta).clip(lower=0)"),
          rsi_tests, "Bug report: calc_rsi returns values above 100 or NaN on falling prices. The average loss is "
          "computed from the wrong sign of the price change.", "calc_rsi(close, period=14)", "math_screener.py")

    macd = SCREEN_HDR + "def _ema(s, span):\n    return s.ewm(span=span, adjust=False).mean()\n\n\n" + \
        toplevel(src, "calc_macd") + "\n"
    macd_tests = '''
import numpy as np
import pandas as pd
import solution as s


def test_histogram_sign_and_value():
    rng = np.random.default_rng(5)
    c = pd.Series(100 + np.cumsum(rng.normal(0.2, 1, 90)))
    m, sig, h = s.calc_macd(c)
    em = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    esig = em.ewm(span=9, adjust=False).mean()
    assert np.allclose(m.values, em.values)
    assert np.allclose(sig.values, esig.values)
    assert np.allclose(h.values, (em - esig).values)


def test_fast_minus_slow():
    m, sig, h = s.calc_macd(pd.Series(np.linspace(10, 50, 60)))
    assert m.iloc[-1] > 0
'''
    synth("code_syn_macd_hist_sign", "math_screener.calc_macd", macd,
          replace_once(macd, "return macd, sig, macd - sig", "return macd, sig, sig - macd"), macd_tests,
          "Bug report: calc_macd returns (macd, signal, histogram), but the histogram has the wrong sign, so "
          "'histogram accelerating' checks in the screener are inverted.", "calc_macd(close, fast=12, slow=26, signal=9)",
          "math_screener.py")
    synth("code_syn_macd_swapped_spans", "math_screener.calc_macd", macd,
          replace_once(macd, "macd = _ema(close, fast) - _ema(close, slow)", "macd = _ema(close, slow) - _ema(close, fast)"),
          macd_tests, "Bug report: the MACD line is negative throughout steady uptrends. The fast and slow EMAs are "
          "subtracted in the wrong order.", "calc_macd(close, fast=12, slow=26, signal=9)", "math_screener.py")

    atr = SCREEN_HDR + toplevel(src, "calc_atr") + "\n"
    atr_tests = '''
import numpy as np
import pandas as pd
import solution as s


def test_gap_counts_in_true_range():
    close = pd.Series([100.0] * 20 + [110.0] * 20)
    high, low = close + 0.5, close - 0.5
    a = s.calc_atr(high, low, close)
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    exp = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    assert np.allclose(a.values, exp.values, equal_nan=True)


def test_plain_range():
    close = pd.Series([100.0] * 40)
    assert abs(s.calc_atr(close + 1, close - 1, close).iloc[-1] - 2.0) < 1e-9
'''
    synth("code_syn_atr_ignores_gaps", "math_screener.calc_atr", atr,
          replace_once(atr, "tr = pd.concat([high-low, (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)",
                       "tr = high - low"), atr_tests,
          "Bug report: calc_atr understates volatility for names that gap overnight. It uses only the day's high-low "
          "range instead of the true range, which must also account for gaps from the previous close.",
          "calc_atr(high, low, close, period=14)", "math_screener.py")

    obv = SCREEN_HDR + toplevel(src, "calc_obv") + "\n"
    obv_tests = '''
import pandas as pd
import solution as s


def test_obv_direction():
    o = s.calc_obv(pd.Series([10.0, 11.0, 10.5, 10.5, 12.0]), pd.Series([100.0, 200.0, 300.0, 400.0, 500.0]))
    assert list(o.values) == [0.0, 200.0, -100.0, -100.0, 400.0]


def test_downtrend_negative():
    assert s.calc_obv(pd.Series([10.0 - i for i in range(10)]), pd.Series([100.0] * 10)).iloc[-1] < 0
'''
    synth("code_syn_obv_sign", "math_screener.calc_obv", obv,
          replace_once(obv, "np.sign(close.diff())", "np.sign(-close.diff())"), obv_tests,
          "Bug report: OBV falls on up days and rises on down days, so the obv_rising confirmation is inverted.",
          "calc_obv(close, volume)", "math_screener.py")

    roc = SCREEN_HDR + toplevel(src, "calc_roc") + "\n"
    roc_tests = '''
import pandas as pd
import solution as s


def test_roc_values():
    assert abs(s.calc_roc(pd.Series([100.0] * 10 + [110.0]), 10).iloc[-1] - 10.0) < 1e-9
    assert abs(s.calc_roc(pd.Series([50.0] * 10 + [45.0]), 10).iloc[-1] + 10.0) < 1e-9
    assert abs(s.calc_roc(pd.Series([20.0 + i for i in range(15)]), 10).iloc[-1] - (34.0 / 24.0 - 1) * 100) < 1e-9
'''
    synth("code_syn_roc_denominator", "math_screener.calc_roc", roc,
          replace_once(roc, "/ close.shift(period)) * 100", "/ close) * 100"), roc_tests,
          "Bug report: calc_roc (rate of change over the given period, in percent) divides by the wrong price, so ROC "
          "is systematically off.", "calc_roc(close, period=10)", "math_screener.py")

    bb = SCREEN_HDR + "def _sma(s, period):\n    return s.rolling(window=period, min_periods=period).mean()\n\n\n" + \
        toplevel(src, "calc_bollinger") + "\n"
    bb_tests = '''
import numpy as np
import pandas as pd
import solution as s


def test_pctb_and_bandwidth():
    rng = np.random.default_rng(7)
    c = pd.Series(100 + np.cumsum(rng.normal(0, 1, 60)))
    bw, pctb = s.calc_bollinger(c)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    assert np.allclose(pctb.dropna().values, ((c - (mid - 2 * sd)) / (4 * sd)).dropna().values)
    assert np.allclose(bw.dropna().values, (4 * sd / mid * 100).dropna().values)
'''
    synth("code_syn_bollinger_band_width", "math_screener.calc_bollinger", bb,
          replace_once(bb, "/ (std*sd*2)", "/ (std*sd)"), bb_tests,
          "Bug report: calc_bollinger returns (bandwidth, pct_b). pct_b should be 0 at the lower band, 0.5 at the "
          "middle band and 1 at the upper band, but it comes out doubled.", "calc_bollinger(close, period=20, std=2.0)",
          "math_screener.py")

    adx = SCREEN_HDR + toplevel(src, "calc_atr") + "\n\n\n" + toplevel(src, "calc_adx") + "\n"
    adx_tests = '''
import numpy as np
import pandas as pd
import solution as s


def ref(high, low, close, period=14):
    ph, pl = high.shift(1), low.shift(1)
    up, down = high - ph, pl - low
    pdm = up.where((up > down) & (up > 0), 0.0)
    mdm = down.where((down > up) & (down > 0), 0.0)
    atr = s.calc_atr(high, low, close, period)
    sm = lambda x: x.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    pdi = 100 * sm(pdm) / atr
    mdi = 100 * sm(mdm) / atr
    dx = 100 * ((pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan))
    return sm(dx), pdi, mdi


def frame(seed, drift):
    rng = np.random.default_rng(seed)
    c = pd.Series(100 + np.cumsum(rng.normal(drift, 1, 90)))
    return c + rng.uniform(0.2, 1.0, 90), c - rng.uniform(0.2, 1.0, 90), c


def test_adx_matches_reference():
    for seed, drift in ((11, 0.3), (12, -0.3), (13, 0.0)):
        h, l, c = frame(seed, drift)
        a, p, m = s.calc_adx(h, l, c)
        ea, ep, em = ref(h, l, c)
        assert np.allclose(a.values, ea.values, equal_nan=True)
        assert np.allclose(p.values, ep.values, equal_nan=True)
        assert np.allclose(m.values, em.values, equal_nan=True)
'''
    synth("code_syn_adx_dm_conditions", "math_screener.calc_adx", adx,
          replace_once(adx, "pdm = up.where((up > down) & (up > 0), 0.0)", "pdm = up.where((up < down) & (up > 0), 0.0)"),
          adx_tests, "Bug report: +DI and ADX from calc_adx disagree with Wilder's definition on bars where both the "
          "high and the low moved. The directional-movement condition for +DM is wrong.",
          "calc_adx(high, low, close, period=14)", "math_screener.py")
    synth("code_syn_adx_minus_dm_shift", "math_screener.calc_adx", adx,
          replace_once(adx, "up, down = high - ph, pl - low", "up, down = high - ph, low - pl"), adx_tests,
          "Bug report: -DI is computed from the wrong difference (it should measure how far today's LOW is below "
          "yesterday's low), so bearish directional movement is inverted.",
          "calc_adx(high, low, close, period=14)", "math_screener.py")


def synthetic_decision():
    src = cur("position_sizer.py")
    kf = "from typing import Tuple\n\n" + '''_TIERS: list[Tuple[int, float]] = [
    (80, 0.60),   # >=80 -> 0.60 of full Kelly
    (72, 0.40),   # >=72 -> 0.40 of full Kelly
    (60, 0.20),   # >=60 -> 0.20 of full Kelly
    (0,  0.00),   # <60 -> skip
]


''' + toplevel(src, "_kelly_fraction") + "\n"
    kf_tests = '''
import solution as s


def test_tiers():
    exp = {95: 0.60, 80: 0.60, 79: 0.40, 72: 0.40, 71: 0.20, 60: 0.20, 59: 0.0, 0: 0.0}
    for c, f in exp.items():
        assert s._kelly_fraction(c) == f, (c, s._kelly_fraction(c))
'''
    synth("code_syn_kelly_tier_boundary", "position_sizer._kelly_fraction", kf,
          replace_once(kf, "if confidence >= threshold:", "if confidence > threshold:"), kf_tests,
          "Bug report: a synthesis confidence of exactly 80, 72 or 60 lands in the tier BELOW the intended one "
          "(e.g. 80 gets the 0.40 Kelly fraction instead of 0.60). Tier thresholds are inclusive.",
          "_kelly_fraction(confidence)", "position_sizer.py")

    kr = "import logging\n\nlog = logging.getLogger('d')\n\n\n" + toplevel(src, "_kelly_raw") + "\n"
    kr_tests = '''
import solution as s


def test_kelly_formula():
    assert abs(s._kelly_raw(0.6, 1.8, 1.0) - (1.8 * 0.6 - 0.4) / 1.8) < 1e-9
    assert abs(s._kelly_raw(0.55, 1.0, 1.0) - 0.10) < 1e-9
    assert abs(s._kelly_raw(0.5, 3.0, 1.0) - (1.5 - 0.5) / 3.0) < 1e-9


def test_negative_edge_zero():
    assert s._kelly_raw(0.3, 1.0, 1.0) == 0.0


def test_clamped_and_guards():
    assert s._kelly_raw(1.0, 5.0, 0.1) <= 0.99
    assert s._kelly_raw(0.6, 0.0, 1.0) == 0.0
    assert s._kelly_raw(0.6, 1.0, 0.0) == 0.0
'''
    synth("code_syn_kelly_raw_formula", "position_sizer._kelly_raw", kr,
          replace_once(kr, "k = (b * win_rate - (1.0 - win_rate)) / b", "k = (b * win_rate - (1.0 - win_rate)) * b"),
          kr_tests, "Bug report: raw Kelly should be f* = (b*p - q) / b with b = avg_win/avg_loss and q = 1-p, but the "
          "sizing comes out far too large whenever the payoff ratio b is above 1.",
          "_kelly_raw(win_rate, avg_win, avg_loss)", "position_sizer.py")
    synth("code_syn_kelly_raw_q", "position_sizer._kelly_raw", kr,
          replace_once(kr, "(1.0 - win_rate)) / b", "win_rate) / b"), kr_tests,
          "Bug report: raw Kelly subtracts the win rate instead of the loss probability q = 1 - win_rate, so losing "
          "edges can still produce positive sizes.", "_kelly_raw(win_rate, avg_win, avg_loss)", "position_sizer.py")

    stub = '''
from __future__ import annotations
import logging
from typing import Any, Dict, Tuple

_TIERS: list[Tuple[int, float]] = [(80, 0.60), (72, 0.40), (60, 0.20), (0, 0.00)]

log = logging.getLogger("position_sizer")
MAX_POSITION_PCT = 4.0
MIN_POSITION_PCT = 0.4
CB = {"halted": False, "daily_pnl": 0.0, "weekly_pnl": 0.0}
EB = {"blocked": False, "earnings_date": None, "days_away": None}
STATS = {"win_rate": 0.60, "avg_win": 1.80, "avg_loss": 1.00, "trade_count": 0, "source": "defaults"}


def _circuit_breakers(db_conn):
    return dict(CB)


def _earnings_blackout(ticker):
    return dict(EB)


def _fetch_stats(db_conn, ticker=None):
    return dict(STATS)

'''
    body = "\n\n\n".join(toplevel(src, n) for n in ("_kelly_fraction", "_kelly_raw", "compute_position_size", "_skip"))
    cps = stub + body + "\n"
    cps_tests = '''
import solution as s


def reset():
    s.CB = {"halted": False, "daily_pnl": 0.0, "weekly_pnl": 0.0}
    s.EB = {"blocked": False, "earnings_date": None, "days_away": None}
    s.STATS = {"win_rate": 0.60, "avg_win": 1.80, "avg_loss": 1.00, "trade_count": 0, "source": "defaults"}


def test_cap_at_max():
    reset()
    r = s.compute_position_size(95, "ZQAW", 10000.0, None, 1.5, 1.5)
    assert r["execute"] is True
    assert r["position_pct"] <= 4.0 + 1e-9
    assert abs(r["position_usd"] - r["position_pct"] / 100 * 10000.0) < 0.01


def test_multipliers_clamped():
    reset()
    a = s.compute_position_size(75, "ZQAW", 100000.0, None, 10.0, 1.0)
    b = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.5, 1.0)
    assert a["sector_mult"] == 1.5 and abs(a["final_multiplier"] - b["final_multiplier"]) < 1e-9
    c = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.0, 9.0)
    d = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.0, 1.5)
    assert c["timeframe_mult"] == 1.5 and abs(c["final_multiplier"] - d["final_multiplier"]) < 1e-9
    n = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.0, -3.0)
    assert n["timeframe_mult"] == 0.0
    assert s.compute_position_size(75, "ZQAW", 100000.0, None, -2.0, 1.0)["sector_mult"] == 0.0


def test_low_confidence_skips():
    reset()
    assert s.compute_position_size(55, "ZQAW", 10000.0, None)["execute"] is False


def test_float_confidence_rounded():
    reset()
    assert s.compute_position_size(79.6, "ZQAW", 10000.0, None)["kelly_fraction"] == 0.60
    assert s.compute_position_size(71.6, "ZQAW", 10000.0, None)["kelly_fraction"] == 0.40


def test_circuit_and_earnings_block():
    reset()
    s.CB["halted"] = True
    assert s.compute_position_size(95, "ZQAW", 10000.0, None)["execute"] is False
    reset()
    s.EB["blocked"] = True
    assert s.compute_position_size(95, "ZQAW", 10000.0, None)["execute"] is False
    reset()
    assert s.compute_position_size(95, "ZQAW", 0.0, None)["execute"] is False
'''
    synth("code_syn_position_cap_removed", "position_sizer.compute_position_size", cps,
          replace_once(cps, "pos_pct = min(final_k * 100.0, MAX_POSITION_PCT)", "pos_pct = final_k * 100.0"), cps_tests,
          "Bug report: position sizes above the hard cap MAX_POSITION_PCT (4% of portfolio) are being returned when "
          "confidence and multipliers are high.", "compute_position_size(...)", "position_sizer.py")
    synth("code_syn_multiplier_clamp", "position_sizer.compute_position_size", cps,
          replace_once(cps, "sector_multiplier    = max(0.0, min(float(sector_multiplier), 1.5))",
                       "sector_multiplier    = max(0.0, float(sector_multiplier))"), cps_tests,
          "Bug report: an upstream bug that sends sector_multiplier=10.0 amplifies the position 10x. Multipliers must be "
          "clamped to [0, 1.5].", "compute_position_size(...)", "position_sizer.py")
    synth("code_syn_timeframe_multiplier_clamp", "position_sizer.compute_position_size", cps,
          replace_once(cps, "timeframe_multiplier = max(0.0, min(float(timeframe_multiplier), 1.5))",
                       "timeframe_multiplier = min(float(timeframe_multiplier), 1.5)"), cps_tests,
          "Bug report: a negative timeframe_multiplier from an upstream bug produces a negative position size that is "
          "not rejected as below the minimum. Multipliers must be clamped to [0, 1.5].",
          "compute_position_size(...)", "position_sizer.py")
    synth("code_syn_confidence_rounding", "position_sizer.compute_position_size", cps,
          replace_once(cps, "confidence = int(round(float(confidence)))", "confidence = int(float(confidence))"), cps_tests,
          "Bug report: the synthesis model may return a float confidence such as 79.6. It should be rounded to the "
          "nearest integer before the tier lookup, but 79.6 is currently treated as 79.",
          "compute_position_size(...)", "position_sizer.py")


def ratchet_module(update_src=None):
    src = cur("trail_stop.py")
    return "\n".join([
        "from __future__ import annotations", "import logging", "from dataclasses import dataclass",
        "from typing import Dict, List, Optional, Tuple", "", "log = logging.getLogger('ratchet')", "",
        toplevel(src, "INITIAL_STOP_PCT"), toplevel(src, "MAX_HOLD_DAYS"),
        toplevel(src, "RATCHET_LEVELS"), "", "", "@dataclass", toplevel(src, "RatchetState"), "", "",
        "class RatchetManager:", "    def __init__(self, store):", "        self.store = store", "",
        "    def _load(self, ticker):", "        return self.store.get(ticker)", "",
        "    def _upsert(self, state):", "        self.store[state.ticker] = state", "",
        "    def _remove(self, ticker):", "        self.store.pop(ticker, None)", "",
        "\n".join("    " + ln if ln.strip() else ln for ln in (update_src or method(src, "RatchetManager", "update")).splitlines()), "",
    ]) + "\n"



RATCHET_TESTS = '''
from datetime import datetime, timedelta, timezone
import solution as s


def mgr(entry=100.0, opened_days_ago=1, level=0, floor=None, hw=None):
    opened = (datetime.now(timezone.utc) - timedelta(days=opened_days_ago)).isoformat()
    st = s.RatchetState(ticker="ZQAW", entry_price=entry, stop_floor=floor if floor is not None else entry * 0.92,
                        ratchet_level=level, high_water=hw if hw is not None else entry, opened_at=opened)
    return s.RatchetManager({"ZQAW": st}), st


def test_initial_stop():
    m, st = mgr()
    r = m.update("ZQAW", 91.0)
    assert r["stopped"] is True and r["exit_type"] == "hard_stop"
    m, st = mgr()
    assert m.update("ZQAW", 92.0)["stopped"] is True
    m, st = mgr()
    assert m.update("ZQAW", 95.0)["stopped"] is False


def test_ladder_locks_profit():
    m, st = mgr()
    r = m.update("ZQAW", 111.0)
    assert r["ratchet_level"] >= 2 and abs(r["stop_floor"] - 105.0) < 1e-6
    r = m.update("ZQAW", 104.0)
    assert r["stopped"] is True and r["exit_type"] == "ratchet_floor"


def test_floor_never_moves_down():
    m, st = mgr()
    m.update("ZQAW", 125.0)
    f = st.stop_floor
    m.update("ZQAW", 116.0)
    assert st.stop_floor >= f


def test_high_water_tracks():
    m, st = mgr()
    m.update("ZQAW", 107.0)
    m.update("ZQAW", 103.0)
    assert abs(st.high_water - 107.0) < 1e-9


def test_max_hold_only_losers():
    m, st = mgr(opened_days_ago=60)
    r = m.update("ZQAW", 99.0)
    assert r["stopped"] is True and r["exit_type"] == "max_hold_days"
    m, st = mgr(opened_days_ago=60)
    r = m.update("ZQAW", 112.0)
    assert not (r["stopped"] and r["exit_type"] == "max_hold_days")


def test_bad_price_ignored():
    m, st = mgr()
    assert m.update("ZQAW", 0.0)["stopped"] is False
'''


def synthetic_ratchet():
    ref = ratchet_module()
    synth("code_syn_trail_stop_compare", "trail_stop.RatchetManager.update", ref,
          replace_once(ref, "stopped   = current_price <= state.stop_floor", "stopped   = current_price < state.stop_floor"),
          RATCHET_TESTS, "Bug report: a position whose price lands EXACTLY on the stop floor is not stopped out. "
          "The stop must trigger at or below the floor.", "RatchetManager.update(ticker, current_price)", "trail_stop.py")
    synth("code_syn_ratchet_floor_down", "trail_stop.RatchetManager.update", ref,
          replace_once(ref, "if candidate_floor > state.stop_floor:", "if candidate_floor != state.stop_floor:"),
          RATCHET_TESTS, "Bug report: the ratchet floor sometimes moves DOWN after a pullback, giving back locked-in "
          "profit. The floor may only ever move up.", "RatchetManager.update(ticker, current_price)", "trail_stop.py")
    synth("code_syn_ratchet_high_water", "trail_stop.RatchetManager.update", ref,
          replace_once(ref, "if current_price > state.high_water:",
                       "if current_price < state.high_water:"),
          RATCHET_TESTS, "Bug report: high_water ends up tracking the LOWEST price seen instead of the highest.",
          "RatchetManager.update(ticker, current_price)", "trail_stop.py")
    synth("code_syn_max_hold_winners", "trail_stop.RatchetManager.update", ref,
          replace_once(ref, "if days_held >= MAX_HOLD_DAYS and gain_pct <= 0.0:", "if days_held >= MAX_HOLD_DAYS:"),
          RATCHET_TESTS, "Bug report: positions held longer than MAX_HOLD_DAYS are force-closed even when they are in "
          "profit, capping multi-baggers. The time stop must only close flat or losing positions (gain_pct <= 0).",
          "RatchetManager.update(ticker, current_price)", "trail_stop.py")
    synth("code_syn_ratchet_level_index", "trail_stop.RatchetManager.update", ref,
          replace_once(ref, "state.ratchet_level = i + 1", "state.ratchet_level = i"),
          RATCHET_TESTS, "Bug report: after the first ratchet level (+5%) triggers, ratchet_level is still 0, so a later "
          "stop-out is reported as exit_type 'hard_stop' instead of 'ratchet_floor'. Levels are 1-based.",
          "RatchetManager.update(ticker, current_price)", "trail_stop.py")


def synthetic_rule_checks():
    src = cur("rule_checks.py")
    hdr = '''from __future__ import annotations
import math
from datetime import date
from typing import Any, Dict, Iterable, List, Optional

'''
    helpers = toplevel(src, "_f")
    checks = "\n\n\n".join(toplevel(src, n) for n in ("check_earnings", "check_liquidity", "check_regime", "check_sector",
                                                     "atr", "check_atr_stop"))
    ev = toplevel(src, "evaluate")
    ev = ev.replace("df = _upto(price_df if price_df is not None else fetch_daily(ticker), as_of)", "df = price_df")
    ev = ev.replace('spy = _upto(spy_df if spy_df is not None else fetch_daily("SPY"), as_of)', "spy = spy_df")
    ev = ev.replace('    if isinstance(earnings, str) and earnings == "fetch":\n        earnings = fetch_earnings_dates(ticker)\n', "")
    mod = (hdr + toplevel(src, "DEFAULTS") + "\n\n\n" + 'STOP_RISK_NOTE = "stop risk"\n\n\n' + helpers
           + "\n\n\ndef load_config(path=None):\n    return dict(DEFAULTS)\n\n\n" + checks + "\n\n\n" + ev + "\n")
    assert "fetch_daily" not in mod and "_upto" not in mod, [l for l in mod.splitlines() if "fetch" in l or "_upto" in l]
    tests = '''
from datetime import date, timedelta
import pandas as pd
import solution as s

AS_OF = date(2026, 12, 1)


def prices(n=60, px=100.0, vol=1e6, rng=2.0):
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=n)
    return pd.DataFrame({"Open": px, "High": px + rng / 2, "Low": px - rng / 2, "Close": px, "Volume": vol}, index=idx)


def spy(above=True):
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=220)
    vals = [100.0] * 220
    vals[-1] = 110.0 if above else 90.0
    return pd.DataFrame({"Close": vals}, index=idx)


def run(**kw):
    args = dict(ticker="ZQAW", stage1={"composite_score": 80, "confidence": 80, "final_verdict": "EXECUTE"},
                sector="semis", account_usd=10000.0, held_sectors=[], batch_sectors=[], vix=18.0, as_of=AS_OF,
                price_df=prices(), spy_df=spy(), earnings=[AS_OF + timedelta(days=40)])
    args.update(kw)
    return s.evaluate(**args)


def test_clean_execute():
    r = run()
    assert r["execute"] is True and r["final_verdict"] == "EXECUTE"


def test_earnings_inside_window_blocks():
    r = run(earnings=[AS_OF + timedelta(days=14)])
    assert r["execute"] is False and "earnings" in r["blocked_by"]
    r = run(earnings=[AS_OF + timedelta(days=15)])
    assert r["execute"] is True


def test_liquidity_blocks():
    assert "liquidity" in run(price_df=prices(vol=1000.0))["blocked_by"]
    assert "liquidity" in run(price_df=None)["blocked_by"]


def test_sector_cap():
    assert "sector" in run(held_sectors=["semis"])["blocked_by"]
    assert "sector" in run(batch_sectors=["semis"])["blocked_by"]
    assert "sector" in run(held_sectors=None)["blocked_by"]
    assert "sector" not in run(sector="etf", held_sectors=["etf"])["blocked_by"]


def test_thresholds():
    base = {"composite_score": 67, "confidence": 80, "final_verdict": "EXECUTE"}
    assert run(stage1=base)["execute"] is True
    assert run(stage1=base, vix=27.0)["execute"] is False
    assert run(stage1=base, spy_df=spy(above=False))["execute"] is False
    assert run(stage1=base, spy_df=None)["effective_threshold"] == 70
    assert run(stage1={**base, "final_verdict": "WAIT"})["execute"] is False


def test_atr_stop_wide_blocks():
    assert "atr_stop" in run(price_df=prices(rng=20.0))["blocked_by"]


def test_position_sizing_numbers():
    c = s.check_atr_stop(prices(rng=2.0), 10000.0, s.load_config())
    # ATR = 2.0, stop distance 4.0 -> 4%; risk 1% of 10k = $100 -> $2500, capped at 20% = $2000
    assert abs(c["stop_pct"] - 4.0) < 0.01
    assert abs(c["position_usd"] - 2000.0) < 0.01
'''
    synth("code_syn_rc_earnings_boundary", "rule_checks.check_earnings", mod,
          replace_once(mod, "if days <= win:", "if days < win:"), tests,
          "Bug report: a name reporting earnings exactly earnings_window_days (14) calendar days after the scan is not "
          "blocked, although the window is inclusive.", "evaluate(...)", "rule_checks.py")
    synth("code_syn_rc_liquidity_fail_open", "rule_checks.check_liquidity", mod,
          replace_once(mod, 'return {"name": "liquidity", "status": "block", "detail": "price/volume data unavailable - fail closed"}',
                       'return {"name": "liquidity", "status": "pass", "detail": "price/volume data unavailable"}'), tests,
          "Bug report: when price/volume data is missing the liquidity check passes instead of blocking. Missing data "
          "must fail closed.", "evaluate(...)", "rule_checks.py")
    synth("code_syn_rc_sector_pending", "rule_checks.check_sector", mod,
          replace_once(mod, 'pending = sum(1 for s in (batch_sectors or []) if s == sector)', 'pending = 0'), tests,
          "Bug report: two names from the same sector approved in the same batch both pass the sector cap, "
          "because names approved earlier in the batch are not counted.", "evaluate(...)", "rule_checks.py")
    synth("code_syn_rc_regime_unknown_bump", "rule_checks.evaluate", mod,
          replace_once(mod, 'thr += int(next((c.get("bump", 0) for c in checks if c["name"] == "regime"), 0))',
                       'thr += int(next((c.get("bump", 0) for c in checks if c["name"] == "regime" and c.get("regime") == "bear"), 0))'),
          tests, "Bug report: when the SPY regime is UNKNOWN the effective threshold is not raised, although an unknown "
          "regime must be treated as bearish (+regime_threshold_bump).", "evaluate(...)", "rule_checks.py")
    synth("code_syn_rc_vix_bump", "rule_checks.evaluate", mod,
          replace_once(mod, 'if v is not None and v > float(cfg["vix_elevated"]):', 'if v is not None and v > 30:'), tests,
          "Bug report: the VIX threshold bump (+5) only kicks in above VIX 30, but the rule is VIX > vix_elevated (25).",
          "evaluate(...)", "rule_checks.py")
    synth("code_syn_rc_position_cap", "rule_checks.check_atr_stop", mod,
          replace_once(mod, "pos_usd = min(cap_usd, max_loss / (stop_pct / 100)) if stop_pct > 0 else 0.0",
                       "pos_usd = max_loss / (stop_pct / 100) if stop_pct > 0 else 0.0"), tests,
          "Bug report: the risk-sized position can exceed max_position_pct of the account when the stop is tight. "
          "The position must be capped at max_position_pct.", "evaluate(...)", "rule_checks.py")
    synth("code_syn_rc_verdict_required", "rule_checks.evaluate", mod,
          replace_once(mod, 'execute = (not blocks) and verdict1 == "EXECUTE" and score >= thr',
                       'execute = (not blocks) and score >= thr'), tests,
          "Bug report: Stage 2 marks execute=True for names whose Stage 1 verdict was WAIT, as long as the score clears "
          "the threshold. Execute requires the Stage 1 verdict to be EXECUTE.", "evaluate(...)", "rule_checks.py")


def synthetic_misc():
    src = cur("analysis_pipeline.py")
    mod = "import os\nimport logging\n\nlog = logging.getLogger('agentic')\n\n" + "\n\n\n".join(toplevel(src, n) for n in (
        "_vix", "_s1_rsi", "_stage1_hard_filters", "_apply_stage1_hard_filters")) + "\n\nS1_HARD_FILTER_CLAMP = True\n"
    tests = '''
import solution as s


def test_rsi_boundary():
    assert "RSI>78" not in s._stage1_hard_filters({"rsi": 78.0})
    assert "RSI>78" in s._stage1_hard_filters({"rsi": 78.1})


def test_vix_from_macro():
    assert "VIX>38" in s._stage1_hard_filters({"macro": {"vix": 39}})
    assert "VIX>38" not in s._stage1_hard_filters({"macro": {"vix": 38}})


def test_rsi_precedence_top_level_first():
    assert s._s1_rsi({"rsi": 82, "technical": {"rsi": 50}}) == 82
    assert s._s1_rsi({"technical": {"rsi": 61}}) == 61


def test_liquidity_only_wait_others_avoid():
    r = s._apply_stage1_hard_filters({"safety": {"liquidity_ok": False}}, {"final_verdict": "EXECUTE", "composite_score": 80})
    assert r["final_verdict"] == "WAIT" and r["composite_score"] == 0
    r = s._apply_stage1_hard_filters({"rsi": 85, "safety": {"liquidity_ok": False}},
                                     {"final_verdict": "EXECUTE", "composite_score": 80})
    assert r["final_verdict"] == "AVOID"


def test_other_filters():
    assert "put_call>2.2" in s._stage1_hard_filters({"options_flow": {"put_call_ratio": 2.5}})
    assert "beta>3.5" in s._stage1_hard_filters({"technical": {"beta": 3.7}})
    assert "upside<-30" in s._stage1_hard_filters({"analyst": {"upside_pct": -31}})
    assert "earnings_days<=3" in s._stage1_hard_filters({"safety": {"earnings_days": 3}})
    assert s._stage1_hard_filters({"rsi": 55}) == []
'''
    synth("code_syn_hardfilter_rsi_boundary", "analysis_pipeline._stage1_hard_filters", mod,
          replace_once(mod, "if rsi > 78.0:", "if rsi >= 78.0:"), tests,
          "Bug report: hard filter #2 says 'RSI > 78.0 (RSI=78.1 triggers; RSI=77.9 does NOT)', but a name with RSI "
          "exactly 78.0 is being filtered out.", "_stage1_hard_filters(signals)", "analysis_pipeline.py")
    synth("code_syn_vix_toplevel", "analysis_pipeline._vix", mod,
          replace_once(mod, 'for candidate in (macro.get("vix"), signals.get("vix")):', 'for candidate in (signals.get("vix"),):'),
          tests, "Bug report: the VIX > 38 auto-filter never fires. The signal collector stores VIX at "
          "signals['macro']['vix'], but the reader only looks at a top-level signals['vix'] that does not exist, so it "
          "always falls back to the default 20.0.", "_vix(signals)", "analysis_pipeline.py")
    synth("code_syn_rsi_precedence", "analysis_pipeline._s1_rsi", mod,
          replace_once(mod, 'for candidate in (signals.get("rsi"), (signals.get("technical") or {}).get("rsi")):',
                       'for candidate in ((signals.get("technical") or {}).get("rsi"), signals.get("rsi")):'),
          tests, "Bug report: the Stage 1 RSI should prefer the top-level math-screener (Wilder) RSI and only fall back "
          "to technical.rsi, but the collector's technical.rsi wins.", "_s1_rsi(signals)", "analysis_pipeline.py")
    synth("code_syn_liquidity_verdict", "analysis_pipeline._apply_stage1_hard_filters", mod,
          replace_once(mod, 'want = "WAIT" if fired == ["liquidity"] else "AVOID"', 'want = "AVOID"'), tests,
          "Bug report: when ONLY the liquidity filter fires, Stage 1 must be forced to WAIT (score 0); any other hard "
          "filter forces AVOID. Currently liquidity-only failures are marked AVOID.",
          "_apply_stage1_hard_filters(signals, result)", "analysis_pipeline.py")

    gsrc = cur("bear_review.py")
    gmod = "import re\n\n\n" + toplevel(gsrc, "_strip_think") + "\n\n\n" + toplevel(gsrc, "_extract_json") + "\n"
    gtests = '''
import json
import solution as s

F = chr(96) * 3


def test_think_block_removed():
    assert json.loads(s._extract_json('<think>hmm {not json}</think>{"bear_score": 40}'))["bear_score"] == 40


def test_fenced_json():
    txt = "Here:\\n" + F + "json\\n{\\"bear_score\\": 55}\\n" + F
    assert json.loads(s._extract_json(txt))["bear_score"] == 55


def test_think_then_fence():
    txt = "<think>line one\\nline two</think>\\n" + F + "json\\n{\\"bear_score\\": 12}\\n" + F
    assert json.loads(s._extract_json(txt))["bear_score"] == 12


def test_multiline_think_stripped():
    txt = "<think>a" + chr(10) + "b</think>{}"
    assert "<think>" not in s._strip_think(txt)


def test_plain():
    assert json.loads(s._extract_json(' {"a": 1} '))["a"] == 1
'''
    synth("code_syn_extract_json_think", "bear_review._extract_json", gmod,
          replace_once(gmod, "content = _strip_think(content)\n    if", "if"), gtests,
          "Bug report: bear-case replies from the thinking model start with a <think>...</think> block; when that block "
          "contains braces or the JSON is fenced, parsing fails and the gate errors. Thinking blocks must be removed "
          "before extracting JSON.", "_extract_json(content)", "bear_review.py")
    synth("code_syn_strip_think_multiline", "bear_review._strip_think", gmod,
          replace_once(gmod, 'return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()',
                       'return re.sub(r"<think>.*?</think>", "", content).strip()'), gtests,
          "Bug report: _strip_think leaves multi-line <think> blocks in place because the pattern does not match across "
          "newlines.", "_strip_think(content)", "bear_review.py")

    amod = "import math\n\n\n" + toplevel(cur("api.py"), "_sanitize") + "\n"
    atests = '''
import solution as s


def test_nan_inf_to_none():
    out = s._sanitize({"a": float("nan"), "b": [1.0, float("inf"), {"c": float("-inf")}], "d": "x", "e": 3})
    assert out == {"a": None, "b": [1.0, None, {"c": None}], "d": "x", "e": 3}


def test_scalars_untouched():
    assert s._sanitize(2.5) == 2.5 and s._sanitize(None) is None
'''
    synth("code_syn_sanitize_neg_inf", "api._sanitize", amod,
          replace_once(amod, "(math.isnan(obj) or math.isinf(obj))", "obj != obj"), atests,
          "Bug report: API responses sometimes contain Infinity, which is invalid JSON. _sanitize replaces NaN with "
          "None but lets +/-Infinity through.", "_sanitize(obj)", "api.py")

    lsrc = cur("forward_labels.py")
    lmod = "\n".join(["from bisect import bisect_left", "from datetime import date, datetime, time, timedelta",
                      "from zoneinfo import ZoneInfo", "", 'ET = ZoneInfo("America/New_York")', "CLOSE = time(16, 0)",
                      "HORIZONS = (1, 5, 20)", "", "", toplevel(lsrc, "entry_session_date"), "", "",
                      toplevel(lsrc, "forward_returns"), ""])
    ltests = '''
from datetime import date, datetime
from zoneinfo import ZoneInfo
import solution as s

ET = ZoneInfo("America/New_York")
DAYS = [date(2026, 12, d) for d in (7, 8, 9, 10, 11, 14, 15)]


def closes():
    return {"ZQAW": [(d, 100.0 + i) for i, d in enumerate(DAYS)]}


def test_intraday_scan_enters_same_close():
    rows, sk = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 8, 11, 30, tzinfo=ET))], closes(), horizons=(1,))
    assert rows[0]["entry_date"] == date(2026, 12, 8) and rows[0]["exit_date"] == date(2026, 12, 9)


def test_after_close_enters_next_session():
    rows, sk = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 8, 16, 30, tzinfo=ET))], closes(), horizons=(1,))
    assert rows[0]["entry_date"] == date(2026, 12, 9)


def test_weekend_scan_resolves_to_monday():
    rows, sk = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 12, 12, 0, tzinfo=ET))], closes(), horizons=(1,))
    assert rows[0]["entry_date"] == date(2026, 12, 14)


def test_returns_and_bench():
    bench = [(d, 50.0 + i) for i, d in enumerate(DAYS)]
    rows, sk = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 7, 10, 0, tzinfo=ET))], closes(), horizons=(5,), bench=bench)
    assert abs(rows[0]["fwd_return"] - (105.0 / 100.0 - 1)) < 1e-12
    assert abs(rows[0]["bench_return"] - (55.0 / 50.0 - 1)) < 1e-12


def test_not_yet_skipped():
    rows, sk = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 14, 10, 0, tzinfo=ET))], closes(), horizons=(5,))
    assert rows == [] and sk["not_yet"] == 1
'''
    synth("code_syn_label_lookahead", "forward_labels.entry_session_date", lmod,
          replace_once(lmod, "return d if local.time() < CLOSE else d + timedelta(days=1)",
                       "return d if local.time() < CLOSE else d - timedelta(days=1)"), ltests,
          "Bug report: scans after the 16:00 ET close are labelled with the PREVIOUS day's close as entry, which is "
          "lookahead. Entry must be the first close at or after the scan: the same day if before 16:00 ET, otherwise "
          "the next day (weekends resolve forward to the next trading day).",
          "entry_session_date(ts)", "forward_labels.py")
    synth("code_syn_forward_horizon_offset", "forward_labels.forward_returns", lmod,
          replace_once(lmod, "j = i + h", "j = i + h - 1"), ltests,
          "Bug report: forward returns at horizon h sessions are computed one session too early (horizon 1 compares the "
          "entry close with itself, giving 0).", "forward_returns(events, closes, horizons, bench)",
          "forward_labels.py")

    dmod = toplevel(cur("recurring_invest.py"), "_missed_months") + "\n"
    dtests = '''
import solution as s


def test_same_year():
    assert s._missed_months("2026-01", "2026-04") == ["2026-02", "2026-03"]


def test_year_rollover():
    assert s._missed_months("2025-11", "2026-02") == ["2025-12", "2026-01"]


def test_none_missed_and_empty():
    assert s._missed_months("2026-03", "2026-04") == []
    assert s._missed_months("", "2026-04") == []
    assert s._missed_months("garbage", "2026-04") == []
'''
    synth("code_syn_missed_months_rollover", "recurring_invest._missed_months", dmod,
          replace_once(dmod, "if m > 12: m, y = 1, y + 1", "if m > 12: m = 1"), dtests,
          "Bug report: _missed_months lists the calendar months strictly between the last DCA contribution and this "
          "one, but it hangs or returns wrong months when the gap crosses a year boundary (e.g. 2025-11 to 2026-02).",
          "_missed_months(last_month, this_month)", "recurring_invest.py")

    pmod = toplevel(cur("sim_equity.py"), "effective_stop") + "\n"
    ptests = '''
import solution as s

CFG = {"stop_cap_pct": 15.0}


def test_signal_stop_used_when_tighter_than_cap():
    assert abs(s.effective_stop(CFG, 100.0, 90.0) - 90.0) < 1e-9


def test_wide_signal_stop_capped():
    assert abs(s.effective_stop(CFG, 100.0, 70.0) - 85.0) < 1e-9


def test_invalid_signal_stop_uses_floor():
    for bad in (None, "x", -1, 0, 120.0):
        assert abs(s.effective_stop(CFG, 100.0, bad) - 85.0) < 1e-9
'''
    synth("code_syn_paper_stop_cap", "sim_equity.effective_stop", pmod,
          replace_once(pmod, "return max(s, floor) if 0 < s < entry else floor", "return min(s, floor) if 0 < s < entry else floor"),
          ptests, "Bug report: the paper book uses the WIDER of the signal stop and the stop cap, so stops can be more "
          "than stop_cap_pct below entry. The effective stop must be the tighter (higher) of the two, and the floor "
          "when the signal stop is missing or invalid.", "effective_stop(cfg, entry, sig_stop)", "sim_equity.py")

    wmod = '''import datetime

ROWS = []


class _Cur:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=()):
        if sql.strip().upper().startswith("INSERT"):
            ROWS.append({"ticker": params[0], "loss_date": params[1], "loss_amount": params[2],
                         "expiry_date": params[3], "repurchased": False})
        elif sql.strip().upper().startswith("SELECT"):
            today = params[0]
            self._out = sorted({r["ticker"] for r in ROWS if r["expiry_date"] >= today and not r["repurchased"]})

    def fetchall(self):
        return [(t,) for t in self._out]


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _Cur()

    def close(self):
        pass


def _conn():
    return _Conn()


''' + toplevel(cur("repurchase_rule.py"), "record_loss") + "\n\n\n" + toplevel(cur("repurchase_rule.py"), "blocked") + "\n"
    wtests = '''
import datetime
import solution as s


def test_expiry_is_31_days():
    s.ROWS.clear()
    s.record_loss("VOO", 50.0, datetime.date(2026, 1, 1))
    assert s.ROWS[0]["expiry_date"] == datetime.date(2026, 2, 1)


def test_window_covers_30_days_after_sale():
    s.ROWS.clear()
    today = datetime.date.today()
    s.record_loss("VXUS", 10.0, today - datetime.timedelta(days=30))
    assert "VXUS" in s.blocked()
    s.ROWS.clear()
    s.record_loss("VXUS", 10.0, today - datetime.timedelta(days=32))
    assert "VXUS" not in s.blocked()  # expired


def test_non_positive_loss_ignored():
    s.ROWS.clear()
    s.record_loss("VOO", 0.0)
    s.record_loss("VOO", None)
    assert s.ROWS == []
'''
    synth("code_syn_repurchase_rule_window", "repurchase_rule.record_loss", wmod,
          replace_once(wmod, "exp = d + datetime.timedelta(days=31)", "exp = d + datetime.timedelta(days=30)"), wtests,
          "Bug report: a ticker sold at a loss can be rebought on day 30 and still trigger a wash sale, because it "
          "drops out of blocked() one day early. The stored expiry is loss_date + 31 days (blocked while "
          "expiry_date >= today), covering the 30 days after the sale.", "record_loss(ticker, loss_amount, loss_date)",
          "repurchase_rule.py")

    tmod = "import pandas as pd\n\n\n" + toplevel(cur("timeframe_votes.py"), "_squeeze") + "\n"
    ttests = '''
import numpy as np
import pandas as pd
import solution as s


def test_multiindex_and_alignment():
    idx = pd.bdate_range("2026-11-02", periods=6)
    df = pd.DataFrame({("Close", "ZQAW"): [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]}, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    out = s._squeeze(df)
    assert len(out) == 6
    assert out.iloc[2] == 2.0
    assert list(out.index) == list(idx)


def test_plain_columns():
    out = s._squeeze(pd.DataFrame({"Close": [1.0, np.nan, 3.0]}))
    assert len(out) == 3 and out.iloc[1] == 1.0
'''
    synth("code_syn_squeeze_dropna", "timeframe_votes._squeeze", tmod,
          replace_once(tmod, "return c.ffill()", "return c.dropna()"), ttests,
          "Bug report: _squeeze drops NaN rows, which shortens the series and breaks iloc[-N] slope calculations that "
          "assume consecutive trading-day spacing. Gaps must be forward-filled so the index alignment is preserved.",
          "_squeeze(df, col='Close')", "timeframe_votes.py")

    csrc = cur("signal_inputs.py")
    cmod = "import numpy as np\nimport pandas as pd\n\n\n" + toplevel(csrc, "calc_volume_surge") + "\n\n\n" + \
        toplevel(csrc, "calc_beta") + "\n"
    ctests = '''
import numpy as np
import pandas as pd
import solution as s


def test_surge_excludes_today():
    assert s.calc_volume_surge(pd.Series([100.0] * 25 + [151.0])) is True
    assert s.calc_volume_surge(pd.Series([100.0] * 25 + [140.0])) is False


def test_beta():
    rng = np.random.default_rng(2)
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 200)))
    stock = pd.Series(50 * np.cumprod(1 + 2 * spy.pct_change().fillna(0)))
    assert abs(s.calc_beta(stock, spy) - 2.0) < 0.05
    assert abs(s.calc_beta(spy, spy) - 1.0) < 1e-6
'''
    synth("code_syn_volume_surge_includes_today", "signal_inputs.calc_volume_surge", cmod,
          replace_once(cmod, "avg_vol = volume.iloc[-lookback-1:-1].mean()", "avg_vol = volume.iloc[-lookback-1:].mean()"),
          ctests, "Bug report: calc_volume_surge compares today's volume with an average that INCLUDES today, which "
          "dilutes real surges. The baseline must be the prior lookback sessions only.",
          "calc_volume_surge(volume, lookback=20)", "signal_inputs.py")
    synth("code_syn_beta_ratio", "signal_inputs.calc_beta", cmod,
          replace_once(cmod, "cov[0,1] / cov[1,1]", "cov[1,1] / cov[0,1]"), ctests,
          "Bug report: calc_beta returns the reciprocal of beta (benchmark variance over covariance), so high-beta "
          "names look defensive.", "calc_beta(close, spy_close)", "signal_inputs.py")


def build():
    for f in (hist_rsi, hist_volume_bb, hist_sector_scale, hist_sector_keyerror, hist_gate_failclosed, hist_divergence,
              hist_bullish, hist_scanner, hist_news_key, hist_failed_agents, hist_circuit, hist_earnings, hist_tf_cache,
              synthetic_indicators, synthetic_decision, synthetic_ratchet, synthetic_rule_checks, synthetic_misc):
        f()
    for t in TASKS:
        t["tests"] = suite_for(t["id"])
        for k in ("buggy", "reference"):
            t[k] = t[k].replace('log.error("[MULTI_AGENT] %s — all agents failed', 'log.error("[MULTI_AGENT] all agents failed').replace(
                'log.warning("[MULTI_AGENT] %s — agents failed (excluded): %s", failed)',
                'log.warning("[MULTI_AGENT] agents failed (excluded): %s", failed)').replace(
                'log.warning("[MULTI_AGENT] %s — agents failed (excluded): %s", ticker, failed)',
                'log.warning("[MULTI_AGENT] agents failed (excluded): %s", failed)')
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids))
    sc = Scrubber()            # private names -> neutral text and synthetic tickers (refuses without the table)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for t in TASKS:
            fh.write(json.dumps(sc.task(t)) + "\n")
    print("wrote", len(TASKS), "coding tasks;", sum(t["origin"] == "history" for t in TASKS), "history")


if __name__ == "__main__":
    sys.exit(build())
