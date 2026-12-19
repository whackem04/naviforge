"""Task-set v5 out-of-process grading suites (probe + check) for all 58 coding tasks.

Every suite splits cleanly into:
  - probe: runs inside the sandboxed child process. Imports solution, invokes it on deterministic inputs,
    and returns plain JSON-serializable values. Contains NO expected outputs and NO assertions.
  - check: runs in the parent process (which never imports solution) on the json.loads()-parsed dict
    from the child. Uses only Python stdlib (math, json, datetime, allclose).
"""
from __future__ import annotations


def _s(probe: str, check: str) -> dict:
    return {"version": 5, "probe": probe.lstrip("\n"), "check": check.lstrip("\n")}


# Pure-stdlib indicator helpers embedded in check scripts that compare against Wilder/EMA/rolling references.
_STDLIB_EWM = """
def _ewm_alpha(vals, alpha, min_periods=1):
    out = []
    avg = None
    count = 0
    for x in vals:
        if math.isnan(x):
            out.append(float("nan"))
            continue
        count += 1
        avg = x if avg is None else (alpha * x + (1.0 - alpha) * avg)
        out.append(avg if count >= min_periods else float("nan"))
    return out
"""

_STDLIB_ROLLING = """
def _rolling_mean_std(vals, window):
    means, stds = [], []
    for i in range(len(vals)):
        if i + 1 < window:
            means.append(float("nan"))
            stds.append(float("nan"))
        else:
            w = vals[i + 1 - window:i + 1]
            m = sum(w) / window
            var = sum((x - m) ** 2 for x in w) / (window - 1)
            means.append(m)
            stds.append(math.sqrt(var))
    return means, stds
"""

# ── 35 unique suites mapped to their task IDs ────────────────────────────────────────────

SUITES: list[tuple[list[str], dict]] = [
    # 1. code_hist_rsi_momentum
    (["code_hist_rsi_momentum"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def _frame(closes):
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": pd.Series([1e6] * len(c))})


def _series(drift, seed):
    rng = np.random.default_rng(seed)
    return list(60 + np.cumsum(rng.normal(drift, 0.6, 80)))


def run():
    s._DF = _frame(_series(-0.1, 0))
    sweet = s.enrich_signals("TEST", {})
    s._DF = _frame(_series(-0.4, 3))
    over = s.enrich_signals("TEST", {})
    return {
        "sweet_rsi": sweet.get("rsi"),
        "over_rsi": over.get("rsi"),
        "sweet_score": sweet.get("math_score"),
        "over_score": over.get("math_score"),
        "sweet_keys": sorted(sweet.keys()),
    }
""",
        """
def check(res):
    assert 55 <= res["sweet_rsi"] <= 70, res["sweet_rsi"]
    assert res["over_rsi"] < 30, res["over_rsi"]
    assert res["sweet_score"] > res["over_score"], (res["sweet_score"], res["over_score"])
    keys = set(res["sweet_keys"])
    for k in ("math_score", "math_stop_loss", "math_take_profit", "math_risk_reward", "rsi"):
        assert k in keys, k
"""
    )),

    # 2. code_hist_volume_baseline
    (["code_hist_volume_baseline"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def _frame(closes, vols):
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": pd.Series(vols, dtype=float)})


def run():
    s._DF = _frame(list(np.linspace(50, 70, 80)), [1_000_000.0] * 79 + [3_000_000.0])
    r1 = s.enrich_signals("T", {})
    s._DF = _frame(list(np.linspace(50, 55, 80)), [1_000_000.0] * 79 + [5_000_000.0])
    r2 = s.enrich_signals("T", {})
    s._DF = _frame(list(np.linspace(50, 55, 80)), [1_000_000.0] * 80)
    r3 = s.enrich_signals("T", {})
    return {"surge": r1["volume_ratio"], "prior5": r2["volume_ratio"], "normal": r3["volume_ratio"]}
""",
        """
def check(res):
    assert res["surge"] >= 1.5, res["surge"]
    assert abs(res["prior5"] - 5.0) < 0.02, res["prior5"]
    assert abs(res["normal"] - 1.0) < 0.01, res["normal"]
"""
    )),

    # 3. code_hist_bb_squeeze_relative
    (["code_hist_bb_squeeze_relative"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def _frame(closes, vols):
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": pd.Series(vols, dtype=float)})


def run():
    closes_stable = [100 + 0.3 * np.sin(i / 3.0) + 0.02 * i for i in range(80)]
    s._DF = _frame(closes_stable, [1e6] * 80)
    stable = s.enrich_signals("T", {})["bb_squeeze"]

    rng = np.random.default_rng(1)
    closes_sq = list(100 + np.cumsum(rng.normal(0, 3.0, 60)))
    last = closes_sq[-1]
    closes_sq += [last + 0.05 * (i % 2) for i in range(20)]
    s._DF = _frame(closes_sq, [1e6] * 80)
    squeeze = s.enrich_signals("T", {})["bb_squeeze"]

    s._DF = _frame([100 + 0.1 * i for i in range(80)], [1e6] * 80)
    plain = s.enrich_signals("T", {})["bb_squeeze"]
    return {"stable": stable, "squeeze": squeeze, "plain": plain}
""",
        """
def check(res):
    assert res["stable"] is False, res["stable"]
    assert res["squeeze"] is True, res["squeeze"]
    assert type(res["plain"]) is bool, type(res["plain"])
"""
    )),

    # 4. code_hist_sector_scale
    (["code_hist_sector_scale"], _s(
        """
import solution as s


def _setup(regs):
    keys = list(s.ETF_WEIGHTS)
    s.clear_cache()
    s._REGIMES.clear()
    s._REGIMES.update(dict(zip(keys, regs)))
    return s.get_sector_regime()


def run():
    return {
        "weights": [float(v) for v in s.ETF_WEIGHTS.values()],
        "bull": _setup(["BULL"] * 4),
        "s_bear": _setup(["STRONG_BEAR"] * 4),
        "neutral": _setup(["NEUTRAL"] * 4),
        "mixed": _setup(["BULL", "BEAR", "NEUTRAL", "STRONG_BEAR"]),
        "mostly_bear": _setup(["BEAR", "BEAR", "STRONG_BEAR", "NEUTRAL"]),
    }
""",
        """
def check(res):
    b = res["bull"]
    assert b["regime"] == "BULL" and b["kelly_multiplier"] == 1.0 and b["should_block"] is False
    sb = res["s_bear"]
    assert sb["regime"] == "STRONG_BEAR" and sb["should_block"] is True
    n = res["neutral"]
    assert n["regime"] == "NEUTRAL" and abs(n["composite_rank"] - 2.0) < 1e-9
    w = [0.30, 0.30, 0.20, 0.20]
    assert len(res["weights"]) == 4 and allclose(res["weights"], w, atol=1e-9)
    exp = sum(a * b for a, b in zip([3, 1, 2, 0], w)) / sum(w)
    assert abs(res["mixed"]["composite_rank"] - exp) < 0.011
    assert res["mostly_bear"]["regime"] in ("BEAR", "STRONG_BEAR")
"""
    )),

    # 5. code_hist_sector_keyerror
    (["code_hist_sector_keyerror"], _s(
        """
import solution as s


def _setup(regs):
    s.clear_cache()
    s._REGIMES.clear()
    s._REGIMES.update(regs)


def run():
    _setup({"SOXX": "BULL"})
    semis = s.get_sector_regime("semis")
    _setup({"XLV": "BEAR", "SPY": "NEUTRAL", "QQQ": "NEUTRAL"})
    hc = s.get_sector_regime("healthcare")
    default = s.get_sector_regime()
    _setup({"ZQAK": "STRONG_BEAR", "IGV": "BEAR"})
    cloud = s.get_sector_regime("cloud")
    return {"semis": semis, "hc": hc, "default": default, "cloud": cloud}
""",
        """
def check(res):
    assert res["semis"]["regime"] == "BULL" and res["semis"]["soxx_regime"] == "BULL"
    assert res["hc"]["regime"] == "BEAR"
    assert res["default"]["regime"] == "NEUTRAL"
    assert res["cloud"]["regime"] in ("BEAR", "STRONG_BEAR")
"""
    )),

    # 6. code_hist_bear_review_fail_closed
    (["code_hist_bear_review_fail_closed"], _s(
        """
import solution as s


class _Resp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def run():
    if hasattr(s, "ALLOW_DEGRADED"):
        s.ALLOW_DEGRADED = False
    s.requests.handler = lambda *a, **k: _Resp("not json at all")
    parse_err = s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"]

    def _boom(*a, **k):
        raise s.RequestException("down")
    s.requests.handler = _boom
    unreach = s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"]

    s.requests.handler = lambda *a, **k: _Resp('{"bear_score": 40}')
    clear_ok = s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"]

    s.requests.handler = lambda *a, **k: _Resp('<think>x</think>{"bear_score": 75}')
    block_ok = s.run_bear_review({"symbol": "ZQAW"}, "bull", 80)["cleared"]
    return {"parse_err": parse_err, "unreach": unreach, "clear_ok": clear_ok, "block_ok": block_ok}
""",
        """
def check(res):
    assert res["parse_err"] is False
    assert res["unreach"] is False
    assert res["clear_ok"] is True
    assert res["block_ok"] is False
"""
    )),

    # 7. code_hist_divergence_dead_check
    (["code_hist_divergence_dead_check"], _s(
        """
import solution as s


def run():
    return {
        "div": list(s._validate_llm_decision({"direction": "LONG", "final_score": 85, "confidence": 80},
                                             {"_composite_score": 60.0})),
        "close": list(s._validate_llm_decision({"direction": "LONG", "final_score": 70, "confidence": 80},
                                               {"_composite_score": 62.0})),
        "short": list(s._validate_llm_decision({"direction": "SHORT", "final_score": 70, "confidence": 80}, {})),
        "incomp": list(s._validate_llm_decision({"direction": "LONG", "confidence": 80}, {})),
        "no_enr": list(s._validate_llm_decision({"final_score": 70, "confidence": 80}, None)),
    }
""",
        """
def check(res):
    assert res["div"][0] is False and res["div"][1] == "llm_score_diverges_from_agents"
    assert res["close"][0] is True
    assert res["short"][0] is False
    assert res["incomp"][1] == "llm_response_incomplete"
    assert res["no_enr"][0] is True
"""
    )),

    # 8. code_hist_stage1_bullish_flag
    (["code_hist_stage1_bullish_flag"], _s(
        """
import solution as s


def run():
    s._ENRICHED = {"math_score": 30.0}
    r1 = s.agentic_analysis({"ticker": "ZQAW"})
    s._ENRICHED = {"math_score": None}
    r2 = s.agentic_analysis({"ticker": "ZQAW"})
    s._ENRICHED = {"math_score": 70.0}
    s._STAGE1 = {s._ERR: "timeout"}
    r3 = s.agentic_analysis({"ticker": "ZQAW"})
    return {
        "r1_verdict": r1.get("final_verdict"),
        "r1_bull": r1.get("stage1_bullish"),
        "r2_bull": r2.get("stage1_bullish"),
        "r3_verdict": r3.get("final_verdict"),
        "r3_bull": r3.get("stage1_bullish"),
    }
""",
        """
def check(res):
    assert res["r1_verdict"] == "WAIT" and res["r1_bull"] is False
    assert res["r2_bull"] is False
    assert res["r3_verdict"] == "WAIT" and res["r3_bull"] is False
"""
    )),

    # 9. code_hist_scanner_batch_chunk
    (["code_hist_scanner_batch_chunk"], _s(
        """
import solution as s


def run():
    s._Req.calls = []
    results, executes = s.scan_batch()
    return {
        "scanned": sorted(r["ticker"] for r in results),
        "executes": sorted(r["ticker"] for r in executes),
        "call_lens": [len(c) for c in s._Req.calls],
    }
""",
        """
def check(res):
    exp_u = sorted(["ZQBC", "ZQAT", "ZQAD", "ZQBB", "ZQAU", "ZQBF", "ZQBA", "ZQAG", "ZQAQ", "ZQBG"])
    assert res["scanned"] == exp_u
    assert res["executes"] == ["ZQAQ", "ZQBA"]
    assert res["call_lens"] and all(n <= 5 for n in res["call_lens"])
"""
    )),

    # 10. code_hist_news_field_key
    (["code_hist_news_field_key"], _s(
        """
import solution as s


def run():
    sig1 = {"news_sentiment": {"headlines": ["ZQAW beats", "HBM demand up"]}, "technical": {}}
    sig2 = {"technical": {}}
    sig3 = {"news": ["wrong place"], "news_sentiment": {"headlines": ["right"]}, "technical": {}}
    return {
        "r1": s._enrich_signals("ZQAW", sig1, 70, "bull")["news_headlines"],
        "r2": s._enrich_signals("ZQAW", sig2, 70, "bull")["news_headlines"],
        "r3": s._enrich_signals("ZQAW", sig3, 70, "bull")["news_headlines"],
    }
""",
        """
def check(res):
    assert res["r1"] == ["ZQAW beats", "HBM demand up"]
    assert res["r2"] == []
    assert res["r3"] == ["right"]
"""
    )),

    # 11. code_hist_failed_agents_composite
    (["code_hist_failed_agents_composite"], _s(
        """
import solution as s


def run():
    ok = {"_ok": True}
    r_all = {"momentum": {"score": 80, **ok}, "sentiment": {"score": 60, **ok},
             "mean_reversion": {"score": 40, **ok}, "macro_regime": {"score": 50, **ok}}
    r_part = {"momentum": {"score": 90, **ok}, "sentiment": {"score": 50, "_ok": False},
              "mean_reversion": {"score": 80, **ok}, "macro_regime": {"score": 70, **ok}}
    r_fail = {n: {"score": 50, "_ok": False} for n in s.AGENT_WEIGHTS}
    all_failed_raised = False
    all_failed_out = None
    try:
        all_failed_out = s.composite_score(r_fail)
    except Exception:
        all_failed_raised = True
    return {
        "all_ok": s.composite_score(r_all)["composite"],
        "part_ok": s.composite_score(r_part)["composite"],
        "all_failed_raised": all_failed_raised,
        "all_failed_out": all_failed_out,
    }
""",
        """
def check(res):
    w = {"momentum": 0.30, "sentiment": 0.25, "mean_reversion": 0.20, "macro_regime": 0.25}
    s_all = {"momentum": 80, "sentiment": 60, "mean_reversion": 40, "macro_regime": 50}
    exp_all = sum(s_all[n] * w[n] for n in w) / sum(w.values())
    assert abs(res["all_ok"] - exp_all) < 1e-6
    s_part = {"momentum": 90, "mean_reversion": 80, "macro_regime": 70}
    exp_part = sum(s_part[n] * w[n] for n in s_part) / sum(w[n] for n in s_part)
    assert abs(res["part_ok"] - exp_part) < 1e-6
    assert not res["all_failed_raised"], "composite_score raised when every agent failed (the bug report asks for an error dict)"
    out = res["all_failed_out"]
    assert isinstance(out, dict) and out.get("error") == "all_agents_failed", out
"""
    )),

    # 12. code_hist_circuit_weighting
    (["code_hist_circuit_weighting"], _s(
        """
import solution as s


def _row(pct, size, age=0.5):
    return {"outcome_pct": pct, "position_size_pct": size, "age_days": age, "was_correct": pct > 0,
            "final_verdict": "EXECUTE", "traded": True}


def run():
    return {
        "small": s._circuit_breakers(s.FakeConn([_row(-8.0, 0.5)]))["halted"],
        "full": s._circuit_breakers(s.FakeConn([_row(-70.0, 5.0)]))["halted"],
        "null_sz": s._circuit_breakers(s.FakeConn([_row(-50.0, None), _row(-1.0, 1.0)]))["halted"],
        "weekly": s._circuit_breakers(s.FakeConn([_row(-80.0, 4.0, age=3), _row(-80.0, 4.0, age=4)]))["halted"],
    }
""",
        """
def check(res):
    assert res["small"] is False
    assert res["full"] is True
    assert res["null_sz"] is False
    assert res["weekly"] is True
"""
    )),

    # 13. code_hist_earnings_fail_closed
    (["code_hist_earnings_fail_closed"], _s(
        """
from datetime import date, timedelta
import solution as s


def _reset():
    s._earnings_cache.clear()
    s._Ticker.fail = False
    s._Ticker.calendar_value = None


def run():
    _reset()
    s._Ticker.fail = True
    b_fail = s._earnings_blackout("ZQAW")["blocked"]
    s._Ticker.fail = False
    s._Ticker.calendar_value = {"Earnings Date": [date.today() + timedelta(days=1)]}
    b_after_fail = s._earnings_blackout("ZQAW")["blocked"]

    _reset()
    s._Ticker.calendar_value = {"Earnings Date": [date.today() + timedelta(days=2)]}
    b_in = s._earnings_blackout("ZQAA")["blocked"]
    _reset()
    s._Ticker.calendar_value = {"Earnings Date": [date.today() + timedelta(days=10)]}
    b_out = s._earnings_blackout("ZQAA")["blocked"]

    _reset()
    s._Ticker.calendar_value = {}
    b_none = s._earnings_blackout("ZQAZ")["blocked"]
    return {"b_fail": b_fail, "b_after_fail": b_after_fail, "b_in": b_in, "b_out": b_out, "b_none": b_none}
""",
        """
def check(res):
    assert res["b_fail"] is True
    assert res["b_after_fail"] is True
    assert res["b_in"] is True
    assert res["b_out"] is False
    assert res["b_none"] is False
"""
    )),

    # 14. code_hist_tf_cache_failed
    (["code_hist_tf_cache_failed"], _s(
        """
import solution as s


def run():
    s._tf_cache.clear()
    s._DAILY = {"bias": "NEUTRAL", "ok": False}
    s._WEEKLY = {"bias": "NEUTRAL", "ok": False}
    s.check_consensus("ZQAW")
    cached_after_fail = "ZQAW" in s._tf_cache
    s._DAILY = {"bias": "LONG", "ok": True}
    s._WEEKLY = {"bias": "LONG", "ok": True}
    r_recover = s.check_consensus("ZQAW")

    s._tf_cache.clear()
    s._DAILY = {"bias": "LONG", "ok": True}
    s._WEEKLY = {"bias": "NEUTRAL", "ok": True}
    s.check_consensus("ZQAA")
    s._DAILY = {"bias": "SHORT", "ok": True}
    r_cached = s.check_consensus("ZQAA")

    s._tf_cache.clear()
    s._DAILY = {"bias": "NEUTRAL", "ok": False}
    s._WEEKLY = {"bias": "LONG", "ok": True}
    r_data_ok = s.check_consensus("X")["data_ok"]
    return {
        "cached_after_fail": cached_after_fail,
        "recover_bias": r_recover["daily_bias"],
        "recover_mult": r_recover["kelly_multiplier"],
        "cached_bias": r_cached["daily_bias"],
        "data_ok": r_data_ok,
    }
""",
        """
def check(res):
    assert res["cached_after_fail"] is False
    assert res["recover_bias"] == "LONG" and res["recover_mult"] == 1.0
    assert res["cached_bias"] == "LONG"
    assert res["data_ok"] is False
"""
    )),

    # 15. code_syn_rsi_wilder_alpha, code_syn_rsi_loss_sign
    (["code_syn_rsi_wilder_alpha", "code_syn_rsi_loss_sign"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def run():
    rng = np.random.default_rng(3)
    closes = [float(x) for x in (100 + np.cumsum(rng.normal(0, 1, 80)))]
    got = [float(x) for x in s.calc_rsi(pd.Series(closes)).values]
    rng2 = np.random.default_rng(4)
    up = pd.Series(10 + np.cumsum(rng2.normal(1.0, 0.8, 40)))
    up_last = float(s.calc_rsi(up).iloc[-1])
    return {"closes": closes, "got": got, "up_last": up_last}
""",
        _STDLIB_EWM + """
def check(res):
    c = res["closes"]
    d = [float("nan")] + [c[i] - c[i - 1] for i in range(1, len(c))]
    gains = [float("nan") if math.isnan(x) else max(x, 0.0) for x in d]
    losses = [float("nan") if math.isnan(x) else max(-x, 0.0) for x in d]
    ag = _ewm_alpha(gains, 1.0 / 14, min_periods=14)
    al = _ewm_alpha(losses, 1.0 / 14, min_periods=14)
    exp = [float("nan") if (math.isnan(g) or math.isnan(l)) else (100.0 - 100.0 / (1.0 + g / l))
           for g, l in zip(ag, al)]
    assert allclose(res["got"], exp, equal_nan=True, atol=1e-9)
    assert res["up_last"] > 80
"""
    )),

    # 16. code_syn_macd_hist_sign, code_syn_macd_swapped_spans
    (["code_syn_macd_hist_sign", "code_syn_macd_swapped_spans"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def run():
    rng = np.random.default_rng(5)
    c = [float(x) for x in (100 + np.cumsum(rng.normal(0.2, 1, 90)))]
    m, sig, h = s.calc_macd(pd.Series(c))
    m2, _, _ = s.calc_macd(pd.Series(np.linspace(10, 50, 60)))
    return {
        "c": c,
        "m": [float(x) for x in m.values],
        "sig": [float(x) for x in sig.values],
        "h": [float(x) for x in h.values],
        "trend_last": float(m2.iloc[-1]),
    }
""",
        _STDLIB_EWM + """
def check(res):
    c = res["c"]
    ef = _ewm_alpha(c, 2.0 / 13.0)
    es = _ewm_alpha(c, 2.0 / 27.0)
    em = [a - b for a, b in zip(ef, es)]
    esig = _ewm_alpha(em, 2.0 / 10.0)
    eh = [a - b for a, b in zip(em, esig)]
    assert allclose(res["m"], em)
    assert allclose(res["sig"], esig)
    assert allclose(res["h"], eh)
    assert res["trend_last"] > 0
"""
    )),

    # 17. code_syn_atr_ignores_gaps
    (["code_syn_atr_ignores_gaps"], _s(
        """
import pandas as pd
import solution as s


def run():
    close = pd.Series([100.0] * 20 + [110.0] * 20)
    high, low = close + 0.5, close - 0.5
    gap_atr = [float(x) for x in s.calc_atr(high, low, close).values]
    flat = pd.Series([100.0] * 40)
    plain_last = float(s.calc_atr(flat + 1, flat - 1, flat).iloc[-1])
    return {"gap_atr": gap_atr, "plain_last": plain_last}
""",
        _STDLIB_EWM + """
def check(res):
    close = [100.0] * 20 + [110.0] * 20
    tr = []
    for i, c in enumerate(close):
        h, l = c + 0.5, c - 0.5
        if i == 0:
            tr.append(h - l)
        else:
            p = close[i - 1]
            tr.append(max(h - l, abs(h - p), abs(l - p)))
    exp = _ewm_alpha(tr, 1.0 / 14, min_periods=14)
    assert allclose(res["gap_atr"], exp, equal_nan=True)
    assert abs(res["plain_last"] - 2.0) < 1e-9
"""
    )),

    # 18. code_syn_obv_sign
    (["code_syn_obv_sign"], _s(
        """
import pandas as pd
import solution as s


def run():
    o = s.calc_obv(pd.Series([10.0, 11.0, 10.5, 10.5, 12.0]), pd.Series([100.0, 200.0, 300.0, 400.0, 500.0]))
    down = s.calc_obv(pd.Series([10.0 - i for i in range(10)]), pd.Series([100.0] * 10))
    return {"obv": [float(x) for x in o.values], "down_last": float(down.iloc[-1])}
""",
        """
def check(res):
    assert res["obv"] == [0.0, 200.0, -100.0, -100.0, 400.0]
    assert res["down_last"] < 0
"""
    )),

    # 19. code_syn_roc_denominator
    (["code_syn_roc_denominator"], _s(
        """
import pandas as pd
import solution as s


def run():
    return {
        "r1": float(s.calc_roc(pd.Series([100.0] * 10 + [110.0]), 10).iloc[-1]),
        "r2": float(s.calc_roc(pd.Series([50.0] * 10 + [45.0]), 10).iloc[-1]),
        "r3": float(s.calc_roc(pd.Series([20.0 + i for i in range(15)]), 10).iloc[-1]),
    }
""",
        """
def check(res):
    assert abs(res["r1"] - 10.0) < 1e-9
    assert abs(res["r2"] + 10.0) < 1e-9
    assert abs(res["r3"] - (34.0 / 24.0 - 1) * 100) < 1e-9
"""
    )),

    # 20. code_syn_bollinger_band_width
    (["code_syn_bollinger_band_width"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def run():
    rng = np.random.default_rng(7)
    c = [float(x) for x in (100 + np.cumsum(rng.normal(0, 1, 60)))]
    bw, pctb = s.calc_bollinger(pd.Series(c))
    return {
        "c": c,
        "bw": [float(x) for x in bw.dropna().values],
        "pctb": [float(x) for x in pctb.dropna().values],
    }
""",
        _STDLIB_ROLLING + """
def check(res):
    c = res["c"]
    means, stds = _rolling_mean_std(c, 20)
    exp_pctb = [(x - (m - 2 * sd)) / (4 * sd) for x, m, sd in zip(c, means, stds) if not math.isnan(m)]
    exp_bw = [4 * sd / m * 100 for m, sd in zip(means, stds) if not math.isnan(m)]
    assert allclose(res["pctb"], exp_pctb)
    assert allclose(res["bw"], exp_bw)
"""
    )),

    # 21. code_syn_adx_dm_conditions, code_syn_adx_minus_dm_shift
    (["code_syn_adx_dm_conditions", "code_syn_adx_minus_dm_shift"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def _frame(seed, drift):
    rng = np.random.default_rng(seed)
    c = pd.Series(100 + np.cumsum(rng.normal(drift, 1, 90)))
    h = c + rng.uniform(0.2, 1.0, 90)
    l = c - rng.uniform(0.2, 1.0, 90)
    return h, l, c


def run():
    cases = []
    for seed, drift in ((11, 0.3), (12, -0.3), (13, 0.0)):
        h, l, c = _frame(seed, drift)
        a, p, m = s.calc_adx(h, l, c)
        cases.append({
            "h": [float(x) for x in h.values],
            "l": [float(x) for x in l.values],
            "c": [float(x) for x in c.values],
            "a": [float(x) for x in a.values],
            "p": [float(x) for x in p.values],
            "m": [float(x) for x in m.values],
        })
    return {"cases": cases}
""",
        _STDLIB_EWM + """
def check(res):
    period = 14
    for case in res["cases"]:
        h, l, c = case["h"], case["l"], case["c"]
        n = len(c)
        tr = [h[0] - l[0]]
        pdm = [0.0]
        mdm = [0.0]
        for i in range(1, n):
            tr.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
            up = h[i] - h[i - 1]
            dn = l[i - 1] - l[i]
            pdm.append(up if (up > dn and up > 0) else 0.0)
            mdm.append(dn if (dn > up and dn > 0) else 0.0)
        atr = _ewm_alpha(tr, 1.0 / period, min_periods=period)
        sp = _ewm_alpha(pdm, 1.0 / period, min_periods=period)
        sm = _ewm_alpha(mdm, 1.0 / period, min_periods=period)
        pdi = [float("nan") if math.isnan(a) else 100.0 * p / a for p, a in zip(sp, atr)]
        mdi = [float("nan") if math.isnan(a) else 100.0 * m / a for m, a in zip(sm, atr)]
        dx = []
        for p, m in zip(pdi, mdi):
            if math.isnan(p) or math.isnan(m) or (p + m) == 0:
                dx.append(float("nan"))
            else:
                dx.append(100.0 * abs(p - m) / (p + m))
        adx = _ewm_alpha(dx, 1.0 / period, min_periods=period)
        assert allclose(case["a"], adx, equal_nan=True)
        assert allclose(case["p"], pdi, equal_nan=True)
        assert allclose(case["m"], mdi, equal_nan=True)
"""
    )),

    # 22. code_syn_kelly_tier_boundary
    (["code_syn_kelly_tier_boundary"], _s(
        """
import solution as s


def run():
    return {str(c): s._kelly_fraction(c) for c in (95, 80, 79, 72, 71, 60, 59, 0)}
""",
        """
def check(res):
    exp = {"95": 0.60, "80": 0.60, "79": 0.40, "72": 0.40, "71": 0.20, "60": 0.20, "59": 0.0, "0": 0.0}
    for k, f in exp.items():
        assert res[k] == f, (k, res[k])
"""
    )),

    # 23. code_syn_kelly_raw_formula, code_syn_kelly_raw_q
    (["code_syn_kelly_raw_formula", "code_syn_kelly_raw_q"], _s(
        """
import solution as s


def run():
    return {
        "k1": s._kelly_raw(0.6, 1.8, 1.0),
        "k2": s._kelly_raw(0.55, 1.0, 1.0),
        "k3": s._kelly_raw(0.5, 3.0, 1.0),
        "neg": s._kelly_raw(0.3, 1.0, 1.0),
        "clamp": s._kelly_raw(1.0, 5.0, 0.1),
        "z_win": s._kelly_raw(0.6, 0.0, 1.0),
        "z_loss": s._kelly_raw(0.6, 1.0, 0.0),
    }
""",
        """
def check(res):
    assert abs(res["k1"] - (1.8 * 0.6 - 0.4) / 1.8) < 1e-9
    assert abs(res["k2"] - 0.10) < 1e-9
    assert abs(res["k3"] - (1.5 - 0.5) / 3.0) < 1e-9
    assert res["neg"] == 0.0
    assert res["clamp"] <= 0.99
    assert res["z_win"] == 0.0
    assert res["z_loss"] == 0.0
"""
    )),

    # 24. code_syn_position_cap_removed, multiplier_clamp, timeframe_multiplier_clamp, confidence_rounding
    (["code_syn_position_cap_removed", "code_syn_multiplier_clamp",
      "code_syn_timeframe_multiplier_clamp", "code_syn_confidence_rounding"], _s(
        """
import solution as s


def _reset():
    s.CB = {"halted": False, "daily_pnl": 0.0, "weekly_pnl": 0.0}
    s.EB = {"blocked": False, "earnings_date": None, "days_away": None}
    s.STATS = {"win_rate": 0.60, "avg_win": 1.80, "avg_loss": 1.00, "trade_count": 0, "source": "defaults"}


def run():
    _reset()
    cap = s.compute_position_size(95, "ZQAW", 10000.0, None, 1.5, 1.5)
    _reset()
    ma = s.compute_position_size(75, "ZQAW", 100000.0, None, 10.0, 1.0)
    mb = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.5, 1.0)
    mc = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.0, 9.0)
    md = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.0, 1.5)
    mn = s.compute_position_size(75, "ZQAW", 100000.0, None, 1.0, -3.0)
    ms = s.compute_position_size(75, "ZQAW", 100000.0, None, -2.0, 1.0)
    _reset()
    low = s.compute_position_size(55, "ZQAW", 10000.0, None)
    _reset()
    r796 = s.compute_position_size(79.6, "ZQAW", 10000.0, None)
    r716 = s.compute_position_size(71.6, "ZQAW", 10000.0, None)
    _reset()
    s.CB["halted"] = True
    cb_blk = s.compute_position_size(95, "ZQAW", 10000.0, None)
    _reset()
    s.EB["blocked"] = True
    eb_blk = s.compute_position_size(95, "ZQAW", 10000.0, None)
    _reset()
    zero_acc = s.compute_position_size(95, "ZQAW", 0.0, None)
    return {
        "cap": cap, "ma": ma, "mb": mb, "mc": mc, "md": md, "mn": mn, "ms": ms,
        "low_exec": low["execute"], "f796": r796["kelly_fraction"], "f716": r716["kelly_fraction"],
        "cb_exec": cb_blk["execute"], "eb_exec": eb_blk["execute"], "zero_exec": zero_acc["execute"],
    }
""",
        """
def check(res):
    r = res["cap"]
    assert r["execute"] is True
    assert r["position_pct"] <= 4.0 + 1e-9
    assert abs(r["position_usd"] - r["position_pct"] / 100 * 10000.0) < 0.01
    assert res["ma"]["sector_mult"] == 1.5 and abs(res["ma"]["final_multiplier"] - res["mb"]["final_multiplier"]) < 1e-9
    assert res["mc"]["timeframe_mult"] == 1.5 and abs(res["mc"]["final_multiplier"] - res["md"]["final_multiplier"]) < 1e-9
    assert res["mn"]["timeframe_mult"] == 0.0
    assert res["ms"]["sector_mult"] == 0.0
    assert res["low_exec"] is False
    assert res["f796"] == 0.60 and res["f716"] == 0.40
    assert res["cb_exec"] is False and res["eb_exec"] is False and res["zero_exec"] is False
"""
    )),

    # 25. code_syn_trail_stop_compare, ratchet_floor_down, ratchet_high_water, max_hold_winners, ratchet_level_index
    (["code_syn_trail_stop_compare", "code_syn_ratchet_floor_down", "code_syn_ratchet_high_water",
      "code_syn_max_hold_winners", "code_syn_ratchet_level_index"], _s(
        """
from datetime import datetime, timedelta, timezone
import solution as s


def _mgr(entry=100.0, opened_days_ago=1, level=0, floor=None, hw=None):
    opened = (datetime.now(timezone.utc) - timedelta(days=opened_days_ago)).isoformat()
    st = s.RatchetState(ticker="ZQAW", entry_price=entry, stop_floor=floor if floor is not None else entry * 0.92,
                        ratchet_level=level, high_water=hw if hw is not None else entry, opened_at=opened)
    return s.RatchetManager({"ZQAW": st}), st


def run():
    m, _ = _mgr()
    s91 = m.update("ZQAW", 91.0)
    m, _ = _mgr()
    s92 = m.update("ZQAW", 92.0)
    m, _ = _mgr()
    s95 = m.update("ZQAW", 95.0)

    m, _ = _mgr()
    l1 = m.update("ZQAW", 111.0)
    l2 = m.update("ZQAW", 104.0)

    m, st = _mgr()
    m.update("ZQAW", 125.0)
    f_before = st.stop_floor
    m.update("ZQAW", 116.0)
    f_after = st.stop_floor

    m, st = _mgr()
    m.update("ZQAW", 107.0)
    m.update("ZQAW", 103.0)
    hw_val = st.high_water

    m, _ = _mgr(opened_days_ago=60)
    mh_lose = m.update("ZQAW", 99.0)
    m, _ = _mgr(opened_days_ago=60)
    mh_win = m.update("ZQAW", 112.0)

    m, _ = _mgr()
    bad_px = m.update("ZQAW", 0.0)
    return {
        "s91": s91, "s92": s92, "s95": s95, "l1": l1, "l2": l2,
        "f_before": f_before, "f_after": f_after, "hw_val": hw_val,
        "mh_lose": mh_lose, "mh_win": mh_win, "bad_px": bad_px,
    }
""",
        """
def check(res):
    assert res["s91"]["stopped"] is True and res["s91"]["exit_type"] == "hard_stop"
    assert res["s92"]["stopped"] is True
    assert res["s95"]["stopped"] is False
    assert res["l1"]["ratchet_level"] >= 2 and abs(res["l1"]["stop_floor"] - 105.0) < 1e-6
    assert res["l2"]["stopped"] is True and res["l2"]["exit_type"] == "ratchet_floor"
    assert res["f_after"] >= res["f_before"]
    assert abs(res["hw_val"] - 107.0) < 1e-9
    assert res["mh_lose"]["stopped"] is True and res["mh_lose"]["exit_type"] == "max_hold_days"
    assert not (res["mh_win"]["stopped"] and res["mh_win"]["exit_type"] == "max_hold_days")
    assert res["bad_px"]["stopped"] is False
"""
    )),

    # 26. code_syn_rc_* (7 tasks)
    (["code_syn_rc_earnings_boundary", "code_syn_rc_liquidity_fail_open", "code_syn_rc_sector_pending",
      "code_syn_rc_regime_unknown_bump", "code_syn_rc_vix_bump", "code_syn_rc_position_cap",
      "code_syn_rc_verdict_required"], _s(
        """
from datetime import date, timedelta
import pandas as pd
import solution as s

AS_OF = date(2026, 12, 1)


def _prices(n=60, px=100.0, vol=1e6, rng=2.0):
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=n)
    return pd.DataFrame({"Open": px, "High": px + rng / 2, "Low": px - rng / 2, "Close": px, "Volume": vol}, index=idx)


def _spy(above=True):
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=220)
    vals = [100.0] * 220
    vals[-1] = 110.0 if above else 90.0
    return pd.DataFrame({"Close": vals}, index=idx)


def _ev(**kw):
    args = dict(ticker="ZQAW", stage1={"composite_score": 80, "confidence": 80, "final_verdict": "EXECUTE"},
                sector="semis", account_usd=10000.0, held_sectors=[], batch_sectors=[], vix=18.0, as_of=AS_OF,
                price_df=_prices(), spy_df=_spy(), earnings=[AS_OF + timedelta(days=40)])
    args.update(kw)
    r = s.evaluate(**args)
    return {"execute": r["execute"], "final_verdict": r["final_verdict"],
            "blocked_by": list(r["blocked_by"]), "effective_threshold": r["effective_threshold"]}


def run():
    base = {"composite_score": 67, "confidence": 80, "final_verdict": "EXECUTE"}
    c = s.check_atr_stop(_prices(rng=2.0), 10000.0, s.load_config())
    return {
        "clean": _ev(),
        "earn14": _ev(earnings=[AS_OF + timedelta(days=14)]),
        "earn15": _ev(earnings=[AS_OF + timedelta(days=15)]),
        "liq_low": _ev(price_df=_prices(vol=1000.0)),
        "liq_none": _ev(price_df=None),
        "sec_held": _ev(held_sectors=["semis"]),
        "sec_batch": _ev(batch_sectors=["semis"]),
        "sec_none": _ev(held_sectors=None),
        "sec_etf": _ev(sector="etf", held_sectors=["etf"]),
        "thr_ok": _ev(stage1=base),
        "thr_vix": _ev(stage1=base, vix=27.0),
        "thr_spy_dn": _ev(stage1=base, spy_df=_spy(above=False)),
        "thr_spy_none": _ev(stage1=base, spy_df=None),
        "thr_wait": _ev(stage1={**base, "final_verdict": "WAIT"}),
        "atr_wide": _ev(price_df=_prices(rng=20.0)),
        "atr_stop_pct": c["stop_pct"],
        "atr_pos_usd": c["position_usd"],
    }
""",
        """
def check(res):
    assert res["clean"]["execute"] is True and res["clean"]["final_verdict"] == "EXECUTE"
    assert res["earn14"]["execute"] is False and "earnings" in res["earn14"]["blocked_by"]
    assert res["earn15"]["execute"] is True
    assert "liquidity" in res["liq_low"]["blocked_by"]
    assert "liquidity" in res["liq_none"]["blocked_by"]
    assert "sector" in res["sec_held"]["blocked_by"]
    assert "sector" in res["sec_batch"]["blocked_by"]
    assert "sector" in res["sec_none"]["blocked_by"]
    assert "sector" not in res["sec_etf"]["blocked_by"]
    assert res["thr_ok"]["execute"] is True
    assert res["thr_vix"]["execute"] is False
    assert res["thr_spy_dn"]["execute"] is False
    assert res["thr_spy_none"]["effective_threshold"] == 70
    assert res["thr_wait"]["execute"] is False
    assert "atr_stop" in res["atr_wide"]["blocked_by"]
    assert abs(res["atr_stop_pct"] - 4.0) < 0.01
    assert abs(res["atr_pos_usd"] - 2000.0) < 0.01
"""
    )),

    # 27. code_syn_hardfilter_* (4 tasks)
    (["code_syn_hardfilter_rsi_boundary", "code_syn_vix_toplevel",
      "code_syn_rsi_precedence", "code_syn_liquidity_verdict"], _s(
        """
import solution as s


def run():
    return {
        "rsi78": s._stage1_hard_filters({"rsi": 78.0}),
        "rsi781": s._stage1_hard_filters({"rsi": 78.1}),
        "vix39": s._stage1_hard_filters({"macro": {"vix": 39}}),
        "vix38": s._stage1_hard_filters({"macro": {"vix": 38}}),
        "prec_top": s._s1_rsi({"rsi": 82, "technical": {"rsi": 50}}),
        "prec_sub": s._s1_rsi({"technical": {"rsi": 61}}),
        "liq_only": s._apply_stage1_hard_filters({"safety": {"liquidity_ok": False}},
                                                 {"final_verdict": "EXECUTE", "composite_score": 80}),
        "liq_rsi": s._apply_stage1_hard_filters({"rsi": 85, "safety": {"liquidity_ok": False}},
                                                {"final_verdict": "EXECUTE", "composite_score": 80}),
        "pc": s._stage1_hard_filters({"options_flow": {"put_call_ratio": 2.5}}),
        "beta": s._stage1_hard_filters({"technical": {"beta": 3.7}}),
        "upside": s._stage1_hard_filters({"analyst": {"upside_pct": -31}}),
        "earn": s._stage1_hard_filters({"safety": {"earnings_days": 3}}),
        "clean": s._stage1_hard_filters({"rsi": 55}),
    }
""",
        """
def check(res):
    assert "RSI>78" not in res["rsi78"]
    assert "RSI>78" in res["rsi781"]
    assert "VIX>38" in res["vix39"]
    assert "VIX>38" not in res["vix38"]
    assert res["prec_top"] == 82 and res["prec_sub"] == 61
    assert res["liq_only"]["final_verdict"] == "WAIT" and res["liq_only"]["composite_score"] == 0
    assert res["liq_rsi"]["final_verdict"] == "AVOID"
    assert "put_call>2.2" in res["pc"]
    assert "beta>3.5" in res["beta"]
    assert "upside<-30" in res["upside"]
    assert "earnings_days<=3" in res["earn"]
    assert res["clean"] == []
"""
    )),

    # 28. code_syn_extract_json_think, code_syn_strip_think_multiline
    (["code_syn_extract_json_think", "code_syn_strip_think_multiline"], _s(
        """
import solution as s

F = chr(96) * 3


def run():
    return {
        "think": s._extract_json('<think>hmm {not json}</think>{"bear_score": 40}'),
        "fence": s._extract_json("Here:\\n" + F + 'json\\n{"bear_score": 55}\\n' + F),
        "both": s._extract_json("<think>line one\\nline two</think>\\n" + F + 'json\\n{"bear_score": 12}\\n' + F),
        "stripped": s._strip_think("<think>a" + chr(10) + "b</think>{}"),
        "plain": s._extract_json(' {"a": 1} '),
    }
""",
        """
def check(res):
    assert json.loads(res["think"])["bear_score"] == 40
    assert json.loads(res["fence"])["bear_score"] == 55
    assert json.loads(res["both"])["bear_score"] == 12
    assert "<think>" not in res["stripped"]
    assert json.loads(res["plain"])["a"] == 1
"""
    )),

    # 29. code_syn_sanitize_neg_inf
    (["code_syn_sanitize_neg_inf"], _s(
        """
import solution as s


def run():
    return {
        "nested": s._sanitize({"a": float("nan"), "b": [1.0, float("inf"), {"c": float("-inf")}], "d": "x", "e": 3}),
        "f": s._sanitize(2.5),
        "n": s._sanitize(None),
    }
""",
        """
def check(res):
    assert res["nested"] == {"a": None, "b": [1.0, None, {"c": None}], "d": "x", "e": 3}
    assert res["f"] == 2.5 and res["n"] is None
"""
    )),

    # 30. code_syn_label_lookahead, code_syn_forward_horizon_offset
    (["code_syn_label_lookahead", "code_syn_forward_horizon_offset"], _s(
        """
from datetime import date, datetime
from zoneinfo import ZoneInfo
import solution as s

ET = ZoneInfo("America/New_York")
DAYS = [date(2026, 12, d) for d in (7, 8, 9, 10, 11, 14, 15)]


def _closes():
    return {"ZQAW": [(d, 100.0 + i) for i, d in enumerate(DAYS)]}


def _plain_rows(rows):
    return [{k: (v.isoformat() if isinstance(v, date) else v) for k, v in r.items()} for r in rows]


def run():
    r_intra, _ = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 8, 11, 30, tzinfo=ET))], _closes(), horizons=(1,))
    r_after, _ = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 8, 16, 30, tzinfo=ET))], _closes(), horizons=(1,))
    r_wknd, _ = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 12, 12, 0, tzinfo=ET))], _closes(), horizons=(1,))
    bench = [(d, 50.0 + i) for i, d in enumerate(DAYS)]
    r_ret, _ = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 7, 10, 0, tzinfo=ET))], _closes(), horizons=(5,), bench=bench)
    r_skip, sk = s.forward_returns([(1, "ZQAW", datetime(2026, 12, 14, 10, 0, tzinfo=ET))], _closes(), horizons=(5,))
    return {
        "intra": _plain_rows(r_intra),
        "after": _plain_rows(r_after),
        "wknd": _plain_rows(r_wknd),
        "ret": _plain_rows(r_ret),
        "skip_rows": _plain_rows(r_skip),
        "skip_counts": sk,
    }
""",
        """
def check(res):
    assert res["intra"][0]["entry_date"] == "2026-12-08" and res["intra"][0]["exit_date"] == "2026-12-09"
    assert res["after"][0]["entry_date"] == "2026-12-09"
    assert res["wknd"][0]["entry_date"] == "2026-12-14"
    assert abs(res["ret"][0]["fwd_return"] - (105.0 / 100.0 - 1)) < 1e-12
    assert abs(res["ret"][0]["bench_return"] - (55.0 / 50.0 - 1)) < 1e-12
    assert res["skip_rows"] == [] and res["skip_counts"]["not_yet"] == 1
"""
    )),

    # 31. code_syn_missed_months_rollover
    (["code_syn_missed_months_rollover"], _s(
        """
import solution as s


def run():
    return {
        "same": s._missed_months("2026-01", "2026-04"),
        "roll": s._missed_months("2025-11", "2026-02"),
        "none": s._missed_months("2026-03", "2026-04"),
        "empty": s._missed_months("", "2026-04"),
        "bad": s._missed_months("garbage", "2026-04"),
    }
""",
        """
def check(res):
    assert res["same"] == ["2026-02", "2026-03"]
    assert res["roll"] == ["2025-12", "2026-01"]
    assert res["none"] == [] and res["empty"] == [] and res["bad"] == []
"""
    )),

    # 32. code_syn_paper_stop_cap
    (["code_syn_paper_stop_cap"], _s(
        """
import solution as s

CFG = {"stop_cap_pct": 15.0}


def run():
    return {
        "tight": s.effective_stop(CFG, 100.0, 90.0),
        "wide": s.effective_stop(CFG, 100.0, 70.0),
        "bad": [s.effective_stop(CFG, 100.0, bad) for bad in (None, "x", -1, 0, 120.0)],
    }
""",
        """
def check(res):
    assert abs(res["tight"] - 90.0) < 1e-9
    assert abs(res["wide"] - 85.0) < 1e-9
    for v in res["bad"]:
        assert abs(v - 85.0) < 1e-9
"""
    )),

    # 33. code_syn_repurchase_rule_window
    (["code_syn_repurchase_rule_window"], _s(
        """
import datetime
import solution as s


def run():
    s.ROWS.clear()
    s.record_loss("VOO", 50.0, datetime.date(2026, 1, 1))
    exp1 = s.ROWS[0]["expiry_date"].isoformat()

    s.ROWS.clear()
    today = datetime.date.today()
    s.record_loss("VXUS", 10.0, today - datetime.timedelta(days=30))
    blk30 = "VXUS" in s.blocked()
    s.ROWS.clear()
    s.record_loss("VXUS", 10.0, today - datetime.timedelta(days=32))
    blk32 = "VXUS" in s.blocked()

    s.ROWS.clear()
    s.record_loss("VOO", 0.0)
    s.record_loss("VOO", None)
    empty_len = len(s.ROWS)
    return {"exp1": exp1, "blk30": blk30, "blk32": blk32, "empty_len": empty_len}
""",
        """
def check(res):
    assert res["exp1"] == "2026-02-01"
    assert res["blk30"] is True
    assert res["blk32"] is False
    assert res["empty_len"] == 0
"""
    )),

    # 34. code_syn_squeeze_dropna
    (["code_syn_squeeze_dropna"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def run():
    idx = pd.bdate_range("2026-11-02", periods=6)
    df = pd.DataFrame({("Close", "ZQAW"): [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]}, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    out = s._squeeze(df)
    plain = s._squeeze(pd.DataFrame({"Close": [1.0, np.nan, 3.0]}))
    return {
        "mi_vals": [float(x) for x in out.values],
        "mi_idx": [str(x) for x in out.index],
        "exp_idx": [str(x) for x in idx],
        "plain_vals": [float(x) for x in plain.values],
    }
""",
        """
def check(res):
    assert len(res["mi_vals"]) == 6
    assert res["mi_vals"][2] == 2.0
    assert res["mi_idx"] == res["exp_idx"]
    assert len(res["plain_vals"]) == 3 and res["plain_vals"][1] == 1.0
"""
    )),

    # 35. code_syn_volume_surge_includes_today, code_syn_beta_ratio
    (["code_syn_volume_surge_includes_today", "code_syn_beta_ratio"], _s(
        """
import numpy as np
import pandas as pd
import solution as s


def run():
    surge_t = s.calc_volume_surge(pd.Series([100.0] * 25 + [151.0]))
    surge_f = s.calc_volume_surge(pd.Series([100.0] * 25 + [140.0]))
    rng = np.random.default_rng(2)
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 200)))
    stock = pd.Series(50 * np.cumprod(1 + 2 * spy.pct_change().fillna(0)))
    return {
        "surge_t": surge_t,
        "surge_f": surge_f,
        "beta2": float(s.calc_beta(stock, spy)),
        "beta1": float(s.calc_beta(spy, spy)),
    }
""",
        """
def check(res):
    assert res["surge_t"] is True
    assert res["surge_f"] is False
    assert abs(res["beta2"] - 2.0) < 0.05
    assert abs(res["beta1"] - 1.0) < 1e-6
"""
    )),
]

BY_TASK_ID: dict[str, dict] = {}
for _ids, _spec in SUITES:
    for _tid in _ids:
        BY_TASK_ID[_tid] = _spec


def suite_for(task_id: str) -> dict:
    return BY_TASK_ID[task_id]
