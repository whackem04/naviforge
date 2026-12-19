#!/usr/bin/env python3
"""Build tasks/logic.jsonl: deterministic trading-logic tasks derived from DemoScreener's own
prompts, schemas and rules (analysis_pipeline.py Stage 1 prompt + _S1_SCHEMA, bear_review.py,
position_sizer.py, rule_checks.py, math_screener.py, trail_stop.py, timeframe_votes.py,
sector_regime.py). Every answer is computed here from those rules, so it is exact.

Sources: a read-only copy of the DemoScreener repo (private, not shipped); this script itself is standalone.
Run: python3 build/build_logic.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrub import Scrubber  # noqa: E402


def r2(x, nd=2):
    """Round half up (away from zero) to nd decimals, as a person rounding by hand would.

    Float round() rounds the binary value, and a computed .xx5 can sit just below the halfway point:
    the old logic_combo_04 key was 1.8749999999999996, stored as 1.87 instead of 1.88."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-nd)
    # 12 significant digits drop binary noise (1.875 stored as 1.8749999999999996) but keep real values
    return float(Decimal("%.12g" % x).quantize(q, rounding=ROUND_HALF_UP))

OUT = Path(__file__).resolve().parent.parent / "tasks" / "logic.jsonl"
TASKS = []

TAIL_LABEL = '\n\nThink it through, then end your reply with one line: "Answer: <LABEL>".'
TAIL_NUM = '\n\nShow your working, then end your reply with one line: "Answer: <number>".'
TAIL_JSON = "\n\nReturn ONLY the JSON object. No preamble. No commentary. No markdown."


def add(tid, category, source, prompt, grader, answer, reference_response):
    TASKS.append({"id": tid, "type": "logic", "category": category, "source": source,
                  "prompt": prompt, "grader": grader, "answer": answer,
                  "reference_response": reference_response})


def label_task(tid, category, source, prompt, labels, answer):
    add(tid, category, source, prompt + TAIL_LABEL, {"type": "label", "labels": labels}, answer,
        "Applying the rules given above gives: %s\nAnswer: %s" % (answer, answer))


def number_task(tid, category, source, prompt, answer, tol=0.005, abs_tol=False, work=""):
    add(tid, category, source, prompt + TAIL_NUM, {"type": "number", "tol": tol, "abs_tol": abs_tol},
        answer, (work + "\n" if work else "") + "Answer: %s" % answer)


def json_task(tid, category, source, prompt, answer, schema=None, tol=0.01, abs_tol=False):
    g = {"type": "json", "tol": tol}
    if abs_tol:
        g["abs_tol"] = True
    if schema:
        g["schema"] = schema
    add(tid, category, source, prompt + TAIL_JSON, g, answer, json.dumps(answer))


# ── Stage 1 prompt rules (analysis_pipeline.py) ──────────────────────────────────
S1_RULES = """Stage 1 rules (from DemoScreener's Stage 1 screener prompt):

HARD AUTO-FILTERS (any hit ends analysis):
1. earnings_days <= 3                  -> AVOID  score=0
2. RSI > 78.0 (RSI=78.1 triggers; RSI=77.9 does NOT)  -> AVOID  score=0
3. VIX > 38                            -> AVOID  score=0
4. put_call_ratio > 2.2                -> AVOID  score=0
5. upside_pct < -30                    -> AVOID  score=0
6. beta > 3.5                          -> AVOID  score=0
7. liquidity_ok = false                -> WAIT   score=0

SCORING RUBRIC (start at 50, apply all adjustments):
TECHNICAL (max +30, min -30):
  RSI 40-58: +4  |  RSI 58-68: +2  |  RSI 68-78: -8  |  RSI < 30: -6
  MACD bullish crossover: +7  |  MACD bearish crossover: -7
  Price above SMA20+SMA50+SMA200: +6  |  SMA50+SMA200 only: +3  |  Below SMA50: -4
  Momentum 1w > 8pct: +3  |  Momentum 1m > 20pct: +2  |  Volume surge: +2
FUNDAMENTAL (max +20, min -20):
  Analyst BUY + upside > 12pct: +7  |  BUY + upside 0-12pct: +3  |  BUY + upside < 0: -5
  Insider buy: +5  |  Insider sell: -3
  Unusual calls > 40: +3  |  put_call < 0.6: +2  |  put_call > 1.3: -4
MACRO AND SECTOR (max +15, min -15):
  VIX < 17: +4  |  VIX 17-25: 0  |  VIX 25-30: -4  |  VIX > 30: -10
  Bullish news dominates (bullish > 2x bearish): +4  |  Bearish news dominant: -4
  Earnings in 10 days: -12  |  Earnings in 3 days: HARD FAIL (auto-filter)

final_verdict = EXECUTE only if composite_score >= effective threshold AND no auto-filter triggered,
otherwise WAIT (unless an auto-filter forces AVOID/WAIT).
Effective threshold = 65 when VIX <= 25, 70 when VIX > 25. WAIT is better than a wrong EXECUTE."""


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def stage1(s):
    """Independent implementation of the Stage 1 hard filters + rubric."""
    fires = []
    if s["earnings_days"] is not None and s["earnings_days"] <= 3:
        fires.append("AVOID")
    if s["rsi"] > 78.0:
        fires.append("AVOID")
    if s["vix"] > 38:
        fires.append("AVOID")
    if s["put_call"] > 2.2:
        fires.append("AVOID")
    if s["upside_pct"] < -30:
        fires.append("AVOID")
    if s["beta"] > 3.5:
        fires.append("AVOID")
    if s.get("liquidity_ok", True) is False:
        fires.append("WAIT")
    if fires:
        return {"final_verdict": "AVOID" if "AVOID" in fires else "WAIT", "composite_score": 0}
    r = s["rsi"]
    tech = 0
    if 40 <= r <= 58:
        tech += 4
    elif 58 < r <= 68:
        tech += 2
    elif 68 < r <= 78:
        tech -= 8
    elif r < 30:
        tech -= 6
    tech += {"bullish_crossover": 7, "bearish_crossover": -7}.get(s["macd_event"], 0)
    tech += {"above_all": 6, "sma50_sma200_only": 3, "below_sma50": -4}.get(s["ma_position"], 0)
    if s["mom_1w"] > 8:
        tech += 3
    if s["mom_1m"] > 20:
        tech += 2
    if s["volume_surge"]:
        tech += 2
    tech = clamp(tech, -30, 30)
    fund = 0
    if s["analyst"] == "BUY":
        fund += 7 if s["upside_pct"] > 12 else (3 if s["upside_pct"] >= 0 else -5)
    fund += {"buy": 5, "sell": -3}.get(s["insider"], 0)
    if s["unusual_calls"] > 40:
        fund += 3
    if s["put_call"] < 0.6:
        fund += 2
    if s["put_call"] > 1.3:
        fund -= 4
    fund = clamp(fund, -20, 20)
    v = s["vix"]
    mac = 4 if v < 17 else (0 if v <= 25 else (-4 if v <= 30 else -10))
    if s["bull_news"] > 2 * s["bear_news"]:
        mac += 4
    elif s["bear_news"] > s["bull_news"]:
        mac -= 4
    if s["earnings_days"] is not None and 3 < s["earnings_days"] <= 10:
        mac -= 12
    mac = clamp(mac, -15, 15)
    score = clamp(50 + tech + fund + mac, 0, 100)
    thr = 65 + (5 if v > 25 else 0)
    return {"final_verdict": "EXECUTE" if score >= thr else "WAIT", "composite_score": score}


def fmt_signals(name, s):
    ed = "none scheduled" if s["earnings_days"] is None else str(s["earnings_days"])
    ma = {"above_all": "price above SMA20, SMA50 and SMA200",
          "sma50_sma200_only": "price above SMA50 and SMA200 but below SMA20",
          "below_sma50": "price below SMA50", "none": "price above SMA50 but below SMA200"}[s["ma_position"]]
    macd = {"bullish_crossover": "bullish crossover confirmed on this bar",
            "bearish_crossover": "bearish crossover confirmed on this bar",
            "above_no_cross": "MACD line above the signal line, no crossover on this bar",
            "below_no_cross": "MACD line below the signal line, no crossover on this bar"}[s["macd_event"]]
    return "\n".join([
        "Ticker: %s" % name,
        "RSI(14): %s" % s["rsi"],
        "MACD: %s" % macd,
        "Moving averages: %s" % ma,
        "Momentum 1w: %s%%   Momentum 1m: %s%%" % (s["mom_1w"], s["mom_1m"]),
        "Volume surge: %s" % ("yes" if s["volume_surge"] else "no"),
        "Analyst rating: %s   Upside to target: %s%%" % (s["analyst"], s["upside_pct"]),
        "Insider activity: %s" % s["insider"],
        "Unusual call contracts: %s   Put/call ratio: %s" % (s["unusual_calls"], s["put_call"]),
        "VIX: %s" % s["vix"],
        "News: %d bullish, %d bearish headlines" % (s["bull_news"], s["bear_news"]),
        "Days to earnings: %s" % ed,
        "Beta: %s" % s["beta"],
        "liquidity_ok: %s" % ("true" if s.get("liquidity_ok", True) else "false"),
    ])


BASE = dict(rsi=52.0, macd_event="above_no_cross", ma_position="above_all", mom_1w=2.0, mom_1m=5.0,
            volume_surge=False, analyst="HOLD", upside_pct=8.0, insider="none", unusual_calls=10,
            put_call=0.9, vix=20.0, bull_news=1, bear_news=1, earnings_days=40, beta=1.2, liquidity_ok=True)

S1_CASES = [
    ("AAA", {}),
    ("BBB", dict(rsi=64.0, macd_event="bullish_crossover", mom_1w=11.5, volume_surge=True, analyst="BUY",
                 upside_pct=18.0, vix=16.0, bull_news=5, bear_news=2, put_call=0.45)),
    ("CCC", dict(earnings_days=3, rsi=55.0, analyst="BUY", upside_pct=20.0, macd_event="bullish_crossover")),
    ("DDD", dict(rsi=78.0, analyst="BUY", upside_pct=16.0)),
    ("EEE", dict(rsi=78.1)),
    ("FFF", dict(vix=27.0, rsi=62.0, macd_event="bullish_crossover", analyst="BUY", upside_pct=17.0,
                 volume_surge=True, insider="buy")),
    ("GGG", dict(vix=39.0, rsi=58.0, analyst="BUY", upside_pct=25.0)),
    ("HHH", dict(liquidity_ok=False, rsi=55.0, analyst="BUY", upside_pct=30.0)),
    ("III", dict(earnings_days=9, rsi=50.0, analyst="BUY", upside_pct=16.0, macd_event="bullish_crossover")),
    ("JJJ", dict(rsi=27.0, ma_position="below_sma50", macd_event="bearish_crossover", insider="sell",
                 put_call=1.5, vix=31.0, bear_news=6, bull_news=1)),
    ("KKK", dict(rsi=74.0, mom_1m=27.0, analyst="BUY", upside_pct=-3.0, put_call=2.2)),
    ("LLL", dict(put_call=2.3, rsi=50.0)),
    ("MMM", dict(beta=3.7, rsi=50.0)),
    ("NNN", dict(upside_pct=-31.0, rsi=50.0)),
    ("OOO", dict(vix=25.0, rsi=45.0, analyst="BUY", upside_pct=12.0, volume_surge=True, insider="buy",
                 ma_position="sma50_sma200_only", mom_1m=26.0)),
    ("PPP", dict(vix=25.5, rsi=45.0, analyst="BUY", upside_pct=12.0, volume_surge=True, insider="buy",
                 ma_position="sma50_sma200_only", mom_1m=26.0)),
    ("QQQ", dict(rsi=66.0, macd_event="bullish_crossover", mom_1w=12.0, mom_1m=30.0, volume_surge=True,
                 analyst="BUY", upside_pct=22.0, insider="buy", unusual_calls=80, put_call=0.4, vix=15.0,
                 bull_news=6, bear_news=1)),
    ("RRR", dict(liquidity_ok=False, earnings_days=1, rsi=50.0)),
]
S1_SCHEMA_MIN = {"type": "object", "properties": {
    "final_verdict": {"type": "string", "enum": ["EXECUTE", "WAIT", "AVOID"]},
    "composite_score": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["final_verdict", "composite_score"]}
for i, (name, over) in enumerate(S1_CASES, 1):
    s = dict(BASE, **over)
    a = stage1(s)
    ans = {"final_verdict": a["final_verdict"], "composite_score": a["composite_score"]}
    prompt = (S1_RULES + "\n\nSIGNALS:\n" + fmt_signals(name, s) +
              '\n\nApply the rules exactly and return JSON like {"final_verdict": "WAIT", "composite_score": 55}.')
    json_task("logic_stage1_%02d" % i, "stage1_rubric", "analysis_pipeline.py Stage 1 prompt", prompt, ans,
              S1_SCHEMA_MIN, tol=0.0, abs_tol=True)

# ── Stage 1 output validation against _S1_SCHEMA ─────────────────────────────
S1_SCHEMA = {
    "type": "object",
    "properties": {
        "final_verdict": {"type": "string", "enum": ["EXECUTE", "WAIT", "AVOID"]},
        "composite_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        "reasoning": {"type": "string", "maxLength": 1200},
        "risks": {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 5},
        "suggested_action": {"type": "string", "maxLength": 300},
        "signal_snapshot": {
            "type": "object",
            "properties": {
                "rsi": {"type": "number"},
                "macd_signal": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
                "trend": {"type": "string", "enum": ["up", "down", "sideways"]},
                "volume_note": {"type": "string", "maxLength": 200},
            },
            "required": ["rsi", "macd_signal", "trend", "volume_note"],
        },
        "sector_catalyst": {"type": "string", "maxLength": 300},
    },
    "required": ["final_verdict", "composite_score", "confidence", "reasoning",
                 "risks", "suggested_action", "signal_snapshot"],
}


def schema_errors(obj, schema):
    errs = []

    def typ(x, t):
        return {"object": isinstance(x, dict), "array": isinstance(x, list), "string": isinstance(x, str),
                "integer": isinstance(x, int) and not isinstance(x, bool),
                "number": isinstance(x, (int, float)) and not isinstance(x, bool),
                "boolean": isinstance(x, bool)}.get(t, True)
    t = schema.get("type")
    if t and not typ(obj, t):
        return ["bad type"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append("enum")
    if isinstance(obj, dict):
        errs += [k for k in schema.get("required", []) if k not in obj]
        for k, v in obj.items():
            if k in schema.get("properties", {}):
                errs += schema_errors(v, schema["properties"][k])
    if isinstance(obj, list):
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append("maxItems")
        for v in obj:
            errs += schema_errors(v, schema.get("items", {}))
    if isinstance(obj, str) and "maxLength" in schema and len(obj) > schema["maxLength"]:
        errs.append("maxLength")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append("min")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append("max")
    return errs


GOOD = {"final_verdict": "WAIT", "composite_score": 61, "confidence": 55,
        "reasoning": "Momentum is positive but volume is average.", "risks": ["Broad market pullback"],
        "suggested_action": "Watch for a volume-backed breakout.",
        "signal_snapshot": {"rsi": 57.3, "macd_signal": "bullish", "trend": "up", "volume_note": "average"}}
SCHEMA_CASES = [
    GOOD,
    dict(GOOD, final_verdict="AWAIT"),
    {k: v for k, v in GOOD.items() if k != "confidence"},
    dict(GOOD, composite_score=72.5),
    dict(GOOD, confidence=104),
    dict(GOOD, risks=["r1", "r2", "r3", "r4", "r5", "r6"]),
    dict(GOOD, signal_snapshot={"rsi": "57.3", "macd_signal": "bullish", "trend": "up", "volume_note": "x"}),
    dict(GOOD, signal_snapshot={"rsi": 44.0, "macd_signal": "bullish", "trend": "upward", "volume_note": "x"}),
    dict(GOOD, signal_snapshot={"rsi": 44.0, "macd_signal": "neutral", "trend": "sideways"}),
    dict(GOOD, final_verdict="EXECUTE", composite_score=0),
]
for i, obj in enumerate(SCHEMA_CASES, 1):
    valid = not schema_errors(obj, S1_SCHEMA)
    prompt = ("DemoScreener's Stage 1 LLM step must return JSON that validates against this JSON schema "
              "(llama.cpp json_schema, strict):\n\n" + json.dumps(S1_SCHEMA, indent=2) +
              "\n\nCandidate output:\n" + json.dumps(obj, indent=2) +
              "\n\nDoes the candidate validate against the schema? Answer VALID or INVALID.")
    label_task("logic_schema_s1_%02d" % i, "json_validation", "analysis_pipeline.py _S1_SCHEMA", prompt,
               ["VALID", "INVALID"], "VALID" if valid else "INVALID")

# ── adversarial gate ─────────────────────────────────────────────────────────
GATE = ("DemoScreener's adversarial bear-case gate (bear_review.py): a second model argues against the bull "
        "thesis and returns JSON with bear_score (0-100). bull_score is the Stage 1 composite_score. Thinking "
        "blocks and markdown fences are stripped, then the JSON is parsed. bear_score = int(bear_score), "
        "defaulting to 50 if the key is missing. The entry clears only when bull_score - bear_score >= 10. "
        "If the response is not parseable JSON, or the model call fails, the gate fails closed: BLOCKED.")
GATE_CASES = [
    (71, '{"bear_score": 60, "top_bear_reason": "x", "key_risks": ["a"], "catalyst_risk": "c", "technical_concern": "t"}'),
    (70, '{"bear_score": 60, "top_bear_reason": "x", "key_risks": ["a"], "catalyst_risk": "c", "technical_concern": "t"}'),
    (69, '{"bear_score": 60, "top_bear_reason": "x", "key_risks": ["a"], "catalyst_risk": "c", "technical_concern": "t"}'),
    (80, '<think>bear case is weak</think>\n```json\n{"bear_score": 35, "top_bear_reason": "x", "key_risks": [], '
         '"catalyst_risk": "c", "technical_concern": "t"}\n```'),
    (72, '{"top_bear_reason": "valuation stretched", "key_risks": ["a"], "catalyst_risk": "c", "technical_concern": "t"}'),
    (90, 'The bear case is moderate. I would rate it about 40.'),
    (70, '{"bear_score": 55.5, "top_bear_reason": "x", "key_risks": ["a"], "catalyst_risk": "c", "technical_concern": "t"}'),
    (70, 'HTTP 500 from model server'),
]
for i, (bull, raw) in enumerate(GATE_CASES, 1):
    import re as _re
    txt = _re.sub(r"<think>.*?</think>", "", raw, flags=_re.DOTALL).strip()
    if "```" in txt:
        for part in txt.split("```"):
            part = part.strip().lstrip("json").strip()
            if part.startswith("{"):
                txt = part
                break
    try:
        bear = json.loads(txt)
        cleared = bull - int(bear.get("bear_score", 50)) >= 10
    except (ValueError, AttributeError):
        cleared = False
    prompt = (GATE + "\n\nbull_score = %d\nRaw bear-model response:\n%s\n\nIs the entry CLEARED or BLOCKED?" % (bull, raw))
    label_task("logic_gate_%02d" % i, "bear_review", "bear_review.py", prompt,
               ["CLEARED", "BLOCKED"], "CLEARED" if cleared else "BLOCKED")

# ── position_sizer confidence-tiered Kelly ─────────────────────────────────────
KELLY = ("DemoScreener position sizing (position_sizer.py), confidence-tiered Kelly:\n"
         "  confidence >= 80 -> Kelly fraction 0.60;  >= 72 -> 0.40;  >= 60 -> 0.20;  < 60 -> skip (0%).\n"
         "  Full Kelly f* = (b*p - q) / b with b = avg_win / avg_loss, p = win rate, q = 1 - p, clamped to [0, 0.99].\n"
         "  Multipliers sector_multiplier and timeframe_multiplier are each clamped to [0, 1.5].\n"
         "  position % = f* * Kelly fraction * sector_multiplier * timeframe_multiplier * 100, capped at 4.0% of "
         "the portfolio; below 0.4% -> skip (0%).\n"
         "  Circuit breaker halts sizing if daily P&L <= -2.5% or weekly P&L <= -5.0%. Earnings blackout blocks "
         "entries 5 or fewer days before earnings.\n"
         "  Stats: ticker-specific if it has >= 10 closed trades, else global if >= 10, else defaults "
         "p=0.60, avg_win=1.80, avg_loss=1.00.")


def kelly(conf, p=0.60, aw=1.80, al=1.00, sect=1.0, tf=1.0, daily=0.0, weekly=0.0, earn=None, pv=100000.0):
    sect = max(0.0, min(float(sect), 1.5))
    tf = max(0.0, min(float(tf), 1.5))
    if pv <= 0 or daily <= -2.5 or weekly <= -5.0:
        return 0.0
    if earn is not None and earn <= 5:
        return 0.0
    kf = 0.6 if conf >= 80 else 0.4 if conf >= 72 else 0.2 if conf >= 60 else 0.0
    if kf == 0.0:
        return 0.0
    b = aw / al
    raw = max(0.0, min((b * p - (1 - p)) / b, 0.99))
    pct = min(raw * kf * sect * tf * 100.0, 4.0)
    return 0.0 if pct < 0.4 else r2(pct, 2)


KELLY_CASES = [
    dict(conf=78, p=0.50, aw=1.2, al=1.0),
    dict(conf=80, p=0.50, aw=1.2, al=1.0),
    dict(conf=71, p=0.50, aw=1.3, al=1.0),
    dict(conf=59, p=0.52, aw=1.2, al=1.0),
    dict(conf=82, p=0.50, aw=1.15, al=1.0),
    dict(conf=65, p=0.48, aw=1.4, al=1.0, sect=1.4, tf=1.3),
    dict(conf=68, p=0.48, aw=1.4, al=1.0, sect=2.0, tf=0.75),
    dict(conf=85, daily=-2.7),
    dict(conf=81, earn=5),
    dict(conf=81, earn=6, weekly=-5.0),
    dict(conf=62, p=0.45, aw=1.1, al=1.0, tf=0.5),
    dict(conf=76, p=0.55, aw=1.5, al=1.0, tf=-0.5),
]
for i, c in enumerate(KELLY_CASES, 1):
    a = kelly(**c)
    desc = ["confidence = %d" % c["conf"],
            "win rate p = %s, avg_win = %s, avg_loss = %s" % (c.get("p", 0.60), c.get("aw", 1.80), c.get("al", 1.00)),
            "sector_multiplier = %s, timeframe_multiplier = %s" % (c.get("sect", 1.0), c.get("tf", 1.0)),
            "daily P&L = %s%%, weekly P&L = %s%%" % (c.get("daily", 0.0), c.get("weekly", 0.0)),
            "days to earnings = %s" % ("unknown/none" if c.get("earn") is None else c["earn"]),
            "portfolio value = $100,000"]
    prompt = KELLY + "\n\nINPUTS:\n" + "\n".join(desc) + \
        "\n\nWhat position size, as a percentage of the portfolio (0 if skipped/halted), does DemoScreener assign? Round to 2 decimals."
    number_task("logic_kelly_%02d" % i, "position_sizing", "position_sizer.py", prompt, a, tol=0.006, abs_tol=True,
                work="position_pct = %s" % a)

# ── math_screener dynamic ATR stops ───────────────────────────────────────
ATR = ("DemoScreener math screener stops (math_screener.py), dynamic ATR stops by ADX:\n"
       "  ADX >= 30: stop = price - 1.25*ATR, take profit = price + 3.0*ATR\n"
       "  ADX >= 25: stop = price - 1.5*ATR,  take profit = price + 2.5*ATR\n"
       "  ADX >= 20: stop = price - 1.75*ATR, take profit = price + 2.0*ATR\n"
       "  else:      stop = price - 2.0*ATR,  take profit = price + 1.5*ATR\n"
       "  stop and take profit are rounded to 2 decimals; risk/reward = (tp - price) / (price - stop), rounded to 2 decimals.")


def atr_stops(price, atr, adx):
    sm, tm = (1.25, 3.0) if adx >= 30 else (1.5, 2.5) if adx >= 25 else (1.75, 2.0) if adx >= 20 else (2.0, 1.5)
    stop = r2(price - sm * atr, 2)
    tp = r2(price + tm * atr, 2)
    risk = price - stop
    rr = r2((tp - price) / risk, 2) if risk > 0 else 0
    return {"stop": stop, "take_profit": tp, "risk_reward": rr}


ATR_CASES = [(104.30, 2.4, 32.0), (58.10, 1.15, 27.5), (212.75, 5.6, 22.0), (33.40, 0.92, 18.0),
             (150.00, 3.0, 30.0), (87.65, 2.05, 25.0), (19.99, 0.61, 20.0), (415.20, 9.8, 35.4)]
for i, (p, a, x) in enumerate(ATR_CASES, 1):
    ans = atr_stops(p, a, x)
    prompt = ATR + "\n\nprice = %s, ATR(14) = %s, ADX = %s\n\nReturn JSON {\"stop\": ..., \"take_profit\": ..., \"risk_reward\": ...}." % (p, a, x)
    json_task("logic_atr_stop_%02d" % i, "stops_risk_reward", "math_screener.py", prompt, ans, tol=0.006, abs_tol=True)

RR = [(50.0, 46.0, 59.0), (120.0, 114.0, 129.0), (23.5, 21.9, 27.1), (305.0, 296.5, 330.0)]
for i, (e, s_, t) in enumerate(RR, 1):
    a = r2((t - e) / (e - s_), 2)
    prompt = ("A long trade: entry %s, stop %s, target %s. Risk/reward = (target - entry) / (entry - stop). "
              "What is the risk/reward ratio, rounded to 2 decimals?" % (e, s_, t))
    number_task("logic_rr_%02d" % i, "stops_risk_reward", "generic DemoScreener risk/reward", prompt, a, tol=0.006, abs_tol=True)

# ── rule_checks Stage 2 rules ────────────────────────────────────────────────
RC = ("DemoScreener Stage 2 rule checks (rule_checks.py), defaults:\n"
      "  earnings: block if next earnings is within 14 calendar days (inclusive); unknown date -> warn (fail open).\n"
      "  liquidity: block if the 20-session average of Close*Volume < $20,000,000, or data unavailable (fail closed).\n"
      "  regime: if SPY close < its 200-day SMA, or the regime is unknown -> warning, threshold +5.\n"
      "  sector: block if held + earlier-in-batch positions in the same sector >= 1 (index ETFs are not capped); "
      "held positions unavailable -> block.\n"
      "  ATR stop: stop distance = 2.0 * ATR(14); block if stop distance > 15% of price. Risk-sized position = "
      "min(20% of account, 1% of account / stop_pct); block if below $25. ATR unavailable -> block.\n"
      "  effective threshold = 65 + 5 if VIX > 25 + regime bump.\n"
      "  final_verdict = AVOID if any check blocks; else EXECUTE if Stage 1 verdict is EXECUTE and "
      "composite_score >= effective threshold; else WAIT.")


def stage2(c):
    blocks, bump = [], 0
    if c["earn"] is not None and c["earn"] <= 14:
        blocks.append("earnings")
    if c["dv"] is None or c["dv"] < 20e6:
        blocks.append("liquidity")
    if c["spy"] is None or c["spy"] < c["spy_sma"]:
        bump = 5
    held = c["held"]
    if held is None:
        blocks.append("sector")
    elif c["sector"] not in ("etf", "etf_core") and held + c["pending"] >= 1:
        blocks.append("sector")
    if c["atr"] is None:
        blocks.append("atr_stop")
    else:
        sp = 2.0 * c["atr"] / c["price"] * 100
        pos = min(c["acct"] * 0.2, c["acct"] * 0.01 / (sp / 100))
        if sp > 15.0 or pos < 25.0:
            blocks.append("atr_stop")
    thr = 65 + (5 if c["vix"] > 25 else 0) + bump
    if blocks:
        fv = "AVOID"
    elif c["v1"] == "EXECUTE" and c["score"] >= thr:
        fv = "EXECUTE"
    else:
        fv = "WAIT"
    return {"final_verdict": fv, "effective_threshold": thr, "blocked_by": sorted(blocks)}


S2_BASE = dict(earn=30, dv=80e6, spy=520.0, spy_sma=500.0, held=0, pending=0, sector="semis", atr=2.5,
               price=100.0, acct=10000.0, vix=18.0, v1="EXECUTE", score=71)
S2_CASES = [
    {},
    dict(earn=14),
    dict(earn=15, score=67),
    dict(dv=18e6),
    dict(spy=490.0, score=68),
    dict(spy=490.0, score=70),
    dict(vix=26.0, score=69),
    dict(vix=26.0, spy=490.0, score=74),
    dict(held=1),
    dict(pending=1),
    dict(held=1, sector="etf"),
    dict(held=None),
    dict(atr=8.0),
    dict(earn=None, v1="WAIT"),
    dict(acct=2000.0, atr=7.0),
    dict(dv=None),
]
for i, over in enumerate(S2_CASES, 1):
    c = dict(S2_BASE, **over)
    a = stage2(c)
    desc = ["Stage 1: final_verdict=%s, composite_score=%d" % (c["v1"], c["score"]),
            "days to next earnings: %s" % ("unknown" if c["earn"] is None else c["earn"]),
            "20d average dollar volume: %s" % ("unavailable" if c["dv"] is None else "$%.1fM" % (c["dv"] / 1e6)),
            "SPY close: %s, SPY 200d SMA: %s" % ("unavailable" if c["spy"] is None else c["spy"], c["spy_sma"]),
            "sector: %s, positions held in sector: %s, same-sector names earlier in this batch: %d" % (
                c["sector"], "unavailable" if c["held"] is None else c["held"], c["pending"]),
            "price: %s, ATR(14): %s, account: $%.0f" % (c["price"], "unavailable" if c["atr"] is None else c["atr"], c["acct"]),
            "VIX: %s" % c["vix"]]
    prompt = RC + "\n\nINPUTS:\n" + "\n".join(desc) + \
        '\n\nReturn JSON {"final_verdict": ..., "effective_threshold": ..., "blocked_by": [check names]} ' \
        "(blocked_by uses the names earnings, liquidity, sector, atr_stop; empty list if none)."
    json_task("logic_stage2_%02d" % i, "stage2_rules", "rule_checks.py", prompt, a, tol=0.0, abs_tol=True)

# ── ratchet ladder ───────────────────────────────────────────────────────────
LADDER = [(5.0, 0.0), (10.0, 5.0), (15.0, 10.0), (20.0, 15.0), (30.0, 22.0), (50.0, 35.0), (75.0, 50.0),
          (100.0, 65.0), (150.0, 80.0)]
RAT = ("DemoScreener ratchet stop (trail_stop.py): the stop floor only ever moves UP.\n"
       "  Initial floor = entry * (1 - 8%).\n  Ladder (highest gain reached -> locked floor):\n" +
       "\n".join("    gain >= +%g%%  -> floor = entry * (1 + %g%%)" % lv for lv in LADDER) +
       "\n  A position is stopped out when the current price falls to or below the stop floor.\n"
       "  After 45 or more days held, a NON-profitable position (gain <= 0%) is force-closed; profitable ones are not.")


def ratchet(entry, highs, cur, days):
    hw = max([entry] + highs + [cur])
    gain_hw = (hw - entry) / entry * 100
    floor_pct = -8.0
    for g, f in LADDER:
        if gain_hw >= g:
            floor_pct = f
    floor = r2(entry * (1 + floor_pct / 100), 2)
    gain_now = (cur - entry) / entry * 100
    stopped = cur <= floor or (days >= 45 and gain_now <= 0.0)
    return {"stop_floor": floor, "stopped": bool(stopped)}


RAT_CASES = [
    (100.0, [103.0], 101.5, 3), (50.0, [52.6], 50.2, 5), (50.0, [52.6], 49.9, 5),
    (20.0, [22.1, 23.2], 22.4, 12), (80.0, [90.0, 105.0], 108.0, 20), (12.5, [13.0], 11.6, 2),
    (40.0, [41.0], 39.6, 46), (40.0, [43.0], 41.0, 50), (25.0, [64.0], 50.0, 30), (60.0, [61.0], 55.2, 45),
]
for i, (e, hs, cur, d) in enumerate(RAT_CASES, 1):
    a = ratchet(e, hs, cur, d)
    prompt = RAT + "\n\nentry = %s, prices seen since entry (highs) = %s, current price = %s, days held = %d\n\n" \
        'Return JSON {"stop_floor": <price, 2 decimals>, "stopped": <true|false>}.' % (e, hs, cur, d)
    json_task("logic_ratchet_%02d" % i, "trail_stop", "trail_stop.py", prompt, a, tol=0.006, abs_tol=True)

# ── timeframe consensus and sector regime multipliers ───────────────────────
TF = ("DemoScreener timeframe consensus (timeframe_votes.py) Kelly multipliers:\n"
      "  daily LONG + weekly LONG -> 1.00\n  daily LONG + weekly NEUTRAL -> 0.75\n  daily NEUTRAL + weekly LONG -> 0.75\n"
      "  daily LONG + weekly SHORT -> 0.50\n  daily SHORT + anything -> 0.00 (blocked)\n  otherwise -> 0.60")


def tf_mult(d, w):
    if d == "LONG" and w == "LONG":
        return 1.0
    if (d, w) in (("LONG", "NEUTRAL"), ("NEUTRAL", "LONG")):
        return 0.75
    if (d, w) == ("LONG", "SHORT"):
        return 0.5
    if d == "SHORT":
        return 0.0
    return 0.6


for i, (d, w) in enumerate([("LONG", "LONG"), ("NEUTRAL", "LONG"), ("LONG", "SHORT"), ("SHORT", "LONG"),
                            ("NEUTRAL", "NEUTRAL"), ("SHORT", "SHORT"), ("NEUTRAL", "SHORT")], 1):
    a = tf_mult(d, w)
    prompt = TF + "\n\ndaily bias = %s, weekly bias = %s\n\nWhat Kelly multiplier applies?" % (d, w)
    number_task("logic_tf_%02d" % i, "multipliers", "timeframe_votes.py", prompt, a, tol=0.001, abs_tol=True)

SEC = ("DemoScreener sector regime gate (sector_regime.py) Kelly multipliers: BULL -> 1.00, NEUTRAL -> 0.75, "
       "BEAR -> 0.50, STRONG_BEAR -> 0.00 (block entries). The regime is a composite of price vs SMA50 and the "
       "5-day EMA slope direction for the sector ETF basket.")
for i, r in enumerate(["BEAR", "STRONG_BEAR", "NEUTRAL"], 1):
    a = {"BEAR": 0.5, "STRONG_BEAR": 0.0, "NEUTRAL": 0.75}[r]
    prompt = SEC + "\n\nsector regime = %s\n\nWhat Kelly multiplier applies?" % r
    number_task("logic_sector_%02d" % i, "multipliers", "sector_regime.py", prompt, a, tol=0.001, abs_tol=True)

for i, (conf, d, w, reg) in enumerate([(78, "LONG", "NEUTRAL", "BULL"), (81, "LONG", "LONG", "BEAR"),
                                       (65, "SHORT", "LONG", "BULL"), (76, "NEUTRAL", "NEUTRAL", "NEUTRAL")], 1):
    tfm = tf_mult(d, w)
    sm = {"BULL": 1.0, "NEUTRAL": 0.75, "BEAR": 0.5, "STRONG_BEAR": 0.0}[reg]
    # The prompt says "default stats (p=0.60, avg_win=1.80, avg_loss=1.00)", so compute the answer from those
    # defaults (kelly() defaults). Previously p=0.50, avg_win=1.2 were used, which stored 3.12 / 3.12 / 1.87.
    a = kelly(conf, sect=sm, tf=tfm)
    prompt = (KELLY + "\n\n" + TF + "\n\n" + SEC +
              "\n\nconfidence = %d, default stats (p=0.60, avg_win=1.80, avg_loss=1.00), daily bias = %s, weekly bias = %s, "
              "sector regime = %s, no circuit breaker, no earnings soon.\n\nWhat position size (%% of portfolio, 0 if skipped) "
              "does DemoScreener assign? Round to 2 decimals." % (conf, d, w, reg))
    number_task("logic_combo_%02d" % i, "position_sizing", "position_sizer + timeframe_votes + sector_regime",
                prompt, a, tol=0.006, abs_tol=True)

# ── indicators on small series ───────────────────────────────────────────────
IND = ("DemoScreener uses Wilder-style RSI: gains and losses are smoothed with an exponential moving average with "
       "alpha = 1/period (adjust=False); RSI = 100 - 100 / (1 + avg_gain / avg_loss). "
       "The averages start at the FIRST change: avg_gain and avg_loss are the first change's gain and loss, then every "
       "later change updates avg = avg + alpha * (x - avg). This is pandas delta = close.diff().dropna(), "
       "avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean(), "
       "avg_loss = (-delta).clip(lower=0).ewm(alpha=1/14, adjust=False).mean(). "
       "Do not seed the averages with a 14-period simple average.")
# Task set v2 (2026-12-15): the prompt states where the averages start (v1 left it open and models used the
# classic SMA seed), and the grader allows 0.05 absolute: hand-iterating 23 updates drifts a few hundredths, while the
# two seeding conventions differ by >= 0.6 on every task (tests/test_trader_eval.py RsiTaskKeys).
RSI_TOL = 0.05


def wilder_rsi(closes, period=14):
    """pandas ewm(alpha=1/period, adjust=False) semantics: recursion starts at the first change."""
    a = 1.0 / period
    ag = al = None
    for j in range(1, len(closes)):
        d = closes[j] - closes[j - 1]
        g, l = max(d, 0.0), max(-d, 0.0)
        ag = g if ag is None else (1 - a) * ag + a * g
        al = l if al is None else (1 - a) * al + a * l
    if al == 0:
        return 100.0
    return r2(100 - 100 / (1 + ag / al), 2)


def series(n, seed, drift=0.1, vol=1.0, start=50.0):
    rng = random.Random(seed)
    out, x = [start], start
    for _ in range(n - 1):
        x = x + rng.gauss(drift, vol)
        out.append(r2(x, 2))
    return out


for i, (seed, drift) in enumerate([(1, 0.3), (2, -0.3), (3, 0.0), (4, 0.15)], 1):
    cl = series(24, seed, drift)
    a = wilder_rsi(cl)
    prompt = IND + "\n\nDaily closes (oldest first):\n%s\n\nCompute RSI(14) at the last close, rounded to 2 decimals." % cl
    number_task("logic_rsi_%02d" % i, "indicators", "math_screener.py calc_rsi", prompt, a, tol=RSI_TOL, abs_tol=True)


def sma(xs, n):
    return sum(xs[-n:]) / n


for i, (seed, n) in enumerate([(5, 5), (6, 10), (7, 20)], 1):
    cl = series(22, seed, 0.1)
    a = r2(sma(cl, n), 2)
    prompt = "Daily closes (oldest first):\n%s\n\nCompute the %d-day simple moving average at the last close, rounded to 2 decimals." % (cl, n)
    number_task("logic_sma_%02d" % i, "indicators", "math_screener.py", prompt, a, tol=0.01, abs_tol=True)

for i, seed in enumerate([8, 9], 1):
    cl = series(12, seed, 0.2)
    a = r2((cl[-1] / cl[-6] - 1) * 100, 2)
    prompt = ("Daily closes (oldest first):\n%s\n\nCompute the 5-session rate of change in percent, "
              "(last close / close 5 sessions earlier - 1) * 100, rounded to 2 decimals." % cl)
    number_task("logic_roc_%02d" % i, "indicators", "math_screener.py", prompt, a, tol=0.01, abs_tol=True)

for i, seed in enumerate([10, 11], 1):
    rng = random.Random(seed)
    vols = [rng.randint(800, 1400) * 1000 for _ in range(30)]
    today = rng.randint(1500, 2600) * 1000
    a = r2(today / (sum(vols) / 30), 2)
    prompt = ("Prior 30 sessions' volumes (oldest first, excluding today):\n%s\n\nToday's volume: %d\n\n"
              "Compute the volume ratio = today's volume / average of the prior 30 sessions, rounded to 2 decimals." % (vols, today))
    number_task("logic_volratio_%02d" % i, "indicators", "math_screener.py volume baseline", prompt, a, tol=0.01, abs_tol=True)

# ── pipeline gates ───────────────────────────────────────────────────────────
for i, ms in enumerate([39.9, 40.0, None, 61.3], 1):
    proceeds = ms is not None and ms >= 40
    prompt = ("DemoScreener's deterministic math pre-screener runs before any LLM call (analysis_pipeline.py): if math_score is "
              "missing/None, it fails closed (WAIT, no LLM calls); if math_score < 40 it returns WAIT without LLM calls; "
              "otherwise the ticker proceeds to the LLM stages.\n\nmath_score = %s\n\nDoes the ticker PROCEED to the LLM "
              "stages or get stopped with WAIT?" % ("None (unavailable)" if ms is None else ms))
    label_task("logic_mathgate_%02d" % i, "pipeline_gates", "analysis_pipeline.py math gate", prompt,
               ["PROCEED", "WAIT"], "PROCEED" if proceeds else "WAIT")

BULL = ("DemoScreener decides whether Stage 1 produced a bull case worth attacking with the bear model (analysis_pipeline._is_bull_case): "
        "only final_verdict EXECUTE or WAIT qualify (case/space-insensitive); a result clamped by a hard filter "
        "(_hard_filters set) is not a bull thesis; reasoning starting with 'HARD FAIL' is a rejection, not a thesis.")
BULL_CASES = [
    {"final_verdict": "WAIT", "reasoning": "Score 62, momentum mixed."},
    {"final_verdict": " execute ", "reasoning": "Strong setup."},
    {"final_verdict": "AWAIT", "reasoning": "Watching."},
    {"final_verdict": "WAIT", "reasoning": "HARD FAIL: liquidity_ok=false", "_hard_filters": ["liquidity"]},
    {"final_verdict": "AVOID", "reasoning": "Earnings tomorrow."},
    {"final_verdict": "EXECUTE", "reasoning": "HARD FAIL put/call ratio 2.4"},
]
for i, s1 in enumerate(BULL_CASES, 1):
    v = str(s1.get("final_verdict") or "").strip().upper()
    ok = v in ("EXECUTE", "WAIT") and not s1.get("_hard_filters") and not (s1.get("reasoning") or "").strip().upper().startswith("HARD FAIL")
    prompt = BULL + "\n\nStage 1 result:\n%s\n\nIs this a bull case for the bear model to attack? Answer YES or NO." % json.dumps(s1)
    label_task("logic_bullcase_%02d" % i, "pipeline_gates", "analysis_pipeline.py _is_bull_case", prompt, ["YES", "NO"],
               "YES" if ok else "NO")


# Core suite (kept within the 40-80 target). Everything else goes to logic_extra.jsonl (not graded by default).
CORE_DROP = {
    "stage1_rubric": ["logic_stage1_01", "logic_stage1_07", "logic_stage1_11", "logic_stage1_12", "logic_stage1_13", "logic_stage1_14"],
    "json_validation": ["logic_schema_s1_03", "logic_schema_s1_05", "logic_schema_s1_06", "logic_schema_s1_08"],
    "bear_review": ["logic_gate_02", "logic_gate_08"],
    "position_sizing": ["logic_combo_04", "logic_kelly_10", "logic_kelly_11", "logic_kelly_12"],
    "stops_risk_reward": ["logic_atr_stop_05", "logic_atr_stop_06", "logic_atr_stop_07", "logic_atr_stop_08",
                          "logic_rr_03", "logic_rr_04"],
    "stage2_rules": ["logic_stage2_03", "logic_stage2_04", "logic_stage2_06", "logic_stage2_07", "logic_stage2_10", "logic_stage2_16"],
    "trail_stop": ["logic_ratchet_06", "logic_ratchet_08", "logic_ratchet_09"],
    "multipliers": ["logic_tf_06", "logic_tf_07", "logic_sector_03"],
    "indicators": ["logic_roc_02", "logic_rsi_04", "logic_sma_03", "logic_volratio_02"],
    "pipeline_gates": ["logic_bullcase_02", "logic_mathgate_04", "logic_bullcase_05"],
}


def main():
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    drop = {i for v in CORE_DROP.values() for i in v}
    missing = drop - set(ids)
    assert not missing, missing
    core = [t for t in TASKS if t["id"] not in drop]
    extra = [t for t in TASKS if t["id"] in drop]
    sc = Scrubber()            # private names -> neutral text and synthetic tickers (refuses without the table)
    for path, rows in ((OUT, core), (OUT.with_name("logic_extra.jsonl"), extra)):
        with path.open("w", encoding="utf-8") as f:
            for t in rows:
                f.write(json.dumps(sc.task(t), ensure_ascii=False) + "\n")
    for name, rows in (("core", core), ("extra", extra)):
        cats = {}
        for t in rows:
            cats[t["category"]] = cats.get(t["category"], 0) + 1
        print("wrote %d %s logic tasks: %s" % (len(rows), name, cats))


if __name__ == "__main__":
    main()
