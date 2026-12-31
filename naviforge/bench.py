"""Benchmarks.

  tbx bench http   --url URL      endpoint-level speed (TTFT, emitted tok/s) for ANY OpenAI-compatible backend
  tbx bench phase0 [PHASE0_ARGS]  runs bench/phase0-run.sh (reference-rig guards included); all arguments
                                  are passed through (--dry-run, --quick, --gpu N, --card cardN, ...)
  tbx bench table  RESULTS_DIR    renders a phase0 results folder (summary *.json, or the step *.out files of
                                  older runs) as a Markdown table; exit 1 if it finds no rows
  tbx bench summarize RESULTS_DIR writes one summary <label>.json per phase0 step output (phase0 does this itself)
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import os
import statistics
import sys
import subprocess
import time
import urllib.request
from pathlib import Path

from . import util
from .util import checkout_file

PROMPTS = {
    "short-code": "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into seconds. Include tests.",
    "short-prose": "Explain how HTTP/2 flow control works, including connection and stream windows, in about 300 words.",
}


def chat_once(url: str, prompt: str, max_tokens: int, temperature: float, key: str | None, model: str) -> dict:
    """Send one streaming chat completion; return timings (TTFT, total), token counts and the text."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "stream": True}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    t0 = time.perf_counter()
    ttft = None
    pieces = 0
    usage = None
    with util.urlopen(req, timeout=900) as r:   # no proxy for a loopback endpoint
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    pieces += 1
    total = time.perf_counter() - t0
    toks = (usage or {}).get("completion_tokens") or pieces
    gen_time = max(total - (ttft or 0), 1e-9)
    return {"ttft_s": round(ttft or total, 3), "total_s": round(total, 3), "completion_tokens": toks,
            "decode_tok_s": round(max(toks - 1, 0) / gen_time, 2), "token_count_source": "usage" if usage else "chunks"}


def http_bench(url: str, runs: int, max_tokens: int, temperature: float, key_env: str | None, model: str) -> dict:
    """Run the HTTP speed benchmark against an OpenAI-compatible endpoint and return the summary."""
    key = os.environ.get(key_env) if key_env else None
    res = {}
    for name, prompt in PROMPTS.items():
        samples = [chat_once(url, prompt, max_tokens, temperature, key, model) for _ in range(runs)]
        res[name] = {"median_decode_tok_s": statistics.median(s["decode_tok_s"] for s in samples),
                     "median_ttft_s": statistics.median(s["ttft_s"] for s in samples), "samples": samples}
    return res


HEADER = ["| label | backend | gpus | quant | ctx | prompt | PP tok/s | TG tok/s | tokens/round | peak VRAM GiB |",
          "|---|---|---|---|---:|---|---:|---:|---:|---:|"]
STEP_ORDER = ["citron-python-256k-ordinary", "citron-python-256k-dflash", "citron-english-256k-ordinary",
              "citron-english-256k-dflash", "citron-python-64k-dflash", "citron-llama-python-64k",
              "llamabench-iq4xs-1card", "llamabench-q4kxl-2card-layer", "llamabench-q4kxl-2card-layer-ub1024",
              "llamabench-q4kxl-2card-layer-ub2048", "llamaserver-q4kxl-2card-layer-mtp"]


def _step_meta(label: str) -> dict:
    """backend, gpus, quant, ctx and prompt of a phase0 step, from its name."""
    m = {"backend": "-", "gpus": "-", "quant": "-", "ctx": "-", "prompt": "-"}
    if label.startswith(("llamabench", "llamaserver")):
        m["backend"] = "llama-bench" if label.startswith("llamabench") else "llama-server"
        m["gpus"] = "2 (layer split)" if "2card" in label else "1"
        m["quant"] = "IQ4_XS" if "iq4xs" in label else ("Q4_K_XL" if "q4kxl" in label else "-")
        return m
    if label.startswith("ramsweep"):
        m.update(backend="citron dflash (RAM sweep)", gpus="1", quant="IQ3_XXS", ctx="262144", prompt="python")
        return m
    if label.startswith("citron"):
        parts = label.split("-")
        m["backend"] = "citron-llama" if label.startswith("citron-llama") else "citron " + parts[-1]
        m["gpus"], m["quant"] = "1", "IQ3_XXS"
        for x in parts:
            if x in ("python", "english", "code"):
                m["prompt"] = x
            if re.fullmatch(r"\d+k", x):
                m["ctx"] = str(int(x[:-1]) * 1024)
    return m


def _num(x) -> str:
    if x is None or x == "":
        return "-"
    try:
        return f"{float(x):.1f}"
    except (TypeError, ValueError):
        return str(x)


def _last(pattern: str, text: str, flags: int = re.M):
    hits = re.findall(pattern, text, flags)
    return hits[-1] if hits else None


def parse_citron_out(label: str, text: str) -> list[dict]:
    """One row from a citron-bench step output (.out), or [] if it has no speed line.

    Formats seen (real outputs):
      prompt eval 65024 tokens in 17.651 s (3683.9 tokens/s)
      decode 177.213 emitted tokens/s after first token                  (ordinary)
      prompt 65024, first token 17.123 s (...), 256 emitted, 291.24 emitted tokens/s   (dflash)
      65 rounds, 190/321 accepted, 3.923 emitted tokens/round            (dflash)
      ... common_perf_print: prompt eval time = ... ms / 65024 tokens (...,  1562.92 tokens per second)   (llama)
      ... common_perf_print:        eval time = ... ms /   255 runs   (...,    86.26 tokens per second)
      RX 7900 ... VRAM, sampled every 50 ms: 0.026 GiB baseline, 18.181 GiB peak, ...
    """
    pp = _last(r"^prompt eval \d+ tokens in [0-9.]+ s \(([0-9.]+) tokens/s\)", text)
    if pp is None:
        pp = _last(r"prompt eval time =\s*[0-9.]+ ms /\s*\d+ tokens \([^)]*?([0-9.]+) tokens per second\)", text)
    tg = _last(r"^decode ([0-9.]+) emitted tokens/s", text)                       # ordinary
    if tg is None:
        tg = _last(r"^prompt \d+, first token [^\n]*?, \d+ emitted, ([0-9.]+) emitted tokens/s", text)   # dflash
    if tg is None:                                                               # llama.cpp perf print
        tg = _last(r"common_perf_print:\s+eval time =\s*[0-9.]+ ms /\s*\d+ (?:runs|tokens)\s*\([^)]*?([0-9.]+) tokens per second\)", text)
    if pp is None and tg is None:
        return []
    prompt_tokens = _last(r"^prompt eval (\d+) tokens", text) or _last(r"prompt eval time =\s*[0-9.]+ ms /\s*(\d+) tokens", text)
    row = {"label": label, **_step_meta(label), "pp_tok_s": pp, "tg_tok_s": tg,
           "tokens_per_round": _last(r"([0-9.]+) emitted tokens/round", text),
           "peak_vram_gib": _last(r"VRAM, sampled every [^\n]*?([0-9.]+) GiB peak", text)}
    if prompt_tokens and row["prompt"] != "-":
        row["prompt"] = f"{row['prompt']} ({prompt_tokens})"
    return [row]


def _llama_bench_json(text: str) -> list[dict]:
    """The JSON array in a llama-bench -o json output (which may start with backend log lines)."""
    i = text.find("[")
    while i != -1:
        try:
            data, _ = json.JSONDecoder().raw_decode(text[i:])
            if isinstance(data, list) and all(isinstance(x, dict) for x in data):
                return data
        except json.JSONDecodeError:
            pass
        i = text.find("[", i + 1)
    return []


def parse_llamabench_out(label: str, text: str) -> list[dict]:
    """One row per llama-bench test: pp for n_prompt > 0, tg for n_gen > 0."""
    rows = []
    for r in _llama_bench_json(text):
        n_prompt, n_gen = int(r.get("n_prompt") or 0), int(r.get("n_gen") or 0)
        if n_prompt and not n_gen:
            kind, prompt = "pp", f"pp{n_prompt}"
        elif n_gen and not n_prompt:
            kind, prompt = "tg", f"tg{n_gen}"
        else:
            kind, prompt = "pg", f"pp{n_prompt}+tg{n_gen}"
        ub = r.get("n_ubatch")
        if isinstance(ub, int) and ub != 512:   # a -ub sweep: the rows differ only in the micro-batch size
            prompt += f" ub{ub}"
        meta = _step_meta(label)
        model_type = str(r.get("model_type") or "")
        if meta["quant"] == "-" and model_type:
            meta["quant"] = model_type
        rows.append({"label": label, **meta, "prompt": prompt,
                     "pp_tok_s": r.get("avg_ts") if kind in ("pp", "pg") else None,
                     "tg_tok_s": r.get("avg_ts") if kind in ("tg", "pg") else None,
                     "tokens_per_round": None, "peak_vram_gib": None})
    return rows


def parse_spec_ab_out(label: str, text: str) -> list[dict]:
    """Rows from bench/spec_ab.py's summary (its last JSON line): plain and speculative decoding per prompt size.
    tokens/round is accepted drafts per verification round plus one; it stays empty when nothing was drafted."""
    summary = None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                summary = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(summary, dict) and isinstance(summary.get("configs"), dict):
                break
            summary = None
    if summary is None:
        return []
    rows = []
    for name, entries in summary["configs"].items():
        for e in entries if isinstance(entries, list) else []:
            if not isinstance(e, dict) or "error" in e:
                continue
            meta = _step_meta(label)
            meta.update(backend="llama-server " + (f"spec {summary.get('spec', '?')}" if name == "spec" else "plain"),
                        ctx=str(summary.get("ctx", "-")))
            rows.append({"label": label, **meta, "prompt": f"chat {e.get('prompt_tokens', '?')} tok",
                         "pp_tok_s": e.get("pp_tok_s"), "tg_tok_s": e.get("tg_tok_s"),
                         "tokens_per_round": e.get("tokens_per_round"), "peak_vram_gib": None})
    return rows


def _parse_step(label: str, text: str) -> list[dict]:
    """Table rows of one phase0 step output, by the kind of step its name says it is."""
    if label.startswith("llamabench"):
        return parse_llamabench_out(label, text)
    if label.startswith("llamaserver"):
        return parse_spec_ab_out(label, text)
    return parse_citron_out(label, text)


_STEP_LINE = re.compile(
    r"\[(?:(\d{4}-\d\d-\d\d)[ T])?(\d\d:\d\d:\d\d)(?:\.\d+)?(?:(Z)| ?([^\]]*))?\] (>>>|<<<) (\S+)")
_UTC_ZONES = {"", "Z", "UTC", "GMT", "UCT", "+0000", "+00:00", "Etc/UTC"}
_HALF_DAY = 12 * 3600


def _step_windows(log_path: Path, first_sample: float) -> dict[str, tuple[float, float]]:
    """(start, end) epoch seconds of every step from the >>>/<<< lines of run.log.

    Stamps are HH:MM:SS (optionally with a zone name) or full 'YYYY-MM-DD HH:MM:SS' / ISO 'YYYY-MM-DDTHH:MM:SSZ'.
    phase0-run.sh writes 'YYYY-MM-DD HH:MM:SS UTC'. Older runs wrote time-only stamps in the rig's own zone
    (date '+%H:%M:%S %Z'): UTC (or no zone) is read as UTC, the zone of the machine running this as local time, and
    any other zone is skipped (no window is better than one shifted by hours onto another step's samples; taking
    every stamp as UTC left a US or Indian rig with no peaks at all). Time-only stamps are placed on the date of
    the first CSV sample in their zone; when the clock runs backwards by more than 12 h the run crossed midnight and
    the date advances by one day. A time-only stamp more than 12 h after the first sample means sampling began just
    after midnight, so that stamp belongs to the previous day."""
    import time as _time
    windows: dict[str, tuple[float, float]] = {}
    start: dict[str, float] = {}
    local_zones = {z for z in _time.tzname if z}
    shift = 0
    prev: float | None = None
    for ln in log_path.read_text(errors="replace").splitlines():
        m = _STEP_LINE.match(ln)
        if not m:
            continue
        date_s, hms, z, zone, kind, name = m.groups()
        zone = "Z" if z else (zone or "").strip()
        if zone in _UTC_ZONES:
            tz = datetime.timezone.utc
        elif zone in local_zones:
            tz = None                               # this machine's zone: naive -> local with astimezone()
        else:
            continue
        tod = datetime.time.fromisoformat(hms)

        def stamp(day: datetime.date) -> float:
            dt = datetime.datetime.combine(day, tod, tz) if tz else datetime.datetime.combine(day, tod).astimezone()
            return dt.timestamp()
        if date_s:
            ts = stamp(datetime.date.fromisoformat(date_s))
        else:
            day = (datetime.datetime.fromtimestamp(first_sample, tz) if tz else
                   datetime.datetime.fromtimestamp(first_sample)).date()
            ts = stamp(day) + shift
            if prev is None:
                if ts - first_sample > _HALF_DAY:
                    ts -= 86400
            elif ts < prev - _HALF_DAY:
                shift += 86400
                ts += 86400
            prev = ts if prev is None else max(prev, ts)
        if kind == ">>>":
            start[name] = ts
        elif name in start:
            windows[name] = (start[name], ts)
    return windows


def _vram_peaks(results: Path) -> dict[str, float]:
    """Peak VRAM (GiB, summed over the sampled cards) per step, from vram.csv and the >>>/<<< lines of run.log.

    run.log stamps are HH:MM:SS in the run's TZ (or full UTC timestamps); vram.csv stamps are epoch seconds.
    Both are taken as UTC. Runs that cross midnight UTC are handled by _step_windows."""
    csv_path, log_path = results / "vram.csv", results / "run.log"
    if not (csv_path.is_file() and log_path.is_file()):
        return {}
    try:
        lines = csv_path.read_text().splitlines()
        samples = []
        for ln in lines[1:]:
            parts = ln.split(",")
            try:
                samples.append((float(parts[0]), sum(int(x) for x in parts[1:] if x.strip())))
            except ValueError:
                continue
        if not samples:
            return {}
        peaks = {}
        for name, (t0, t1) in _step_windows(log_path, samples[0][0]).items():
            seg = [v for t, v in samples if t0 - 1 <= t <= t1 + 1]
            if seg:
                peaks[name] = max(seg) / 2**30
        return peaks
    except (OSError, ValueError):
        return {}


def _temp_peaks(results: Path) -> dict[str, float]:
    """Peak junction temperature (C, max over sampled cards) per step, from thermal.csv + run.log
    or per-step <label>.thermal.json files written by naviforge.thermal --peak-out."""
    peaks: dict[str, float] = {}
    for p in sorted(results.glob("*.thermal.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            v = data.get("peak_junction_c") if isinstance(data, dict) else None
            if _is_number(v):
                peaks[p.name[:-len(".thermal.json")]] = float(v)
        except (OSError, json.JSONDecodeError):
            continue
    csv_path, log_path = results / "thermal.csv", results / "run.log"
    if not (csv_path.is_file() and log_path.is_file()):
        return peaks
    try:
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        samples = []
        for ln in lines[1:]:
            parts = ln.split(",")
            vals = []
            for x in parts[1:]:
                if x.strip():
                    try:
                        vals.append(float(x))
                    except ValueError:
                        pass
            if vals:
                try:
                    samples.append((float(parts[0]), max(vals)))
                except ValueError:
                    continue
        if not samples:
            return peaks
        for name, (t0, t1) in _step_windows(log_path, samples[0][0]).items():
            seg = [v for t, v in samples if t0 - 1 <= t <= t1 + 1]
            if seg and name not in peaks:
                peaks[name] = max(seg)
        return peaks
    except (OSError, ValueError):
        return peaks


def _json_rows(p: Path) -> list[dict]:
    try:
        r = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(r, dict) and isinstance(r.get("rows"), list):
        return [x for x in r["rows"] if isinstance(x, dict) and "label" in x]
    if isinstance(r, dict) and "label" in r:
        return [r]
    if isinstance(r, list) and all(isinstance(x, dict) for x in r):
        if all("label" in x for x in r):   # summary written by summarize(): a list of table rows
            return list(r)
        return parse_llamabench_out(p.stem, p.read_text())   # a llama-bench -o json array saved as <label>.json
    return []


def collect_rows(results_dir: str) -> list[dict]:
    """Table rows for a results directory: summary JSON files first, then step outputs (.out) for steps that
    have no summary JSON (older phase0 runs wrote only .out/.txt/.log)."""
    d = Path(results_dir)
    rows, seen = [], set()
    for p in sorted(d.glob("*.json")):
        got = _json_rows(p)
        if got:
            rows += got
            seen.add(p.stem)
            seen.update(str(x.get("label")) for x in got)
    for p in sorted(d.glob("*.out")):
        label = p.stem
        if label in seen or label == "rake-compile":
            continue
        rows += _parse_step(label, p.read_text(errors="replace"))
    peaks = _vram_peaks(d)
    tpeaks = _temp_peaks(d)
    for r in rows:
        lbl = str(r.get("label"))
        if r.get("peak_vram_gib") in (None, "", "-") and lbl in peaks:
            r["peak_vram_gib"] = peaks[lbl]
        if r.get("peak_junction_c") in (None, "", "-") and lbl in tpeaks:
            r["peak_junction_c"] = tpeaks[lbl]
    order = {n: i for i, n in enumerate(STEP_ORDER)}
    rows.sort(key=lambda r: order.get(str(r.get("label")), len(order)))   # stable: keeps file order otherwise
    return rows


def render_rows(rows: list[dict]) -> str:
    has_temp = any(_is_number(r.get("peak_junction_c")) for r in rows)
    out = ([HEADER[0] + " peak °C |", HEADER[1] + "---:|"] if has_temp else list(HEADER))
    for r in rows:
        line = "| {label} | {backend} | {gpus} | {quant} | {ctx} | {prompt} | {pp} | {tg} | {tpr} | {vram} |".format(
            label=r.get("label"), backend=r.get("backend", "-"), gpus=r.get("gpus", "-"), quant=r.get("quant", "-"),
            ctx=r.get("ctx", "-"), prompt=r.get("prompt", "-"), pp=_num(r.get("pp_tok_s")), tg=_num(r.get("tg_tok_s")),
            tpr=f"{float(r['tokens_per_round']):.2f}" if _is_number(r.get("tokens_per_round")) else "-",
            vram=f"{float(r['peak_vram_gib']):.2f}" if _is_number(r.get("peak_vram_gib")) else "-")
        if has_temp:
            tc = f"{float(r['peak_junction_c']):.1f}" if _is_number(r.get("peak_junction_c")) else "—"
            line += f" {tc} |"
        out.append(line)
    return "\n".join(out)


def _is_number(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def table(results_dir: str) -> str:
    """Render a phase0 results directory (summary JSON files and/or step outputs) as a Markdown table."""
    return render_rows(collect_rows(results_dir))


def summarize(results_dir: str) -> list[Path]:
    """Write <label>.json (a list of rows) for every step output in results_dir; returns the files written."""
    d = Path(results_dir)
    written = []
    peaks = _vram_peaks(d)
    tpeaks = _temp_peaks(d)
    for p in sorted(d.glob("*.out")):
        label = p.stem
        if label == "rake-compile":
            continue
        rows = _parse_step(label, p.read_text(errors="replace"))
        if not rows:
            continue
        for r in rows:
            if r.get("peak_vram_gib") in (None, "") and label in peaks:
                r["peak_vram_gib"] = round(peaks[label], 3)
            elif _is_number(r.get("peak_vram_gib")):
                r["peak_vram_gib"] = float(r["peak_vram_gib"])
            if r.get("peak_junction_c") in (None, "") and label in tpeaks:
                r["peak_junction_c"] = round(tpeaks[label], 1)
            elif _is_number(r.get("peak_junction_c")):
                r["peak_junction_c"] = float(r["peak_junction_c"])
            for k in ("pp_tok_s", "tg_tok_s", "tokens_per_round"):
                if _is_number(r.get(k)):
                    r[k] = float(r[k])
        out = d / f"{label}.json"
        out.write_text(json.dumps(rows, indent=1) + "\n")
        written.append(out)
    return written


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx bench."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["phase0"] and not any(x in ("-h", "--help") for x in argv[1:]):
        # every other argument goes to bench/phase0-run.sh unchanged (--quick, --gpu N, --card cardN, --two-card,
        # --ram-sweep, --rig FILE, --rig-guards, --allow-prod-down, --dry-run); a lone "--" separator is dropped.
        # argparse REMAINDER rejected flags placed before the first positional ("unrecognized arguments: --quick").
        rest = [x for x in argv[1:] if x != "--"]
        script = checkout_file("bench/phase0-run.sh", "tbx bench phase0")
        return subprocess.call(["bash", str(script), *rest])
    ap = argparse.ArgumentParser(prog="tbx bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("http")
    h.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:18099")
    h.add_argument("--runs", type=int, default=3, help="measured requests (default 3)")
    h.add_argument("--max-tokens", type=int, default=256, help="tokens to generate per request (default 256)")
    h.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0)")
    h.add_argument("--key-env", help="env var holding an API key (value never printed)")
    h.add_argument("--model", default="default", help="model name sent in the request (default: default)")
    h.add_argument("--out", help="write the result JSON here")
    p0 = sub.add_parser("phase0")
    p0.add_argument("--dry-run", action="store_true", help="print the phase0 plan without GPU work")
    p0.add_argument("args", nargs=argparse.REMAINDER, metavar="PHASE0_ARGS",
                    help="passed to bench/phase0-run.sh (--gpu N, --card cardN, --two-card, --quick, ...)")
    t = sub.add_parser("table")
    t.add_argument("results_dir", help="phase0 results directory (summary JSON files and/or step .out files)")
    s = sub.add_parser("summarize")
    s.add_argument("results_dir", help="phase0 results directory; writes <label>.json per step output")
    a = ap.parse_args(argv)
    if a.cmd == "http":
        res = http_bench(a.url, a.runs, a.max_tokens, a.temperature, a.key_env, a.model)
        text = json.dumps(res, indent=1)
        if a.out:
            Path(a.out).write_text(text)
        for k, v in res.items():
            print(f"{k}: decode {v['median_decode_tok_s']} tok/s, TTFT {v['median_ttft_s']} s")
        return 0
    if a.cmd == "phase0":   # only reached for -h/--help
        script = checkout_file("bench/phase0-run.sh", "tbx bench phase0")
        cmd = ["bash", str(script)] + (["--dry-run"] if a.dry_run else []) + a.args
        return subprocess.call(cmd)
    if a.cmd == "summarize":
        written = summarize(a.results_dir)
        print(f"wrote {len(written)} summary file(s) in {a.results_dir}")
        return 0 if written else 1
    if not Path(a.results_dir).is_dir():
        print(f"tbx bench table: {a.results_dir} is not a directory", file=sys.stderr)
        return 2
    rows = collect_rows(a.results_dir)
    print(render_rows(rows))
    if not rows:
        print(f"warning: tbx bench table: no benchmark rows found in {a.results_dir} (no summary *.json with a label, "
              "no parsable step *.out)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
