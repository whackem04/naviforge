#!/usr/bin/env python3
"""Tiny local shim between third-party eval harnesses and an OpenAI-compatible endpoint (stdlib only).

Why: EvalPlus and lm-evaluation-harness cannot easily send Citron's "reasoning_effort": "off", and EvalPlus
crashes on a null "content" (it calls .strip() on it). Qwen4 thinks by default, so a small max_tokens can
leave "content" empty and score 0.

The shim listens on 127.0.0.1 only, forwards every request to --upstream, and for JSON bodies:
  * adds "reasoning_effort": "off" unless the request already sets it or --keep-reasoning is given
  * sets "tbx_mode" to --mode (router mode: speed, retry, ...) unless the request already sets it
  * in chat-completion JSON responses only: replaces a null "content" with "" and, when content is empty but
    reasoning_content holds text, copies the text after the last "</think>" into content. Reasoning without a
    closing "</think>" (cut off mid-thought) is never promoted to an answer: content stays "" and the reply is
    counted as unterminated_reasoning. Counts are written to --stats
Non-JSON requests (GET /v1/models, /health) are passed through unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from naviforge.util import urlopen  # noqa: E402 - a loopback upstream never goes through an http_proxy

STAT_KEYS = ("requests", "null_content", "reasoning_only", "recovered_from_reasoning", "unterminated_reasoning",
             "finish_length")
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host"}


def is_chat_completion(path: str, ctype: str | None, data) -> bool:
    """Only chat-completion JSON is repaired; everything else is passed through byte for byte."""
    if not path.split("?", 1)[0].rstrip("/").endswith("/chat/completions"):
        return False
    if (ctype or "").split(";")[0].strip().lower() != "application/json":
        return False
    return isinstance(data, dict) and isinstance(data.get("choices"), list) and \
        data.get("object", "chat.completion") in ("chat.completion",)


def fix_response(data: dict, stats: dict) -> dict:
    for k in STAT_KEYS:
        stats.setdefault(k, 0)
    for ch in data.get("choices") or []:
        msg = ch.get("message") if isinstance(ch, dict) else None
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if content is None:
            msg["content"] = content = ""
            stats["null_content"] += 1
        if not str(content).strip():
            rc = msg.get("reasoning_content") or ""
            if rc.strip():
                stats["reasoning_only"] += 1
                if "</think>" in rc:
                    msg["content"] = rc.rsplit("</think>", 1)[-1].strip()
                    stats["recovered_from_reasoning"] += 1
                else:
                    stats["unterminated_reasoning"] += 1
        if ch.get("finish_reason") == "length":
            stats["finish_length"] += 1
    return data


def make_handler(upstream: str, mode: str | None, keep_reasoning: bool, timeout: float, stats: dict, lock,
                 force_max_tokens: int | None = None):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _proxy(self):
            # loopback-only helper: refuse browser cross-origin requests and non-JSON POST bodies
            if self.headers.get("Origin") is not None:
                self._send(403, json.dumps({"error": {"message": "shim: requests with an Origin header are refused"}}).encode())
                return
            n = int(self.headers.get("Content-Length") or 0)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if self.command == "POST" and n and ctype != "application/json":
                self._send(415, json.dumps({"error": {"message": "shim: Content-Type must be application/json"}}).encode())
                return
            body = self.rfile.read(n) if n else b""
            if body and "json" in (self.headers.get("Content-Type") or ""):
                try:
                    d = json.loads(body)
                    if isinstance(d, dict) and "messages" in d:
                        if not keep_reasoning and "reasoning_effort" not in d:
                            d["reasoning_effort"] = "off"
                        if mode and "tbx_mode" not in d:
                            d["tbx_mode"] = mode
                        if force_max_tokens:
                            # EvalPlus has no CLI flag for max_new_tokens (default 768); raise the budget here
                            d["max_tokens"] = max(int(d.get("max_tokens") or 0), force_max_tokens)
                            d.pop("max_completion_tokens", None)
                        body = json.dumps(d).encode()
                        with lock:
                            stats["requests"] += 1
                except ValueError:
                    pass
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            if body:
                hdrs["Content-Type"] = "application/json"
            req = urllib.request.Request(upstream + self.path, data=body or None, headers=hdrs, method=self.command)
            try:
                with urlopen(req, timeout=timeout) as r:
                    code, out, ctype = r.status, r.read(), r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                code, out, ctype = e.code, e.read(), e.headers.get("Content-Type", "application/json")
            except Exception as e:  # upstream down or timed out
                self._send(502, json.dumps({"error": {"message": f"shim upstream error: {e}"}}).encode())
                return
            if code == 200 and b'"choices"' in out:
                try:
                    d = json.loads(out)
                except ValueError:
                    d = None
                if is_chat_completion(self.path, ctype, d):
                    with lock:
                        fix_response(d, stats)
                    out = json.dumps(d).encode()
            self._send(code, out, ctype)

        do_GET = do_POST = _proxy

    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upstream", required=True, help="endpoint root, e.g. http://127.0.0.1:18099 (no /v1)")
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--mode", default=None, help="router mode to inject as tbx_mode (speed, retry, ...)")
    ap.add_argument("--keep-reasoning", action="store_true", help="do not add reasoning_effort=off")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--force-max-tokens", type=int, default=None,
                    help="raise max_tokens of every chat request to at least this value")
    ap.add_argument("--stats", default=None, help="write request/repair counters here on exit")
    a = ap.parse_args(argv)
    stats = {k: 0 for k in STAT_KEYS}
    lock = threading.Lock()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.upstream.rstrip("/"), a.mode, a.keep_reasoning,
                                                                a.timeout, stats, lock, a.force_max_tokens))
    srv.daemon_threads = True

    def stop(*_):
        if a.stats:
            with open(a.stats, "w") as fh:
                json.dump(stats, fh)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"shim on 127.0.0.1:{a.port} -> {a.upstream} mode={a.mode}", flush=True)
    srv.serve_forever()
    if a.stats:
        with open(a.stats, "w") as fh:
            json.dump(stats, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
