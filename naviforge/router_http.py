"""The router's HTTP side: media types, CORS origin checks, streaming chunks, the request handler, preset loading
and listen-address parsing (stdlib only). Re-exported by naviforge.router; import from there."""
from __future__ import annotations

import hmac
import json
import math
import socket
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .router_backend import RequestRejected, error_status, message_text, tool_calls_of, with_failover

if TYPE_CHECKING:   # annotations only; router.py imports this module
    from .router import Router


def parse_media_type(value: str | None) -> tuple[str, dict]:
    """'Application/JSON; charset="UTF-8"' -> ('application/json', {'charset': 'utf-8'}); '' -> ('', {})."""
    parts = (value or "").split(";")
    mtype = parts[0].strip().lower()
    params = {}
    for p in parts[1:]:
        k, sep, v = p.partition("=")
        if sep:
            params[k.strip().lower()] = v.strip().strip('"').strip().lower()
    return mtype, params


_DEFAULT_PORTS = {"http": 80, "https": 443}
CORS_ALLOW_HEADERS = "Content-Type, Authorization, X-TBX-Mode, X-TBX-Route, X-TBX-Reasoning"
CORS_EXPOSE = "X-TBX-Route, X-TBX-Route-Source, X-TBX-Route-Mode, X-TBX-Reasoning, X-TBX-Failover"


def normalize_origin(origin: str) -> str | None:
    """scheme://host[:port] with scheme and host lower-cased, the scheme's default port dropped and no trailing
    slash; "null" stays "null". None when it is not an origin (no scheme or host, a path, query, user info...)."""
    o = origin.strip()
    if o.lower() == "null":
        return "null"
    try:
        u = urlsplit(o)
        port = u.port
    except ValueError:
        return None
    if not u.scheme or not u.hostname or u.path not in ("", "/") or u.query or u.fragment or "@" in u.netloc:
        return None
    scheme, host = u.scheme.lower(), u.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        return f"{scheme}://{host}:{port}"
    return f"{scheme}://{host}"


def origin_allowed(origin: str | None, allowed: set) -> bool:
    """No Origin header: not a browser cross-site request, allowed. "null" (sandboxed iframes, file:// pages,
    some redirects) is refused unless "null" itself is allowlisted. Anything else must match an allowlisted origin
    after normalize_origin (allowed holds normalised entries)."""
    if origin is None:
        return True
    n = normalize_origin(origin)
    return n is not None and n in allowed


def sse_chunk(out: dict) -> dict:
    """A whole non-streamed reply as one streaming chunk (modes that cannot stream: best_of_n, retry, verifier).
    Keeps tool calls (with the per-call index streaming clients need), a legacy function_call, reasoning text,
    usage and the real finish_reason; content is left out when the reply is only a tool call."""
    ch = (out.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    delta: dict = {"role": "assistant"}
    text = message_text(out)
    if text or not (msg.get("tool_calls") or msg.get("function_call")):
        delta["content"] = text
    if msg.get("reasoning_content"):
        delta["reasoning_content"] = msg["reasoning_content"]
    if msg.get("tool_calls"):
        delta["tool_calls"] = [{**tc, "index": tc.get("index", i)} for i, tc in enumerate(msg["tool_calls"])]
    elif msg.get("function_call"):
        delta["function_call"] = msg["function_call"]
    finish = ch.get("finish_reason") or ("tool_calls" if tool_calls_of(out) else "stop")
    chunk = {"id": out.get("id", "tbx"), "object": "chat.completion.chunk", "model": out.get("model"),
             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "tbx": out.get("tbx")}
    if out.get("usage"):
        chunk["usage"] = out["usage"]
    return chunk


def parse_body(raw: bytes) -> dict:
    """A request body as a JSON object, standard JSON only (ValueError otherwise, answered with 400).

    Python's json accepts NaN, Infinity and -Infinity and turns a number like 1e400 into inf; int() of that raised
    OverflowError, which no except clause expected: "tbx_n": 1e400, or "max_tokens": 1e400 on a split logic route,
    closed the connection without a reply and printed a traceback, and retry mode answered 500 for the client's
    mistake. A body nested deeper than the parser's recursion limit raised RecursionError the same way."""
    def finite(text: str) -> float:
        v = float(text)
        if not math.isfinite(v):
            raise ValueError(f"number {text[:40]} is out of range")
        return v

    def not_json(name: str):
        raise ValueError(f"{name} is not valid JSON")
    try:
        body = json.loads(raw or b"{}", parse_float=finite, parse_constant=not_json)
    except RecursionError:
        raise ValueError("request body is nested too deeply") from None
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    return body


def split_headers(info: dict) -> dict:
    """Response headers reporting the split route decision."""
    return {"X-TBX-Route": info["route"], "X-TBX-Route-Source": info["source"], "X-TBX-Route-Mode": info["mode"],
            "X-TBX-Reasoning": info["reasoning"]}


def make_handler(router: Router):
    """Build the HTTP request handler class bound to a router."""
    class H(BaseHTTPRequestHandler):
        server_version = "rx7900-toolbox-router/0.1"

        def log_message(self, fmt, *args):  # keep logs short; never log headers (may carry keys)
            print("[router] " + (fmt % args))

        def _send(self, code: int, obj: dict, extra: dict | None = None) -> None:
            data = json.dumps(obj).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (extra or {}).items():
                    self.send_header(k, str(v))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # The client went away before the reply (e.g. it closed while its body was still being read and
                # the 408 is written to a reset connection). Nothing to report: without this the error escaped to
                # socketserver.handle_error, which printed a traceback from the handler thread, and a daemon
                # thread still writing to stderr at interpreter shutdown can abort the process.
                self.close_connection = True

        timeout = router.read_timeout   # socket timeout: a slow or stalled client cannot pin a thread

        def end_headers(self):
            # CORS: echo only an allowlisted Origin (exact match after normalize_origin); never a wildcard
            origin = self.headers.get("Origin") if self.headers is not None else None
            if origin is not None and origin_allowed(origin, router.allowed_origins):
                self.send_header("Access-Control-Allow-Origin", normalize_origin(origin))
                self.send_header("Access-Control-Expose-Headers", CORS_EXPOSE)
                self.send_header("Vary", "Origin")
            super().end_headers()

        def do_OPTIONS(self):
            """CORS preflight: 204 for an allowlisted Origin, 403 otherwise. Carries no body and needs no token
            (browsers never send credentials on a preflight); the real request is still checked as usual."""
            origin = self.headers.get("Origin")
            self.close_connection = True
            if origin is None or not origin_allowed(origin, router.allowed_origins):
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", CORS_ALLOW_HEADERS)
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authorized(self) -> bool:
            if not router.auth_token:
                return True
            got = self.headers.get("Authorization") or ""
            want = "Bearer " + router.auth_token
            return hmac.compare_digest(got.encode(), want.encode())

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                h = router.health()
                return self._send(200 if h["status"] == "ok" else 503, h)
            if not self._authorized():
                return self._send(401, {"error": "missing or wrong bearer token"})
            if self.path == "/v1/models":
                return self._send(200, router.models())
            if self.path == "/metrics":
                data = router.prometheus_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return None
            return self._send(404, {"error": "not found"})

        def _reject_unsafe(self) -> tuple[int, str] | None:
            """Refuse browser cross-origin requests and non-JSON bodies before reading anything."""
            if not origin_allowed(self.headers.get("Origin"), router.allowed_origins):
                return 403, "requests with an Origin header are refused (add it to router.allowed_origins to allow)"
            if self.headers.get("Transfer-Encoding") is not None:
                # chunked bodies are not supported; with Content-Length also present the framing would be ambiguous
                return 501, "Transfer-Encoding is not supported; send a Content-Length body"
            mtype, params = parse_media_type(self.headers.get("Content-Type"))
            if mtype != "application/json":
                return 415, "Content-Type must be application/json"
            if params.get("charset", "utf-8") not in ("utf-8", "utf8"):
                return 415, "Content-Type charset must be utf-8"
            vals = self.headers.get_all("Content-Length") or []
            if not vals:
                return 411, "Content-Length required"
            # RFC 9110: Content-Length is 1*DIGIT. int() would also accept "+45", "4_5", "-0" and non-ASCII digits.
            parts = [v.strip() for val in vals for v in val.split(",")]
            if not all(v.isascii() and v.isdigit() for v in parts):
                return 400, "bad Content-Length"
            # int() refuses strings of more than 4,300 digits, leading zeros included: such a header got no reply
            # and a traceback. 18 significant digits is far above any max_body_bytes.
            sizes = {int(v.lstrip("0") or "0") if len(v.lstrip("0")) <= 18 else -1 for v in parts}
            if len(sizes) > 1:
                return 400, "conflicting Content-Length headers"
            n = sizes.pop()
            if n < 0 or n > router.max_body_bytes:
                return 413, f"body larger than router.max_body_bytes ({router.max_body_bytes})"
            self.body_length = n
            return None

        def _read_body(self, n: int) -> bytes:
            """Read exactly n bytes under one overall deadline (router.read_timeout), so a client trickling a byte
            at a time cannot hold the thread for longer than that. A short body (EOF) is a 400, not parsed."""
            deadline = time.monotonic() + router.read_timeout
            buf = bytearray()
            try:
                while len(buf) < n:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise RequestRejected(408, f"request body not received within router.read_timeout ({router.read_timeout:g} s)")
                    self.connection.settimeout(left)
                    try:
                        chunk = self.rfile.read1(n - len(buf))
                    except TimeoutError:
                        raise RequestRejected(408, f"request body not received within router.read_timeout ({router.read_timeout:g} s)") from None
                    if not chunk:
                        raise RequestRejected(400, f"request body shorter than Content-Length ({len(buf)} of {n} bytes)")
                    buf += chunk
            finally:
                self.connection.settimeout(router.read_timeout)
            return bytes(buf)

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                return self._send(404, {"error": "not found"})
            if not self._authorized():
                self.close_connection = True
                return self._send(401, {"error": "missing or wrong bearer token"})
            bad = self._reject_unsafe()
            if bad:
                self.close_connection = True
                return self._send(bad[0], {"error": bad[1]})
            split = None
            try:
                raw = self._read_body(self.body_length)  # set by _reject_unsafe
            except RequestRejected as e:
                self.close_connection = True   # the stream position is unknown; never reuse this connection
                return self._send(e.status, {"error": str(e)})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True   # the client reset the connection while its body was being read
                return
            try:
                body = parse_body(raw)
                mode = router.mode_of(body, self.headers.get("X-TBX-Mode"))
                if mode == "split":
                    split = router.resolve_split(body, self.headers)
                    mode = split["mode"]
                router.check_request(body, mode)
            except RequestRejected as e:
                return self._send(e.status, {"error": str(e)})
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 - any other error (a TypeError from "messages": true on a split
                # route, say) still gets its mapped status: never a dropped connection and a traceback
                code, msg = error_status(e)
                return self._send(code, {"error": msg})
            hdrs = split_headers(split) if split else None
            route_lbl = split["route"] if split else "direct"
            t0 = time.monotonic()
            stream = bool(body.get("stream"))
            try:
                if stream and mode in ("speed", "quality"):
                    self._proxy_stream(mode, body, hdrs)
                    router.record_request(route_lbl, mode, 200, time.monotonic() - t0)
                    return None
                out = router.complete(self.path, body, mode)
            except Exception as e:  # noqa: BLE001 - mapped to a precise status
                code, msg = error_status(e)
                router.record_request(route_lbl, mode, code, time.monotonic() - t0)
                return self._send(code, {"error": msg}, hdrs)
            usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
            tbx_meta = out.get("tbx") if isinstance(out.get("tbx"), dict) else {}
            router.record_request(route_lbl, mode, 200, time.monotonic() - t0,
                                  backend=tbx_meta.get("backend"),
                                  completion_tokens=usage.get("completion_tokens"))   # validated there
            if split:
                out.setdefault("tbx", {})["split"] = split
                print(f"[router] split route={split['route']} source={split['source']} mode={mode} "
                      f"reasoning={split['reasoning']} max_tokens={split['max_tokens']}")
            if tbx_meta.get("failover"):
                fo = tbx_meta["failover"]
                print(f"[router] failover: {fo['from']} failed ({fo['reason']}), answered by {tbx_meta.get('backend')}")
            if stream:
                return self._sse_single(out, hdrs)
            return self._send(200, out, hdrs)

        def _proxy_stream(self, mode: str, body: dict, extra: dict | None = None):
            """Connect to the backend first, so connect/HTTP errors still get a clean JSON status; once the
            200 and SSE headers are out, a failure is reported as an SSE error event."""
            deadline = time.monotonic() + router.stream_deadline
            # socket timeout = idle limit: each read waits at most stream_idle_timeout for the next bytes. The open
            # raises before any byte goes out, so a backend that refuses or drops it can still fail over; the
            # backend stays reserved (counted under the pick lock) until the finally below.
            r, b, failed_over = with_failover(
                router, mode, lambda b: b.open_stream(self.path, body, timeout=router.stream_idle_timeout), keep=True)
            try:
                if failed_over:
                    print(f"[router] failover: {failed_over['from']} failed ({failed_over['reason']}), streaming from {b.name}")
                with r:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")   # nginx would otherwise hold the stream back
                    if failed_over:
                        self.send_header("X-TBX-Failover", failed_over["from"])
                    for k, v in (extra or {}).items():
                        self.send_header(k, str(v))
                    self.end_headers()
                    def fail(msg: str, kind: str):
                        err = {"error": {"message": msg, "type": kind}}
                        self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
                        self.close_connection = True
                    try:
                        while True:
                            if time.monotonic() > deadline:
                                fail(f"stream exceeded router.stream_deadline ({router.stream_deadline:g} s)",
                                     "stream_deadline")
                                break
                            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return   # client went away
                    except TimeoutError:
                        fail(f"no data from the backend for router.stream_idle_timeout "
                             f"({router.stream_idle_timeout:g} s)", "stream_idle_timeout")
                    except Exception as e:  # noqa: BLE001 - headers already sent: report in-band
                        _, msg = error_status(e)
                        fail(msg, "upstream_stream_error")
            finally:
                b.release()

        def _sse_single(self, out: dict, extra: dict | None = None):
            chunk = sse_chunk(out)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Accel-Buffering", "no")
            for k_, v_ in (extra or {}).items():
                self.send_header(k_, str(v_))
            self.end_headers()
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n")

    return H


def load_config(path: str) -> dict:
    """Load and validate a router preset TOML."""
    with open(path, "rb") as fh:
        return tomllib.load(fh)


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def parse_listen(listen: str) -> tuple[str, int]:
    """'HOST:PORT', '[::1]:PORT' or ':PORT' -> (host, port); IPv6 hosts come back without brackets. Raises
    ValueError with a readable message for anything else (bad port, unbracketed IPv6, extra parts)."""
    s = str(listen).strip()
    try:
        u = urlsplit("http://" + s)
        port = u.port
    except ValueError as e:
        raise ValueError(f"listen {listen!r}: {e}") from None
    if port is None or u.path or u.query or u.fragment or "@" in u.netloc:
        raise ValueError(f"listen {listen!r}: expected HOST:PORT (IPv6 as [::1]:PORT)")
    if not 1 <= port <= 65535:
        raise ValueError(f"listen {listen!r}: port out of range")
    return (u.hostname or "127.0.0.1"), port


class _Server6(ThreadingHTTPServer):
    address_family = socket.AF_INET6
