"""Router building blocks: the mode list, request errors, the Backend client and helpers that read or repair
OpenAI-style replies (stdlib only). Re-exported by naviforge.router; import from there."""
from __future__ import annotations

import collections
import contextlib
import http.client
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request

from . import util
from .grading import normalise


MODES = ("speed", "quality", "best_of_n", "verifier", "retry", "retry_verifier", "split")
MAX_TESTS = 64                 # tbx_tests: at most this many assert lines
MAX_TESTS_CHARS = 64 * 1024    # ... and this many characters in total


class NoBackend(RuntimeError):
    """No healthy backend for the request (HTTP 503)."""


class DeadlineExceeded(RuntimeError):
    """A best_of_n request produced no usable sample before router.mode_deadline (HTTP 504)."""


class UpstreamError(RuntimeError):
    """A backend answered, but not with a usable OpenAI-style JSON object (HTTP 502). Kept apart from ValueError
    so a broken backend is never reported to the client as the client's own bad request."""


def error_status(e: BaseException) -> tuple[int, str]:
    """Map an exception from request handling to (HTTP status, message).

    400 bad input; RequestRejected carries its own status; 502 upstream HTTP error, unreachable backend or a
    connection the backend dropped; 503 no healthy backend; 504 upstream timeout; 500 anything else (a router bug)."""
    import socket
    if isinstance(e, RequestRejected):
        return e.status, str(e)
    if isinstance(e, urllib.error.HTTPError):
        detail = ""
        try:
            detail = e.read(2000).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            pass
        return 502, f"backend HTTP {e.code}" + (f": {detail}" if detail else "")
    if isinstance(e, (TimeoutError, socket.timeout)) or (
            isinstance(e, urllib.error.URLError) and isinstance(e.reason, (TimeoutError, socket.timeout))):
        return 504, "backend timed out"
    if isinstance(e, urllib.error.URLError):
        return 502, f"backend unreachable: {e.reason}"
    if isinstance(e, (ConnectionError, http.client.HTTPException)):
        # urllib only wraps errors raised while sending; a backend that closes the connection before or during
        # its reply (crashed, restarted) raises RemoteDisconnected / IncompleteRead / ConnectionResetError as is
        return 502, f"backend connection failed: {type(e).__name__}: {e}"
    if isinstance(e, NoBackend):
        return 503, str(e)
    if isinstance(e, DeadlineExceeded):
        return 504, str(e)
    if isinstance(e, UpstreamError):
        return 502, str(e)
    if isinstance(e, (KeyError, ValueError, TypeError)):
        return 400, f"bad request: {e}"
    return 500, f"router error: {type(e).__name__}: {e}"


def setting(r: dict, key: str, default, lo: int | None = None):
    """router.<key> from the preset, checked when the router starts: with lo None a finite number > 0 (seconds, a
    factor), otherwise an int >= lo (counts, sizes). Before, a bad value only showed up per request: read_timeout = -1
    dropped every connection, read_timeout = 0 made every POST a 408, max_body_bytes = 0 every POST a 413, and
    health_interval = 0 polled the backends' /health about a thousand times a second."""
    raw = r.get(key, default)
    try:
        if isinstance(raw, bool):
            raise TypeError(key)
        val = float(raw) if lo is None else int(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"router.{key} must be a number, got {raw!r}") from None
    if lo is None and not (math.isfinite(val) and val > 0):
        raise ValueError(f"router.{key} must be a positive number, got {raw!r}")
    if lo is not None and val < lo:
        raise ValueError(f"router.{key} must be >= {lo}, got {raw!r}")
    return val


# a backend that dropped or refused the connection produced nothing: the request can go to another backend
FAILOVER_ERRORS = (ConnectionRefusedError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
                   http.client.IncompleteRead)


def failover_reason(e: BaseException) -> str | None:
    """Why a failed backend call may run again on another backend, or None when it must not. Only failures that
    gave the client nothing and say nothing against the request: the connection was refused or dropped before a
    complete reply (the backend crashed or restarted), or the backend answered 503 (still loading, or overloaded).
    Timeouts (the time budget may be spent), other HTTP errors and malformed replies are not retried."""
    if isinstance(e, urllib.error.HTTPError):
        return "HTTP 503" if e.code == 503 else None
    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    return type(reason).__name__ if isinstance(reason, FAILOVER_ERRORS) else None


def with_failover(router, role: str, call, keep: bool = False):
    """call(backend) on router.pick(role), the backend reserved while it runs. If it fails in a way failover_reason
    accepts and router.failover is on, the call runs once more on another healthy backend (pick's fallback order,
    without the one that failed). Returns (result, backend, None or {"from": name, "reason": ...}). keep=True
    leaves the backend reserved for the caller to release (a stream still being read)."""
    tried, first_err, info = set(), None, None
    while True:
        try:
            b = router.pick(role, exclude=tried, reserve=True)
        except NoBackend:
            if first_err is None:
                raise
            raise first_err from None   # no second backend: the client gets the first failure, not "no backend"
        try:
            out = call(b)
        except BaseException as e:
            b.release()
            why = failover_reason(e) if router.failover and not tried and isinstance(e, Exception) else None
            if why is None:
                raise
            with b.lock:
                b.failovers += 1
            tried.add(b.name)
            first_err, info = e, {"from": b.name, "reason": why}
            continue
        if not keep:
            b.release()
        return out, b, info


class RequestRejected(Exception):
    """A client error with an HTTP status (400 bad request, 403 forbidden, 413, 415, 503)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Backend:
    def __init__(self, name: str, url: str, role: str = "speed", model: str | None = None,
                 api_key_env: str | None = None, health_path: str = "/health"):
        self.name, self.url, self.role, self.model = name, url.rstrip("/"), role, model
        self.api_key_env, self.health_path = api_key_env, health_path
        self.healthy = False
        self.inflight = 0
        self.failovers = 0         # requests this backend failed that went on to another backend
        self.last_busy_end = 0.0   # when the last request finished
        self.health_grace = 10.0   # s after a request during which a failed /health is treated as "still busy"
        self.requests_total: dict[str, int] = {}
        self.lock = threading.Lock()

    def _record_request(self, status: str) -> None:
        with self.lock:
            self.requests_total[status] = self.requests_total.get(status, 0) + 1

    def request_counts(self) -> dict[str, int]:
        with self.lock:
            return dict(self.requests_total)

    def headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key_env and os.environ.get(self.api_key_env):
            h["Authorization"] = "Bearer " + os.environ[self.api_key_env]
        return h

    def check(self, timeout: float = 3.0) -> bool:
        started = time.time()
        try:
            req = urllib.request.Request(self.url + self.health_path, headers=self.headers())
            with util.urlopen(req, timeout=timeout) as r:
                ok = r.status == 200
            with self.lock:
                self.healthy = ok
        except Exception:  # noqa: BLE001
            # Citron serves one request at a time and answers /health only between requests, so a
            # long prefill (e.g. 27K tokens, ~8-23 s) makes /health time out. On the GPU runs the
            # follow-up 503s came right after the long requests finished: a check that began while
            # the backend was busy can fail after inflight dropped back to 0. So a failed check does not
            # mark a previously healthy backend down while it is busy or was busy recently.
            with self.lock:
                busy = (self.inflight > 0 or self.last_busy_end >= started
                        or time.time() - self.last_busy_end < self.health_grace)
                if not (busy and self.healthy):
                    self.healthy = False
                return self.healthy
        with self.lock:
            return self.healthy

    def is_healthy(self) -> bool:
        with self.lock:
            return self.healthy

    def reserve(self) -> None:
        with self.lock:
            self.inflight += 1

    def release(self) -> None:
        with self.lock:
            self.inflight -= 1
            self.last_busy_end = time.time()

    def _request(self, path: str, body: dict) -> urllib.request.Request:
        """The POST to send for path. A "model" field is replaced by this backend's model, or dropped when it has
        none: clients put a router mode (tbx-<mode>) or llama-swap's preset id there, and Citron answers 404 to a
        name it does not serve."""
        data = dict(body)
        if self.model and "model" in data:
            data["model"] = self.model
        else:
            data.pop("model", None)
        return urllib.request.Request(self.url + path, data=json.dumps(data).encode(), headers=self.headers(),
                                      method="POST")

    def post(self, path: str, body: dict, timeout: float = 600.0, reserved: bool = False) -> dict:
        """reserved=True: the caller already counted this request (Router.use), so inflight is not touched here."""
        req = self._request(path, body)
        if not reserved:
            self.reserve()
        try:
            with self._mark_down_if_refused():
                with util.urlopen(req, timeout=timeout) as r:
                    raw = r.read()
            try:
                out = json.loads(raw)
            except ValueError:
                self._record_request("bad_json")
                raise UpstreamError(f"backend {self.name} returned a non-JSON body "
                                    f"({len(raw)} bytes, starts {raw[:60]!r})") from None
            if not isinstance(out, dict):
                self._record_request("bad_json")
                raise UpstreamError(f"backend {self.name} returned JSON {type(out).__name__}, not an object")
            self._record_request("200")
            return out
        except urllib.error.HTTPError as e:
            self._record_request(str(e.code))
            raise
        except UpstreamError:
            raise
        except Exception:
            self._record_request("error")
            raise
        finally:
            if not reserved:
                self.release()

    def open_stream(self, path: str, body: dict, timeout: float = 600.0):
        req = self._request(path, body)
        try:
            with self._mark_down_if_refused():
                resp = util.urlopen(req, timeout=timeout)
            self._record_request("200")
            return resp
        except urllib.error.HTTPError as e:
            self._record_request(str(e.code))
            raise
        except Exception:
            self._record_request("error")
            raise

    @contextlib.contextmanager
    def _mark_down_if_refused(self):
        """A refused connection means the server process is gone, not busy: stop routing here at once instead of
        waiting for the health loop (whose busy-grace kept a crashed backend "healthy"). /health brings it back."""
        try:
            yield
        except urllib.error.URLError as e:
            if isinstance(getattr(e, "reason", None), ConnectionRefusedError):
                with self.lock:
                    self.healthy = False
            raise
        except ConnectionRefusedError:
            with self.lock:
                self.healthy = False
            raise


# ---------- answer extraction / voting ----------
def majority(answers: list[str]) -> tuple[int, dict]:
    """Majority vote over answers: index of the first answer in the largest group, and the counts."""
    counts = collections.Counter(normalise(a) for a in answers)
    best, _ = counts.most_common(1)[0]
    idx = next(i for i, a in enumerate(answers) if normalise(a) == best)
    return idx, dict(counts)


def message_text(resp: dict) -> str:
    """The assistant text of a chat completion response."""
    ch = (resp.get("choices") or [{}])[0]
    if "message" in ch:
        return ch["message"].get("content") or ""
    return ch.get("text") or ""


_FENCE_LINE = re.compile(r"(?m)^[ \t]*" + re.escape(chr(96) * 3))


def merge_continuation(sofar: str, more: str) -> str:
    """Join a reply cut off at the length limit with its continuation.

    A reply cut inside a code block leaves an odd number of fence lines. If the continuation then has an even
    number (>= 2), the model restarted the block instead of continuing it, so the unclosed partial block is
    dropped (otherwise extract_code "first" picks the truncated code). An odd number closes the open block: a
    real continuation, both kept. (From an outside review.)"""
    open_fences = len(_FENCE_LINE.findall(sofar))
    more_fences = len(_FENCE_LINE.findall(more))
    if open_fences % 2 == 1 and more_fences >= 2 and more_fences % 2 == 0:
        last_open = list(_FENCE_LINE.finditer(sofar))[-1].start()
        sofar = sofar[:last_open].rstrip()
        return (sofar + "\n" + more) if sofar else more
    return sofar + "\n" + more


def add_usage(into: dict, other: dict) -> bool:
    """Add other's token counts to into (each a reply's "usage"; the router merges them across retry and
    continuation steps). Returns True when either side lacks total_tokens (absent or null): the summed total is
    then not trustworthy, and the caller fills it from prompt_tokens + completion_tokens after the last step."""
    missing = into.get("total_tokens") is None or other.get("total_tokens") is None
    for k in ("completion_tokens", "prompt_tokens", "total_tokens"):
        if k in other:
            if k == "total_tokens" and (into.get(k) is None or other[k] is None):
                into[k] = None   # filled from the summed parts by the caller
            else:
                into[k] = int(into.get(k, 0) or 0) + int(other[k] or 0)
    return missing


JUDGE_QUESTION_CHARS = 20000   # the old hard cut, now the default total
JUDGE_QUESTION_HEAD = 4000


def judge_question(body: dict, limit: int = JUDGE_QUESTION_CHARS, head: int = JUDGE_QUESTION_HEAD) -> str:
    """The conversation as the judge sees it. A long one keeps its start (system prompt, task) and its end (the
    last user turn, where long-context prompts put the question); only the middle is elided, with a marker."""
    q = json.dumps(body.get("messages") or body.get("prompt"))
    if len(q) <= limit:
        return q
    tail = limit - head
    return q[:head] + f"\n[... {len(q) - head - tail} characters omitted ...]\n" + q[-tail:]


def _call_timeout(deadline: float, cap: float = 600.0) -> float:
    """Per-call timeout under a shared deadline: what is left, at most cap (the old fixed value), at least 1 s."""
    return max(1.0, min(cap, deadline - time.monotonic()))


def tool_calls_of(resp: dict) -> list:
    """The first choice's tool calls (OpenAI tool_calls, or a legacy function_call), [] when there are none."""
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    if msg.get("tool_calls"):
        return list(msg["tool_calls"])
    if msg.get("function_call"):
        return [{"type": "function", "function": msg["function_call"]}]
    return []


REASONING_NOTE = ("the reply budget (max_tokens) was used up by reasoning_content before any answer text; "
                  "raise max_tokens, send reasoning_effort/chat_template_kwargs to disable thinking, "
                  "or start the backend with reasoning = \"off\" in the preset")


def reasoning_only(resp: dict) -> bool:
    """True when a chat reply has reasoning text but empty answer content (thinking models, e.g. Qwen4 via Citron)."""
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return not (msg.get("content") or "").strip() and bool((msg.get("reasoning_content") or "").strip())


def annotate_reasoning(resp: dict) -> dict:
    """Fill empty content from reasoning_content where that is safe, and record it."""
    if reasoning_only(resp):
        ch = (resp.get("choices") or [{}])[0]
        t = resp.setdefault("tbx", {})
        t["empty_content"] = "reasoning_only"
        if ch.get("finish_reason") == "length":
            t["note"] = REASONING_NOTE
    return resp


CONTINUE_NUDGE = ("Your reply was cut off at the length limit. Continue from exactly where you stopped, without "
                  "repeating anything, be concise, and finish with the final answer in the format the question asked for.")
FINAL_NUDGE = ("You are out of space. Stop working now and state only your final answer, "
               "in the format the question asked for.")


# ---------- router core ----------
