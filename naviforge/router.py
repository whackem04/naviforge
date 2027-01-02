"""OpenAI-compatible router with speed / quality / best_of_n / verifier modes (stdlib only).

Mode selection per request (first match wins):
  1. JSON field "tbx_mode"        2. header X-TBX-Mode
  3. model name "tbx-<mode>"      4. router default_mode (preset, or --default-mode)
Mode "split" picks a route per request: logic -> thinking on + speed, code -> thinking off + retry_verifier
(see the split routing preset section below).
Backends come from the preset's [[backends]] tables: name, url, role (speed|quality|judge), model,
api_key_env (name of an environment variable holding the key; the value is never logged).

Request hardening (the router is meant for loopback use, but a browser on the same machine can reach loopback):
  * POST bodies must be Content-Type: application/json (415 otherwise), so a cross-origin "simple" request
    (text/plain form post, no CORS preflight) is refused.
  * a request carrying an Origin header is refused (403) unless that origin is listed in router.allowed_origins
    (compared after normalising: lower-case scheme and host, default port and trailing slash dropped).
  * bodies need a valid Content-Length (411/400) no larger than router.max_body_bytes (default 8 MiB, 413), and
    the whole body must arrive within router.read_timeout seconds (default 30, one deadline, not per read; 408),
    a short body is 400 and Transfer-Encoding is 501.
  * optional bearer token: router.auth_token, or the environment variable named by router.auth_token_env
    (default TBX_ROUTER_TOKEN). Required when the router listens on a non-loopback address. /health stays open.
  * best_of_n test selection (tbx_tests) runs model-written code. It is off unless the preset sets
    router.allow_code_exec = true, and then runs in a bubblewrap sandbox with rlimits (naviforge/sandbox.py); with
    no working sandbox it is refused unless router.allow_unsandboxed = true. allow_code_exec also needs a bearer
    token, even on loopback (any local process or browser page could otherwise reach it), unless the preset sets
    router.allow_code_exec_without_token = true (unsafe). It is refused when running as root. tbx_n is capped by
    router.max_n.

The code is split by concern; this module stays the public one and re-exports everything:
  router_backend.py  modes, errors, the Backend client, reply helpers
  router_split.py    mode "split" routing and the code vote/test helpers
  router_http.py     the HTTP handler, CORS/media-type checks, preset loading, listen parsing
  router.py          the Router (mode logic), serve() and the CLI
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import hmac  # noqa: F401 - callers patch R.hmac.compare_digest
import os
import re
import threading
import time
import urllib.error
import urllib.request  # noqa: F401 - kept for callers; backend calls go through naviforge.util.urlopen (patch that)
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from http.server import ThreadingHTTPServer

from . import sandbox
from .grading import extract_answer, extract_code, normalise, strip_think  # noqa: F401 - re-exported
from .router_backend import (  # noqa: F401 - re-exported: naviforge.router stays the public module
    Backend, CONTINUE_NUDGE, DeadlineExceeded, FINAL_NUDGE, JUDGE_QUESTION_CHARS, JUDGE_QUESTION_HEAD,
    MAX_TESTS, MAX_TESTS_CHARS, MODES, NoBackend, REASONING_NOTE, RequestRejected,
    UpstreamError, _FENCE_LINE, _call_timeout, add_usage, annotate_reasoning, error_status, failover_reason,
    judge_question, majority, merge_continuation, message_text, reasoning_only, setting, tool_calls_of, with_failover,
)
from .router_split import (  # noqa: F401 - re-exported: naviforge.router stays the public module
    DEFAULT_CODE_PATTERNS, DEFAULT_LOGIC_PATTERNS, ROUTES, SPLIT_DEFAULTS, SplitConfig, _F3,
    _compile, _reasoning_value, classify, code_passes, has_tool_signal, looks_like_code,
    normalise_code, request_text,
)
from .router_http import (  # noqa: F401 - re-exported: naviforge.router stays the public module
    CORS_ALLOW_HEADERS, CORS_EXPOSE, LOOPBACK, _DEFAULT_PORTS, _Server6, load_config,
    make_handler, normalize_origin, origin_allowed, parse_body, parse_listen, parse_media_type, split_headers,
    sse_chunk,
)


class Router:
    def __init__(self, cfg: dict):
        r = cfg.get("router", {})
        self.default_mode = r.get("default_mode", "speed")
        self.best_of_n = setting(r, "best_of_n", 4, lo=1)
        self.verifier_rounds = setting(r, "verifier_rounds", 2, lo=0)
        # one wall-clock budget for all backend calls of a retry / verifier / retry_verifier request (continue,
        # final, every generator and judge round); default = the eval clients' 1800 s request timeout
        self.mode_deadline = setting(r, "mode_deadline", 1800)
        # retry-on-cutoff: when a reply stops at finish_reason=length, ask the same backend to continue
        # (concisely) with retry_factor x the original max_tokens, then, if still cut off, force a short final answer.
        self.retry_factor = setting(r, "retry_factor", 1.0)
        self.retry_final_tokens = setting(r, "retry_final_tokens", 256, lo=1)
        self.health_interval = setting(r, "health_interval", 5)
        self.failover = r.get("failover", True)   # speed/quality: one more try elsewhere (with_failover)
        if not isinstance(self.failover, bool):
            raise ValueError(f"router.failover must be true or false, got {self.failover!r}")
        # security settings (see module docstring); all default to the safe side
        self.allow_code_exec = bool(r.get("allow_code_exec", False))
        self.allow_unsandboxed = bool(r.get("allow_unsandboxed", False))
        if self.allow_code_exec and sandbox.running_as_root():
            raise ValueError("router.allow_code_exec refuses to run as root (RLIMIT_NPROC is not enforced for uid 0); "
                             "run the router as an unprivileged user")
        self.max_n = setting(r, "max_n", 8, lo=1)
        # how much of the conversation the judge sees: the start and the end, the middle elided (see judge_question)
        self.judge_question_chars = setting(r, "judge_question_chars", JUDGE_QUESTION_CHARS, lo=1)
        self.judge_question_head = setting(r, "judge_question_head", JUDGE_QUESTION_HEAD, lo=0)
        if not 0 <= self.judge_question_head < self.judge_question_chars:
            raise ValueError("router.judge_question_head must be >= 0 and below router.judge_question_chars")
        self.allowed_origins = set()
        for o in r.get("allowed_origins", []):
            n = normalize_origin(str(o))
            if n is None:
                raise ValueError(f"router.allowed_origins: {o!r} is not an origin (scheme://host[:port])")
            self.allowed_origins.add(n)
        self.max_body_bytes = setting(r, "max_body_bytes", 8 << 20, lo=1)
        self.read_timeout = setting(r, "read_timeout", 30)
        # streamed passthrough: longest silence from the backend (also covers connect + first byte, so it must
        # outlast a long prefill; 600 s was the fixed value before) and a cap on the whole stream
        self.stream_idle_timeout = setting(r, "stream_idle_timeout", 600)
        self.stream_deadline = setting(r, "stream_deadline", 1800)
        tok_env = r.get("auth_token_env", "TBX_ROUTER_TOKEN")
        self.auth_token = str(r.get("auth_token") or os.environ.get(tok_env, "") or "")
        if self.allow_code_exec and not self.auth_token and not r.get("allow_code_exec_without_token"):
            raise ValueError(f"router.allow_code_exec needs a bearer token even on loopback (router.auth_token or {tok_env}); "
                             "set router.allow_code_exec_without_token = true to accept the risk")
        self.code_limits = sandbox.Limits.from_config(r)
        if self.allow_code_exec:
            # also reads TBX_SANDBOX_CGROUP_MEM_MIB: a bad value fails here, at startup, instead of turning every
            # code-checking request into "400 bad request"
            sandbox.cgroup_request(self.code_limits)
        # best_of_n runs every candidate's tests in parallel; this bounds the whole selection step (each run also
        # has its own code_exec_timeout). Default: two sandbox timeouts plus start-up slack.
        self.code_exec_deadline = setting(r, "code_exec_deadline", 2 * self.code_limits.timeout_s + 5)
        if not 1 <= self.best_of_n <= self.max_n:
            raise ValueError(f"router.best_of_n must be between 1 and router.max_n ({self.max_n})")
        self.backends = [Backend(b["name"], b["url"], b.get("role", "speed"), b.get("model"),
                                 b.get("api_key_env"), b.get("health_path", "/health"))
                         for b in cfg.get("backends", [])]
        if not self.backends or len({str(b.name) for b in self.backends}) < len(self.backends):
            raise ValueError("backend names must differ (judge exclusion and /metrics go by name)" if self.backends else "no backends configured")
        self.split = SplitConfig(cfg)
        self.pool = ThreadPoolExecutor(max_workers=max(8, 2 * self.best_of_n))
        self._stop = threading.Event()
        self._pick_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._req_counts: dict[tuple[str, str, str], int] = {}
        self._req_dur_sum: dict[tuple[str, str], float] = {}
        self._req_dur_cnt: dict[tuple[str, str], int] = {}
        self._comp_tokens: dict[tuple[str, str], int] = {}

    # health
    def check_all(self) -> None:
        for b in self.backends:
            b.check()

    def start_health(self) -> None:
        def loop():
            while not self._stop.is_set():
                self.check_all()
                self._stop.wait(self.health_interval)
        threading.Thread(target=loop, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def pick(self, role: str, exclude: set | None = None, reserve: bool = False) -> Backend:
        """Least-loaded healthy backend for role. reserve=True counts the request on it while still holding the
        pick lock, so concurrent picks see each other (use Router.use, which also releases it)."""
        with self._pick_lock:
            b = self._choose(role, exclude)
            if reserve:
                b.reserve()
            return b

    @contextlib.contextmanager
    def use(self, role: str, exclude: set | None = None):
        b = self.pick(role, exclude, reserve=True)
        try:
            yield b
        finally:
            b.release()

    def _choose(self, role: str, exclude: set | None = None) -> Backend:
        exclude = exclude or set()
        cands = [b for b in self.backends if b.is_healthy() and b.role == role and b.name not in exclude]
        if not cands and role in ("quality", "judge"):
            cands = [b for b in self.backends if b.is_healthy() and b.role == "speed" and b.name not in exclude]
        if not cands:
            cands = [b for b in self.backends if b.is_healthy() and b.name not in exclude]
        if not cands:
            raise NoBackend("no healthy backend")
        return min(cands, key=lambda b: b.inflight)

    def check_request(self, body: dict, mode: str) -> None:
        """Validate router-only fields before any backend call. Raises RequestRejected.

        body is only changed (tbx_n normalised to int, tbx_tests dropped outside best_of_n) after every check has
        passed, so a rejected request leaves it as the client sent it."""
        if "tbx_test_setup" in body:
            raise RequestRejected(400, "tbx_test_setup was removed; put setup lines (imports) at the start of tbx_tests")
        n = None
        if "tbx_n" in body:
            try:
                n = int(body["tbx_n"])
            except (TypeError, ValueError, OverflowError):   # OverflowError: an infinite float (1e400, Infinity)
                raise RequestRejected(400, "tbx_n must be an integer") from None
            if not 1 <= n <= self.max_n:
                raise RequestRejected(400, f"tbx_n must be between 1 and {self.max_n} (router.max_n)")
        drop_tests = False
        if "tbx_tests" in body:
            if not self.allow_code_exec:
                raise RequestRejected(403, "tbx_tests runs code on this machine and is disabled; set "
                                           "router.allow_code_exec = true in the preset to enable it")
            tests = body["tbx_tests"]
            if not isinstance(tests, list) or not all(isinstance(t, str) for t in tests):
                raise RequestRejected(400, "tbx_tests must be a list of strings")
            if len(tests) > MAX_TESTS or sum(len(t) for t in tests) > MAX_TESTS_CHARS:
                raise RequestRejected(400, f"tbx_tests too large (max {MAX_TESTS} lines, {MAX_TESTS_CHARS} chars)")
            if mode != "best_of_n":
                drop_tests = True       # only best_of_n uses tests; never forward them to a backend
            elif not self.allow_unsandboxed and not sandbox.bwrap_works():
                raise RequestRejected(503, "allow_code_exec is set but no working bubblewrap sandbox was found; install "
                                           "bubblewrap or set router.allow_unsandboxed = true (not recommended)")
        if n is not None:
            body["tbx_n"] = n
        if drop_tests:
            body.pop("tbx_tests")

    def mode_of(self, body: dict, header: str | None) -> str:
        m = body.pop("tbx_mode", None) or header
        model = str(body.get("model") or "")
        if not m and model.startswith("tbx-") and model[4:] in MODES:
            m = model[4:]
        m = m or self.default_mode
        if m not in MODES:
            raise ValueError(f"unknown mode {m}; choose from {MODES}")
        return m

    def resolve_split(self, body: dict, headers) -> dict:
        """Choose the split route and apply its mode / reasoning / max_tokens to body (in place).

        Precedence (first match wins):
          route:     JSON "tbx_route" > header X-TBX-Route > heuristic / default
          reasoning: JSON "tbx_reasoning" > header X-TBX-Reasoning > client's own reasoning_effort or
                     chat_template_kwargs.enable_thinking > the route's reasoning
        Router-only fields (tbx_route, tbx_reasoning) are removed before the body goes to a backend.
        """
        def hv(name):
            return headers.get(name) if headers is not None else None
        r_field, r_head = body.pop("tbx_route", None), hv("X-TBX-Route")
        rs_field, rs_head = body.pop("tbx_reasoning", None), hv("X-TBX-Reasoning")
        forced = r_field or r_head
        if forced:
            route = str(forced).strip().lower()
            if route not in ROUTES:
                raise ValueError(f"unknown route {forced!r}; choose from {ROUTES}")
            info = {"route": route, "source": "override:tbx_route" if r_field else "override:X-TBX-Route",
                    "signals": None, "heuristic": classify(body, self.split)["route"]}
        else:
            info = classify(body, self.split)
        rc = self.split.routes[info["route"]]
        info["mode"] = rc["mode"]

        ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        if rs_field is not None or rs_head:
            reasoning = _reasoning_value(rs_field if rs_field is not None else rs_head)
            info["reasoning_source"] = "override:tbx_reasoning" if rs_field is not None else "override:X-TBX-Reasoning"
            body["reasoning_effort"] = reasoning
            if "enable_thinking" in ctk:  # keep the two switches consistent with the explicit override
                ctk["enable_thinking"] = reasoning != "off"
        elif "reasoning_effort" in body:
            reasoning, info["reasoning_source"] = _reasoning_value(body["reasoning_effort"]), "client:reasoning_effort"
        elif "enable_thinking" in ctk:
            reasoning, info["reasoning_source"] = _reasoning_value(ctk["enable_thinking"]), "client:enable_thinking"
        else:
            reasoning, info["reasoning_source"] = rc["reasoning"], "route"
            if reasoning:
                body["reasoning_effort"] = reasoning
        info["reasoning"] = reasoning or "server_default"

        key = next((k for k in ("max_tokens", "max_completion_tokens", "n_predict") if body.get(k) is not None), None)
        if key is None:
            if rc["max_tokens"] > 0:
                body["max_tokens"] = rc["max_tokens"]
                info["max_tokens_source"] = "route"
            key = "max_tokens" if rc["max_tokens"] > 0 else None
        elif not isinstance(body[key], (int, float, str)) or isinstance(body[key], bool):
            raise ValueError(f"{key} must be a number")
        elif rc["min_max_tokens"] and int(body[key]) < rc["min_max_tokens"]:
            body[key] = rc["min_max_tokens"]
            info["max_tokens_source"] = "route_min"
        info.setdefault("max_tokens_source", "client" if key else "backend_default")
        info["max_tokens"] = body.get(key) if key else None
        return info

    def models(self) -> dict:
        return {"object": "list", "data": [{"id": f"tbx-{m}", "object": "model", "owned_by": "rx7900-toolbox"} for m in MODES]}

    def health(self) -> dict:
        return {"status": "ok" if any(b.is_healthy() for b in self.backends) else "degraded",
                "backends": [{"name": b.name, "role": b.role, "healthy": b.is_healthy(), "inflight": b.inflight,
                              "url": b.url} for b in self.backends]}

    def record_request(self, route: str, mode: str, status: int, duration_s: float,
                       backend: str | None = None, completion_tokens: object = 0) -> None:
        r_lbl = route or "direct"
        m_lbl = mode or self.default_mode
        s_lbl = str(int(status))
        dur = max(0.0, float(duration_s))
        # best effort: whatever a backend reports in usage must never break the reply it came with
        toks = completion_tokens if type(completion_tokens) is int and completion_tokens > 0 else 0
        with self._metrics_lock:
            k = (r_lbl, m_lbl, s_lbl)
            self._req_counts[k] = self._req_counts.get(k, 0) + 1
            dk = (r_lbl, m_lbl)
            self._req_dur_sum[dk] = self._req_dur_sum.get(dk, 0.0) + dur
            self._req_dur_cnt[dk] = self._req_dur_cnt.get(dk, 0) + 1
            if toks and backend:
                tk = (backend, r_lbl)
                self._comp_tokens[tk] = self._comp_tokens.get(tk, 0) + toks

    def prometheus_metrics(self) -> str:
        """Prometheus text exposition (0.0.4) for router and backend counters/gauges."""
        def esc(v: str) -> str:
            return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

        with self._metrics_lock:
            req_counts = dict(self._req_counts)
            dur_sum = dict(self._req_dur_sum)
            dur_cnt = dict(self._req_dur_cnt)
            comp_tokens = dict(self._comp_tokens)

        lines = [
            "# HELP naviforge_router_requests_total Total router completion requests by route, mode and HTTP status.",
            "# TYPE naviforge_router_requests_total counter",
        ]
        for (route, mode, status), val in sorted(req_counts.items()):
            lines.append(
                f'naviforge_router_requests_total{{route="{esc(route)}",mode="{esc(mode)}",status="{esc(status)}"}} {val}'
            )
        lines += [
            "# HELP naviforge_router_backend_inflight Current in-flight requests per backend.",
            "# TYPE naviforge_router_backend_inflight gauge",
        ]
        for b in self.backends:
            with b.lock:
                inf = b.inflight
            lines.append(f'naviforge_router_backend_inflight{{backend="{esc(b.name)}"}} {inf}')
        lines += ["# HELP naviforge_router_failovers_total Requests a backend failed that were sent to another backend.",
                  "# TYPE naviforge_router_failovers_total counter"]
        lines += [f'naviforge_router_failovers_total{{backend="{esc(b.name)}"}} {b.failovers}' for b in self.backends]
        lines += [
            "# HELP naviforge_router_backend_requests_total Total backend requests by backend name and status.",
            "# TYPE naviforge_router_backend_requests_total counter",
        ]
        for b in self.backends:
            for st, val in sorted(b.request_counts().items()):
                lines.append(
                    f'naviforge_router_backend_requests_total{{backend="{esc(b.name)}",status="{esc(st)}"}} {val}'
                )
        lines += [
            "# HELP naviforge_router_request_duration_seconds Request handling duration in seconds by route and mode.",
            "# TYPE naviforge_router_request_duration_seconds summary",
        ]
        for (route, mode), val in sorted(dur_sum.items()):
            lines.append(
                f'naviforge_router_request_duration_seconds_sum{{route="{esc(route)}",mode="{esc(mode)}"}} {val:.6f}'
            )
            lines.append(
                f'naviforge_router_request_duration_seconds_count{{route="{esc(route)}",mode="{esc(mode)}"}} {dur_cnt[(route, mode)]}'
            )
        lines += [
            "# HELP naviforge_router_completion_tokens_total Total completion tokens returned by backend and route.",
            "# TYPE naviforge_router_completion_tokens_total counter",
        ]
        for (backend, route), val in sorted(comp_tokens.items()):
            lines.append(
                f'naviforge_router_completion_tokens_total{{backend="{esc(backend)}",route="{esc(route)}"}} {val}'
            )
        return "\n".join(lines) + "\n"

    # modes
    def complete(self, path: str, body: dict, mode: str) -> dict:
        if mode in ("speed", "quality"):
            out, b, failed_over = with_failover(self, mode, lambda b: b.post(path, body, reserved=True))
            meta = {"backend": b.name, **({"failover": failed_over} if failed_over else {})}
            out["tbx"] = {**out["tbx"], **meta} if isinstance(out.get("tbx"), dict) else meta
            return annotate_reasoning(out)
        if mode == "best_of_n":
            return self._best_of_n(path, body)
        if mode == "retry":
            q = copy.deepcopy(body)
            q.pop("stream", None)
            with self.use("speed") as b:
                out = self._post_with_retry(b, path, q, reserved=True)
            out["tbx"] = {**out.get("tbx", {}), "mode": "retry", "backend": b.name}
            return annotate_reasoning(out)
        return self._verifier(path, body, retry=(mode == "retry_verifier"))

    def _post_with_retry(self, b: "Backend", path: str, body: dict, reserved: bool = False,
                         deadline: float | None = None) -> dict:
        """POST once; on finish_reason=length continue once, then force a short final answer if still cut off.

        A reply cut off while still reasoning (reasoning_content only, no answer text) has nothing to continue
        from, so the first step instead asks again with reasoning off and the original budget (step
        "no_reasoning"); the final step still applies if that is cut off too. deadline (time.monotonic()) bounds
        every call; a step that would start after it is skipped and recorded."""
        deadline = deadline if deadline is not None else time.monotonic() + self.mode_deadline
        out = b.post(path, body, timeout=_call_timeout(deadline), reserved=reserved)
        steps = []
        total_missing = False
        base_max = int(body.get("max_tokens") or body.get("n_predict") or 1024)
        for i, (extra, nudge) in enumerate((
                (max(64, int(base_max * self.retry_factor)), CONTINUE_NUDGE),
                (self.retry_final_tokens, FINAL_NUDGE))):
            ch = (out.get("choices") or [{}])[0]
            if ch.get("finish_reason") != "length":
                break
            if time.monotonic() >= deadline:
                steps.append({"step": ("continue", "final")[i], "skipped": "deadline"})
                break
            if i == 0 and reasoning_only(out):
                q = copy.deepcopy(body)
                q["reasoning_effort"] = "off"
                if isinstance(q.get("chat_template_kwargs"), dict):
                    q["chat_template_kwargs"]["enable_thinking"] = False
                q["max_tokens"] = max(base_max, extra)
                q.pop("n_predict", None)
                nxt = b.post(path, q, timeout=_call_timeout(deadline), reserved=reserved)
                total_missing |= add_usage(nxt.setdefault("usage", {}), out.get("usage") or {})
                steps.append({"step": "no_reasoning", "max_tokens": q["max_tokens"],
                              "finish": ((nxt.get("choices") or [{}])[0]).get("finish_reason")})
                out = nxt
                continue
            sofar = message_text(out)
            q = copy.deepcopy(body)
            q["max_tokens"] = extra
            q.pop("n_predict", None)
            if "messages" in q:
                q["messages"] = list(body["messages"]) + [{"role": "assistant", "content": sofar},
                                                          {"role": "user", "content": nudge}]
            else:
                q["prompt"] = str(body.get("prompt", "")) + sofar + "\n\n" + nudge + "\n"
            nxt = b.post(path, q, timeout=_call_timeout(deadline), reserved=reserved)
            more = message_text(nxt)
            nch = (nxt.get("choices") or [{}])[0]
            merged = merge_continuation(sofar, more)
            if "message" in ch or "messages" in body:
                ch.setdefault("message", {"role": "assistant"})["content"] = merged
            else:
                ch["text"] = merged
            ch["finish_reason"] = nch.get("finish_reason")
            total_missing |= add_usage(out.setdefault("usage", {}), nxt.get("usage") or {})
            steps.append({"step": ("continue", "final")[i], "max_tokens": extra, "finish": nch.get("finish_reason")})
        if steps:
            out.setdefault("tbx", {})["retries"] = steps
            # A merged usage whose backend left total_tokens out (or null) gets it from the summed parts.
            u = out.get("usage")
            if isinstance(u, dict) and (total_missing or u.get("total_tokens") is None):
                pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
                if isinstance(pt, int) and isinstance(ct, int):
                    u["total_tokens"] = pt + ct
        if ((out.get("choices") or [{}])[0]).get("finish_reason") == "length":
            out.setdefault("tbx", {})["truncated"] = True   # still cut off after the final step; say so
        return out

    def _best_of_n(self, path: str, body: dict) -> dict:
        n = int(body.pop("tbx_n", self.best_of_n))
        if not 1 <= n <= self.max_n:   # also enforced in check_request; kept here for direct callers
            raise RequestRejected(400, f"tbx_n must be between 1 and {self.max_n}")
        body_tests = body.pop("tbx_tests", None)      # list of assert statements (code tasks)
        if body_tests and not self.allow_code_exec:
            raise RequestRejected(403, "tbx_tests is disabled (router.allow_code_exec = false)")
        body_orig = copy.deepcopy(body)
        # Spread samples over every healthy backend, including a judge card: with card 1 as role "judge",
        # best-of-2 otherwise ran both samples on card 0 (seen in the router-modes eval batch).
        healthy = [b for b in self.backends if b.is_healthy()]
        if not healthy:
            raise NoBackend("no healthy backend")
        reqs = []
        for i in range(n):
            q = copy.deepcopy(body)
            q["temperature"] = max(float(q.get("temperature", 0.7) or 0.7), 0.6)
            q["seed"] = int(q.get("seed", 0) or 0) + i + 1
            q.pop("stream", None)
            reqs.append((healthy[i % len(healthy)], q))
        # One wall-clock budget for the samples and the selection that follows (the judge), as retry / verifier
        # have (router.mode_deadline). Each sample's call timeout is what is left of it, and a sample that has
        # not answered by the deadline counts as failed instead of holding the request.
        deadline = time.monotonic() + self.mode_deadline
        futures = [self.pool.submit(b.post, path, q, timeout=_call_timeout(deadline)) for b, q in reqs]
        outs = []
        late = 0
        for f in futures:
            try:
                outs.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
            except FuturesTimeout:
                f.cancel()
                late += 1
                outs.append({"error": f"sample not finished by router.mode_deadline ({self.mode_deadline:g} s)"})
            except Exception as e:  # noqa: BLE001
                outs.append({"error": str(e)})
        good = [o for o in outs if "choices" in o]
        if not good:
            first = next((o["error"] for o in outs if "error" in o), "no choices in any reply")
            if late or time.monotonic() >= deadline:
                raise DeadlineExceeded(f"no best-of-n sample finished by router.mode_deadline "
                                       f"({self.mode_deadline:g} s); all {n} samples failed (first error: {first})")
            raise UpstreamError(f"all {n} best-of-n samples failed (first error: {first})")
        fallback: dict = {}   # filled by _judge_pick when the judge could not choose
        tool_idx = [i for i, o in enumerate(good) if tool_calls_of(o)]
        if tool_idx:
            # A tool call is an action, not an answer: tests, votes and the judge all read the text, which is
            # empty here. Return the first candidate that called a tool, unjudged.
            chosen = good[tool_idx[0]]
            chosen["tbx"] = {"mode": "best_of_n", "n": n, "ok": len(good), "select": "tool_calls",
                             "tool_call_candidates": tool_idx}
            return self._bon_done(chosen, late)
        if body_tests:
            # Code: pick the first candidate that passes the provided tests (never vote on the last number).
            passed, timed_out = self._run_tests(good, body_tests)
            if any(passed):
                idx, how = passed.index(True), "tests"
            else:
                idx, how = self._judge_pick(body_orig, good, fallback, deadline), "judge"
            chosen = good[idx]
            chosen["tbx"] = {"mode": "best_of_n", "n": n, "ok": len(good), "select": how, "passed": passed, **fallback}
            if timed_out:
                chosen["tbx"]["tests_timed_out"] = timed_out
            return self._bon_done(chosen, late)
        texts = [strip_think(message_text(o)) for o in good]
        if all(looks_like_code(t) for t in texts):
            # Code without provided tests: identical programs win by majority, otherwise let the judge choose.
            norm = [normalise_code(t) for t in texts]
            top, cnt = collections.Counter(norm).most_common(1)[0]
            if cnt > 1:
                idx, how = norm.index(top), "code_majority"
            else:
                idx, how = self._judge_pick(body_orig, good, fallback, deadline), "judge"
            chosen = good[idx]
            chosen["tbx"] = {"mode": "best_of_n", "n": n, "ok": len(good), "select": how, **fallback}
            return self._bon_done(chosen, late)
        answers = [extract_answer(message_text(o)) for o in good]
        idx, votes = majority(answers)
        chosen = good[idx]
        chosen["tbx"] = {"mode": "best_of_n", "n": n, "ok": len(good), "select": "answer_vote", "votes": votes,
                         "answer": answers[idx]}
        return self._bon_done(chosen, late)

    @staticmethod
    def _bon_done(chosen: dict, late: int) -> dict:
        if late:
            chosen["tbx"]["deadline_exceeded"] = late   # samples dropped because router.mode_deadline passed
        return chosen

    def _run_tests(self, good: list[dict], tests: list[str]) -> tuple[list[bool], list[int]]:
        """Run each candidate's tests in the pool, all under one deadline (router.code_exec_deadline). A candidate
        whose run has not finished by then counts as failed; its index is returned in timed_out."""
        futs = [self.pool.submit(code_passes, message_text(o), tests, self.code_limits, self.allow_unsandboxed)
                for o in good]
        deadline = time.monotonic() + self.code_exec_deadline
        passed, timed_out = [], []
        for i, f in enumerate(futs):
            try:
                passed.append(bool(f.result(timeout=max(0.0, deadline - time.monotonic()))))
            except FuturesTimeout:
                f.cancel()
                passed.append(False)
                timed_out.append(i)
            except sandbox.SandboxUnavailable as e:
                for g in futs:
                    g.cancel()
                raise RequestRejected(503, str(e)) from None
        return passed, timed_out

    def _judge_pick(self, body: dict, good: list[dict], fallback: dict | None = None,
                    deadline: float | None = None) -> int:
        """Index of the candidate the judge picks. When it cannot pick (judge error, no CHOICE line, out of range)
        candidate 0 is returned and fallback (if given) gets judge_fallback = True and the reason."""
        def fall(reason: str) -> int:
            if fallback is not None:
                fallback.update(judge_fallback=True, judge_fallback_reason=reason)
            return 0
        if len(good) == 1:
            return 0
        question = judge_question(body, self.judge_question_chars, self.judge_question_head)
        cands = "\n\n".join(f"Candidate {i + 1}:\n{strip_think(message_text(o))[:6000]}" for i, o in enumerate(good))
        req = {"temperature": 0, "max_tokens": 512,
               "messages": [{"role": "system", "content": "You are a strict verifier. Decide which candidate answer is correct. "
                             "Reply with a short reason, then a final line 'CHOICE: <number>'."},
                            {"role": "user", "content": f"Question:\n{question}\n\n{cands}"}]}
        if deadline is not None and time.monotonic() >= deadline:
            return fall("router.mode_deadline reached before the judge could choose")
        timeout = _call_timeout(deadline) if deadline is not None else 600.0
        try:
            with self.use("judge") as judge:
                v = strip_think(message_text(judge.post("/v1/chat/completions", req, timeout=timeout, reserved=True)))
        except Exception as e:  # noqa: BLE001
            return fall(f"judge request failed: {error_status(e)[1]}"[:300])
        m = re.findall(r"CHOICE:\s*(\d+)", v.upper())
        if not m:
            return fall("no CHOICE line in the judge reply")
        if not 1 <= int(m[-1]) <= len(good):
            return fall(f"judge chose {m[-1]}, outside 1-{len(good)}")
        return int(m[-1]) - 1

    def _verifier(self, path: str, body: dict, retry: bool = False) -> dict:
        gen_body = copy.deepcopy(body)
        gen_body.pop("stream", None)
        history = []
        out = None
        deadline = time.monotonic() + self.mode_deadline
        for rnd in range(self.verifier_rounds + 1):
            if out is not None and time.monotonic() >= deadline:
                history.append({"round": rnd, "stopped": "deadline"})   # return the last answer, unverified
                break
            with self.use("speed", exclude={b.name for b in self.backends if b.role == "judge"} if any(
                    b.role == "judge" and b.is_healthy() for b in self.backends) else set()) as gen:
                out = (self._post_with_retry(gen, path, gen_body, reserved=True, deadline=deadline) if retry
                       else gen.post(path, gen_body, timeout=_call_timeout(deadline), reserved=True))
            if tool_calls_of(out):
                # the generator called a tool; there is no answer text to verify, so hand the call back as is
                history.append({"round": rnd, "generator": gen.name, "skipped": "tool_calls"})
                break
            answer = strip_think(message_text(out))
            question = judge_question(body, self.judge_question_chars, self.judge_question_head)
            verdict_req = {"model": body.get("model", "judge"), "temperature": 0, "max_tokens": 512,
                           "messages": [{"role": "system", "content": "You are a strict verifier. Check the answer for correctness. "
                                         "Reply with a short reason, then a final line 'VERDICT: PASS' or 'VERDICT: FAIL'."},
                                        {"role": "user", "content": f"Question/conversation:\n{question}\n\nProposed answer:\n{answer}"}]}
            if time.monotonic() >= deadline:
                history.append({"round": rnd, "generator": gen.name, "stopped": "deadline"})
                break
            with self.use("judge") as judge:
                v = judge.post("/v1/chat/completions", verdict_req, timeout=_call_timeout(deadline), reserved=True)
            vtext = strip_think(message_text(v))
            passed = "VERDICT: PASS" in vtext.upper()
            history.append({"round": rnd, "generator": gen.name, "judge": judge.name, "pass": passed, "reason": vtext[-400:]})
            if passed:
                break
            if "messages" in gen_body:
                gen_body["messages"] = list(body["messages"]) + [
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": "A reviewer found a problem:\n" + vtext[-1500:] + "\nPlease give a corrected, complete answer."}]
        out["tbx"] = {**({"retries": out["tbx"]["retries"]} if retry and "retries" in out.get("tbx", {}) else {}),
                      "mode": "retry_verifier" if retry else "verifier", "rounds": history}
        return out


def serve(cfg: dict, host: str, port: int) -> ThreadingHTTPServer:
    """Run the router HTTP server."""
    router = Router(cfg)
    if host not in LOOPBACK and not router.auth_token:
        router.stop()
        raise ValueError(f"refusing to listen on non-loopback {host} without a bearer token "
                         "(set router.auth_token or the TBX_ROUTER_TOKEN environment variable)")
    cls = _Server6 if ":" in host else ThreadingHTTPServer
    httpd = cls((host, port), make_handler(router))   # bind first: a taken port fails before any backend call or thread
    router.check_all()
    router.start_health()
    httpd.router = router  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx router."""
    ap = argparse.ArgumentParser(prog="tbx router", description=__doc__)
    ap.add_argument("--config", required=True, help="preset TOML with [router] and [[backends]]")
    ap.add_argument("--listen", help="HOST:PORT (default from preset, else 127.0.0.1:18099)")
    ap.add_argument("--rig", help="rig profile TOML (adds its [router.split] extras); default $TBX_RIG")
    ap.add_argument("--default-mode", choices=MODES,
                    help="override the preset's router default_mode (e.g. split, without editing the preset)")
    a = ap.parse_args(argv)
    from . import rig as rigmod
    cfg = rigmod.merge_router(load_config(a.config), rigmod.load(a.rig))
    if a.default_mode:
        cfg.setdefault("router", {})["default_mode"] = a.default_mode
    listen = a.listen or cfg.get("router", {}).get("listen", "127.0.0.1:18099")
    try:
        host, port = parse_listen(listen)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    try:
        httpd = serve(cfg, host, port)
    except (ValueError, OSError) as e:   # a malformed preset value (code_exec_*, ...), or a listen port already taken
        raise SystemExit(f"error: {a.config}: {e}" if isinstance(e, ValueError) else f"error: cannot listen on {listen}: {e.strerror or e}") from None
    print(f"router listening on http://{listen} modes={MODES} backends={[b.name for b in httpd.router.backends]}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.router.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
