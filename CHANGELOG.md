# Changelog

## [Unreleased]

### Comparison follow-ups (2026-12-31)
From a comparison with other local LLM routers and AMD GPU toolboxes.
#### Added
- Preset keys for llama.cpp instances: `spec` (`--spec-type`, one type or a list; `draft-mtp` runs the model's own
  MTP layers without a drafter file), `spec_draft_max`, `spec_draft_p_min`, `batch` and `ubatch` (`-b` / `-ub`).
  `tbx serve` checks them (types known to the pinned llama.cpp, drafter-based types need `draft`, ranges,
  `ubatch <= batch`) and refuses them on Citron instances. `tbx fit --ubatch N` scales the llama.cpp compute-buffer
  estimate with it.
- `bench/spec_ab.py`: starts llama-server twice on a free loopback port, without and with `--spec-type`, sends the
  same greedy requests at two prompt lengths, and prints decode tok/s, draft acceptance, tokens per decode round and
  whether speculation was active at all (a GGUF without MTP layers runs without it). The servers are stopped on exit,
  SIGTERM and Ctrl-C.
- `bench/phase0-run.sh`, two-card runs: a llama-bench `-ub 1024` / `-ub 2048` prefill sweep and the MTP A/B on the
  UD-Q4_K_XL layer split, each skipped (with a message) when a card lacks the free VRAM. `tbx bench table` shows the
  ubatch in the prompt column and the A/B rows with their tokens per round.
- Router failover for speed and quality, streamed or not: a backend that refuses or drops the connection before its
  reply is complete, or answers 503, gets the request retried once on another healthy backend. The reply carries
  `tbx.failover` (header `X-TBX-Failover` on a stream, readable by allowed browser origins) and `/metrics` has
  `naviforge_router_failovers_total`. `failover = false` in `[router]` turns it off.
- Streamed replies send `X-Accel-Buffering: no`, so an nginx reverse proxy passes tokens through as they arrive.
#### Fixed
- Router: a backend that closed the connection without a reply (crashed or restarted mid-request) got the client a
  500 "router error: RemoteDisconnected", the status for a router bug. urllib wraps only errors raised while sending,
  so RemoteDisconnected, IncompleteRead and ConnectionResetError from the reply arrived unwrapped. They are now 502
  "backend connection failed". Repro r48.

### Round 21 review fixes (2026-12-31)
#### Added
- `SECURITY.md`: report vulnerabilities through GitHub private vulnerability reporting, with what is in scope.
- `.github/dependabot.yml`: weekly pull requests when the SHA-pinned actions in CI get a new release. The pip pins in
  `tools/ci-requirements.txt` stay manual (numpy 2.4.x is the last line with Python 3.11 wheels).
- `pyproject.toml`: project URLs (homepage, issues, changelog).
#### Changed
- The docs name the published repository: README clones `https://github.com/whackem04/naviforge` (it said
  `git clone <this repo>`) and no longer says the repository is still named `rx7900-toolbox`; NOTICE names the same
  copyright holder as LICENSE (Navi Forge contributors).
#### Fixed
- Router, split mode: a `messages` field that is not a list now gets 400 "messages must be a list of message
  objects". `true` or `5` got Python's own error text ("'bool' object is not iterable"), and a string or an object
  was read character by character or key by key, classified as an empty request and sent on to a backend. A content
  part whose `text` is not a string is skipped for route classification instead of a TypeError. Repro r47.

## [0.1.0] - 2026-12-19

Initial public release.

### Round 20 review fixes (2026-12-19)
#### Changed
- Clarity, no change in behaviour: `Backend._request` builds the POST for both `post` and `open_stream` (the
  "model" rewrite was copied in each); `add_usage` (in router_backend, re-exported by `naviforge.router`) replaces
  the two copies of the usage merge in the retry and continuation steps; `Backend.last_check`, which was written but
  never read, is gone.
- `bench/eval_modes.py` and `bench/eval_hard.py` print the same failed-request warning as `tbx eval run`, with the
  first error (`evalh.failed_requests_warning`), and close their result files.
- Small cleanups: an f-string without placeholders in `tbx doctor`, an unused import in a test, and a code comment
  that named a private test session.
#### Fixed
- `tbx serve --run` checks every instance port and the router port before it starts anything. With a port already
  taken (a second `tbx serve`, say), the other server answered the readiness checks: tbx serve printed "listening"
  and "model loaded" for it, sent the Citron warm-up there, started its router, and only then saw its own backend
  exit with "address already in use" (exit 6). It now stops with `error: <name>: port N is already in use` (exit 2).
  Repro r44.
- `bench/eval_modes.py` and `bench/eval_hard.py` exit 3 with a warning when any request failed, as `tbx eval run`
  does: a failed request is graded as a wrong answer. eval_hard counted them but exited 0; eval_modes did not count
  them, and in speed mode dropped the error from the item, so a run against a router that was down looked like a
  model that answered everything wrong (accuracy 0.0, exit 0). Both record a failed item's `error`, and eval_modes
  now counts `errors` too. Repro r45.
- `tbx tune`: a plan with nothing to change (for example `--cap` above every card's live cap, which r41 made
  possible) now says `nothing to change`; `apply` no longer records an empty state file or schedules a restore timer
  for nothing.
#### Security
- The router no longer sends a backend's `api_key_env` key to another origin when the backend redirects. urllib
  copies every header into a redirected request, so a backend (or a proxy in front of it) that answered 302 with
  another host's address got the key there, on every health check and on chat requests, which urllib turns into a
  GET. `util.urlopen` now follows redirects with the handler `tbx eval` already used (moved from evalh to util as
  `SafeRedirects`): the key is dropped when scheme, host or port changes and kept within the same origin, and
  non-http(s) redirects are refused. This covers `tbx bench http` and serve's readiness checks too. Repro r46.

### Round 19 review fixes (2026-12-18)
#### Fixed
- `tbx tune apply --cap N` also switched the DPM level: with no `--preset` it used `stock`, whose level is `auto`, so
  a request to lower the cap moved cards from `manual` to `auto` (the round 16 live check saw exactly that). On
  amdgpu, leaving `manual` resets clock limits set in manual mode (`pp_dpm_sclk` / `pp_dpm_mclk`), and `restore` puts
  back only the level and the cap. `--cap` alone now changes only the caps; a preset (named, or `stock` when neither
  is given) still sets the level, with a note per card that leaves `manual`. `--cap` must be a finite number above
  0 (`--cap nan` was a traceback while planning; nothing was written). Repro r41.
- Router `best_of_n`: one sample answering "infinity" (or "inf", "1e400") made the request a 500. The vote's
  `grading.normalise` turned it into an infinite float and `int()` raised OverflowError. Such answers now stay text,
  as NaN already did, so the vote returns the majority. `tbx eval run` counted the same answer as a failed request
  (exit 3) instead of a wrong answer. Repro r42.
- Router: a `Content-Length` of more than 4,300 digits (leading zeros count) closed the connection with no reply
  and a traceback: `int()` refuses such strings. It is now a 413; leading zeros before a small length are still
  accepted. Repro r43.
- `repro/run_all.py` gives every repro a private `TMPDIR` and removes it (r14 and r23 left two entries in `/tmp` per
  `check.sh` run; both now also clean up when run alone). The repro helper's own requests skip environment proxies.
- `tests/helpers.py`: `fake_sysfs()` / `fake_proc()` trees are removed when the test process exits (a module run
  directly, without `tools/run_tests.py`, left about 80 of them in `/tmp`).
- `tests/test_build.py`: the patch-stack tests had no cleanup (four temporary trees left per direct run) and used the
  developer's git config, so `commit.gpgsign = true` gave five errors (or a signing prompt). They now pass
  `-c commit.gpgsign=false` and remove their trees.
- `tests/test_review_round17.py` uses a documentation address (192.0.2.10, TEST-NET-1) instead of a private-range
  one, which a private-address leak scan flagged.

### Round 18 review fixes (2026-12-18)
#### Fixed
- Router: some request bodies closed the connection with no reply and printed a traceback. Python's json accepts
  `NaN` / `Infinity` and turns `1e400` into inf; `int()` of that raised OverflowError, which request validation did
  not catch: `"tbx_n": 1e400` (or `Infinity`), and `"max_tokens": 1e400` on a split logic route, got no response;
  retry mode answered 500 for the client's mistake. A body nested past the parser's recursion limit (RecursionError)
  and `"messages": true` on a split route (TypeError) did the same. Bodies are now parsed as standard JSON only
  (non-finite numbers and NaN/Infinity are a 400), and any other error while validating a request is answered with
  its mapped status. Repro r37.
- Router, `tbx serve`, `tbx try`, `tbx bench http`, `tbx eval run`, the trader eval and the bench clients: calls to
  this machine's own servers went through `http_proxy` / `https_proxy` / `all_proxy` from the environment unless
  `no_proxy` listed 127.0.0.1. With a proxy exported, the router sent its backend health checks and every prompt to
  the proxy; a proxy on another machine cannot reach this machine's loopback, so every backend looked down (503).
  Loopback URLs (127.0.0.0/8, ::1, localhost) now never use a proxy (`naviforge.util.urlopen`); other hosts keep the
  environment's settings. curl does the same, so the loopback health checks in `bench/phase0-run.sh` (production
  ports) and `bench/ext_evals.sh` (shim port) pass `--noproxy`: a proxy's 502 read as "production down" and as a busy
  or ready shim. Repro r38.
- `install.sh --help` failed outside the checkout (`sed: can't read install.sh`, exit 2): it read `"$0"` after
  changing directory. A `--prefix` other than `$TBX_LAB` / the default lab built there but ended with
  "Next: ./tbx try ...", which looks in the default lab; the dry run and the last line now say
  `export TBX_LAB=<prefix>`. Repro r39.
- Router settings are checked at startup: timeouts, intervals, deadlines and `retry_factor` must be finite and > 0,
  counts and sizes >= 1 (`verifier_rounds`, `judge_question_head` >= 0). Before, `health_interval = 0` polled the
  backends' `/health` about 1,200 times a second, `read_timeout = -1` dropped every connection, `read_timeout = 0`
  made every POST a 408 and `max_body_bytes = 0` a 413. `tbx router` on a port that is already taken says
  `error: cannot listen on HOST:PORT: Address already in use` instead of a traceback, and binds before contacting
  any backend. Repro r40.
- `tbx doctor`: the sandbox section said "only for the trader eval's sandboxed grading", but bwrap also runs the
  router's `tbx_tests` and `bench/eval_hard.py` / `eval_modes.py`. "systemd user cgroup: available" now also needs
  the memory controller delegated to the systemd user manager (`user@<uid>.service`), not only present at the
  cgroup root: without delegation `systemd-run` accepts `MemoryMax=` but does not enforce it.
- CI: `actions/checkout` v4.4.0 and `actions/setup-python` v5.6.0 are Node 20 actions, and GitHub removed Node 20
  from its runners on 2026-09-23; now v6.1.0 and v6.3.0 (Node 24), still pinned by SHA. The workflow sets
  `permissions: contents: read`, `persist-credentials: false`, a 30-minute job timeout and `fail-fast: false`, and
  tests Python 3.14 (the reference rig's interpreter; added to the classifiers). The stale "hidden pytest tests"
  comments are corrected.
- `tools/run_tests.py` gives each run a private `TMPDIR` and removes it: tests that never cleaned up left about 160
  entries in `/tmp` per run (82 `tbx-sysfs-*` alone).
- `test_unsandboxed_path_caps_process_count` depended on timing: the unsandboxed cap is the uid's current task count
  plus `nproc`, and other test workers' threads coming and going made all 64 forks succeed once (Python 3.14, full
  parallel run). The test now pins the count, so the cap is always below what the uid runs.

### Smoke-test fixes (2026-12-18)
#### Fixed
- `install.sh`: the `tbx doctor` check it runs (dry run and `--apply`) now reports the requested `--prefix`
  (`TBX_LAB=<prefix>`); before, `== backends (lab ...)` showed the default lab. `unknown option ...` and the
  "no supported package manager" / "Python >= 3.11 required" errors now go to stderr.
- `tbx doctor`: free disk space is measured on the lab directory (or its nearest existing parent when the lab does
  not exist yet), not on the current directory. The text line names the directory measured. New `--lab DIR`
  (`--prefix DIR`) selects the lab to report.
- `tbx doctor`: new informational section for the optional trader-eval sandbox: whether `bwrap` is found and whether
  a systemd user cgroup looks available (systemd-run, cgroup v2 memory controller, user manager socket). Read-only
  checks only; doctor never starts bwrap or a scope and never fails because of them. `--json` gains a `sandbox`
  object; existing keys are unchanged.

### Round 16 review fixes (2026-12-18)
#### Fixed
- Pinned builds: the README said one build step (Citron's `rake chat_ui`) downloads unpinned content and "everything
  else is pinned". At the pinned llama.cpp, building `llama-server` also downloads its chat page from the Hugging Face
  bucket `ggml-org/llama-ui` (`LLAMA_USE_PREBUILT_UI` defaults to ON), checked only against a hash from the same
  bucket: in `tbx build llama.cpp-vulkan` / `llama.cpp-rocm` (and `./install.sh --apply`) and in Citron's
  `rake reference`. The llama.cpp recipes now pass `-DLLAMA_USE_PREBUILT_UI=OFF` (tbx only uses the server's API),
  and the README lists both Citron steps; vendoring the archive into `deps/llama.cpp/ui/apps/chat/dist/` covers
  both. Repro r36.
- `tbx build --jobs` must be >= 1 (0 ran the clone and the Citron steps, then failed at `cmake --parallel 0`).
- `paths.citron_llama_bin_dir` docstring: Citron's bundled build does include a `llama-server` (from `rake reference`).

### Round 15 review fixes (2026-12-18)
#### Fixed
- Trader eval, pytest grading path (hidden tests as a pytest module; no shipped v5 task uses it): the harness imported
  pytest inside a try/except, so a grading Python without pytest reported "pytest/stdlib internals changed" and
  the answer was scored wrong. The only setup check matched "No module named 'pytest'" in the run's output, which
  the candidate writes, so a wrong answer that printed that line raised a setup error and `run` stopped the whole
  eval. pytest is now checked once per interpreter inside the sandbox before any candidate runs, and the output
  check is gone. Repro r35.
- A `--python` (or `TBX_EVAL_PY`) that cannot be started (wrong path, not executable) was a traceback from the
  grading-Python check; it is now a setup error (exit 3). The check's own probes get at least 60 s whatever
  `--test-timeout` is.
- Tests: on an interpreter without pytest (the reference rig's eval venv), 7 tests of the pytest path failed and 3
  more passed only because every answer fails there; two had skip checks for a message the harness no longer
  printed. They now skip when pytest is missing. The end-to-end run test needs only numpy and pandas (all coding
  tasks are v5), so it runs there too.

### Round 14 review fixes (2026-12-18)
#### Fixed
- Trader eval: the grading Python defaults to the one running the eval, and nothing checked that it has numpy and
  pandas. Without them (the reference rig's system Python 3.14 has neither) 23 of the 58 reference solutions fail
  with `ModuleNotFoundError`, and a run in which every answer was the reference scored 35/58 coding with exit 0 and
  no error: a setup problem counted against the model. `run`, `grade-reference` and `validate_tasks.py` now import
  both inside the grading sandbox first and stop with a setup error (exit 3, before any request) if they cannot.
  The check runs in the sandbox because a `pip install --user` copy imports outside but is hidden there.
#### Added
- `*.results.json` meta records `grader_python` (e.g. `3.12.16, numpy 2.5.5, pandas 3.1.2`); `grade-reference` and
  `validate_tasks.py` print it.
#### Changed
- `--python` help, the runner's docstring and the README no longer say grading needs pytest: every shipped coding
  task uses the v5 probe/check path; the pytest harness is described as the path for pytest-module task files.

### Round 13 review fixes (2026-12-18)
#### Fixed
- Trader eval memory cgroup: `TBX_SANDBOX_REQUIRE_CGROUP=1` only applied once a size was set, so with the new default
  (size unset) a host with no working scope graded every answer with no cgroup and no message. It now makes the
  default mandatory: no working scope is a setup error. Repro r32.
- Memory cgroup state was shared by worker threads without a lock. A recheck cleared the cached mode before probing,
  so another worker building its command meanwhile probed the dead scope itself, saw no scope and no "lost" flag yet,
  and ran its candidate without the cgroup (trader eval with `--workers` > 1, and the router). Probes, rechecks and
  wrap decisions now hold one lock, so that worker waits and then gets the setup error; parallel workers also no
  longer start one probe each. Repro r33.
- `run_trader_eval.py run`: `--retries -1` sent no request and graded an empty answer for every task (0% with 0
  errors, exit 0), `--workers 0` was a traceback, and `--limit -2` dropped the last two tasks. `--workers` must be
  >= 1 and `--retries` / `--limit` >= 0. `grade-reference` reports a setup error (root, no sandbox, a required
  cgroup missing) as `error: ...` with exit status 3, as `run` does, instead of a traceback.
#### Added
- `*.results.json` meta records `grader_memory_cgroup` (e.g. `1024 MiB, user scope` or `off`), probed once before
  the workers start, since by default the cgroup depends on the host.

### Round 12 review fixes (2026-12-18)
#### Changed
- Trader eval: each graded answer now runs in a 1 GiB memory cgroup (`Limits.mem_mib`) by default when a
  `systemd-run` scope with an enforced `MemoryMax` works on the host, bounding memfd and SysV shared memory. Where no
  such scope works, grading continues without one and without a warning. `TBX_SANDBOX_CGROUP_MEM_MIB=0` opts out,
  `<MiB>` or `auto` sets the size, and bad values or values below 64 MiB stay setup errors. A scope that worked and
  then stopped still stops the run as a setup error (partial results kept). The router is unchanged (off by default).

#### Fixed
- GGUF header numbers: `kvcache.layout()` built per-layer lists sized by `block_count`, so a 276-byte header claiming
  150M layers took 2.4 GiB and 13 s under `tbx try --plan` (linear in the claimed count), and float64 values past the
  uint32 range made the KV estimate raise `OverflowError`. A `block_count` above 4,096 (llama.cpp loads at most 512)
  is refused as not a usable model header, and header values must be ints in 0..2^32-1, else they fall back to the
  default. Repro r28.
- `tbx eval run` scored failed requests (dead endpoint, 401, bad JSON) as wrong answers and exited 0, with nothing
  in the results to show it. Failed requests are now counted (`errors`, and `error` per item), a warning says the
  accuracy is not the model's, and the exit status is 3. `--key-env` naming an unset variable is an error instead of
  an unauthenticated run. Repro r29.
- `tbx eval run`: a `completion_tokens` too large for a float still crashed the run after grading (the tokens/s
  division); counts outside 0..2^31 now count 0. Repro r30.
- `tbx eval run --limit 0` evaluated every item and `--limit -2` dropped the last two; `--limit` and `--max-tokens`
  must now be >= 1 (`run_suite(limit=0)` evaluates none). `tbx try --ctx` must be >= 1 (a negative value was a
  traceback after round 11's kvcache check).
- `tbx serve`: two instances with the same name (or names that are equal once reduced to `[A-Za-z0-9._-]` for the
  log file) passed validation, shared one run log, and `wait_ready` waited for only one of them. Instance names must
  differ, also as log names, and backend names must differ (`tbx serve` and `tbx router` both refuse). Repro r31.
- `tbx compare` still crashed on a hand-edited row whose `date`, `model_name` or `backend` was not a string; every
  cell is now printed as text on one line.
- `tbx fit --sweep --vram nan` (or `--gpus 0`) was a traceback; it is now the same usage error as without `--sweep`.
- `install.sh`: a relative `--prefix` was taken relative to the checkout (the script cd's there first); it is now
  relative to the directory you ran it from.
- `tools/check.sh`: `bash -n a b c` parses only `a` (the rest become `$1`, `$2`), so the shell syntax step checked
  `tbx` alone; each script is now parsed, and `install.sh` is parsed and shellchecked too.
- CHANGELOG: the round 11 audit section had been inserted under the round 11 review heading, above its first
  entries, so those entries read as audit fixes; the two lists are now separate.

### Round 11 review fixes (2026-12-18)
#### Fixed
- Rig time windows that cross midnight never blocked: `rig.in_block` (tbx serve --rig-guards) and phase0-run.sh's
  `in_window` and watchdog compared `start <= now < end`, which no time satisfies for `["22:00", "06:00"]`, so an
  overnight production schedule was never protected. An end before the start now crosses midnight (the window
  belongs to the weekday it starts on); `rig.load` refuses start == end, non-HH:MM times, unknown time zones and
  weekdays outside 1..7 instead of failing later inside the guard. Repro r25.
- GGUF header reader: every element of an array under the 5M skip limit became a Python object, so a crafted header
  took about 10x its size in memory (95 MiB file: 969 MiB) under `tbx try` / `tbx fit`. Arrays over 65,536 entries
  and strings over 1 MiB are skipped and recorded by length, inner arrays are never kept, header-wide budgets cap
  the rest, and tensor names / dimensions get llama.cpp-like limits. A 150k-entry tokenizer vocabulary is no longer
  materialised either. Repro r26.
- `TBX_SANDBOX_CGROUP_MEM_MIB` was validated per run, so a bad value (or one under the new 64 MiB floor) made every
  code-checking request a "400 bad request". The router now refuses to start with it when `allow_code_exec` is on,
  and a run that meets it raises `SandboxUnavailable` (503). Repro r27.
- Memory cgroup requested but not required: after a scope stopped working mid-life, the first run was refused and the
  cached failure then let later runs go on without any limit. A lost scope now keeps refusing until the retried probe
  passes again, required or not (a scope that never worked still only warns).

#### Fixed (audit of evalh, trycmd, serve logs, fit/kvcache, install.sh)
- `tbx eval`: a redirect to another origin carried the bearer token (`--key-env`) along, and redirects to ftp://
  were followed (urllib already refused file://). Cross-origin redirects now drop `Authorization`; non-http(s)
  redirects are refused.
  Responses are read up to 64 MiB. A `usage` that was not an object, or a non-numeric `completion_tokens`, crashed
  the run after the answer was graded; such values now count 0. Non-object responses raise a clear error (counted as a
  failed item). The dataset fetch checks that the page has a `rows` list.
- `tbx try`: file paths from a Hugging Face repo listing were joined to the download folder unchecked, so `../` or
  absolute paths could write outside it. Unsafe paths are dropped from the listing and refused by download and
  `--plan` header fetch; download also refuses to write onto a symlink. The repo listing read is capped at 64 MiB.
- `tbx compare`: one malformed leaderboard line (invalid JSON, non-object row, wrong `bench`/`eval` type, non-UTF-8
  bytes) crashed the whole table. Bad lines are skipped and counted.
- `tbx serve`: an instance name with `../` in a preset put the run log outside the logs folder; names are reduced to
  `[A-Za-z0-9._-]`. Run logs are opened with `O_NOFOLLOW`, so a symlink planted at the log path is not followed.
- `kvcache`: negative header values (e.g. `key_length = -128`) were used as-is and inflated the KV estimate; negative
  or non-finite values now fall back to the default, and a negative context is refused.
- `tbx fit`: `--ctx -5` gave a negative KV size and reported FITS; `--vram nan` printed `nan`. ctx < 1, gpus < 1,
  and negative or non-finite vram/ram/reserve/cache-ram are now errors.
- `install.sh`: `--prefix` without a directory died with an "unbound variable" message, and `--prefix --apply`
  silently took `--apply` as the directory (dry run). Both now exit 2 with a clear error.

### Round 10 review fixes (2026-12-18)
#### Fixed
- Memory cgroup probe: `cgroup_memory_works()` trusted systemd-run's exit status, but systemd accepts
  `-p MemoryMax=` where the kernel cannot apply it (memory controller not delegated to the user manager, or
  `cgroup_disable=memory`), so `require_cgroup` could pass with memfd and SysV shm unbounded. The probe now reads
  `memory.max` / `memory.swap.max` in its own scope, with the same environment the runs get. Repro r24.
- A scope that could not be created during a run (systemd-run exits 1 before the command starts, e.g. the user
  manager stopped with the last ssh session) was graded as the candidate failing: every remaining correct answer
  was marked wrong. After a failed wrapped run the scope is re-probed; a dead scope raises `SandboxUnavailable`
  (router) / `GraderSetupError` (trader eval), which a candidate cannot fake. `run_trader_eval` now keeps the
  tasks graded before a setup error (marked partial, exit 3) and `compare` flags partial runs. Repro r23.
- Scopes: `--collect` (an OOM-killed run no longer leaves a failed unit loaded), `--no-ask-password`; a failed probe
  is cached for 60 s and the "no cgroup" warning is printed once per process, not once per graded task; values below
  64 MiB are refused (every run would be OOM-killed and graded as the model's failure).
- The trader grader wraps its unsandboxed path (`TBX_ALLOW_UNSANDBOXED=1`) too, as `run_python` already did.
- `tbx router`: a malformed preset value (`code_exec_*`) was a traceback; now `error: <preset>: <reason>`.

### Round 9 review fixes (2026-12-18)
#### Added
- Optional memory cgroup for sandboxed code (`naviforge/sandbox.py`): `Limits.cgroup_mem_mib`,
  `router.code_exec_cgroup_mem_mib` or `TBX_SANDBOX_CGROUP_MEM_MIB` (MiB or `auto`) wraps the sandbox command in
  `systemd-run --user --scope -p MemoryMax=<N>M -p MemorySwapMax=0` (system scope as fallback), so `memfd_create`
  and SysV shared memory are bounded by the kernel. `cgroup_memory_works()` probes the host. Without a working
  scope it warns and continues, or fails closed with `require_cgroup` / `TBX_SANDBOX_REQUIRE_CGROUP=1`. Off by
  default. The trader grader honours the env var.
#### Fixed
- Trader grader: child stdout/stderr went through `communicate()` into the grader's memory (768 MiB of output: 3.9 GB
  resident; an infinite print loop in a model answer would have run the box out of memory). Both streams now go to
  files under the child's RLIMIT_FSIZE and only their last 64 KiB is read back. Repro r18.
- Trader grader: the sandbox showed all of `/` except a few hidden directories, so a checkout under `/opt`/`/data` or
  any other copy of `tasks/coding.jsonl` was readable; a generic answer-key search passed 58/58 coding tasks. The
  grading sandbox now binds only the system directories and the interpreter (`minimal_root`) and hides the checkout
  and lab folder. Repro r19.
- Trader grader (v5): the result file was read with `is_file()` + `read_bytes()`, following a planted symlink: a large
  file was read whole, a sandbox-hidden file was parsed, and an unreadable one raised out of `run_hidden_tests` and
  ended `run_trader_eval` (which writes results only at the end). Now `O_NOFOLLOW`, regular file, 2 MiB cap; per-task
  grader errors fail that task (`GraderSetupError` still stops the run). Repro r20.
- Sandbox (router code execution too): every bwrap tmpfs (`/tmp`, `/dev`, `/sys`, the hidden directories) was
  writable and unbounded host RAM (2 GiB from 256 MiB into each), and RLIMIT_FSIZE capped files, not their number
  (1 GiB from 64 files). Tmpfs mounts are read-only, `/tmp` and `/dev/shm` live in the workdir, and `watch_quota`
  kills a run whose workdir passes `disk_mib` / `disk_entries`. memfd/SysV shm remain unbounded without a cgroup
  (documented). Repro r21.
- `tbx tune apply --for`: the systemd unit ran `python3 -m naviforge.tune` without `./tbx`'s PYTHONPATH and failed
  with "No module named naviforge", so caps were never restored (the rig run used `--dry-run`); a relative `--state`
  was recorded relative. `restore --dry-run` performed the restore. Cancel sent SIGTERM as root to any pid in the
  timer file (stale after a failed restore or a reboot) and stopped any unit named there. Fixed: PYTHONPATH and
  absolute paths passed explicitly, helper output logged, `--dry-run` honoured, only our helper (pid + start time +
  marker) or a `naviforge-tune-restore-N` unit is ever signalled or stopped, and the timer's own restore no longer
  stops itself. Repro r22.
- `tbx bench table` peaks: `run.log` stamps were local time-only but read as UTC, so a rig not set to UTC got no
  peak VRAM / peak C at all. phase0 now stamps `YYYY-MM-DD HH:MM:SS UTC`; old stamps are read in their zone when it
  is the local one and skipped otherwise (never shifted onto another step's samples).
- `tools/run_tests.py`: a target that exited 0 without running its tests (`os._exit(0)` in code under test) counted as
  OK. Targets must now report at least the tests they define (from the AST), and each has a timeout.
- Task `code_hist_failed_agents_composite`: the builder sliced the buggy version one line short (it did not parse, so
  "buggy fails" was vacuous and the model was shown broken code); the reference raised NameError on `ticker` when
  every agent failed and the tests accepted any exception there, although the prompt asks for
  `{'error': 'all_agents_failed'}`. Builder, record and check fixed; `validate_tasks.py` now requires both versions
  to parse.
- Router metrics: `int(usage["completion_tokens"])` ran after a successful completion; a backend reporting "n/a"
  turned the answer into a 500. Token totals are best effort now.
- Docs and comments: 23 stale `toolbox/...` references after the rename.

### Round 8 A+ pass & bonus features (2026-12-17)
#### Fixed (after the Dec 17 live hardware verification)
- `tbx bench table` / `bench summarize`: per-step `peak °C` (and VRAM peaks from `vram.csv`) were missing for runs
  that cross 00:00 UTC. `run.log` stamps are time-only, and they were all placed on the UTC date of the first
  sample, so steps after midnight matched no samples. `_temp_peaks` and `_vram_peaks` now share `_step_windows`,
  which moves the date forward when the clock jumps back across midnight and also reads full
  `YYYY-MM-DD HH:MM:SS` / ISO timestamps. Checked on the captured live `phase0 --quick` run (23:59:46 to
  00:02:53 UTC): per-step peaks 69 / 75 / 85 / 79 / 72 °C. New tests cover the midnight crossing.
- `tbx bench phase0 --quick` (and other `phase0-run.sh` flags placed before a positional argument) failed with
  `unrecognized arguments: --quick`, and `-- --quick` reached the script as `unknown arg --`. `tbx bench phase0`
  now passes every argument through to `bench/phase0-run.sh` unchanged and drops a lone `--` separator.
#### Added
- Trader eval task set v5 (out-of-process grading): all 58 coding tasks split into `probe` (runs inside the bwrap
  sandbox, returns strictly plain JSON primitives to a dedicated result file, exits via `os._exit`) and `check`
  (runs in the parent process on `json.loads()` data using only Python stdlib, never importing candidate code).
  Structurally closes `sys._getframe()` frame-walking, `gc` introspection, pytest monkeypatching, `atexit`
  forgery and always-equal objects. New repro `repro/r17_frame_walk_forged_pass.py`.
- `naviforge` import package: renamed from `toolbox/` to `naviforge/` with a `toolbox/` backwards-compatibility
  shim preserving `sys.modules` module identity for one release; verified via non-editable `pip install .`.
- Peak junction temperature per step in `tbx bench table`: `naviforge.thermal` supports `--peak-out` and
  `--samples-out`; `phase0-run.sh` and `bench.py summarize` record `peak_junction_c`; `tbx bench table`
  renders a `peak °C` column whenever any row has peak temp data.
- Prometheus `GET /metrics` endpoint on the router (`text/plain; version=0.0.4; charset=utf-8`, read-only,
  honors bearer token when configured, exposes request totals, backend inflight gauge, backend request totals,
  request duration sum/count, and completion token totals).
- `tbx tune apply --for <duration>` (10s..24h, e.g. `30m`, `2h`, `90s`) with `--dry-run`: schedules an
  automatic `tbx tune restore` via `systemd-run --on-active` or a detached background fallback, cancelled cleanly
  by manual `tbx tune restore`.
- Stdlib-only parallel test runner (`tools/run_tests.py`, wired into `tools/check.sh` and `Makefile`),
  bringing the 454-test suite to ~12.5 s across 8 workers (down from ~56 s serial).

### Round 7 review fixes (2026-12-17)
#### Fixed
- Trader eval: three-line monkeypatches with no token and no introspection still forged passes (replace
  `_pytest.reports.BaseReport.failed`/`.passed`, a no-op `Function.runtest`, a patched `math.isclose`, or a patch
  inside `f()` that a thread undoes later). The harness now snapshots pytest/stdlib/test-import internals at session
  start and checks them before counting each report. Repro r16 and five tests.
- Trader eval: a module-level "always equal" object passed 10 of 58 coding tasks. The generated conftest rejects
  returned objects whose own class overrides comparison, truth or numeric conversion.
- Thermal guard: `--sustain nan|inf` never aborted and a negative `--interval` crashed it after one poll; both are
  validated now (sustain 0..60 s, interval 0.05..5 s), and `ext_evals.sh` checks `TBX_THERMAL_SUSTAIN_S` /
  `TBX_THERMAL_INTERVAL_S` before any work.
- `phase0-run.sh` and `ext_evals.sh` only checked the guard at start; a guard that died later (crash, OOM kill)
  left the run unguarded. A supervisor now stops the running step and every later one when the guard exits.
- A non-editable `pip install .` resolved REPO_ROOT to site-packages: `tbx bench phase0` died inside bash and
  `tbx eval fetch` defaulted to writing into site-packages. Checkout-only commands now say so; eval data defaults
  to `~/.local/share/naviforge/evals` outside a checkout.

### Round 6 review fixes (2026-12-17)
#### Fixed
- Trader eval: a candidate could forge a pass by printing a fake pytest summary at exit. Hidden tests now run in-process
  under a harness that binds os.write/os._exit before importing the candidate, reads a per-run token from stdin
  (then points stdin at /dev/null), and prints one token-tagged `TBX-RESULT` line; the old last-line parser is gone.
  A timeout kills the whole process group. New repro `repro/r15_atexit_forged_pass.py` and five forgery tests.
  Known limit: frame or gc introspection in the same process can still forge a result; the fix is a task-format
  change (planned for task-set v5).
- `python3 -m toolbox.bench summarize` did nothing (no `__main__` guard). Every command module now has one, with a
  test that runs each module's `--help` through `-m`.
- Thermal guard fails closed: 5 consecutive unreadable junction polls abort the run, and it refuses to start with no
  readable sensor unless `--allow-unreadable` (or `TBX_THERMAL_ALLOW_UNREADABLE=1`) is given or
  `TBX_ABORT_JUNCTION_C=off`. `bench/ext_evals.sh` exits 3 when no amdgpu card is found.
- Citron patches: `CITRON_GPU` / `CITRON_SPLIT_GPU` are parsed strictly (decimal 0..1023, anything else is an error);
  staging buffers are released on every error path and `stage_copy` checks its fence.
- `install.sh`: the `--prefix` argument is quoted.
- `build/scrub.py --check` without the private table exits 2 ("cannot check; nothing was written") instead of
  passing; new `tests/test_scrub.py`.
- Phase0 fixtures use a neutral lab path.
- .gitignore anchors `build/` to the repo root; unanchored, it hid `evals/trader/build/` from fresh imports (test added).
#### Changed
- `toolbox/router.py` is split by concern into `router_backend.py`, `router_split.py` and `router_http.py`;
  `toolbox.router` re-exports every public name, so imports and `python3 -m toolbox.router` are unchanged.
- One implementation each of `strip_think`, `extract_code` (`toolbox/grading.py`) and `wilson` (`toolbox/stats.py`);
  the trader eval re-exports them under the old names.
- Trader eval task set v4: the pipeline is called DemoScreener, and its thresholds, Kelly tiers, caps, circuit-breaker
  and blackout limits and gate margins are generic values. Answers recomputed; v4 scores are not directly comparable
  with v3. `scrub.py` gains whole-word replacements so the old short name cannot come back.
- README grading section rewritten for the new harness.
#### Added
- `pyproject.toml` (PEP 621, `pip install -e .`, console script `tbx`).
- CI: actions pinned by commit SHA, test dependencies pinned in `tools/ci-requirements.txt`.

### Review fixes (2026-12-15)
- Tests: the unit suite runs in about 36 s instead of about 116 s, with the same 405 tests and assertions. Most of
  the time went to stopping test HTTP servers: `socketserver.serve_forever` polls for shutdown every 0.5 s, and the
  router tests start and stop one to three servers per test. The tests now start them with a 0.02 s poll
  (`tests.helpers.serve_in_thread`). A few real-time waits in timeout tests are shorter but still exercise the same
  paths. `bench/ext_evals.sh` accepts optional `TBX_THERMAL_SUSTAIN_S` / `TBX_THERMAL_INTERVAL_S` overrides for its
  thermal guard (defaults unchanged: 5 s and 0.5 s). The GGUF reader skips huge string arrays by walking their
  lengths in a memory map instead of decoding each string (same checks and errors).
- Hardware-check fixes (phase0 run on the reference rig):
  - `tbx bench table` no longer prints headers only for a `bench/phase0-run.sh` results folder. phase0 now writes one
    summary JSON per step (`<label>.json`: label, backend, gpus, quant, ctx, prompt, pp_tok_s, tg_tok_s,
    tokens_per_round when there is one, peak_vram_gib), via the new `tbx bench summarize DIR`. `table` reads those
    summaries and, for older folders without them, parses the step outputs itself: Citron bench `.out` lines
    (`prompt eval ... (N tokens/s)`, `decode N emitted tokens/s`, `N emitted tokens/round`), citron-llama
    `common_perf_print` lines, and llama-bench `-o json` (one row per pp/tg test). Missing peak VRAM is filled from
    `vram.csv` + `run.log`. `table` prints a warning and exits 1 when it finds no rows (2 if the path is not a folder).
  - Sandbox: a relative interpreter path (`../venv/bin/python`) is made absolute before bwrap runs it (bwrap
    changes into the workdir first, so it failed with execvp "No such file").
  - Sandbox: the AppArmor/userns hint is shown only when the bwrap probe actually failed with a user-namespace or
    permission error, not just because the userns sysctl is 1.
- Router: a client that resets or closes the connection before the reply (for example while its body is still
  being read, so the 408 or the body read hits a reset connection) no longer makes the handler thread print a
  traceback through `socketserver.handle_error`. Such a daemon thread still writing to stderr at interpreter
  shutdown could abort the process, which showed up as a flaky SIGABRT (exit 134) from repro r07 after it had
  already reported "fixed". Regression test: `test_client_reset_before_408_prints_no_traceback`.
- Trader task set v2: the logic_rsi prompts state that the averages start at the first change (pandas diff().dropna() + ewm(alpha=1/14, adjust=False)), and those tasks grade at 0.05 absolute; answers re-verified, unchanged. Runs record task_set_version. The split preset logic route is reasoning low, max_tokens/min_max_tokens 16384. See docs/results/ext-evals.md.
- GPU validation fixes: `tbx build citron` also runs `rake chat_ui` (without it `bin/citron --listen` refuses to start).
  Re-running `tbx build` is idempotent: the patch stack is replayed on the HEAD files in a scratch dir and compared with
  the tree (applied -> no-op, pristine -> apply in order, anything else -> refuse with a reset hint).
  `phase0-run.sh --gpu N` is a one-card run: the 2-card step is skipped (opt in with `--two-card`), the citron-bench llama step is pinned with NODEVICE_SELECT=1 GGML_VK_VISIBLE_DEVICES=N, and --card defaults to cardN.
  phase0 never reuses a results folder: the name carries seconds + PID and an existing folder is refused (a reused one inherited a stale stop flag).
  `tbx serve` reports "listening" (/health 200) and "model loaded" separately: each Citron instance gets a 1-token warm-up request (Citron loads lazily); a failed warm-up stops the run (exit 5). `--no-warmup` skips it.
  Note: Citron rebinds its GPU graph (12-14 s on the test rig, like a reload) whenever the sampling configuration changes between requests (greedy vs sampled, reasoning off vs on); the warm-up binds the instance default, so a client with other settings pays one rebind.
  `tbx tune` treats the live cap as the ceiling: a plan never raises a cap (a target above the live cap leaves that card alone, with a note).
  `tbx serve` writes one log per run (logs/serve-NAME-STAMP.log); logs/serve-NAME.log is a symlink to the newest.
  A pre-existing regular logs/serve-NAME.log from older versions is moved to serve-NAME.legacy.log so the symlink can take its place.
- CI installs pytest, numpy and pandas (the trader eval sandbox tests need them). `phase0-run.sh` reports a missing `--gpu`/`--card`/`--rig` value with a clear error.
  `tbx tune` leaves a cap alone when the live cap cannot be read, unless `--allow-unknown-live-cap` is given.
- Name: the project is now called Navi Forge in the docs (package and paths are still `rx7900-toolbox`).
- Security: router code execution (`tbx_tests`) is off unless `router.allow_code_exec = true` and runs in a bubblewrap sandbox;
  JSON-only POSTs, normalised Origin allowlist, body size cap, overall body-read deadline, Transfer-Encoding refused,
  optional bearer token (required off loopback, and for `allow_code_exec` everywhere); code execution refused as root;
  eval graders run generated code in the same sandbox (`--unsandboxed` to opt out); private files 0600 / dirs 0700.
- Pinned inputs: Citron by full commit SHA; `tbx try` downloads from a pinned Hugging Face commit (catalog `hf_revision`,
  else main resolved once) and checks sha256 (catalog, else the HF LFS oid); `--no-verify` skips the check.
- One `toolbox/paths.py` for lab, build, model and binary paths; preset model paths are `[vars]`; `tbx try` uses it too.
- KV cache estimates come from the GGUF header (`toolbox/kvcache.py`).
- Rig-specific behaviour (time windows, production ports, trading keywords) moved to a rig profile (`configs/rigs/example.toml` shows the schema), used only
  with `--rig` / `--rig-guards`. `2x-dual-citron` is 256K on both cards; the shared-card variant is a separate preset.
- Installer and doctor handle apt, dnf and pacman; doctor finds Vulkan headers generically and knows other RDNA cards.
- Router: connect-first streaming, precise error statuses; `tbx serve` waits for readiness and closes its log handles.
- `toolbox/grading.py` holds all graders (bench/mathgrade.py moved to toolbox/mathgrade.py); stored published results are
  re-graded in the tests.
- Citron layer-split patch: VkDeviceSize copy math, staging growth, teardown (needs a GPU run).
- Results moved from the README to `docs/results/`, with notes on uncorrected statistics, run-to-run divergence and the
  inflated MBPP best-of-n number.

### 2026-12-15
#### Added
- `evals/trader/`: trader eval suite. 58 coding-fix tasks (14 from real DemoScreener fix commits, 44 synthetic bugs in real DemoScreener functions,
  hidden pytest tests, sandboxed offline) and 80 deterministic trading-logic tasks from DemoScreener's prompts, schemas and rules (+41 extra).
  `run_trader_eval.py` runs any OpenAI-compatible endpoint with --mode / --reasoning / --max-tokens / --route, writes per-task results
  and a summary, and compares two runs with paired exact McNemar. `build/export_sft.py` writes 179 reference prompt/response pairs (SFT seed, generated locally, not shipped).
  11 new unit tests.
- Router: new mode `split` (split routing preset). Logic/math requests go to thinking on + `speed`, coding requests go to
  thinking off + `retry_verifier`. The route comes from a configurable keyword heuristic, and clients can override it with
  `tbx_route` / `X-TBX-Route` and the reasoning with `tbx_reasoning` / `X-TBX-Reasoning`. The choice is reported in
  `tbx.split` and in `X-TBX-Route*` response headers. Select it with preset `2x-gen-plus-judge-split`,
  `tbx router --default-mode split`, or per request. Other modes and the defaults are unchanged. Not yet measured on GPUs.
- `bench/ext_evals.sh`: EvalPlus (HumanEval+, MBPP+) and lm-evaluation-harness (gsm8k, arc_challenge, mmlu_pro) against any OpenAI-compatible
  endpoint (router or Citron), with --mode, --limit, --id-range, --dry-run. Pinned in `bench/ext-evals-requirements.txt` (evalplus 0.3.1, lm_eval 0.4.13).
- `bench/ext_eval_shim.py`: localhost shim that sends reasoning_effort off, injects the router mode, and repairs null/empty content
  (EvalPlus crashes on null; empty content would score 0).
- `tools/check.sh` runs an ext_evals.sh --dry-run (no network); 5 new tests (65 total).
#### Measured (IQ3_XXS single card, router)
- HumanEval+ speed 0.933 / 0.909 (base / plus), retry 0.927 / 0.902; lm-eval gsm8k (200 items, 5-shot) 0.955.

### 2026-12-14 evening
#### Fixed
- Router: a failed /health right after a long request finished no longer marks a previously healthy backend down
  (10 s grace after the last request ended). GPU re-test (batch F, 18:03 ET): 4 rounds of concurrent ~27K-token prompts
  plus 24 follow-up requests, 0 responses with 503.
- Router: best-of-n for code no longer votes on the last number. With provided tests (tbx_tests) it picks the first
  candidate that passes; without tests it uses identical-code majority, otherwise a judge choice.
- Router: best-of-n spreads samples over every healthy backend, including a card with role "judge".
#### Added
- bench/eval_hard.py (MATH-500 L4-5, GSM-Hard, MBPP; Wilson 95% CI) and bench/mathgrade.py.
- README: harder-eval results and Citron layer-split measurements.
#### Measured
- Verifier with card 1 as judge: MATH L4-5 105/120 vs 101/120 single; GSM-Hard 88/100 vs 83/100; MBPP 90/100 vs 89/100.
- Best-of-2: 101/120, 84/100, 91/100. No difference significant at 0.05.

### 2026-12-14 (dual-card runs on the reference rig)
#### Fixed
- Router: `model: "tbx-<mode>"` is no longer forwarded to backends (Citron answered 404, router returned 503).
- Router: a health-check timeout on a backend that is busy with a long prefill no longer marks it down (caused 503s after ~27K-token prompts).
- `phase0-run.sh --ram-sweep`: decode column now parses drafter output (`N emitted, X emitted tokens/s`); llama-bench `-fa 1` -> `-fa on`.
#### Changed
- `tbx fit`: RX 7900 XT transient-peak correction from measured board peaks (IQ3_XXS 256K: 18.50 GiB with DFlash2, 17.82 without).
- Preset `2x-dual-citron`: card 1 at 128K on port 18081 (another GPU service shares card 1 on the reference rig), best_of_n 2.
#### Added
- `bench/dual_client.py`, `bench/eval_modes.py` (GSM8K / HumanEval per router mode), `bench/hoststage.c` (host-staged GPU0<->GPU1 copy latency).
- README: measured single- and dual-card results.

## [0.1.0] - 2026-12-14
### Final additions (late 2026-12-14)
- Router: new modes `retry` and `retry_verifier` (retry-on-cutoff). A reply that ends with `finish_reason = length` is continued
  once (concisely, `retry_factor` x `max_tokens`), then forced to a short final answer if still cut off (`retry_final_tokens`, default 256);
  extra steps are listed in `tbx.retries`. 3 new unit tests (59 total).
- Measured (MATH L4-5, 262 items): retry 225/262 vs single 218/262 (exact McNemar p = 0.039, median 2.08 s, truncated 11 -> 2);
  retry_verifier 230/262 (p = 0.002 vs single, median 3.33 s). UD-Q5_K_XL split 5 224/262 (p = 0.345) and UD-Q4_K_XL split 4
  221/262 (p = 0.720) vs single IQ3: no significant gain, ~50% slower median. README table updated.
- Router: replies whose answer is empty because the token budget went to `reasoning_content` are flagged with
  `tbx.empty_content = "reasoning_only"` and, on `finish_reason = length`, a `tbx.note` explaining the fix (this was the cause of
  empty `content` from `tbx serve` on the split preset with `max_tokens = 256`). 3 new unit tests.
- `tbx try --plan` on a Hugging Face model reads only the GGUF headers (HTTP Range, sparse files under `.plan-headers`) instead of
  downloading the whole model (Qwen4-35B-A3B UD-Q4_K_XL: 33.75 GiB not downloaded, ~32 MiB fetched). 1 new test (56 total).
- Preset `2x-split-q5-256k` (UD-Q5_K_XL, split 5; split 6 runs out of VRAM with the drafter). Split presets document `reasoning = "off"`.
- `tbx fit` detects cards, VRAM and host RAM from sysfs/procfs.
- README: verifier on the full MATH L4-5 set, 228/262 vs 218/262 single (exact McNemar p = 0.013); best-of-2 with the
  spread fix; final split + drafter speed table; split-vs-single correctness notes, including one adaptive-drafting divergence on prose.
### Overnight additions (2026-12-15)
- Drafter by task (IQ3_XXS one card): keep the drafter on for code (~2.3x, 428 vs 185 tok/s on long code); no real gain on long prose
  (183 vs 179 tok/s). Accuracy differences between drafter modes are greedy-trajectory noise, not a drafter cost.
- Long context on the Q4 split, 64K-256K: prefill ~2,200-2,490 tok/s, decode 124-144 tok/s, VRAM card 0 ~12.2 GiB / card 1 ~20 GiB,
  needle 12/12 found.
- Split handoff: fence vs semaphore (`CITRON_SPLIT_SEMA=1`). Fence is faster in every case (64K decode ~133 vs ~72 tok/s,
  256K ~128 vs ~73 tok/s; needles found in all runs). `tbx serve` now pins `CITRON_SPLIT_SEMA=0` for split instances; preset key
  `split_sema = true` opts in. 1 new unit test (60 total).

### Phase C (2026-12-15)
- MBPP 100, IQ3 one card: retry 91/100 vs speed 90/100 (fixed 1, broke 0, p = 1.0), truncated 3 -> 1. Not significant on code.
- Concurrency: two IQ3 instances (one per card) behind the router, workers=2: GSM-Hard 100 85-97 vs 46 items/min, MBPP 100 154 vs 74
  items/min (~1.9-2.1x), same accuracy (p = 1.0).
- Retry on the Q4 split at 64K/128K: needle found 16/16; replies cut at max_tokens 64 or 256 were continued to a normal stop.
  Retry latency not comparable (prefix cache).

### Known gaps
- The layer split and its drafter support are experimental (Citron patch 0002); adaptive drafting on the split is not bit-identical
  to one card on every prompt.
- Citron runs one model family (Qwen4-35B-A3B); other models use llama.cpp through `tbx try`.

### Added (later on 2026-12-14)
- `tbx try <hf-repo[:quant] | local.gguf>`: resumable download, GGUF header summary, backend choice (Citron for `qwen4exp`, otherwise llama.cpp Vulkan), fit estimate for single / one-per-card / split, short bench, quick GSM8K subset, scorecard in a local leaderboard. `--plan` inspects without using the GPU.
- `tbx compare`: leaderboard rows side by side.
- `install.sh`: one-command dependency install and backend build for apt, dnf and pacman (dry-run by default).
- Citron patch 0002: experimental layer split, drafter IQ4_NL embedding support.
- Preset `2x-split-q4-256k`; `tbx serve` passes split_at / split_gpu to Citron.
- NOTICE, CONTRIBUTING.md, issue templates.

### Added
- `tbx` CLI: doctor, fit, install, build, serve, router, bench, eval, tune.
- Model catalog (10 Qwen4-35B-A3B GGUFs + DFlash2 drafter) with HF sizes and sha256.
- Fit calculator calibrated on upstream Citron XTX measurements (IQ3_XXS 256K: 17.36 GiB predicted vs 17.357 measured; UD-Q4_K_M 64K: 23.35 vs 23.416).
- OpenAI-compatible router: speed / quality / best_of_n / verifier modes, health polling, streaming pass-through.
- Presets: 1x Citron IQ3 256K, 1x llama.cpp IQ4_XS, 2x dual Citron, 2x llama.cpp Q4_K_XL split, 2x generator + judge.
- Citron patch 0001: accept RX 7900 XT / GRE; `CITRON_GPU` env for card selection in citron-bench.
- `bench/phase0-run.sh`: guarded reference-rig benchmark (rig time-window block, shared-server health, free-VRAM and disk checks, per-card VRAM sampler, watchdog).
- Stdlib lint, 41 unit tests, GitHub Actions CI (Python 3.11-3.13).
### Known gaps at the first cut (since resolved)
- No GPU benchmark had run yet; the dual-GPU split was a design. Both are measured above.
