# Navi Forge

Navi Forge (repository and Python package `naviforge`; the default lab directory is still `~/.local/share/rx7900-toolbox`)
is an open-source (MIT) toolbox for running large MoE LLMs on **one or two AMD Radeon RX 7900 series** cards (built on
7900 XT; XTX / GRE should work, see *Hardware adaptation*) with Vulkan (Mesa RADV) first and ROCm second. It covers
detection, fitting a model to the cards, installing and building pinned backends, serving behind an OpenAI-compatible
router with quality modes, benchmarking and evals.

Status: **0.1.0.** Every tool runs without GPUs (dry-run by default) and is covered by tests. Results so far come from one
reference rig (2x RX 7900 XT, Ryzen 9 5900X, 30 GiB RAM, PCIe 4.0 x16 on both cards, Ubuntu 26.04, Mesa 26.2.4); see
*Results* below.

## Requirements
* Linux, Python >= 3.11 (stdlib only, no pip packages)
* AMD RX 7900 series with the amdgpu kernel driver; Mesa RADV for Vulkan
* Ubuntu/Debian, Fedora or Arch: `./install.sh` (or `tbx install`) prints the right packages for your package manager
  (`tbx install --pm apt|dnf|pacman` to override the detection). Citron needs Ruby (with webrick), rake, spirv-tools, glslc, Vulkan headers, cmake and a
  C/C++ toolchain; llama.cpp Vulkan needs cmake, glslc, Vulkan headers and git.
* `bubblewrap` (bwrap) to run model-generated code in a sandbox (router `allow_code_exec`, `bench/eval_hard.py`, `bench/eval_modes.py`)
* Optional: `pip install -e .` (from `pyproject.toml`, package `naviforge`) puts `tbx` on your PATH; the checkout stays
  the working copy (presets, bench scripts and patches are read from it). `pip install -e '.[eval]'` adds pytest, numpy
  and pandas for the trader eval's hidden tests.

## Quickstart: one card
```sh
git clone https://github.com/whackem04/naviforge && cd naviforge
./install.sh                                   # dry run: shows the packages for Ubuntu/Debian, Fedora or Arch
./install.sh --apply                           # installs dependencies and builds Citron + llama.cpp Vulkan
./tbx doctor                                   # what you have, what is missing
./tbx fit --model gsq-rco-iq3_xxs --ctx 262144 --cache-ram 2    # Citron IQ3_XXS 256K + DFlash2: 18.50 of 19.98 GiB (measured XT peak)
./tbx install radv citron            # review, then re-run with --apply
./tbx build citron --run                       # pinned kazuho/citron 1dae5ce55c21 (full SHA in build.py) + patches 0001/0002
./tbx serve configs/presets/1x-citron-iq3-256k.toml --run
curl -s localhost:18099/v1/chat/completions -d '{"model":"tbx-speed","messages":[{"role":"user","content":"hi"}]}'
```
Alternative without Ruby: `configs/presets/1x-llamacpp-iq4xs.toml` (llama.cpp Vulkan, UD-IQ4_XS, 32K).

**Chat UI downloads.** llama.cpp's chat page is not in its source tree: by default its build downloads it
(`dist.tar.gz`) from the Hugging Face bucket `ggml-org/llama-ui`, for the llama.cpp build number or else `latest`,
checked only against a `.sha256` fetched from the same place. That catches a broken download but does not pin the
content. Three build steps would do this:
- `tbx build llama.cpp-vulkan` / `llama.cpp-rocm` (and `./install.sh --apply`): tbx passes
  `-DLLAMA_USE_PREBUILT_UI=OFF`, so nothing is downloaded and `llama-server` has no built-in chat page. Its API,
  which tbx serves, is unaffected. To have the page, vendor the archive as below into `<src>/ui/apps/chat/dist/`.
- `tbx build citron`: `rake chat_ui` (needed by `bin/citron --listen`) and `rake reference` (which builds the bundled
  `llama-server`) both download it. These two steps are not pinned; everything else (Citron commit, llama.cpp
  submodule, patches) is.

To pin the UI, vendor a tarball: download `dist.tar.gz` once, record its SHA-256, keep it with your build inputs,
and before building extract it into `<citron src>/deps/llama.cpp/ui/apps/chat/dist/` after checking the hash
(`sha256sum -c`). Both Citron steps use pre-built assets found there and make no network request. A pre-built UI is
also attached to each llama.cpp release on GitHub.

## Quickstart: two cards
```sh
./tbx serve configs/presets/2x-split-q4-256k.toml --run        # one Citron split over both cards (Q4_K_XL, 256K, drafter; needs patch 0002)
./tbx serve configs/presets/2x-split-q5-256k.toml --run        # same with UD-Q5_K_XL at split 5 (split 6 runs out of VRAM with the drafter)
./tbx fit --model gsq-rco-iq3_xxs --gpus 2 --mode dual --ctx 262144 --cache-ram 2   # one Citron per card
./tbx serve configs/presets/2x-dual-citron.toml --run          # router load-balances; best_of_n spreads samples over both cards
./tbx serve configs/presets/2x-llamacpp-q4kxl-split.toml --run # bigger quant split across both cards (quality)
./tbx serve configs/presets/2x-gen-plus-judge.toml --run       # card 0 generates, card 1 verifies (verifier mode)
```

## Hardware adaptation
* `./tbx doctor` reads sysfs: card model (Navi 31 XT / XTX / GRE and other RDNA ids; untested cards get a warning), VRAM, ReBAR,
  PCIe link, power cap, RAM, disk, Vulkan headers (pkg-config, `VULKAN_SDK` or `CPATH`) and missing packages.
* `./tbx fit` detects the card count, VRAM and RAM (override with `--gpus`, `--vram`, `--ram`) and prints the per-card VRAM
  budget for single, dual and split modes; `--kv f16|q8_0|...` and `--json` / `--sweep` are available. For any GGUF,
  `./tbx try MODEL --plan` computes the KV cache from the GGUF header (layers, KV heads, head sizes, hybrid every-Nth-layer attention; sliding-window
  models get an upper bound and a note).
* Paths: `TBX_LAB` (lab prefix, default `~/.local/share/rx7900-toolbox`), `TBX_MODELS_DIR` (models, default `{lab}/models`; `tbx try` downloads there too; the old `TBX_MODELS` still works, deprecated),
  `TBX_CITRON` and `TBX_LLAMA_SERVER` (backend binaries).
* Rig profile (optional): a TOML under `configs/rigs/` with time windows the GPUs must stay free, production ports to protect,
  and extra router keywords. Nothing in it applies unless you pass `--rig FILE` (or `TBX_RIG`) and, for the guards,
  `--rig-guards`. `configs/rigs/example.toml` shows the schema with generic values; keep your own profile out of version control (`private/` is gitignored).
  A window whose end is before its start crosses midnight (`gpu_block = ["22:00", "06:00"]` on Mon-Fri also covers
  Saturday 03:00, Friday's window, but not Monday 03:00); start == end, a time that is not HH:MM, an unknown time zone or
  a weekday outside 1..7 is refused when the rig file is loaded.

## Presets
`configs/presets/*.toml` describe backends, ports and router settings. Model paths are `[vars]` (`{model}`, `{draft}`,
`{judge_model}`, `{models}`, `{lab}`): override them with `--model`, `--draft`, `--models DIR` or `--var NAME=VALUE`;
`tbx serve` refuses a preset with unresolved placeholders, missing keys, unknown backend kinds, an invalid router split, or repeated instance or backend names (instance names must also differ once reduced to `[A-Za-z0-9._-]`, the form used for log file names). With `--run` it also refuses to start when an instance or router port is already in use (another `tbx serve`, say), before anything is started.

llama.cpp instances take five more keys (refused on Citron instances): `spec`, the speculative decoding type(s) for
`--spec-type` (`"draft-mtp"` uses the model's own multi-token-prediction layers and needs no drafter file, the other
`draft-*` types need `draft`, `ngram-*` types need nothing; a list combines them), `spec_draft_max` (1-64, llama.cpp
default 3) and `spec_draft_p_min` (0-1), and `batch` / `ubatch` for `-b` / `-ub` (llama.cpp defaults 2048 / 512;
`ubatch` may not exceed `batch`). A GGUF converted without the MTP layers makes llama-server log `failed to create MTP
context` and run without speculation, so measure before relying on it: `bench/spec_ab.py` starts llama-server without
and with `--spec-type` and reports decode tok/s, draft acceptance and whether speculation was active, and
`bench/phase0-run.sh` runs it and a `-ub 1024` / `-ub 2048` llama-bench sweep on two cards when they have the VRAM.
`tbx fit --ubatch N` scales the llama.cpp compute-buffer estimate with the ubatch.

| preset | what it runs |
|---|---|
| `1x-citron-iq3-256k` | one card: Citron IQ3_XXS, 256K, DFlash2 drafter |
| `1x-llamacpp-iq4xs` | one card: llama.cpp Vulkan UD-IQ4_XS, 32K (no Ruby needed) |
| `2x-dual-citron` | one Citron IQ3_XXS + DFlash2 per card behind the router, 256K on both |
| `2x-dual-citron-shared-card1` | as above, card 1 limited to 128K because it shares VRAM with another service |
| `2x-split-q4-256k` / `2x-split-q5-256k` | one Citron UD-Q4_K_XL / UD-Q5_K_XL instance split across both cards (needs patch 0002) |
| `2x-llamacpp-q4kxl-split` | llama.cpp Vulkan layer split, UD-Q4_K_XL, 64K |
| `2x-gen-plus-judge` | card 0 generates, card 1 llama.cpp judge (verifier modes) |
| `2x-gen-plus-judge-split` | as above with the split router as default (measured Dec 15, 2026: see [docs/results/ext-evals.md](docs/results/ext-evals.md#split-routing-dec-15-2026)) |

## Router modes
Pick per request with `"tbx_mode": "..."`, header `X-TBX-Mode`, or model name `tbx-<mode>`.
* **speed**: least-loaded healthy speed backend; streaming is passed through (with `X-Accel-Buffering: no`, so an nginx
  in front does not hold tokens back).
* **quality**: a backend with role `quality` (falls back to speed).
* Failover (speed and quality, streamed or not): when the chosen backend refuses or drops the connection before
  its reply is complete, or answers 503 (still loading, overloaded), the request runs once more on another healthy
  backend, with its own timeout. The reply says so in `tbx.failover` (`{"from": ..., "reason": ...}`; a stream: header
  `X-TBX-Failover`) and `/metrics` counts `naviforge_router_failovers_total` per failed backend. Timeouts, other HTTP
  errors and a stream that fails after its first byte are not retried. `failover = false` in `[router]` turns it off.
* **best_of_n**: N samples (different seeds, temperature >= 0.6) spread over backends, majority vote on the extracted final answer
  (`\boxed{}`, "Answer:", last number). The response carries `tbx.votes`.
* **verifier**: generate, then a judge backend returns `VERDICT: PASS/FAIL`; on FAIL the critique is fed back (up to `verifier_rounds`).
* **retry**: speed mode, but when a reply stops at `finish_reason = length` the same backend is asked to continue concisely (with `retry_factor` x the original `max_tokens`, default 1.0); if it is still cut off, one short final-answer request follows (`retry_final_tokens`, default 256). The merged reply lists the extra steps in `tbx.retries`. Non-streaming.
* Time limits (all in `[router]`): `mode_deadline` (1800 s) bounds every backend call of one retry / verifier request, and the samples and judge call of one best_of_n request (504 if no sample finishes in time); `stream_idle_timeout` (600 s) and `stream_deadline` (1800 s) end a streamed reply with an SSE error event; `code_exec_deadline` (2 x `code_exec_timeout` + 5 s) bounds best_of_n test runs. The judge sees the start and end of long prompts (`judge_question_chars` 20000, `judge_question_head` 4000). `tbx.judge_fallback` / `tbx.truncated` flag a judge that could not choose and a reply still cut off.
* **retry_verifier**: verifier mode with the retry-on-cutoff applied to each generator reply before it is judged.
Thinking models put their chain of thought in `reasoning_content`. If `max_tokens` runs out while the model is still thinking,
`content` is `""`; the router then adds `tbx.empty_content = "reasoning_only"` (and a `tbx.note` when `finish_reason` is `length`).
Raise `max_tokens`, disable thinking per request, or set `reasoning = "off"` on the instance in the preset.
`/health` reports per-backend health (polled every `health_interval` s); `/v1/models` lists the modes.
* **split** (split routing preset): chooses a route per request. **logic** goes to thinking on + `speed`, because thinking
  raised MATH L4-5 from 218 to 243/262 and the verifier added only one task on top. The split preset
  `2x-gen-plus-judge-split` sends `reasoning_effort: "low"` on this route with `max_tokens`/`min_max_tokens` 16384
  (task set v2: low used fewer tokens than high on the trader RSI tasks for no accuracy loss); the router's built-in
  split defaults, used when a preset does not set the route, are still `reasoning_effort: "high"` and `min_max_tokens` 8192.
  **code** goes to thinking off (`reasoning_effort: "off"`) + `retry_verifier`, because MBPP+ plus was 0.791 with thinking off
  vs 0.733 with thinking on (p = 0.009); thinking-on code adds defensive input checks that raise errors. See
  [docs/results/ext-evals.md](docs/results/ext-evals.md).

### Split routing preset
Enable it in one of three ways:
* preset `configs/presets/2x-gen-plus-judge-split.toml` (`[router] default_mode = "split"`; card 0 Citron generator, card 1 judge);
* `tbx router --config PRESET --default-mode split` on any preset that has a judge backend for the code route;
* per request: `"tbx_mode": "split"`, header `X-TBX-Mode: split`, or model `tbx-split`.

An explicit mode from the client (`tbx_mode`, `X-TBX-Mode`, `tbx-<mode>`) always wins over a `split` default.
When split is not selected, nothing changes: no route, reasoning or max_tokens is touched.

Route choice, first match wins:
1. JSON `"tbx_route": "logic"|"code"`, then header `X-TBX-Route`.
2. A deterministic keyword heuristic (no model call). Code signals: fenced code blocks, `def`/`class`/import lines,
   tracebacks and `*Error` names, "fix this bug", "write a python function", refactor/unit test/docstring wording,
   and `tools`/`functions`/JSON-schema `response_format` in the request. Logic signals: solve/prove/calculate/how many/
   probability/equation, boxed answers, logic/puzzle wording, and compare/rank questions. A rig profile can add
   its own vocabulary (`extra_logic_patterns`; the example rig adds finance words in `configs/rigs/example.toml`). Each code signal counts `code_weight` (2), each logic signal `logic_weight` (1). The higher
   score wins, a tie goes to code, and no signal goes to `default_route` (logic).

Reasoning, first match wins: JSON `tbx_reasoning` (`on`/`off`/`high`/...), header `X-TBX-Reasoning`, the client's own
`reasoning_effort` or `chat_template_kwargs.enable_thinking`, then the route default.
`max_tokens`: the route's `max_tokens` is used only when the request sets none; `min_max_tokens` (default 0 = off) raises a
smaller client value. `tbx_route` and `tbx_reasoning` are removed before the request reaches a backend.

The chosen route is reported in `tbx.split` in the response (`route`, `source`, `mode`, `reasoning`, `max_tokens`, matched
signals), in the headers `X-TBX-Route`, `X-TBX-Route-Source`, `X-TBX-Route-Mode` and `X-TBX-Reasoning`, and in a one-line
router log entry (no prompt text).

Configure it under `[router.split]` and `[router.split.logic]` / `[router.split.code]`: `mode`, `reasoning`, `max_tokens`,
`min_max_tokens` per route; `default_route`, `code_weight`, `logic_weight`, `tool_signals`; `code_patterns` /
`logic_patterns` (regex lists that replace the built-ins) and `extra_code_patterns` / `extra_logic_patterns` (added to them).
The Citron generator must keep its default reasoning (do not set `reasoning = "off"` on the instance), otherwise the logic
route cannot turn thinking on. The split preset was measured on the GPUs on Dec 15, 2026 (MATH L4-5, MBPP+, HumanEval+ and the trader eval); results and caveats are in [docs/results/ext-evals.md](docs/results/ext-evals.md#split-routing-dec-15-2026).


### Router security
* Binds 127.0.0.1 by default. A non-loopback listen needs a bearer token (`router.auth_token`, or the variable named by
  `router.auth_token_env`, default `TBX_ROUTER_TOKEN`); `tbx serve` and the router refuse to start without one.
* Calls to this machine's own servers (router to backends, `tbx serve` / `tbx try` readiness, the bench and eval
  clients) never go through `http_proxy` / `https_proxy` / `all_proxy` when the URL is loopback (127.0.0.0/8, `::1`,
  `localhost`), so prompts do not pass through a proxy. Backends on other hosts follow the environment (`no_proxy`).
* Request bodies must be standard JSON: `NaN`, `Infinity` and numbers too large for a float (`1e400`) are a 400.
  Numeric `[router]` settings are checked at startup (timeouts and intervals > 0, counts and sizes >= 1).
* POST bodies must be `application/json` with a valid Content-Length up to `router.max_body_bytes` (8 MiB); requests with an
  Origin header are refused unless listed in `router.allowed_origins` (blocks browser cross-site requests; compared after
  lower-casing scheme and host and dropping the default port and trailing slash). `Transfer-Encoding` bodies get 501.
  An allowlisted origin gets CORS: `OPTIONS` preflight 204 and `Access-Control-Allow-Origin` on responses (others: 403, no CORS headers).
* `tbx_tests` (code selection for best_of_n) executes model-generated code. It is refused unless the preset sets
  `router.allow_code_exec = true`, and then runs in a bubblewrap sandbox (no network, read-only root, rlimits, timeout).
  Every tmpfs in the sandbox is read-only (a writable one is host RAM no rlimit counts), `/tmp` and `/dev/shm` live in
  the workdir, and the workdir has a disk quota (`router.code_exec_disk_mib`, default 64; `code_exec_disk_entries`,
  default 10000). memfd and SysV shared memory are not bounded by rlimits: on a box that also serves models, run the
  router (or the evals) in a memory cgroup, e.g. `systemd-run --user --scope -p MemoryMax=8G ...`.
  Optionally, each sandboxed run can get its own memory cgroup: set `router.code_exec_cgroup_mem_mib = <MiB>`
  (or `TBX_SANDBOX_CGROUP_MEM_MIB=<MiB>`, or `auto` for `code_exec_mem_mib`) and the sandbox command is wrapped in
  `systemd-run --user --scope -p MemoryMax=<N>M -p MemorySwapMax=0` (system scope if only that works; at least 64 MiB).
  The probe reads `memory.max` inside its own scope, because systemd-run accepts MemoryMax even where the kernel cannot
  apply it (memory controller not delegated, `cgroup_disable=memory`). If no enforced scope works on the host, it warns
  once and runs without the cgroup, unless `router.code_exec_require_cgroup = true` or `TBX_SANDBOX_REQUIRE_CGROUP=1`,
  which then refuses to run. If a scope cannot be created during a run (the user manager stopped with the last ssh
  session, say), that is reported as a sandbox error, never as the program failing, and later runs keep refusing until
  a probe (retried every 60 s) passes again; the trader eval stops and keeps the tasks it graded, marked partial. A bad
  `TBX_SANDBOX_CGROUP_MEM_MIB` stops the router at startup when `allow_code_exec` is on. Off by default for the
  router; the trader eval turns it on by itself (see below).
  `allow_code_exec` also needs a bearer token even on loopback (`router.allow_code_exec_without_token = true` overrides
  that, unsafe) and is refused as root. `bench/eval_hard.py` MBPP best_of_n needs a preset with `allow_code_exec = true`;
  the eval scripts send `TBX_ROUTER_TOKEN` when it is set.

## Results
Full tables, run conditions and caveats: [docs/results/reference-rig.md](docs/results/reference-rig.md) (router modes, quants,
drafter, split, long context) and [docs/results/ext-evals.md](docs/results/ext-evals.md) (EvalPlus, lm-eval, thinking on).
Summary on the reference rig (Qwen4-35B-A3B, Citron IQ3_XXS + DFlash2 unless noted):
* **Accuracy:** thinking on in plain `speed` mode scores **243/262 (0.927)** on MATH levels 4-5 at a 1.94 s median latency.
  Adding the verifier on top gives 244/262, essentially nothing. With thinking off, verifier modes help more (218 -> 228-230/262),
  but those mode comparisons are exploratory: uncorrected p-values over many comparisons; after a Bonferroni correction for the
  five setups on that table, only retry_verifier (p = 0.002) remains significant.
* **Code:** for MBPP+ (plus tests), thinking off + `retry_verifier` scored 0.791 vs 0.733 with thinking on (p = 0.009).
  The MBPP best-of-2 numbers from `bench/eval_hard.py` are inflated (selection used the graded asserts).
* **Speed:** Citron IQ3_XXS + DFlash2 on one card decodes ~390-430 tok/s on code, ~210 tok/s on prose (256K context).
* **Capacity:** UD-Q4_K_XL and UD-Q5_K_XL at 256K with the drafter run split across two cards at ~300-315 tok/s on code.
* **Noise:** the same greedy configuration scored 54 vs 46 of 60 through the server vs the CLI (p = 0.008), so small
  differences between runs are not evidence on their own.

## External evals: EvalPlus and lm-evaluation-harness

`bench/ext_evals.sh` runs the standard harnesses against any OpenAI-compatible endpoint: the tbx router
(`http://127.0.0.1:18099`) or a Citron / llama-server directly (`http://127.0.0.1:18080`).

```bash
python3.12 -m venv ~/evalenv && ~/evalenv/bin/pip install -r bench/ext-evals-requirements.txt   # evalplus 0.3.1, lm_eval 0.4.13
export TBX_EVAL_PY=~/evalenv/bin/python
bench/ext_evals.sh --base-url http://127.0.0.1:18099 --mode speed --suite humaneval --out results/he-speed
bench/ext_evals.sh --base-url http://127.0.0.1:18099 --mode retry --suite humaneval --out results/he-retry
bench/ext_evals.sh --suite mbpp --mode retry
bench/ext_evals.sh --suite gsm8k --limit 200            # also: arc_challenge, mmlu_pro (use --limit for a subset)
bench/ext_evals.sh --suite all --dry-run                # print the commands only
```

* Suites: `humaneval` (HumanEval+, 164), `mbpp` (MBPP+, 378), `gsm8k`, `arc_challenge`, `mmlu_pro`, `all` (HumanEval+ + MBPP+ + gsm8k).
  `--id-range A B` limits EvalPlus to tasks [A, B); `--limit N` limits lm-eval. lm-eval uses `local-chat-completions` with
  `--apply_chat_template` by default (`--lmeval-model local-completions` for the raw completions API).
* Router mode: `--mode` is injected as `tbx_mode`, and the model name defaults to `tbx-<mode>`.
* Reasoning: Qwen4 thinks by default, and a reply whose token budget went to reasoning has an empty `content`, which scores 0.
  Requests go through a small localhost shim (`bench/ext_eval_shim.py`, port 18098) that adds `"reasoning_effort": "off"`
  (as the built-in evals do), unless `--keep-reasoning` is given. The shim also turns a null `content` into `""` (EvalPlus calls
  `.strip()` on it) and, if `content` is empty but `reasoning_content` has text, copies the text after the last `</think>`
  (reasoning with no closing `</think>` is never promoted; it is counted as `unterminated_reasoning`).
  Its counters are written to `shim-stats.json` in the output directory. Starting the backend with `--reasoning off` is still recommended.
* EvalPlus executes model-generated code locally in its own sandbox. Only evaluate output from models you trust.
* Harness quirks: EvalPlus caps each request at 100 s and retries failed requests forever, so stop it yourself if the endpoint is down.
  EvalPlus generates one sample at a time; lm-eval uses `--concurrency` (default 4).


## Commands
| command | what it does | writes anything? |
|---|---|---|
| `tbx doctor` | GPUs from sysfs (VRAM, ReBAR, PCIe link, power cap), RAM, disk, tools, missing packages (per distro), optional health URLs | no |
| `tbx fit` | VRAM/RAM fit per card for single, dual (one instance per card) and split modes; `--sweep` for every catalog model | no |
| `tbx install radv citron` | prints the package-manager commands (apt, dnf or pacman); `--apply` runs them | only with `--apply` |
| `tbx build citron` | clone at a pinned rev, apply patches, build (niced); `--run` to run | only with `--run` |
| `tbx serve PRESET` | prints backend + router command lines; `--run` starts them (loopback, ports 18080-18099; waits until every backend is healthy and, unless `--no-warmup`, until each Citron model is loaded); `--rig-guards` enforces a rig profile's time window. Backend logs: `{lab}/logs/serve-NAME-STAMP.log`, with `serve-NAME.log` a symlink to the newest | only with `--run` |
| `tbx router --config PRESET` | OpenAI-compatible router only | no |
| `tbx bench http/phase0/table` | endpoint speed bench (TTFT, decode tok/s), the Phase 0 script, results table | results files |
| `tbx eval fetch/run` | GSM8K / MMLU-Pro (HF datasets-server) or your own JSONL, per router mode; a request that fails (unreachable, 401, bad JSON) counts as wrong but is listed in the results (`errors`, per-item `error`), with a warning and exit status 3, so a broken endpoint does not read as a 0% model | data/results files |
| `tbx tune status/plan/apply/restore` | stock / bench / quiet presets: power cap <= min(default, live cap) - it never raises a cap, and leaves the cap alone if the live cap cannot be read unless `--allow-unknown-live-cap` is given - and DPM level only; `--cap N` without `--preset` changes only the caps (a preset also sets the DPM level, and leaving `manual` resets clock limits set in manual mode, which `restore` cannot put back); `apply` records the values it replaces and `restore` puts them back (never above the default); `apply --for 30m` (10 s to 24 h) schedules the restore with `systemd-run` (else a detached helper that logs to `tune-saved.timer.log`), and a manual `restore` cancels it; `--dry-run` writes nothing for `apply` and `restore`. **No undervolt or overclock code exists.** | only `apply` / `restore` as root |

## Try any model
```sh
./tbx try path/to/model.gguf --plan            # read the header, pick the backend, estimate fit
./tbx try owner/repo:QUANT --plan               # Hugging Face model: fetches only the GGUF headers, no full download
./tbx try owner/repo:Q4_K_M                    # download (resumable), bench, quick eval, add a scorecard
./tbx compare                                  # local leaderboard, side by side
```
Citron is used for architectures it supports (`qwen4exp`); everything else goes to llama.cpp Vulkan.
Unknown architectures fall back to llama.cpp with a message. Downloads resume with `curl -C -`.
The GGUF header reader keeps only what it uses (scalars, strings up to 1 MiB, arrays up to 65,536 entries; longer
ones are recorded by length) and refuses headers past fixed budgets, so a crafted file cannot make it allocate many
times its size. The KV estimate takes header numbers only as integers in the uint32 range and refuses a
`block_count` above 4,096 (llama.cpp itself loads at most 512 layers), so a tiny header cannot claim billions of
layers either.

## Trader eval suite (`evals/trader/`)

A domain eval for coding fixes and trading logic, built from the source and git history of DemoScreener, an advisory-only stock
screening pipeline. It measures gains on real application code and can seed a LoRA fine-tune. Private names in the
source (owner, hosts, the screener's ticker universe) are replaced at build time: tickers become synthetic `ZQxx`
symbols (broad index and sector ETFs such as SPY are kept); host and owner names, the pipeline's module and
file names, its commit hashes, model-name strings and sector wording become generic wording or neutral placeholders
(`build/scrub.py`; the replacement table itself is private).

| File | Contents |
|---|---|
| `tasks/coding.jsonl` | 58 coding-fix tasks (task set v5): 14 mined from real DemoScreener fix commits (the pre-fix code is the buggy version) and 44 synthetic bugs injected into real DemoScreener functions. Each task is a self-contained module; DB, network and yfinance are replaced by stand-ins. Out-of-process hidden probe + check specs. |
| `tasks/logic.jsonl` | 80 logic tasks with deterministic answers, modelled on DemoScreener's prompts, schemas and rules, with generic thresholds, tiers and limits (task set v4): Stage 1 rubric and hard filters (12), Stage 1 JSON-schema validation (6), adversarial bear gate (6), Kelly position sizing (12), ATR stops and risk/reward (6), Stage 2 rule checks (10), trailing stops (7), timeframe/sector multipliers (7), indicators (7), pipeline gates (7). Graded by JSON fields, number or label. |
| `tasks/logic_extra.jsonl` | 41 more logic tasks of the same kinds, not run by default (`--include-extra`). |
| `run_trader_eval.py` | Runner (`run`), paired comparison (`compare`, exact McNemar + Wilson), and `grade-reference`. |
| `validate_tasks.py` | Checks that every coding reference passes its hidden tests and every buggy version fails, and that every logic reference answer grades correct. |
| `build/` | Regenerates the task files (`build_coding.py` needs a private DemoScreener source copy in `$SCREENER_SRC`, `build_logic.py` is standalone; both need the private scrub table) and the SFT export. |
| SFT export | Not shipped. `python3 evals/trader/build/export_sft.py` writes 179 chat prompt/response pairs from the reference solutions to `private/trader_sft.jsonl` (gitignored). Hold out a split before training on it if the same tasks will be used for scoring, and keep it private: it is the answer key. |

Coding tasks run their hidden tests in the same bubblewrap sandbox as the router's code selection (no network, read-only
root, home directories hidden, read-only test files, CPU/memory/file/process limits; never as root). The grading
Python (`--python`, default the one running the eval) needs numpy and pandas: `run`, `grade-reference` and
`validate_tasks.py` first import both inside that sandbox and stop with a setup error (exit 3, before any request)
if they cannot, since every answer that uses them would otherwise fail with `ModuleNotFoundError` and count against
the model. Use a venv: a `pip install --user` copy imports fine outside but is hidden with `/home` inside. The
versions found are recorded as `meta.grader_python` (pandas 2 and 3 run some code differently).

The rest of this paragraph is the pytest path, kept for task files whose hidden tests are a pytest module; every
shipped coding task uses the v5 path described next. That path checks once per interpreter, inside the sandbox,
that pytest imports, and stops with a setup error if not (nothing the candidate prints can raise one). There the grade
does not come from pytest's printed summary or the exit status. A small harness (`HARNESS` in `traderlib.py`) runs
pytest in-process with its own counting plugin, then writes one result line tagged with a random token and ends
with `os._exit`, so handlers the candidate registers (atexit, finalizers) never run after the count. The token
arrives on stdin, not on the command line (`/proc/self/cmdline` is readable), and stdin is replaced by
`/dev/null` before pytest imports the solution. A task passes only when that line reports every hidden test
passed and none failed; exiting early, printing a forged `N passed` summary, or guessing the line is a failure,
while a correct solution that prints from an atexit handler still passes. On a timeout the whole process group
is killed.

Two more checks close forgeries that need neither the token nor introspection. At session start the harness
records every function, class, descriptor and module reachable from the loaded modules (pytest, pluggy, the stdlib,
and the hidden tests' own imports, which it imports first) and checks before counting each test report that all of
them are unchanged, so replacing `BaseReport.passed`, a no-op `Function.runtest` or `math.isclose` fails the run
(rc 97, the changed names on stderr). And the generated `conftest.py` wraps the solution's functions so a
returned object whose own class decides `==`, ordering, truth or numeric conversion is an error: an "always equal"
object had passed 10 of the 58 coding tasks without reading them. Dataclasses and plain data are unaffected.

Task-set v5 closes deliberate in-process introspection (`sys._getframe()` frame-walking, `gc` counter tampering,
pytest monkeypatching, `atexit` forgery and always-equal return objects) structurally by moving all assertions
out of the candidate's process (`_run_oop_tests` / `OOP_HARNESS` in `traderlib.py`). Each v5 coding task splits
its hidden tests into `probe` (runs inside the bubblewrap sandbox, calls the candidate on fixed inputs, validates
strictly plain JSON primitives with exact `type()` checks, writes JSON to a dedicated result file, and exits via
`os._exit(0)`) and `check` (runs in the parent process on the `json.loads()`-parsed dict, using only Python
stdlib and never importing candidate code). The child is never handed expected outputs or assertions, so there is
no token, plugin counter or test assertion inside the sandbox to forge. That only holds if the child cannot read
them either: every task record (check and reference solution) is in `tasks/coding.jsonl`, and with bwrap showing
the whole host filesystem a checkout outside the hidden directories (or any other copy of the file) was readable;
a candidate that searched `/` for the record matching its `probe.py` and ran that reference passed 58 of 58. The
grading sandbox therefore shows only the system directories (`/usr`, `/etc`, `/bin`, `/lib*`), the interpreter's
prefix and the workdir, and hides this checkout and the lab folder outright. The parent reads the result file
without following links, accepts only a regular file of at most 2 MiB, keeps only the last 64 KiB of the child's
stdout/stderr (both go to files under the child's 16 MiB file-size limit; an infinite print loop had grown the
grader by gigabytes), and a quota stops the workdir at 64 MiB (`/tmp` and `/dev/shm` live inside it). An error
grading one answer fails that task; only setup errors (root, no sandbox, no pytest) stop a `run_trader_eval` run.
The legacy pytest `HARNESS` remains available for string-formatted test suites.
The trader eval puts each graded answer in a 1 GiB memory cgroup (`Limits.mem_mib`) by default whenever a
`systemd-run` scope with an enforced `MemoryMax` works on the host, so memfd and SysV shared memory are bounded too
(see Router security; the reference probes peak near 70 MiB). Where no such scope works (CI, containers, no systemd),
it grades without one and prints no warning; set `TBX_SANDBOX_REQUIRE_CGROUP=1` to make that a setup error instead
(for a box that must never grade outside the cgroup). `TBX_SANDBOX_CGROUP_MEM_MIB=0` turns it off, and
`TBX_SANDBOX_CGROUP_MEM_MIB=<MiB>` (or `auto`) sets another size; a bad value or one below 64 MiB is a setup error.
Because the default depends on the host, each run records what it got in `meta.grader_memory_cgroup` of
`*.results.json` (e.g. `1024 MiB, user scope` or `off`).
Without bubblewrap the runner stops unless `TBX_ALLOW_UNSANDBOXED=1`. The coding probes need `numpy` and `pandas`
(legacy pytest suites also need `pytest`); pass `--python` pointing at an interpreter that has them.

```bash
PY=/path/to/python-with-pytest-numpy-pandas
$PY evals/trader/validate_tasks.py                                  # offline, no model
$PY evals/trader/run_trader_eval.py grade-reference --python $PY     # references grade as correct through the runner
```

### Running it against the router modes

Point `--base-url` at the tbx router on the lab ports (for example `http://127.0.0.1:18099`). On a machine that also runs
a production model server, keep to the lab ports and the time windows of your rig profile (`configs/rigs/`).

```bash
R="evals/trader/run_trader_eval.py"; U=http://127.0.0.1:18099
# thinking off
$PY $R run --base-url $U --mode speed          --reasoning off  --workers 2 --python $PY --out results/trader/speed_off
$PY $R run --base-url $U --mode retry_verifier --reasoning off  --workers 2 --python $PY --out results/trader/rv_off
# thinking on (max_tokens is raised to >= 16384 automatically)
$PY $R run --base-url $U --mode speed          --reasoning high --workers 2 --python $PY --out results/trader/speed_high
$PY $R run --base-url $U --mode retry_verifier --reasoning high --workers 2 --python $PY --out results/trader/rv_high
# split routing preset: coding tasks -> code route, logic tasks -> logic route
$PY $R run --base-url $U --mode split --reasoning default --route auto --workers 2 --python $PY --out results/trader/split
# paired comparison (A = baseline, B = candidate): gained/lost + exact McNemar p, overall and per suite
$PY $R compare results/trader/speed_off.results.json results/trader/split.results.json
```

* `--mode` is sent as `tbx_mode` and as model `tbx-<mode>`. Leave it out for a plain llama-server/Citron endpoint.
* `--reasoning`: `off` (default, sends `reasoning_effort: off`), `on` (server default), `low|high|xhigh`, or `default`,
  which sends nothing so the router decides (use `default` with `--mode split`).
* `--route auto|logic|code|none` sets the split-mode `tbx_route`. With `none`, the split heuristic classifies each prompt itself;
  the summary then reports `split_routes`, showing which route each suite actually took.
* `--suite coding|logic|all`, `--limit N`, `--ids PREFIX`, `--include-extra`, `--max-tokens N`.
* Output: `<out>.results.json` (per task: ok, reason, latency, tokens, finish, full response) and `<out>.summary.json`
  (accuracy with Wilson CI, errors, truncated, latency, per-category counts).

## Tests
`bash tools/check.sh` (or `make check`): stdlib lint, compileall, `bash -n` (+ shellcheck if installed) and the unit tests
(fit calibration, KV-from-header math, doctor on a fake sysfs, tune refusing undervolt and above-default caps, router with fake
HTTP backends in all modes and its security checks, the sandbox, preset validation, graders re-grading stored published
results, Phase 0 guards). No GPU needed; CI runs on Python 3.11-3.13. Grading the trader eval's coding tasks needs
numpy and pandas in the test interpreter, and the tests of the older pytest grading path also need pytest
(`pip install -r tools/ci-requirements.txt`); without pytest those tests are skipped.

## Safety model
* Read-only by default; anything that writes needs `--apply` / `--run`.
* Servers bind 127.0.0.1 unless a preset sets `allow_non_loopback = true` (then a router bearer token is required; put a VPN such
  as Tailscale or WireGuard in front, never the open LAN/WAN).
* Model-generated code only runs in the bubblewrap sandbox; `--unsandboxed` / `allow_unsandboxed` are explicit opt-outs.
* No voltage, undervolt or overclock paths. `tbx tune` never raises a power cap (except `restore`, which only puts back the values its own `apply` recorded): the ceiling is the lower of the card
  default and its live cap, and a card whose live cap cannot be read is left alone unless `--allow-unknown-live-cap`.
* Thermal guard (`naviforge/thermal.py`, read-only, never touches caps): when a card stays at or above `TBX_ABORT_JUNCTION_C`
  (default 100 C; `off` disables it, anything else that is not a number in (0, 150] is refused) junction for 5 s,
  `bench/phase0-run.sh` stops the running step and every later one, and `bench/ext_evals.sh` stops its request shim
  and skips the remaining suites (only when the endpoint is on loopback and amdgpu cards are visible; a remote
  endpoint needs a guard on its own host). `tbx serve` and `tbx eval` have no thermal guard.
* API keys are read from environment variables named in the preset (`api_key_env`); values are never logged, and a
  backend that redirects to another host, port or scheme does not get the key there. Lab logs and the try
  leaderboard are written 0600 in 0700 directories.

## Layout
`naviforge/` Python package (with a `toolbox/` compatibility shim; cli, doctor, fit, kvcache, gguf, install, build, paths, rig, serve, router, sandbox, grading, mathgrade,
bench, evalh, trycmd, tune, timeguard, thermal) · `configs/presets/`, `configs/rigs/` · `backends/citron/patches/` ·
`bench/` (phase0-run.sh, spec_ab.py, ext_evals.sh, eval_hard.py, eval_modes.py) · `evals/` · `docs/results/` · `tests/` · `tools/`

## Upstreams and licenses
Navi Forge: MIT. Citron (kazuho/citron): MIT. llama.cpp/ggml: MIT. Model weights keep their own licenses and are downloaded, never
redistributed. `Theblackcat98/rdna3-qwen4-opt` has no license file, so it is not included.
