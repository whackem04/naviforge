#!/usr/bin/env bash
# bench/ext_evals.sh - run EvalPlus (HumanEval+, MBPP+) and lm-evaluation-harness (gsm8k, arc_challenge, mmlu_pro)
# against any OpenAI-compatible endpoint: the tbx router (http://127.0.0.1:18099) or a Citron server (http://127.0.0.1:18080).
#
#   bench/ext_evals.sh --base-url http://127.0.0.1:18099 --mode retry --suite humaneval --out results/he-retry
#   bench/ext_evals.sh --suite gsm8k --limit 200 --lmeval-model local-chat-completions
#   bench/ext_evals.sh --suite all --dry-run
#
# Needs a Python env with evalplus and lm-eval (TBX_EVAL_PY, default python3). Requests go through
# bench/ext_eval_shim.py on 127.0.0.1:$TBX_SHIM_PORT, which adds reasoning_effort=off (Qwen4 thinks by default and
# an empty "content" would score 0), selects the router mode, and repairs null/empty content.
# EvalPlus runs the generated code locally in its own sandbox; only evaluate output from models you trust.
# Thermal guard: when the endpoint is on this machine (loopback) and amdgpu cards are visible under $TBX_SYSFS
# (default /sys), naviforge/thermal.py watches their junction temperature; a card at or above TBX_ABORT_JUNCTION_C
# (default 100 C, 'off' disables it) for 5 s stops the shim, so no further requests reach the model server, and no
# later suite starts. It is read-only and never touches caps. A remote endpoint needs its own guard on that host.
# It fails closed: no amdgpu card, no readable junction temperature at start, or a card unreadable for 5 polls in
# a row stops the run (TBX_THERMAL_ALLOW_UNREADABLE=1 only warns on unreadable sensors; 'off' disables it).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
SYSFS=${TBX_SYSFS:-/sys}

BASE_URL=${TBX_BASE_URL:-http://127.0.0.1:18099}
MODE=speed
MODEL=""
SUITE=humaneval
LIMIT=""
ID_RANGE=""
OUT=""
LMEVAL_MODEL=local-chat-completions
CONC=4
MAXTOK_CODE=""
MAXTOK_LM=1024
KEEP_REASONING=0
DRY=0
PY=${TBX_EVAL_PY:-python3}
SHIM_PORT=${TBX_SHIM_PORT:-18098}

usage() {
  sed -n "2,16p" "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'
options:
  --base-url URL        endpoint root without /v1 (default http://127.0.0.1:18099, the tbx router)
  --mode MODE           router mode: speed, retry, verifier, retry_verifier, best_of_n (default speed)
  --model NAME          model name sent to the endpoint (default tbx-<mode>, which the router maps to the mode)
  --suite S             humaneval | mbpp | gsm8k | arc_challenge | mmlu_pro | all (default humaneval)
  --limit N             lm-eval --limit N (ignored by EvalPlus)
  --id-range A B        EvalPlus task range [A, B) (e.g. --id-range 0 20 for a smoke test)
  --out DIR             output directory (default ext-evals-<suite>-<mode>-<HHMMSS>)
  --lmeval-model M      local-chat-completions (default) or local-completions
  --concurrency N       lm-eval num_concurrent (default 4)
  --max-tokens-code N   raise EvalPlus max_tokens to at least N via the shim (EvalPlus default is 768; unset = unchanged)
  --max-tokens N        lm-eval max_gen_toks (default 1024)
  --keep-reasoning      do not send reasoning_effort=off
  --python PATH         interpreter of the env holding evalplus/lm_eval (default $TBX_EVAL_PY or python3)
  --dry-run             print the commands and exit (no network, no imports)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --base-url) BASE_URL=$2; shift 2 ;;
    --mode) MODE=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --suite) SUITE=$2; shift 2 ;;
    --limit) LIMIT=$2; shift 2 ;;
    --id-range) ID_RANGE="[$2,$3]"; shift 3 ;;
    --out) OUT=$2; shift 2 ;;
    --lmeval-model) LMEVAL_MODEL=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;;
    --max-tokens-code) MAXTOK_CODE=$2; shift 2 ;;
    --max-tokens) MAXTOK_LM=$2; shift 2 ;;
    --keep-reasoning) KEEP_REASONING=1; shift ;;
    --python) PY=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in speed|quality|retry|verifier|retry_verifier|best_of_n) ;; *) echo "bad --mode $MODE" >&2; exit 2 ;; esac
case "$SUITE" in humaneval|mbpp|gsm8k|arc_challenge|mmlu_pro|all) ;; *) echo "bad --suite $SUITE" >&2; exit 2 ;; esac
case "$LMEVAL_MODEL" in local-chat-completions|local-completions) ;; *) echo "bad --lmeval-model $LMEVAL_MODEL" >&2; exit 2 ;; esac
BASE_URL=${BASE_URL%/}; BASE_URL=${BASE_URL%/v1}
THERM_LIMIT=${TBX_ABORT_JUNCTION_C:-100}
# Optional overrides of the guard's sustain time and poll interval (seconds), e.g. to keep tests short.
# Unset: naviforge/thermal.py defaults (5 s sustain, 0.5 s interval).
if [ "$THERM_LIMIT" != off ] && ! PYTHONPATH="$REPO" python3 -m naviforge.thermal --check-limit --limit "$THERM_LIMIT" >/dev/null 2>&1; then
  echo "error: invalid TBX_ABORT_JUNCTION_C='$THERM_LIMIT' (a junction limit in C, > 0 and <= 150, or 'off')" >&2; exit 2
fi
if [ "$THERM_LIMIT" != off ] && [ -n "${TBX_THERMAL_SUSTAIN_S:-}${TBX_THERMAL_INTERVAL_S:-}" ] &&
   ! PYTHONPATH="$REPO" python3 -m naviforge.thermal --check-limit --limit "$THERM_LIMIT" \
     --sustain "${TBX_THERMAL_SUSTAIN_S:-5}" --interval "${TBX_THERMAL_INTERVAL_S:-0.5}" >/dev/null 2>&1; then
  echo "error: invalid TBX_THERMAL_SUSTAIN_S='${TBX_THERMAL_SUSTAIN_S:-}' or TBX_THERMAL_INTERVAL_S='${TBX_THERMAL_INTERVAL_S:-}' (sustain 0..60 s, interval 0.05..5 s)" >&2; exit 2
fi
[ -n "$MODEL" ] || MODEL=tbx-$MODE
[ -n "$OUT" ] || OUT=ext-evals-$SUITE-$MODE-$(date +%H%M%S)
SHIM=http://127.0.0.1:$SHIM_PORT

run() { if [ "$DRY" = 1 ]; then printf 'DRY:'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }

evalplus_one() { # dataset; returns non-zero if codegen or evaluate failed
  local ds=$1 d=$OUT/$1 tag
  run mkdir -p "$d" || return
  local args=(--model "$MODEL" --dataset "$ds" --backend openai --base-url "$SHIM/v1" --greedy --root "$d/gen")
  [ -n "$ID_RANGE" ] && args+=(--id-range "$ID_RANGE")
  run env OPENAI_API_KEY=none "$PY" -m evalplus.codegen "${args[@]}" || return
  tag=$(echo "$MODEL" | sed 's#^\./##; s#/#--#g')_openai_temp_0.0
  run "$PY" -m evalplus.evaluate --dataset "$ds" --samples "$d/gen/$ds/$tag.jsonl"
}

lmeval_one() { # task
  local t=$1 d=$OUT/$1
  run mkdir -p "$d"
  local margs="model=$MODEL,base_url=$SHIM/v1/chat/completions,num_concurrent=$CONC,max_retries=3,tokenized_requests=False,timeout=900,max_gen_toks=$MAXTOK_LM"
  [ "$LMEVAL_MODEL" = local-completions ] && margs="model=$MODEL,base_url=$SHIM/v1/completions,num_concurrent=$CONC,max_retries=3,tokenized_requests=False,timeout=900,max_gen_toks=$MAXTOK_LM"
  local args=(--model "$LMEVAL_MODEL" --model_args "$margs" --tasks "$t" --output_path "$d" --log_samples)
  [ "$LMEVAL_MODEL" = local-chat-completions ] && args+=(--apply_chat_template)
  [ -n "$LIMIT" ] && args+=(--limit "$LIMIT")
  run env OPENAI_API_KEY=none "$PY" -m lm_eval "${args[@]}"
}

suites=$SUITE
[ "$SUITE" = all ] && suites="humaneval mbpp gsm8k"

if [ "$DRY" = 1 ]; then
  echo "DRY: shim $PY $HERE/ext_eval_shim.py --upstream $BASE_URL --port $SHIM_PORT --mode $MODE"
  for s in $suites; do case $s in humaneval|mbpp) evalplus_one "$s" ;; *) lmeval_one "$s" ;; esac; done
  exit 0
fi

mkdir -p "$OUT"
SHIM_ARGS=(--upstream "$BASE_URL" --port "$SHIM_PORT" --mode "$MODE" --stats "$OUT/shim-stats.json")
[ "$KEEP_REASONING" = 1 ] && SHIM_ARGS+=(--keep-reasoning)
[ -n "$MAXTOK_CODE" ] && SHIM_ARGS+=(--force-max-tokens "$MAXTOK_CODE")
# --noproxy: through an http_proxy the 502 from the proxy looked like a shim already listening (and, below, ready)
if curl -s --noproxy '127.0.0.1,localhost,::1' -o /dev/null --max-time 2 "$SHIM/v1/models"; then echo "port $SHIM_PORT already in use" >&2; exit 3; fi
"$PY" "$HERE/ext_eval_shim.py" "${SHIM_ARGS[@]}" > "$OUT/shim.log" 2>&1 &
SHIM_PID=$!
THERM=""; GUARDMON=""
trap 'kill ${GUARDMON:+"$GUARDMON"} "$SHIM_PID" ${THERM:+"$THERM"} 2>/dev/null || true; wait "$SHIM_PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do curl -s --noproxy '127.0.0.1,localhost,::1' -o /dev/null --max-time 2 "$SHIM/v1/models" && break; sleep 0.2; done

# thermal guard (see the header): its "step" is the shim, the only path from the harnesses to the model server
THERM_STOP=$OUT/.thermal-stop
HOSTPART=${BASE_URL#*://}; HOSTPART=${HOSTPART%%/*}
case "$HOSTPART" in 127.0.0.1|127.0.0.1:*|localhost|localhost:*|\[::1\]|\[::1\]:*) LOCAL_ENDPOINT=1 ;; *) LOCAL_ENDPOINT=0 ;; esac
THERM_CARDS=$(for c in "$SYSFS"/class/drm/card*; do b=$(basename "$c"); case $b in *-*) continue;; esac
  if grep -qs '^DRIVER=amdgpu' "$c/device/uevent"; then echo "$b"; fi; done)
if [ "$THERM_LIMIT" = off ]; then
  echo "WARNING: thermal guard off (TBX_ABORT_JUNCTION_C=off)" >&2
elif [ "$LOCAL_ENDPOINT" = 0 ]; then
  echo "thermal guard: endpoint $BASE_URL is not on this machine; run a guard on the GPU host" >&2
elif [ -z "$THERM_CARDS" ]; then
  # fail closed: a local endpoint with no visible card cannot be guarded
  echo "error: thermal guard: no amdgpu cards under $SYSFS/class/drm; not running unguarded (TBX_ABORT_JUNCTION_C=off to run without it)" >&2
  exit 3
else
  echo "$SHIM_PID" > "$OUT/.shim.pid"
  # shellcheck disable=SC2086  # THERM_CARDS is a list of cardN names
  PYTHONPATH="$REPO" python3 -m naviforge.thermal --sysfs "$SYSFS" --stop "$THERM_STOP" --pid-file "$OUT/.shim.pid" \
    --limit "$THERM_LIMIT" --sustain "${TBX_THERMAL_SUSTAIN_S:-5}" --interval "${TBX_THERMAL_INTERVAL_S:-0.5}" \
    ${TBX_THERMAL_ALLOW_UNREADABLE:+--allow-unreadable} $THERM_CARDS >> "$OUT/thermal.log" 2>&1 &
  THERM=$!
  sleep 1
  kill -0 "$THERM" 2>/dev/null || { echo "error: thermal guard exited at start (see $OUT/thermal.log)" >&2; exit 3; }
  # A guard that exits later for any other reason (crash, OOM killer) stops the shim and later suites the same way.
  ( while kill -0 "$THERM" 2>/dev/null; do sleep 1; done
    [ -e "$THERM_STOP" ] && exit 0
    echo "THERMAL GUARD EXITED: stopping the shim, no further suites (see $OUT/thermal.log)" > "$THERM_STOP"
    kill -TERM "$SHIM_PID" 2>/dev/null ) &
  GUARDMON=$!
fi

# Exit status: 0 only if every harness command of every suite exited 0. Previously set -e + pipefail aborted the
# whole script on the first non-zero command inside a "harness | tee" pipeline, before the summary and shim stats
# were written, so a run showed rc=1 with no record of which suite or command failed. Each suite now runs with
# errexit off, its own status comes from PIPESTATUS[0], every suite runs, and the summary lists the failures.
FAILED=""
for s in $suites; do
  if [ -e "$THERM_STOP" ]; then
    echo "[$s mode=$MODE] skipped: $(head -c 120 "$THERM_STOP")" | tee -a "$OUT/summary.txt"; FAILED="$FAILED $s"; continue
  fi
  t0=$(date +%s)
  set +e
  case $s in humaneval|mbpp) evalplus_one "$s" 2>&1 | tee "$OUT/$s.log" ;; *) lmeval_one "$s" 2>&1 | tee "$OUT/$s.log" ;; esac
  rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" = 0 ] || FAILED="$FAILED $s"
  echo "[$s mode=$MODE] rc=$rc wall=$(( $(date +%s) - t0 ))s" | tee -a "$OUT/summary.txt"
done
kill ${GUARDMON:+"$GUARDMON"} "$SHIM_PID" ${THERM:+"$THERM"} 2>/dev/null || true; wait "$SHIM_PID" 2>/dev/null || true
[ -e "$THERM_STOP" ] && tee -a "$OUT/summary.txt" < "$THERM_STOP" >&2
echo "shim stats: $(cat "$OUT/shim-stats.json" 2>/dev/null)" | tee -a "$OUT/summary.txt"
if [ -n "$FAILED" ]; then echo "FAILED suites:$FAILED" | tee -a "$OUT/summary.txt" >&2; exit 1; fi
exit 0
