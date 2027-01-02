#!/usr/bin/env bash
# Phase 0 reference benchmark for the RX 7900 XT toolbox (1-2 RX 7900 XT cards).
#
# Generic guards (always on, checked before any GPU work):
#   * each step checks free VRAM on the cards it needs and is skipped (not forced) if short
#   * refuses if / is above 85% used
# Rig guards (only with --rig-guards and a rig profile: --rig FILE or TBX_RIG, e.g. configs/rigs/example.toml):
#   * refuses inside the rig's phase0 time window (rig.phase0_block on rig.weekdays, in rig.timezone)
#   * refuses if a required production port (rig.prod_required_ports) is unhealthy, unless --allow-prod-down is
#     given AND rig.prod_service is cleanly inactive (stopped on purpose, not failed). Never stops, starts or
#     reconfigures that service. TBX_CHECK_EMBED=1 also requires rig.prod_watch_ports; otherwise they are warned about.
#   * watchdog: from rig.watchdog until the window ends, the running step is stopped (by tracked PID) and no
#     further steps start
# Thermal guard (always on unless TBX_ABORT_JUNCTION_C=off): a card at or above TBX_ABORT_JUNCTION_C junction
#   (default 100 C) for 5 s stops the running step and all later ones. Read-only; never touches caps. It fails
#   closed: no readable junction temperature at start, or a card unreadable for 5 polls in a row, stops the run
#   too (TBX_THERMAL_ALLOW_UNREADABLE=1 only warns).
# Options:
#   * the 2-card split also gets a prefill batch sweep (llama-bench -ub 1024 and 2048 next to the default 512) and
#     an MTP A/B (bench/spec_ab.py: tbx's own pinned llama-server, plain vs --spec-type draft-mtp, at about 512 and
#     32K prompt tokens). --quick skips both; each needs a little more free VRAM than the 2-card step.
#   * --ram-sweep: citron-bench dflash (IQ3_XXS, python prompt, 256K) inside a
#     systemd-run --user --scope with MemoryMax=8G/12G/16G/infinity, so the 20.27 GiB mmapped
#     PLE n-gram table is forced to page from NVMe under tight limits. Records tok/s, major
#     page faults (/usr/bin/time -v), cgroup memory.stat (file/anon/pgmajfault) and memory.events.
#     Each point starts from a cold table: the table file's clean page-cache pages are dropped
#     with posix_fadvise(DONTNEED) on that file only (never the global drop_caches).
# Usage:
#   ./bench/phase0-run.sh [--dry-run] [--gpu N] [--card cardN] [--two-card] [--quick] [--ram-sweep]
#                         [--rig FILE] [--rig-guards] [--allow-prod-down]
set -uo pipefail
# --gpu N: one-card run. Citron gets CITRON_GPU=N, llama-bench -dev VulkanN, the citron-bench llama step is pinned with
# NODEVICE_SELECT=1 GGML_VK_VISIBLE_DEVICES=N (citron-bench sets MESA_VK_DEVICE_SELECT=1002:744c!, which picks one of two
# identical cards arbitrarily), and the 2-card llama-bench step is skipped unless --two-card is given.
REPO=$(cd "$(dirname "$0")/.." && pwd)

LAB=${TBX_LAB:-$HOME/.local/share/rx7900-toolbox}
SRC=$LAB/citron/src
MODELS=$LAB/models
SYSFS=${TBX_SYSFS:-/sys}
RIG=${TBX_RIG:-}
NOW=${TBX_NOW:-}            # test hook: "YYYY-mm-dd HH:MM" (rig timezone)
GPU=0                         # Vulkan index for Citron (CITRON_GPU) and llama-bench -dev VulkanN
CARD=card0                    # sysfs card expected to match Vulkan index GPU (verified from VRAM deltas)
GPU_SET=0; CARD_SET=0; TWO_CARD=0   # --gpu N pins every step to that card; the 2-card step then needs --two-card
DRY=0; ALLOW_DOWN=0; QUICK=0; RAMSWEEP=0; RIG_GUARDS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --gpu) [ $# -ge 2 ] || { echo "error: --gpu needs a Vulkan index (0, 1, ...)"; exit 2; }
           GPU=$2; GPU_SET=1; shift ;;
    --card) [ $# -ge 2 ] || { echo "error: --card needs a card name (card0, card1, ...)"; exit 2; }
            CARD=$2; CARD_SET=1; shift ;;
    --two-card) TWO_CARD=1 ;;
    --allow-prod-down) ALLOW_DOWN=1 ;;
    --quick) QUICK=1 ;;
    --ram-sweep) RAMSWEEP=1 ;;
    --rig) [ $# -ge 2 ] || { echo "error: --rig needs a rig profile file"; exit 2; }
           RIG=$2; shift ;;
    --rig-guards) RIG_GUARDS=1 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
  shift
done
case "$GPU" in ''|*[!0-9]*) echo "error: --gpu needs a Vulkan index (0, 1, ...), got '$GPU'"; exit 2 ;; esac
[ "$GPU_SET" = 1 ] && [ "$CARD_SET" = 0 ] && CARD=card$GPU   # sysfs cardN matches Vulkan index N on the reference rig
THERM_LIMIT=${TBX_ABORT_JUNCTION_C:-100}
if [ "$THERM_LIMIT" != off ] && ! PYTHONPATH="$REPO" python3 -m naviforge.thermal --check-limit --limit "$THERM_LIMIT" >/dev/null 2>&1; then
  echo "error: invalid TBX_ABORT_JUNCTION_C='$THERM_LIMIT' (a junction limit in C, > 0 and <= 150, or 'off')"; exit 2
fi

IQ3=$MODELS/iq3/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
DRAFT=$MODELS/draft/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
first_match() { local f; for f in "$@"; do [ -e "$f" ] && { printf '%s\n' "$f"; return 0; }; done; return 0; }
Q4XL=$(first_match "$MODELS"/unsloth/UD-Q4_K_XL/*00001-of-*.gguf)
IQ4XS=$(first_match "$MODELS"/unsloth/iq4xs-bench/*00001-of-*.gguf)
LBIN=$SRC/build/llama-vulkan/bin
# MTP needs tbx's own pinned llama.cpp ('tbx build llama.cpp-vulkan'), not the llama.cpp copy bundled with Citron
LSERVER=${TBX_LLAMA_SERVER:-$LAB/llama.cpp-vulkan/src/build/bin/llama-server}
# seconds + PID: two runs in the same minute used to share a folder and inherit its stale .watchdog-stop flag
STAMP=$(date +%Y%m%d-%H%M%S)-$$
OUT=$LAB/results/phase0-$STAMP
NICE=(nice -n 5)   # GPU-bound; mild nice keeps sshd/desktop responsive

# ---------- rig profile (optional) ----------
RIG_NAME=""; RIG_TZ=""; RIG_WEEKDAYS=""; RIG_BLOCK_START=""; RIG_BLOCK_END=""; RIG_WATCHDOG=""
RIG_PROD_HOST=127.0.0.1; RIG_PROD_PORTS=""; RIG_WATCH_PORTS=""; RIG_PROD_SERVICE=""
if [ -n "$RIG" ]; then
  RIG_ENV=$(PYTHONPATH="$REPO" python3 -m naviforge.rig shell "$RIG") || { echo "error: cannot read rig profile $RIG"; exit 2; }
  # naviforge/rig.py prints shlex-quoted RIG_*=... assignments, one per line. Accept nothing else before eval; every
  # RIG_* variable is pre-set above, so set -u cannot trip on an optional field the profile leaves out.
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    [[ "$line" =~ ^RIG_[A-Z_]+= ]] || { echo "error: unexpected line from naviforge.rig shell: $line"; exit 2; }
  done <<< "$RIG_ENV"
  eval "$RIG_ENV"
fi
if [ "$RIG_GUARDS" = 1 ] && [ -z "$RIG" ]; then echo "error: --rig-guards needs a rig profile (--rig FILE or TBX_RIG)"; exit 2; fi
[ "$RIG_GUARDS" = 1 ] && [ -n "$RIG_TZ" ] && export TZ=$RIG_TZ

# UTC with the date: tbx bench table matches these stamps to the epoch-stamped vram/temperature samples, and a
# time-only local stamp ("[19:05:00 EST]") is ambiguous across midnight and zones.
say() { echo "[$(date -u '+%F %T UTC')] $*"; }
die() { say "REFUSE: $*"; exit 3; }
# loopback health checks never go through an http_proxy from the environment (curl, like Python, only skips hosts
# listed in no_proxy): a proxy cannot see this machine's services and answers 502, which read as "production down"
code() { curl -s --noproxy '127.0.0.1,localhost,::1' -o /dev/null -w '%{http_code}' --max-time 5 "$1"; }
weekday_listed() { case " $RIG_WEEKDAYS " in *" $1 "*) return 0;; esac; return 1; }
in_span() { # HHMM DOW START END -> 0 if inside [START, END) of a span that starts on a listed weekday.
  # END before START crosses midnight (22:00-06:00 on Mon-Fri also covers Sat 03:00, not Mon 03:00); compared as
  # START <= now < END such a window never matched. START == END is an empty span.
  local now=$1 dow=$2 s=$((10#$3)) e=$((10#$4)) prev=$(( ($2 + 5) % 7 + 1 ))
  [ "$s" -eq "$e" ] && return 1
  if [ "$s" -lt "$e" ]; then weekday_listed "$dow" && [ "$now" -ge "$s" ] && [ "$now" -lt "$e" ]
  else { weekday_listed "$dow" && [ "$now" -ge "$s" ]; } || { weekday_listed "$prev" && [ "$now" -lt "$e" ]; }; fi; }
in_window() { # HHMM DOW -> 0 if inside the rig's phase0 window
  [ -n "$RIG_BLOCK_START" ] && [ -n "$RIG_BLOCK_END" ] && in_span "$1" "$2" "$RIG_BLOCK_START" "$RIG_BLOCK_END"; }
watch_ports_ok() {
  for p in $RIG_WATCH_PORTS; do c=$(code "http://$RIG_PROD_HOST:$p/health"); [ "$c" = 200 ] || say "WARNING: watched service :$p now $c"; done; }

# ---------- guards ----------
if [ "$RIG_GUARDS" = 1 ]; then
  if [ -n "$NOW" ]; then DOW=$(date -d "$NOW" +%u); HM=$(date -d "$NOW" +%H%M); else DOW=$(date +%u); HM=$(date +%H%M); fi
  HM=$((10#$HM))
  if in_window "$HM" "$DOW"; then
    MSG="rig $RIG_NAME time window ($RIG_BLOCK_START-$RIG_BLOCK_END $RIG_TZ, weekdays $RIG_WEEKDAYS); now dow=$DOW $HM"
    [ "$DRY" = 1 ] && say "time guard would REFUSE now: $MSG" || die "$MSG"
  else
    say "time guard OK (dow=$DOW $HM $RIG_TZ)"
  fi
  for p in $RIG_WATCH_PORTS; do
    c=$(code "http://$RIG_PROD_HOST:$p/health"); say "watched :$p=$c"
    if [ "${TBX_CHECK_EMBED:-0}" = 1 ] && [ "$c" != 200 ]; then [ "$DRY" = 1 ] && say "would REFUSE: watched service :$p unhealthy" || die "watched service :$p unhealthy ($c)"; fi
  done
  for p in $RIG_PROD_PORTS; do
    c=$(code "http://$RIG_PROD_HOST:$p/health"); say "prod health :$p=$c"
    [ "$c" = 200 ] && continue
    ST=$( [ -n "$RIG_PROD_SERVICE" ] && systemctl is-active "$RIG_PROD_SERVICE" 2>/dev/null || true)
    if [ "$ALLOW_DOWN" = 1 ] && [ "$ST" = inactive ]; then
      say "prod :$p down but $RIG_PROD_SERVICE is cleanly inactive and --allow-prod-down given (the owner's OK required)"
    else
      [ "$DRY" = 1 ] && say "would REFUSE: prod :$p unhealthy (service state: $ST)" || die "prod :$p unhealthy ($c, service $ST); not touching it"
    fi
  done
else
  say "rig guards off (no time window or production checks; enable with --rig FILE --rig-guards)"
fi

USE=$(df --output=pcent / | tail -1 | tr -dc 0-9)
[ "$USE" -lt 85 ] || die "/ is $USE% used (limit 85%)"
say "disk / $USE% used"

free_gib() { # card -> free GiB (2 decimals)
  local d="$SYSFS/class/drm/$1/device"
  [ -r "$d/mem_info_vram_total" ] || { echo 0; return; }
  python3 -c "import sys;t,u=int(open(sys.argv[1]).read()),int(open(sys.argv[2]).read());print(f'{(t-u)/2**30:.2f}')" "$d/mem_info_vram_total" "$d/mem_info_vram_used"
}
CARDS=$(for c in "$SYSFS"/class/drm/card*; do b=$(basename "$c"); case $b in *-*) continue;; esac; [ "$(cat "$c/device/device" 2>/dev/null)" = 0x744c ] && echo "$b"; done)
for c in $CARDS; do say "$c free VRAM $(free_gib "$c") GiB"; done   # card names (cardN) never contain spaces
enough() { python3 -c "import sys;sys.exit(0 if float(sys.argv[1])>=float(sys.argv[2]) else 1)" "$(free_gib "$1")" "$2"; }
OTHER=$(echo "$CARDS" | grep -vx "$CARD" | head -1)

HAVE_RUBY=0; command -v ruby >/dev/null && command -v rake >/dev/null && HAVE_RUBY=1
MISSING=""
for t in ruby rake spirv-as spirv-dis; do command -v $t >/dev/null || MISSING="$MISSING $t"; done
[ -n "$MISSING" ] && say "missing tools:$MISSING -> apt: ruby ruby-dev rake ruby-webrick spirv-tools (needs the owner's approval); Citron steps will be skipped"

for f in "$IQ3" "$DRAFT" "$LBIN/llama-bench" "$LBIN/llama-completion" "$LSERVER"; do [ -e "$f" ] || say "missing $f"; done

PLAN=""
add() { PLAN="$PLAN$1"$'\n'; }
if [ "$HAVE_RUBY" = 1 ] && [ -z "$MISSING" ]; then
  if enough "$CARD" 18.0; then
    add "citron-python-256k-ordinary"; add "citron-python-256k-dflash"
    [ "$QUICK" = 1 ] || { add "citron-english-256k-ordinary"; add "citron-english-256k-dflash"; add "citron-python-64k-dflash"; }
    add "citron-llama-python-64k"
  else say "skip Citron: $CARD has $(free_gib "$CARD") GiB free, needs >= 18.0 (IQ3_XXS 256K + DFlash2 est 17.36 GiB)"; fi
fi
if enough "$CARD" 19.5; then add "llamabench-iq4xs-1card"; else say "skip llama-bench IQ4_XS 1-card: needs >= 19.5 GiB free on $CARD"; fi
if [ "$GPU_SET" = 1 ] && [ "$TWO_CARD" = 0 ]; then say "skip 2-card split: --gpu $GPU pins this run to one card (add --two-card to include it)"
elif [ -n "$OTHER" ] && enough "$CARD" 13.0 && enough "$OTHER" 13.0 && [ -n "$Q4XL" ]; then add "llamabench-q4kxl-2card-layer"; else say "skip 2-card split: both cards need >= 13 GiB free"; fi
if [ "$QUICK" = 0 ] && grep -qx "llamabench-q4kxl-2card-layer" <<< "$PLAN"; then
  # free VRAM per card: the 2-card step's 13 GiB plus the bigger compute buffer (tbx fit --ubatch: +0.6 / +1.8 GiB)
  for ub in 1024:13.6 2048:14.8; do
    if enough "$CARD" "${ub#*:}" && enough "$OTHER" "${ub#*:}"; then add "llamabench-q4kxl-2card-layer-ub${ub%:*}"
    else say "skip ubatch ${ub%:*} sweep: both cards need >= ${ub#*:} GiB free"; fi
  done
  if enough "$CARD" 13.5 && enough "$OTHER" 13.5; then add "llamaserver-q4kxl-2card-layer-mtp"
  else say "skip MTP A/B: both cards need >= 13.5 GiB free (the MTP draft context)"; fi
fi
if [ "$RAMSWEEP" = 1 ]; then
  if [ "$HAVE_RUBY" = 1 ] && [ -z "$MISSING" ] && enough "$CARD" 18.0 && command -v systemd-run >/dev/null; then
    for m in 8G 12G 16G infinity; do add "ramsweep-mem-$m"; done
  else say "skip RAM sweep: needs Citron built, systemd-run, and >= 18.0 GiB free on $CARD"; fi
fi
say "plan:"; printf '%s' "$PLAN" | sed 's/^/    /'
[ -n "$PLAN" ] || { say "nothing runnable (free a card / install packages)"; exit 5; }
say "results folder: $OUT"
if [ "$DRY" = 1 ]; then say "dry run: stopping before any GPU work"; exit 0; fi

# ---------- run ----------
mkdir -p "$LAB/results"
# never reuse a results folder: a leftover .watchdog-stop / .step.pid would stop or confuse this run
if ! mkdir "$OUT" 2>/dev/null; then echo "error: results folder $OUT already exists; refusing to reuse it"; exit 1; fi
exec > >(tee -a "$OUT/run.log") 2>&1
say "results -> $OUT"
python3 - "$OUT/vram.csv" "$SYSFS" $CARDS <<'PY' &
import sys, time
out, sysfs, cards = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(out, "w") as fh:
    fh.write("t," + ",".join(cards) + "\n")
    while True:
        vals = []
        for c in cards:
            try: vals.append(str(int(open(f"{sysfs}/class/drm/{c}/device/mem_info_vram_used").read())))
            except OSError: vals.append("")
        fh.write(f"{time.time():.2f}," + ",".join(vals) + "\n"); fh.flush(); time.sleep(0.25)
PY
SAMPLER=$!
STEP_PID=$OUT/.step.pid; STOP=$OUT/.watchdog-stop
# thermal guard: a card at or above TBX_ABORT_JUNCTION_C (default 100) junction for 5 s stops the running step and
# every later one (same stop file as the time watchdog). Read-only: it never writes caps, clocks or voltage.
THERM=""; GUARDMON=""
if [ "$THERM_LIMIT" != off ]; then
  THERM_CARDS=${CARDS:-$CARD}   # no RX 7900 card matched: still watch the card the plan uses
  # shellcheck disable=SC2086  # THERM_CARDS is a list of cardN names
  PYTHONPATH="$REPO" python3 -m naviforge.thermal --sysfs "$SYSFS" --stop "$STOP" --pid-file "$STEP_PID" \
    --limit "$THERM_LIMIT" --peak-out "$OUT/thermal-peak.json" --samples-out "$OUT/thermal.csv" \
    ${TBX_THERMAL_ALLOW_UNREADABLE:+--allow-unreadable} $THERM_CARDS &
  THERM=$!
  sleep 1
  kill -0 "$THERM" 2>/dev/null || { kill "$SAMPLER" 2>/dev/null; die "thermal guard exited at start (see above); not running without it (TBX_ABORT_JUNCTION_C=off disables it)"; }
  # The guard fails closed only while it runs. If it exits for any other reason (a crash, the OOM killer), stop the
  # running step and every later one the same way, instead of carrying on unguarded.
  ( while kill -0 "$THERM" 2>/dev/null; do sleep 1; done
    [ -e "$STOP" ] && exit 0
    echo "THERMAL GUARD EXITED: stopping the running step, no further steps (see the output above)" > "$STOP"
    pid=""; [ -s "$STEP_PID" ] && read -r pid < "$STEP_PID" 2>/dev/null
    case "$pid" in ''|*[!0-9]*) ;; *) kill -TERM "$pid" 2>/dev/null ;; esac ) &
  GUARDMON=$!
else
  say "WARNING: thermal guard off (TBX_ABORT_JUNCTION_C=off)"
fi
WATCH=""
if [ "$RIG_GUARDS" = 1 ] && [ -n "$RIG_WATCHDOG" ]; then
  # Stops only what this script started: the PID of the running step's timeout(1) wrapper (timeout forwards
  # SIGTERM to its child and SIGKILLs it after --kill-after). No pattern matching on other processes.
  ( while sleep 30; do d=$(date +%u); h=$((10#$(date +%H%M)))
      if [ -n "$RIG_BLOCK_END" ] && in_span "$h" "$d" "$RIG_WATCHDOG" "$RIG_BLOCK_END"; then
        echo "WATCHDOG: $RIG_WATCHDOG $RIG_TZ reached - stopping the running step, no further steps"; : > "$STOP"
        pid=""; [ -s "$STEP_PID" ] && read -r pid < "$STEP_PID" 2>/dev/null
        case "$pid" in ''|*[!0-9]*) ;; *) kill -TERM "$pid" 2>/dev/null ;; esac   # the file may vanish as the step ends
        exit 0; fi; done ) &
  WATCH=$!
fi
trap 'kill ${GUARDMON:+"$GUARDMON"} "$SAMPLER" ${WATCH:+"$WATCH"} ${THERM:+"$THERM"} 2>/dev/null' EXIT
run_tracked() { # run "$@" in the background, record its PID for the watchdog, wait for it
  "$@" & local pid=$!; echo "$pid" > "$STEP_PID"; wait "$pid"; local rc=$?; rm -f "$STEP_PID"; return "$rc"; }

prompts() {
  local base=https://raw.githubusercontent.com/nicejunjie/Strata-rdna3/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/benchmarks/prompts/Qwen4
  mkdir -p "$SRC/build/verifier"
  for kind in english code; do
    [ -s "$SRC/build/verifier/strata-$kind.prompt" ] && continue
    curl -fsSL "$base/$kind/65024-r0.json" -o "$SRC/build/verifier/$kind-r0.json" || return 1
    # Port of Citron::Sampling#format_prompt(text) with reasoning: "off" for plain-text prompts.
    python3 - "$SRC/build/verifier/$kind-r0.json" > "$SRC/build/verifier/strata-$kind.prompt" <<'PY' || return 1
import json, sys
t = json.load(open(sys.argv[1]))["text"]
assert not t.startswith("<|im_start|>")
sys.stdout.write("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + t
                 + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
PY
  done
}

step() { # name, timeout seconds, command...
  local name=$1 to=$2; shift 2
  [ -e "$STOP" ] && { say "skip $name ($(head -c 80 "$STOP" 2>/dev/null || echo watchdog))"; return 0; }
  say ">>> $name"; local t0; t0=$(date +%s)
  run_tracked timeout --signal=TERM --kill-after=30 "$to" "$@" > "$OUT/$name.out" 2>&1; local rc=$?
  say "<<< $name rc=$rc in $(( $(date +%s) - t0 ))s"; grep -E 'eval time|first token|decode |dflash2 +[0-9]|rounds,|prompt eval|t/s|"avg_ts"|"tg_speedup"' "$OUT/$name.out" | head -12
  [ "$RIG_GUARDS" = 1 ] && watch_ports_ok
  return 0
}

if grep -q '^citron' <<< "$PLAN"; then
  say "building Citron native + shaders (rake compile, CPU)"; ( cd "$SRC" && nice -n 19 ionice -c3 rake compile ) > "$OUT/rake-compile.out" 2>&1 || say "rake compile failed (see rake-compile.out); Citron steps will fail"
  prompts || say "prompt fetch failed"
fi
cd "$SRC" || die "cannot cd to $SRC"
for s in $PLAN; do
  case $s in
    citron-python-256k-ordinary) step "$s" 1800 env CITRON_GPU="$GPU" "${NICE[@]}" bin/citron-bench ordinary --model "$IQ3" --prompt python --context-size 262144 --label "xt-$s" --vram ;;
    citron-python-256k-dflash)   step "$s" 1800 env CITRON_GPU="$GPU" "${NICE[@]}" bin/citron-bench dflash --model "$IQ3" --draft "$DRAFT" --prompt python --context-size 262144 --label "xt-$s" --vram ;;
    citron-english-256k-ordinary) step "$s" 1800 env CITRON_GPU="$GPU" "${NICE[@]}" bin/citron-bench ordinary --model "$IQ3" --prompt english --context-size 262144 --label "xt-$s" ;;
    citron-english-256k-dflash)  step "$s" 1800 env CITRON_GPU="$GPU" "${NICE[@]}" bin/citron-bench dflash --model "$IQ3" --draft "$DRAFT" --prompt english --context-size 262144 --label "xt-$s" ;;
    citron-python-64k-dflash)    step "$s" 1800 env CITRON_GPU="$GPU" "${NICE[@]}" bin/citron-bench dflash --model "$IQ3" --draft "$DRAFT" --prompt python --context-size 65536 --label "xt-$s" ;;
    citron-llama-python-64k)     step "$s" 2400 env NODEVICE_SELECT=1 GGML_VK_VISIBLE_DEVICES="$GPU" "${NICE[@]}" bin/citron-bench llama --model "$IQ3" --prompt python --context-size 65536 --label "xt-$s" ;;
    llamabench-iq4xs-1card)      step "$s" 1800 "${NICE[@]}" "$LBIN/llama-bench" -m "$IQ4XS" -dev "Vulkan$GPU" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 512,4096 -n 128 -r 3 -o json ;;
    llamabench-q4kxl-2card-layer) step "$s" 2400 "${NICE[@]}" "$LBIN/llama-bench" -m "$Q4XL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm layer -ts 1/1 -p 512,4096 -n 128 -r 3 -o json ;;
    llamabench-q4kxl-2card-layer-ub*)   # prefill only: the micro-batch size does not change one-token decode
      step "$s" 2400 "${NICE[@]}" "$LBIN/llama-bench" -m "$Q4XL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm layer -ts 1/1 -b 2048 -ub "${s##*-ub}" -p 512,4096 -n 0 -r 3 -o json ;;
    llamaserver-q4kxl-2card-layer-mtp)
      step "$s" 3600 "${NICE[@]}" python3 "$REPO/bench/spec_ab.py" --bin "$LSERVER" --model "$Q4XL" --label "$s" --split-mode layer --tensor-split 1,1 --ctx 65536 --spec draft-mtp --draft-max 2 --prompts 512,32768 --log-dir "$OUT" ;;
  esac
done
cp -f "$SRC"/build/iterate/xt-* "$OUT/" 2>/dev/null

if grep -q '^ramsweep' <<< "$PLAN"; then
  NGRAM=$(readlink -f "$MODELS/iq3/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
  TIMEV=(); [ -x /usr/bin/time ] && TIMEV=(/usr/bin/time -v)
  CSV=$OUT/ram-sweep.csv
  echo "memory_max,rc,wall_s,major_faults,minor_faults,max_rss_kib,cg_peak_bytes,cg_file_bytes,cg_anon_bytes,cg_pgmajfault,cg_oom_kill,pp_tok_s,decode_tok_s" > "$CSV"
  for s in $PLAN; do
    case $s in ramsweep-mem-*) ;; *) continue ;; esac
    [ -e "$STOP" ] && { say "skip $s (watchdog)"; continue; }
    M=${s#ramsweep-mem-}
    python3 -c 'import os,sys; fd=os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' "$NGRAM" || say "fadvise failed"
    UNIT=tbx-ramsweep-$$-$M
    say ">>> $s (cold table, MemoryMax=$M)"; t0=$(date +%s)
    ( for _ in $(seq 1 120); do
        CG=$(find /sys/fs/cgroup/user.slice -maxdepth 6 -type d -name "$UNIT.scope" 2>/dev/null | head -1)
        [ -n "$CG" ] && break; sleep 0.5; done
      [ -n "$CG" ] || exit 0
      while [ -d "$CG" ]; do
        for f in memory.peak memory.current; do [ -r "$CG/$f" ] && cat "$CG/$f" >> "$OUT/$s.cg-$f" 2>/dev/null; done
        for k in file anon pgmajfault; do awk -v k="$k" '$1==k{print $2}' "$CG/memory.stat" >> "$OUT/$s.cg-$k" 2>/dev/null; done
        awk '$1=="oom_kill"{print $2}' "$CG/memory.events" >> "$OUT/$s.cg-oom_kill" 2>/dev/null
        sleep 0.5
      done ) &
    CGSAMP=$!
    run_tracked timeout --signal=TERM --kill-after=30 2400 systemd-run --user --scope --quiet --unit="$UNIT" -p "MemoryMax=$M" -p MemorySwapMax=0 \
      "${TIMEV[@]}" env CITRON_GPU="$GPU" "${NICE[@]}" bin/citron-bench dflash --model "$IQ3" --draft "$DRAFT" --prompt python --context-size 262144 --label "xt-$s" \
      > "$OUT/$s.out" 2>&1; rc=$?
    wait "$CGSAMP" 2>/dev/null
    mx() { [ -s "$OUT/$s.cg-$1" ] && sort -n "$OUT/$s.cg-$1" | tail -1 || echo ""; }
    tv() { grep -F "$1" "$OUT/$s.out" | tail -1 | sed 's/.*: //'; }
    PP=$(grep -E '^prompt eval [0-9]+ tokens' "$OUT/$s.out" | tail -1 | grep -oE '\([0-9.]+ tokens/s\)' | grep -oE '[0-9.]+')
    DEC=$(grep -oE '(^decode [0-9.]+ emitted tokens/s|[0-9]+ emitted, [0-9.]+ emitted tokens/s)' "$OUT/$s.out" | tail -1 | grep -oE '[0-9.]+ emitted tokens/s' | awk '{print $1}')
    echo "$M,$rc,$(( $(date +%s) - t0 )),$(tv 'Major (requiring I/O) page faults'),$(tv 'Minor (reclaiming a frame) page faults'),$(tv 'Maximum resident set size (kbytes)'),$(mx memory.peak),$(mx file),$(mx anon),$(mx pgmajfault),$(mx oom_kill),$PP,$DEC" >> "$CSV"
    say "<<< $s rc=$rc"; tail -1 "$CSV"
    systemctl --user stop "$UNIT.scope" 2>/dev/null
    [ "$RIG_GUARDS" = 1 ] && watch_ports_ok
  done
  say "RAM sweep table:"; cat "$CSV"
fi

python3 - "$OUT" <<'PY'
import csv, sys, pathlib
out = pathlib.Path(sys.argv[1]); rows = list(csv.reader(open(out / "vram.csv")))
hdr, data = rows[0], [r for r in rows[1:] if all(r)]
if data:
    for i, c in enumerate(hdr[1:], 1):
        vals = [int(r[i]) for r in data]
        print(f"{c}: baseline {vals[0]/2**30:.3f} GiB, peak {max(vals)/2**30:.3f} GiB, increase {(max(vals)-vals[0])/2**30:.3f} GiB")
PY
if [ "$RIG_GUARDS" = 1 ]; then
  for p in $RIG_PROD_PORTS $RIG_WATCH_PORTS; do say "after: :$p=$(code "http://$RIG_PROD_HOST:$p/health")"; done
  [ "$ALLOW_DOWN" = 1 ] && say "REMINDER: $RIG_PROD_SERVICE was stopped for this run; restart it before it is due."
fi
# one summary <label>.json per step output, which "tbx bench table" renders (it also parses the .out files)
PYTHONPATH="$REPO" python3 -m naviforge.bench summarize "$OUT" >/dev/null || say "WARNING: no step summary JSON written"
say "done -> $OUT (render: tbx bench table $OUT)"
