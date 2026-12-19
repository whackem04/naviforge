#!/usr/bin/env bash
# CI-style check without make: lint, compile, shell syntax, unit tests (no GPU needed)
set -euo pipefail
cd "$(dirname "$0")/.."
# the sandbox refuses to run generated code as root, so ~20 tests would fail with a confusing error
if [ "$(id -u)" = 0 ]; then echo "error: run tools/check.sh as a normal user (generated code is never run as root)" >&2; exit 2; fi
PY=${PY:-python3}
echo "== lint"; $PY tools/lint.py
echo "== compile"; $PY -m compileall -q naviforge toolbox tests tools repro
echo "== shell syntax"; for f in tbx install.sh bench/phase0-run.sh bench/ext_evals.sh tools/check.sh; do bash -n "$f"; done
if command -v shellcheck >/dev/null; then shellcheck -S warning bench/phase0-run.sh bench/ext_evals.sh tbx install.sh tools/check.sh; else echo "shellcheck not installed (skipped)"; fi
echo "== tests"; $PY tools/run_tests.py
echo "== review repros (each must report fixed)"; $PY repro/run_all.py
echo "== ext evals dry-run"; bash bench/ext_evals.sh --suite all --dry-run >/dev/null && echo "ext_evals.sh dry-run ok"
