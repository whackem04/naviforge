#!/usr/bin/env bash
# One-command setup for rx7900-toolbox on Ubuntu/Debian, Fedora, or Arch.
#   ./install.sh            # show what would be installed, then stop
#   ./install.sh --apply    # install dependencies (sudo), fetch+patch+build Citron and llama.cpp Vulkan
# Options: --no-build (dependencies only), --prefix DIR (default ~/.local/share/rx7900-toolbox)
set -euo pipefail
CALLER_DIR=$PWD
SELF=$(readlink -f "$0")   # --help reads this file; "$0" is relative to the caller's directory, not the checkout
cd "$(dirname "$SELF")"
APPLY=0; BUILD=1; PREFIX="${TBX_LAB:-$HOME/.local/share/rx7900-toolbox}"
LAB_LATER=$PREFIX   # where later tbx commands (serve, try, doctor) look: $TBX_LAB, else the default
while [ $# -gt 0 ]; do case "$1" in
  --apply) APPLY=1;; --no-build) BUILD=0;; --prefix) [ $# -ge 2 ] && [ -n "$2" ] || { echo "error: --prefix needs a directory" >&2; exit 2; }
    case "$2" in -*) echo "error: --prefix needs a directory, got option $2" >&2; exit 2;; esac
    PREFIX="$2"; shift;;
  -h|--help) sed -n 2,5p "$SELF"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; shift; done
# a relative --prefix means relative to where install.sh was run, not to the checkout it cd'd into
case "$PREFIX" in /*) ;; *) PREFIX="$CALLER_DIR/$PREFIX";; esac
case "$LAB_LATER" in /*) ;; *) LAB_LATER="$CALLER_DIR/$LAB_LATER";; esac
# a --prefix other than that lab must reach the user's next commands too, or they look in the wrong place
if [ "$PREFIX" != "$LAB_LATER" ]; then NEXT=$(printf 'export TBX_LAB=%q; ' "$PREFIX"); else NEXT=""; fi

if command -v apt-get >/dev/null; then PM=apt
  PKGS="git curl python3 build-essential cmake ruby ruby-dev rake ruby-webrick spirv-tools glslc libvulkan-dev spirv-headers mesa-vulkan-drivers vulkan-tools unzip libgomp1 git-lfs bubblewrap"
  INSTALL="sudo apt-get update && sudo apt-get install -y $PKGS"
elif command -v dnf >/dev/null; then PM=dnf
  PKGS="git curl python3 gcc gcc-c++ make cmake ruby ruby-devel rubygem-rake rubygem-webrick spirv-tools glslc vulkan-loader-devel spirv-headers-devel mesa-vulkan-drivers vulkan-tools unzip libgomp git-lfs bubblewrap"
  INSTALL="sudo dnf install -y $PKGS"
elif command -v pacman >/dev/null; then PM=pacman
  PKGS="git curl python base-devel cmake ruby ruby-rake ruby-webrick spirv-tools shaderc vulkan-headers spirv-headers vulkan-icd-loader vulkan-radeon vulkan-tools unzip git-lfs bubblewrap"
  INSTALL="sudo pacman -S --needed --noconfirm $PKGS"
else echo "error: no supported package manager found (need apt-get, dnf or pacman)" >&2; exit 2; fi
echo "package manager: $PM"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || { echo "error: Python >= 3.11 required" >&2; exit 2; }
echo "dependencies: $INSTALL"
echo "build prefix: $PREFIX"
[ -z "$NEXT" ] || echo "note: tbx serve, try and doctor only look in this prefix when TBX_LAB points to it: ${NEXT%; }"
if [ $APPLY = 0 ]; then echo "(dry run; re-run with --apply)"; TBX_LAB="$PREFIX" ./tbx doctor || true; exit 0; fi
sh -c "$INSTALL"
TBX_LAB="$PREFIX" ./tbx doctor || true
if [ $BUILD = 1 ]; then
  ./tbx build citron --prefix "$PREFIX" --run
  ./tbx build llama.cpp-vulkan --prefix "$PREFIX" --run
fi
echo "done. Next: ${NEXT}./tbx try <model.gguf | hf-repo[:quant]> --plan"
