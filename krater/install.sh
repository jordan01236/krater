#!/usr/bin/env bash
# Sets Krater up on Linux: the ROCm SDK and the server packages in two Python environments inside this folder, then the build.
#   krater/install.sh
#   JOBS=6 krater/install.sh       fewer compile jobs, for a PC short of memory (default: one per CPU thread)
#   DEVICE=1 krater/install.sh     for the second of several cards
# Nothing is installed system-wide and nothing needs root. Safe to run again: finished steps are skipped or repeated without harm.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/linux-env.sh"
PYTHON=${PYTHON:-python3}

need() { echo "Missing: $1" >&2; exit 1; }
for tool in g++ cmake ninja git; do
	command -v $tool >/dev/null || need "$tool. On Ubuntu: sudo apt install build-essential cmake ninja-build git python3-venv"
done
"$PYTHON" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 12))' 2>/dev/null ||
	need "Python 3.12 or newer with venv. On Ubuntu: sudo apt install python3-venv. Another one: PYTHON=/path/to/python3"
[ -r /dev/kfd ] && [ -w /dev/kfd ] || need 'access to the card (/dev/kfd). Run: sudo usermod -aG render,video $USER   then log out and in again'
krater_card; krater_paths

echo "== 1/3  ROCm $ROCM_VERSION for $ARCH in $ROCM (13 GB)"
if [ ! -x "$SDK/lib/llvm/bin/clang++" ] || [ ! -d "${LIBS#*:}" ]; then
	[ -x "$ROCM/bin/python" ] || "$PYTHON" -m venv "$ROCM"
	"$ROCM/bin/python" -m pip install --index-url "https://repo.amd.com/rocm/whl/$family/" "rocm[libraries,devel]==$ROCM_VERSION"
	"$ROCM/bin/rocm-sdk" init   # unpacks the compiler and headers
	krater_paths
	[ -x "$SDK/lib/llvm/bin/clang++" ] || need "the compiler: the ROCm SDK did not unpack to $SDK"
fi

echo "== 2/3  Server packages in $repo/.venv"
[ -x "$repo/.venv/bin/python" ] || "$PYTHON" -m venv "$repo/.venv"
"$repo/.venv/bin/python" -m pip install -q -r "$repo/requirements.txt" huggingface_hub==2.8.0

echo "== 3/3  Building the engine"
"$repo/krater/build.sh"
echo "Done. Next: .venv/bin/python krater/models.py --plain qwen4"
