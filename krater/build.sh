#!/usr/bin/env bash
# Builds the engine (bin/basalt) for this PC's card. install.sh calls this; run it alone after changing code.
#   krater/build.sh [TARGET...]      default: basalt      env: ARCH, DEVICE, JOBS, ROCM
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/linux-env.sh"
if [ -n "${ARCH:-}" ]; then krater_card 2>/dev/null || true; else krater_card; fi   # ARCH alone: for a card in another PC
krater_paths
[ -x "$SDK/lib/llvm/bin/clang++" ] || { echo "No ROCm SDK in $SDK. Run krater/install.sh first." >&2; exit 1; }
[ $# -gt 0 ] || set -- basalt
export ROCM_PATH=$SDK HIP_PATH=$SDK HIP_PLATFORM=amd CPATH=$SDK/include LD_LIBRARY_PATH=$LIBS LIBRARY_PATH=$LIBS
build=$repo/build-$ARCH
cmake -S "$repo" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_BACKEND=HIP \
	"-DBASALT_MODELS=mistral5;museglimmer;qwen4exp;deepseek41" -DBASALT_HIP_ARCHES=$ARCH -DCMAKE_HIP_ARCHITECTURES=$ARCH \
	-DCMAKE_HIP_COMPILER="$SDK/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$SDK" "-DCMAKE_PREFIX_PATH=$SDK;${LIBS//:/;}"
cmake --build "$build" -j "${JOBS:-$(nproc)}" --target "$@"
echo "Built for $ARCH: $*"
