# Sourced by the Linux scripts: where the ROCm wheels are, which card this is, and the variables the engine runs with.
# In: ROCM (default .rocm in the repository), ARCH and DEVICE (default: the first supported card).
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROCM=${ROCM:-$repo/.rocm}
ROCM_VERSION=7.13.0

# ARCH, DEVICE: from the kernel's list of GPUs. DEVICE counts as ROCR_VISIBLE_DEVICES does (GPUs only, integrated ones too).
krater_card() {
	local n=-1 v a node
	for node in $(ls -d /sys/class/kfd/kfd/topology/nodes/* 2>/dev/null | sort -V); do
		v=$(awk '$1 == "gfx_target_version" {print $2}' "$node/properties")
		[ "${v:-0}" -gt 0 ] || continue
		n=$((n + 1)); a=$(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100)))
		[ -z "${DEVICE:-}" ] || [ "$DEVICE" = $n ] || continue
		case ${ARCH:-$a} in gfx1100|gfx1101|gfx1102|gfx1200|gfx1201) [ "${ARCH:-$a}" = "$a" ] && { ARCH=$a; DEVICE=$n; return 0; } ;; esac
	done
	echo "No supported Radeon card found (RX 7000: gfx1100-1102, RX 9000: gfx1200-1201). Is the amdgpu driver loaded? With several cards, set DEVICE=N." >&2
	return 1
}

# SITE, SDK, LIBS: the unpacked wheels
krater_paths() {
	case $ARCH in gfx11*) family=gfx110X-all ;; *) family=gfx120X-all ;; esac
	SITE=$(ls -d "$ROCM"/lib/python3*/site-packages 2>/dev/null | head -1)
	SDK=$SITE/_rocm_sdk_devel
	LIBS=$SITE/_rocm_sdk_core/lib:$SITE/_rocm_sdk_libraries_${family/-/_}/lib
}
