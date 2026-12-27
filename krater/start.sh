#!/usr/bin/env bash
# Starts the Krater server with one model in this terminal; Ctrl+C stops it.
#   krater/start.sh qwen4|mistral|glimmer|glimmer-original|glimmer-16gb|qwen4-uncensored [more server options]
#   krater/start.sh /path/to/a.basalt [more server options]        any other pack
# env: PORT (8085), HOST (127.0.0.1; 0.0.0.0 = the whole network, then also give --api-key), CTX (context, default 262144; glimmer-16gb 196608),
#      MODELS (where models.py put the files), DEVICE (which card), ROCM, EDIT (a file of tools/convert/output_edit.py or tensor_swap.py)
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/linux-env.sh"
name=${1:-}; [ -n "$name" ] || { sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 1; }
shift
krater_card; krater_paths
[ -x "$repo/bin/basalt" ] || { echo "bin/basalt is missing. Run krater/install.sh first." >&2; exit 1; }
MODELS=${MODELS:-$repo/models}; [ "$name" != glimmer-16gb ] || CTX=${CTX:-196608}; CTX=${CTX:-262144}

vram=$(($(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | sort -n | tail -1) >> 30))   # the largest card, GiB
ram=$(($(awk '/^MemTotal/ {print $2}' /proc/meminfo) >> 20))
saved=2048; [ $ram -ge 56 ] && saved=8192   # MiB of RAM for chats that made room for another one
qwen=(--kv int8 --resident-experts --ple-io ram --ram-reserve-mib 6144 --vram-reserve-mib 700 --prompt-cache 6 --checkpoint-pool-mib 2048)
case $name in
	qwen4)            pack=Qwen4-35B-A3B-NVFP4 F=("${qwen[@]}") ;;
	qwen4-uncensored) pack=Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4 F=("${qwen[@]}") ;;
	mistral)          pack=Mistral-5-Nano-Preview-MXFP4 F=(--ram-reserve-mib 4096 --vram-reserve-mib 700 --stall-seconds 300) saved=2048 ;;
	glimmer)          pack=Muse-Glimmer-1.5-30B-Heretic-NVFP4 F=(--kv int8 --vram-reserve-mib 200) ;;
	glimmer-original) pack=Muse-Glimmer-1.5-30B-NVFP4 F=(--kv int8 --vram-reserve-mib 200) ;;
	glimmer-16gb)     pack=Muse-Glimmer-1.5-30B-UD-IQ3_XXS F=(--kv nvfp4 --vram-reserve-mib 200) ;;   # RX 9000
	*.basalt)         pack= file=$name name=$(basename "$name" .basalt) F=() ;;
	*) echo "Unknown model $name" >&2; exit 1 ;;
esac
if [ -n "$pack" ]; then
	file=$MODELS/$pack-krater.basalt; [ -r "$file" ] || file=$MODELS/$pack.basalt
	[ -r "$file" ] || { echo "$file is missing. Run: .venv/bin/python krater/models.py --plain $name" >&2; exit 1; }
fi

export LD_LIBRARY_PATH=$LIBS ROCBLAS_USE_HIPBLASLT=1 ROCR_VISIBLE_DEVICES=$DEVICE MALLOC_ARENA_MAX=4
# Pinned memory as driver memory. Not for models whose experts mostly stay in RAM on a 16 GB card, nor for DeepSeek (docs/linux-amd.md).
case $name in qwen4*|glimmer|glimmer-original) export HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0 ;; esac
# 16 GB: the picture encoder is read from the SSD when a picture comes instead of holding RAM the experts need
[ "$name" = mistral ] && [ $vram -le 16 ] && export BASALT_KRATER_VISION_STREAM=1
[ -z "${EDIT:-}" ] || export BASALT_KRATER_EDIT=$EDIT
ulimit -l unlimited 2>/dev/null || true
cd "$repo"
echo "Krater: $name on $ARCH (device $DEVICE), http://${HOST:-127.0.0.1}:${PORT:-8085}"
exec bin/basalt serve "$file" --python "$repo/.venv/bin/python" --alias "$name" --host "${HOST:-127.0.0.1}" --port "${PORT:-8085}" \
	--vision dynamic --fit-max-tokens --max-context "$CTX" "${F[@]}" --conversation-cache-mib $saved --conversation-cache-disk-mib 4096 \
	--conversation-cache-dir "$repo/conversations/$name" --conversation-cache-disk-queue-mib 2048 "$@"
