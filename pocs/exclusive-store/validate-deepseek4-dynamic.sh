#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${MODEL:-/opt/ai/cache/llama.cpp/deepseek-v4-q8kxl/UD-Q8_K_XL/DeepSeek-V4-Flash-0731-UD-Q8_K_XL-00001-of-00005.gguf}
BUILD=${BUILD:-$ROOT/build-exclusive-store-cuda}
OUT=${OUT:-$ROOT/artifacts/deepseek-v4/qualification-$(date +%Y%m%dT%H%M%S)}
MEMORY_MAX=${MEMORY_MAX:-124G}
[[ $(awk 'NR > 1 { n++ } END { print n + 0 }' /proc/swaps) == 0 ]]
[[ $(git -C "$ROOT" status --porcelain --untracked-files=no | wc -l) == 0 ]] || {
    echo "tracked worktree must be clean" >&2; exit 2; }
mkdir -p "$OUT"
REVISION=$(git -C "$ROOT" rev-parse HEAD)
{
    echo "revision=$REVISION"
    echo "model=$MODEL"
    echo "memory_max=$MEMORY_MAX"
    echo "memory_swap_max=0"
    echo "dspark=disabled"
    date -Ins
} >"$OUT/provenance.txt"
sha256sum "$BUILD/bin/llama-server" >"$OUT/binary.sha256"
sha256sum "$MODEL" >"$OUT/model-first-shard.sha256"
nvidia-smi -q >"$OUT/nvidia-smi-q.txt"
nvidia-smi topo -m >"$OUT/nvidia-topology.txt"
cat /proc/meminfo >"$OUT/meminfo-before.txt"
UNIT=moe-ds4-qual-${REVISION:0:8}-$$
systemd-run --user --unit="$UNIT" --wait --pipe --service-type=exec \
    -p MemoryAccounting=yes -p "MemoryMax=$MEMORY_MAX" -p MemorySwapMax=0 \
    "$ROOT/tests/test-deepseek4-dynamic-exclusive.py" \
    --model "$MODEL" --server "$BUILD/bin/llama-server" \
    --output "$OUT" --revision "$REVISION"
cat /proc/meminfo >"$OUT/meminfo-after.txt"
echo "$OUT"
