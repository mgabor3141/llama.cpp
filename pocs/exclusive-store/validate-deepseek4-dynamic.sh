#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${MODEL:-/opt/ai/cache/llama.cpp/deepseek-v4-q8kxl/UD-Q8_K_XL/DeepSeek-V4-Flash-0731-UD-Q8_K_XL-00001-of-00005.gguf}
BUILD=${BUILD:-$ROOT/build-exclusive-store-cuda}
OUT=${OUT:-$ROOT/artifacts/deepseek-v4/qualification-$(date +%Y%m%dT%H%M%S)}
MEMORY_MAX=${MEMORY_MAX:-124G}
BUDGET_MIB=${BUDGET_MIB:-1024}
RESERVE_MIB=${RESERVE_MIB:-4096}
LONG_BUDGET_MIB=${LONG_BUDGET_MIB:-768}
LONG_RESERVE_MIB=${LONG_RESERVE_MIB:-6144}
TENSOR_SPLIT=${TENSOR_SPLIT:-1,1,1,1}
LONG_TENSOR_SPLIT=${LONG_TENSOR_SPLIT:-1,1,1,1}
BUILD_JOBS=${BUILD_JOBS:-12}
SERVER=$BUILD/bin/llama-server
PERPLEXITY=$BUILD/bin/llama-perplexity
SKIP_LONG=0
NO_TOKEN_EMBD_OVERRIDE=0
for arg in "$@"; do
    case "$arg" in
        --skip-long) SKIP_LONG=1 ;;
        --no-token-embd-override) NO_TOKEN_EMBD_OVERRIDE=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

[[ $(awk 'NR > 1 { n++ } END { print n + 0 }' /proc/swaps) == 0 ]]
[[ -z $(git -C "$ROOT" status --porcelain --untracked-files=all) ]] || {
    echo "source worktree must be completely clean; no uncommitted patch or untracked source is allowed" >&2
    git -C "$ROOT" status --short >&2
    exit 2
}
[[ $MODEL == *-00001-of-00005.gguf ]] || {
    echo "MODEL must name shard 00001-of-00005" >&2; exit 2; }
REVISION=$(git -C "$ROOT" rev-parse HEAD)
SHORT=$(git -C "$ROOT" rev-parse --short HEAD)
mkdir -p "$OUT"
# A version string alone cannot detect a stale object compiled from a dirty
# patch. Rebuild every qualification executable and shared library from the
# clean committed tree before hashing or executing it.
cmake --build "$BUILD" --clean-first -j "$BUILD_JOBS" \
    --target test-moe-cache llama-server llama-perplexity 2>&1 |
    tee "$OUT/clean-build.log"
[[ -x $SERVER && -x $PERPLEXITY ]]
SERVER_VERSION=$($SERVER --version 2>&1)
PERPLEXITY_VERSION=$($PERPLEXITY --version 2>&1)
grep -Fq "($SHORT)" <<<"$SERVER_VERSION" || {
    echo "llama-server was not built from exact HEAD $REVISION" >&2; exit 2; }
grep -Fq "($SHORT)" <<<"$PERPLEXITY_VERSION" || {
    echo "llama-perplexity was not built from exact HEAD $REVISION" >&2; exit 2; }

BASE=${MODEL%-00001-of-00005.gguf}
SHARDS=()
for index in 00001 00002 00003 00004 00005; do
    shard=$BASE-$index-of-00005.gguf
    [[ -f $shard ]] || { echo "missing model shard $shard" >&2; exit 2; }
    SHARDS+=("$shard")
done

cleanup() {
    rc=$?
    cat /proc/meminfo >"$OUT/meminfo-after.txt" || true
    printf '%s\n' "$rc" >"$OUT/exit-status.txt"
    find "$OUT" -type f ! -name MANIFEST.sha256 -printf '%P\0' |
        sort -z | while IFS= read -r -d '' file; do
            (cd "$OUT" && sha256sum "$file")
        done >"$OUT/MANIFEST.sha256" || true
    echo "$OUT"
    exit "$rc"
}
trap cleanup EXIT

printf '%s\n' "$SERVER_VERSION" >"$OUT/llama-server-version.txt"
printf '%s\n' "$PERPLEXITY_VERSION" >"$OUT/llama-perplexity-version.txt"
git -C "$ROOT" show --no-patch --format=fuller HEAD >"$OUT/source-commit.txt"
git -C "$ROOT" status --porcelain=v2 --branch --untracked-files=all >"$OUT/source-status.txt"
git -C "$ROOT" archive --format=tar HEAD | sha256sum >"$OUT/source-archive.sha256"
sha256sum "$SERVER" "$PERPLEXITY" >"$OUT/executables.sha256"
sha256sum "${SHARDS[@]}" >"$OUT/model-shards.sha256"
{
    ldd "$SERVER"
    ldd "$PERPLEXITY"
} >"$OUT/ldd.txt"
{
    ldd "$SERVER"
    ldd "$PERPLEXITY"
} | awk '/=> \/[^ ]+/ { print $3 } /^\// { print $1 }' | sort -u |
    while IFS= read -r library; do [[ -f $library ]] && sha256sum "$library"; done \
    >"$OUT/link-time-libraries.sha256"

{
    echo "revision=$REVISION"
    echo "root=$ROOT"
    echo "model_first_shard=$MODEL"
    echo "model_shards=5"
    echo "server=$(readlink -f "$SERVER")"
    echo "perplexity=$(readlink -f "$PERPLEXITY")"
    echo "memory_max=$MEMORY_MAX"
    echo "memory_swap_max=0"
    echo "budget_mib=$BUDGET_MIB"
    echo "reserve_mib=$RESERVE_MIB"
    echo "long_budget_mib=$LONG_BUDGET_MIB"
    echo "long_reserve_mib=$LONG_RESERVE_MIB"
    echo "tensor_split=$TENSOR_SPLIT"
    echo "long_tensor_split=$LONG_TENSOR_SPLIT"
    echo "ubatch=4096"
    echo "n_cpu_moe=30"
    echo "thp_disable_both_8k_arms=1"
    echo "dspark=disabled"
    echo "skip_long=$SKIP_LONG"
    echo "token_embd_override=$(( ! NO_TOKEN_EMBD_OVERRIDE ))"
    date -Ins
} >"$OUT/provenance.txt"
env -0 >"$OUT/wrapper-environment.bin"
env | sort >"$OUT/wrapper-environment.txt"
printf '%q ' "$0" "$@" >"$OUT/wrapper-invocation.sh"
printf '\n' >>"$OUT/wrapper-invocation.sh"

nvidia-smi -q >"$OUT/nvidia-smi-q.txt"
nvidia-smi topo -m >"$OUT/nvidia-topology.txt"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,vbios_version,memory.total --format=csv,noheader \
    >"$OUT/gpu-identities.csv"
lscpu >"$OUT/lscpu.txt"
uname -a >"$OUT/uname.txt"
cat /proc/cmdline >"$OUT/kernel-cmdline.txt"
cat /sys/kernel/mm/transparent_hugepage/enabled >"$OUT/thp-system-enabled.txt"
cat /proc/meminfo >"$OUT/meminfo-before.txt"
cat /proc/swaps >"$OUT/swaps.txt"

# Authority/checksum defects are a hard stop before the real-model arms.
CUDA_VISIBLE_DEVICES=0 "$BUILD/bin/test-moe-cache" 2>&1 |
    tee "$OUT/unit-test-moe-cache.log"

UNIT=moe-ds4-qual-${SHORT}-$$
COMMAND=(
    "$ROOT/tests/test-deepseek4-dynamic-exclusive.py"
    --model "$MODEL"
    --server "$SERVER"
    --perplexity "$PERPLEXITY"
    --output "$OUT"
    --revision "$REVISION"
    --budget-mib "$BUDGET_MIB"
    --reserve-mib "$RESERVE_MIB"
    --tensor-split "$TENSOR_SPLIT"
    --long-budget-mib "$LONG_BUDGET_MIB"
    --long-reserve-mib "$LONG_RESERVE_MIB"
    --long-tensor-split "$LONG_TENSOR_SPLIT"
)
if (( SKIP_LONG )); then
    COMMAND+=(--skip-long)
fi
if (( NO_TOKEN_EMBD_OVERRIDE )); then
    COMMAND+=(--no-token-embd-override)
fi
printf '%q ' systemd-run --user --unit="$UNIT" --wait --pipe --service-type=exec \
    -p MemoryAccounting=yes -p "MemoryMax=$MEMORY_MAX" -p MemorySwapMax=0 \
    "${COMMAND[@]}" >"$OUT/systemd-command.sh"
printf '\n' >>"$OUT/systemd-command.sh"
printf '%s\0' "${COMMAND[@]}" >"$OUT/harness-argv.bin"

unset DSPARK_ENABLE GGML_CUDA_DSPARK || true
systemd-run --user --unit="$UNIT" --wait --pipe --service-type=exec \
    -p MemoryAccounting=yes -p "MemoryMax=$MEMORY_MAX" -p MemorySwapMax=0 \
    "${COMMAND[@]}" 2>&1 | tee "$OUT/systemd-run.log"
