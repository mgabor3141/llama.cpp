#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${BIN:-$ROOT/build-exclusive-store-cuda/bin/llama-server}
TEST_BIN=${TEST_BIN:-$ROOT/build-exclusive-store-cuda/bin/test-moe-cache}
MODEL=${MODEL:-/opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf}
MODEL_SHA256=${MODEL_SHA256:-8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f}
PORT=${PORT:-8040}
OUT=${OUT:-/tmp/olmoe-static-exclusive}
MEMORY_MAX=${MEMORY_MAX:-6G}
mkdir -p "$OUT/static" "$OUT/off" "$OUT/rejections"
ARM_FILE="$OUT/arm-static-release"
rm -f "$ARM_FILE" "$OUT/manifest.txt" "$OUT/comparison.json" \
    "$OUT/static/server.log" "$OUT/off/server.log"

[[ -x $BIN && -x $TEST_BIN && -f $MODEL ]]
[[ $(sha256sum "$MODEL" | awk '{print $1}') == "$MODEL_SHA256" ]]
[[ $(awk 'NR > 1 { n++ } END { print n + 0 }' /proc/swaps) == 0 ]]
git -C "$ROOT" diff --quiet
git -C "$ROOT" diff --cached --quiet
REV=$(git -C "$ROOT" rev-parse HEAD)
SHORT=$(git -C "$ROOT" rev-parse --short=9 HEAD)
VERSION=$("$BIN" --version 2>&1)
grep -q "$SHORT" <<<"$VERSION"
CUDA_VISIBLE_DEVICES=0 "$TEST_BIN" >"$OUT/static-unit.log" 2>&1
for probe in cache-static-slab-failure-closed \
             cache-static-shadow-allocation-fail-closed \
             cache-static-release-reader-barrier \
             cache-static-partial-madvise-accounting \
             cache-static-inventory-completeness-rejection \
             cache-static-released-rows-64 \
             cache-static-released-rows-over-64-fail-closed; do
    grep -q "^$probe: OK$" "$OUT/static-unit.log"
done

COMMON=(--model "$MODEL" --host 127.0.0.1 --ctx-size 2048 --parallel 1
    --batch-size 512 --ubatch-size 128 --threads 16 --threads-batch 16
    --gpu-layers all --split-mode none --main-gpu 0 --fit off --cpu-moe
    --load-mode none --metrics --no-warmup --cache-ram 0
    --log-verbosity 4 --log-timestamps)
UNIT=""
PID=""
cleanup() {
    if [[ -n ${UNIT:-} ]]; then
        systemctl --user kill --signal=SIGTERM "$UNIT" 2>/dev/null || true
        systemctl --user stop "$UNIT" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

start_arm() {
    local name=$1 port=$2 cache=$3 log=$4 static=$5
    UNIT="moe-static-${name}-$$.service"
    local env_args=(CUDA_VISIBLE_DEVICES=0)
    if [[ $static == 1 ]]; then
        env_args+=(GGML_CUDA_NO_PINNED=1
            GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE=1
            "GGML_CUDA_MOE_EXPERT_STORE_STATIC_ARM_FILE=$ARM_FILE")
    fi
    systemd-run --user --unit="$UNIT" --collect --service-type=exec \
        -p "MemoryMax=$MEMORY_MAX" -p MemorySwapMax=0 \
        -p "StandardOutput=append:$log" -p "StandardError=append:$log" \
        /usr/bin/env "${env_args[@]}" "$BIN" "${COMMON[@]}" \
        --port "$port" --moe-cache "$cache" >/dev/null
    for _ in $(seq 1 60); do
        PID=$(systemctl --user show "$UNIT" -p MainPID --value)
        [[ $PID =~ ^[1-9][0-9]*$ ]] && break
        sleep 1
    done
    [[ $PID =~ ^[1-9][0-9]*$ ]]
    for _ in $(seq 1 240); do
        curl -fsS "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok && return
        kill -0 "$PID" 2>/dev/null || break
        sleep 1
    done
    echo "$name did not become ready" >&2
    exit 1
}

snapshot() {
    local path=$1
    {
        echo "pid=$PID"
        grep -E '^(VmRSS|VmSwap):' "/proc/$PID/status"
        awk '{print "minflt=" $10 " majflt=" $12}' "/proc/$PID/stat"
        grep -E '^(read_bytes):' "/proc/$PID/io"
        echo "model_mappings=$(grep -c "$(basename "$MODEL")" "/proc/$PID/maps" || true)"
        echo -n "vram_mib="
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
            awk -F',' -v pid="$PID" '$1 + 0 == pid { gsub(/ /, "", $2); sum += $2 } END { print sum + 0 }'
    } >"$path"
}

stop_arm() {
    systemctl --user show "$UNIT" -p ControlGroup -p MemoryMax -p MemorySwapMax >"$1"
    systemctl --user kill --signal=SIGTERM "$UNIT"
    for _ in $(seq 1 120); do
        state=$(systemctl --user show "$UNIT" -p ActiveState --value 2>/dev/null || true)
        [[ $state == inactive || $state == failed || -z $state ]] && break
        sleep 1
    done
    UNIT=""
    PID=""
}

value() {
    local key=$1 file=$2
    awk -F'[ =:\t]+' -v key="$key" '{ for (i=1;i<=NF;i++) if ($i == key) for (j=i+1;j<=NF;j++) if ($j ~ /^[0-9]+$/) {print $j; exit} }' "$file"
}

validate_snapshot() {
    local file=$1 key number
    for key in VmRSS VmSwap minflt majflt read_bytes model_mappings vram_mib; do
        number=$(value "$key" "$file")
        if [[ ! $number =~ ^[0-9]+$ ]]; then
            echo "missing numeric $key in $file" >&2
            exit 1
        fi
    done
}

start_arm static "$PORT" 4096 "$OUT/static/server.log" 1
snapshot "$OUT/static/ready.txt"
python3 "$ROOT/pocs/exclusive-store/static-exclusive-runner.py" "$PORT" "$OUT/static" warm
sleep 2
python3 "$ROOT/pocs/exclusive-store/static-exclusive-runner.py" "$PORT" "$OUT/static" baseline
snapshot "$OUT/static/before-release.txt"
touch "$ARM_FILE"
python3 "$ROOT/pocs/exclusive-store/static-exclusive-runner.py" "$PORT" "$OUT/static" post-release
snapshot "$OUT/static/released.txt"
snapshot "$OUT/static/after.txt"
for file in "$OUT/static/ready.txt" "$OUT/static/before-release.txt" \
            "$OUT/static/released.txt" "$OUT/static/after.txt"; do
    validate_snapshot "$file"
done
stop_arm "$OUT/static/cgroup.txt"

grep -Eq 'static-exclusive released-bundles=[1-9][0-9]* restored-bundles=[1-9][0-9]* restore-failures=0 .*failed=0' "$OUT/static/server.log"
STATIC_LINE=$(grep 'static-exclusive released-bundles=' "$OUT/static/server.log" | tail -1)
released_bundles=$(sed -n 's/.*released-bundles=\([0-9]*\).*/\1/p' <<<"$STATIC_LINE")
restored_bundles=$(sed -n 's/.*restored-bundles=\([0-9]*\).*/\1/p' <<<"$STATIC_LINE")
released=$(sed -n 's/.*released-bytes=\([0-9]*\).*/\1/p' <<<"$STATIC_LINE")
logical=$(sed -n 's/.*logical-bytes=\([0-9]*\).*/\1/p' <<<"$STATIC_LINE")
residual=$(sed -n 's/.*residual-bytes=\([0-9]*\).*/\1/p' <<<"$STATIC_LINE")
ready_rss=$(value VmRSS "$OUT/static/before-release.txt")
released_rss=$(value VmRSS "$OUT/static/released.txt")
rss_drop=$(( (ready_rss - released_rss) * 1024 ))
(( released_bundles > 0 && released_bundles == restored_bundles ))
(( released > 0 && logical == released + residual ))
(( rss_drop > released * 8 / 10 ))
ready_vram=$(value vram_mib "$OUT/static/ready.txt")
released_vram=$(value vram_mib "$OUT/static/released.txt")
(( released_vram > ready_vram + 3000 ))
grep -Eq '\[moe-cache\].*managed-gpu=[1-9][0-9]*' "$OUT/static/server.log"
grep -Eq '\[moe-cache\].*evictions=0' "$OUT/static/server.log"

start_arm off "$((PORT + 1))" off "$OUT/off/server.log" 0
snapshot "$OUT/off/ready.txt"
python3 "$ROOT/pocs/exclusive-store/static-exclusive-runner.py" "$((PORT + 1))" "$OUT/off" warm
python3 "$ROOT/pocs/exclusive-store/static-exclusive-runner.py" "$((PORT + 1))" "$OUT/off" baseline
python3 "$ROOT/pocs/exclusive-store/static-exclusive-runner.py" "$((PORT + 1))" "$OUT/off" post-release
snapshot "$OUT/off/after.txt"
validate_snapshot "$OUT/off/ready.txt"
validate_snapshot "$OUT/off/after.txt"
stop_arm "$OUT/off/cgroup.txt"
python3 "$ROOT/pocs/exclusive-store/compare-static-exclusive.py" \
    "$OUT/static" "$OUT/off" "$OUT/comparison.json"

for arm in static off; do
    ready_reads=$(value read_bytes "$OUT/$arm/ready.txt")
    after_reads=$(value read_bytes "$OUT/$arm/after.txt")
    ready_faults=$(value majflt "$OUT/$arm/ready.txt")
    after_faults=$(value majflt "$OUT/$arm/after.txt")
    [[ $ready_reads == "$after_reads" && $ready_faults == "$after_faults" ]]
    grep -q '^VmSwap:[[:space:]]*0 kB' "$OUT/$arm/after.txt"
    grep -q '^model_mappings=0$' "$OUT/$arm/after.txt"
done

# Startup gates: each command must fail before serving.
reject() {
    local name=$1; shift
    set +e
    timeout 45 "$@" >"$OUT/rejections/$name.log" 2>&1
    local rc=$?
    set -e
    if [[ $rc == 0 || $rc == 124 ]]; then
        echo "$name unexpectedly started or failed to reject promptly" >&2
        exit 1
    fi
}
reject budget /usr/bin/env CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1 \
    GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE=1 "$BIN" \
    --model "$MODEL" --parallel 1 --load-mode none --port "$((PORT + 2))" \
    --moe-cache 1024
reject pinned /usr/bin/env CUDA_VISIBLE_DEVICES=0 \
    GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE=1 "$BIN" "${COMMON[@]}" \
    --port "$((PORT + 3))" --moe-cache 4096
reject mmap /usr/bin/env CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1 \
    GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE=1 "$BIN" \
    "${COMMON[@]/--load-mode/--load-mode}" --load-mode mmap \
    --port "$((PORT + 4))" --moe-cache 4096
reject parallel /usr/bin/env CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1 \
    GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE=1 "$BIN" \
    --model "$MODEL" --parallel 2 --load-mode none --port "$((PORT + 5))" \
    --moe-cache 4096

grep -q 'at least 4096 MiB' "$OUT/rejections/budget.log"
grep -q 'GGML_CUDA_NO_PINNED=1' "$OUT/rejections/pinned.log"
grep -q 'load-mode none' "$OUT/rejections/mmap.log"
grep -q 'requires --parallel 1' "$OUT/rejections/parallel.log"

{
    echo "source_revision=$REV"
    echo "binary_sha256=$(sha256sum "$BIN" | awk '{print $1}')"
    printf 'binary_version=%q\n' "$VERSION"
    for library in libggml-base.so libggml-cpu.so libggml-cuda.so libllama.so libllama-common.so libllama-server-impl.so; do
        path=$(readlink -f "$(dirname "$BIN")/$library")
        echo "runtime_library=$path sha256=$(sha256sum "$path" | awk '{print $1}')"
    done
    echo "model_sha256=$MODEL_SHA256"
    echo "memory_max=$MEMORY_MAX memory_swap_max=0"
    echo "static_logical_bytes=$logical"
    echo "static_released_bytes=$released"
    echo "static_residual_bytes=$residual"
    echo "rss_drop_bytes=$rss_drop"
    echo "vram_mib=$ready_vram->$released_vram"
    echo "correctness=byte_and_token_exact_static_before_after_and_cache_off"
} >"$OUT/manifest.txt"

echo "static-exclusive validation passed: $OUT"
