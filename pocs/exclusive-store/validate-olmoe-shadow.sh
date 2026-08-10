#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${BIN:-$ROOT/build-exclusive-store-cuda/bin/llama-server}
MODEL=${MODEL:-/opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf}
MODEL_SHA256=${MODEL_SHA256:-8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f}
PORT=${PORT:-8014}
MAX_RSS_KB=${MAX_RSS_KB:-8388608}
OUT=${OUT:-/tmp/olmoe-managed-shadow}
mkdir -p "$OUT/pressure-256" "$OUT/full-4096" \
    "$OUT/cache-off/scan" "$OUT/cache-off/compare"
rm -f "$OUT/manifest.txt" "$OUT/prefill-comparison.json"

if [[ ! -x "$BIN" || ! -f "$MODEL" ]]; then
    echo "missing BIN=$BIN or MODEL=$MODEL" >&2
    exit 1
fi
if [[ $(awk 'NR > 1 { count++ } END { print count + 0 }' /proc/swaps) != 0 ]]; then
    echo "validation requires a host with no active swap devices" >&2
    exit 1
fi
if ! git -C "$ROOT" diff --quiet || ! git -C "$ROOT" diff --cached --quiet; then
    echo "validation requires a clean source revision" >&2
    exit 1
fi

SOURCE_REV=$(git -C "$ROOT" rev-parse HEAD)
SOURCE_SHORT=$(git -C "$ROOT" rev-parse --short=9 HEAD)
BIN_SHA256=$(sha256sum "$BIN" | awk '{print $1}')
BIN_DIR=$(dirname -- "$BIN")
RUNTIME_LIBS=(libggml-base.so libggml-cuda.so libllama.so libllama-server-impl.so)
for library in "${RUNTIME_LIBS[@]}"; do
    [[ -f "$BIN_DIR/$library" ]] || {
        echo "missing runtime library $BIN_DIR/$library" >&2
        exit 1
    }
done
ACTUAL_MODEL_SHA256=$(sha256sum "$MODEL" | awk '{print $1}')
VERSION_OUTPUT=$("$BIN" --version 2>&1)
[[ $ACTUAL_MODEL_SHA256 == "$MODEL_SHA256" ]] || {
    echo "model SHA256 mismatch" >&2
    exit 1
}
grep -q "$SOURCE_SHORT" <<<"$VERSION_OUTPUT" || {
    echo "binary version does not identify source revision $SOURCE_SHORT" >&2
    exit 1
}

COMMON_SERVER_ARGS=(
    --model "$MODEL" --host 127.0.0.1
    --ctx-size 2048 --parallel 1 --batch-size 512 --ubatch-size 128
    --threads 16 --threads-batch 16
    --gpu-layers all --split-mode none --main-gpu 0 --fit off
    --cpu-moe --load-mode none --metrics --no-warmup
    --cache-ram 0 --log-verbosity 4 --log-timestamps
)
PRESSURE_ARGS=("${COMMON_SERVER_ARGS[@]}" --port "$PORT" --moe-cache 256)
FULL_ARGS=("${COMMON_SERVER_ARGS[@]}" --port "$((PORT + 1))" --moe-cache 4096)
OFF_ARGS=("${COMMON_SERVER_ARGS[@]}" --port "$((PORT + 2))" --moe-cache off)

{
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "source_revision=$SOURCE_REV"
    echo "source_describe=$(git -C "$ROOT" describe --always --dirty)"
    echo "binary=$BIN"
    echo "binary_sha256=$BIN_SHA256"
    printf 'binary_version=%q\n' "$VERSION_OUTPUT"
    for library in "${RUNTIME_LIBS[@]}"; do
        library_path=$(readlink -f "$BIN_DIR/$library")
        echo "runtime_library=$library_path sha256=$(sha256sum "$library_path" | awk '{print $1}')"
    done
    echo "runtime_ldd_begin"
    ldd "$BIN"
    echo "runtime_ldd_end"
    echo "model=$MODEL"
    echo "model_sha256=$ACTUAL_MODEL_SHA256"
    echo "expected_model_sha256=$MODEL_SHA256"
    echo "expected_architecture=olmoe"
    for arm in pressure full off; do
        case $arm in
            pressure) args=("${PRESSURE_ARGS[@]}") ;;
            full) args=("${FULL_ARGS[@]}") ;;
            off) args=("${OFF_ARGS[@]}") ;;
        esac
        printf '%s_command=CUDA_VISIBLE_DEVICES=0 GGML_CUDA_MOE_EXPERT_STORE_SHADOW=1 %q' "$arm" "$BIN"
        printf ' %q' "${args[@]}"
        echo
    done
    echo "uname=$(uname -a)"
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader 2>/dev/null || true
} >"$OUT/manifest.txt"

PID=
cleanup() {
    if [[ -n ${PID:-} ]] && kill -0 "$PID" 2>/dev/null; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

proc_snapshot() {
    local path=$1
    {
        echo "pid=$PID"
        grep -E '^(VmRSS|VmSwap|RssAnon|RssFile|RssShmem):' "/proc/$PID/status"
        awk '{print "minflt=" $10 " majflt=" $12}' "/proc/$PID/stat"
        grep -E '^(rchar|read_bytes|syscr):' "/proc/$PID/io"
        printf 'model_mappings='
        grep -c "$(basename "$MODEL")" "/proc/$PID/maps" || true
    } >"$path"
}

after_value() {
    local field=$1 file=$2
    awk -F'[ =:]+' -v key="$field" '{
        for (i = 1; i < NF; i++) {
            if ($i == key) {
                for (j = i + 1; j <= NF; j++) {
                    if ($j ~ /^[0-9]+$/) { print $j; exit }
                }
            }
        }
    }' "$file"
}

run_arm() {
    local name=$1 port=$2 out_dir=$3 profile=$4
    shift 4
    local args=("$@")
    rm -f "$out_dir/server.log" "$out_dir/process-ready.txt" \
        "$out_dir/process-after.txt" "$out_dir"/request-summary.json \
        "$out_dir"/response-*.json
    CUDA_VISIBLE_DEVICES=0 GGML_CUDA_MOE_EXPERT_STORE_SHADOW=1 \
        "$BIN" "${args[@]}" >"$out_dir/server.log" 2>&1 &
    PID=$!
    local ready=0
    for _ in $(seq 1 240); do
        if curl -fsS "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok; then
            ready=1
            break
        fi
        kill -0 "$PID" 2>/dev/null || break
        sleep 1
    done
    [[ $ready == 1 ]] || { echo "$name server did not become ready" >&2; exit 1; }
    proc_snapshot "$out_dir/process-ready.txt"
    if [[ $profile == both ]]; then
        python3 "$ROOT/pocs/exclusive-store/olmoe-shadow-runner.py" \
            "$port" "$out_dir/scan" scan
        python3 "$ROOT/pocs/exclusive-store/olmoe-shadow-runner.py" \
            "$port" "$out_dir/compare" compare
    else
        python3 "$ROOT/pocs/exclusive-store/olmoe-shadow-runner.py" \
            "$port" "$out_dir" "$profile"
    fi
    proc_snapshot "$out_dir/process-after.txt"
    kill -TERM "$PID"
    wait "$PID" || true
    PID=

    local ready_major after_major ready_reads after_reads after_rss
    ready_major=$(after_value majflt "$out_dir/process-ready.txt")
    after_major=$(after_value majflt "$out_dir/process-after.txt")
    ready_reads=$(after_value read_bytes "$out_dir/process-ready.txt")
    after_reads=$(after_value read_bytes "$out_dir/process-after.txt")
    after_rss=$(after_value VmRSS "$out_dir/process-after.txt")
    for value in "$ready_major" "$after_major" "$ready_reads" "$after_reads" "$after_rss"; do
        [[ $value =~ ^[0-9]+$ ]] || {
            echo "$name has a missing/non-numeric process field" >&2
            exit 1
        }
    done
    [[ $ready_major == "$after_major" ]] || { echo "$name major faults increased" >&2; exit 1; }
    [[ $ready_reads == "$after_reads" ]] || { echo "$name disk reads increased" >&2; exit 1; }
    (( after_rss <= MAX_RSS_KB )) || { echo "$name RSS limit exceeded" >&2; exit 1; }
    grep -q '^VmSwap:[[:space:]]*0 kB' "$out_dir/process-after.txt"
    grep -q '^model_mappings=0$' "$out_dir/process-after.txt"
    {
        echo "${name}_post_readiness_read_bytes=$ready_reads->$after_reads"
        echo "${name}_post_readiness_majflt=$ready_major->$after_major"
        echo "${name}_rss_kb=$after_rss limit_kb=$MAX_RSS_KB"
    } >>"$OUT/manifest.txt"
}

run_arm pressure_256 "$PORT" "$OUT/pressure-256" scan "${PRESSURE_ARGS[@]}"
PRESSURE_LOG="$OUT/pressure-256/server.log"
grep -Eq 'general\.architecture .* = olmoe|arch[[:space:]]*= olmoe' "$PRESSURE_LOG"
grep -Eq 'expert inventory model=[0-9]+ groups=16 bundles=1024 parts=48 .*rejected=0' "$PRESSURE_LOG"
PRESSURE_STATS=$(grep -E '\[moe-cache\].*prefill-probes=' "$PRESSURE_LOG" | tail -1)
grep -Eq 'prefill-probes=[1-9][0-9]*.*prefill-admit=[1-9][0-9]*.*prefill-hits=0([^0-9]|$)' <<<"$PRESSURE_STATS"
grep -Eq 'evictions=[1-9][0-9]*' <<<"$PRESSURE_STATS"
grep -Eq 'expert-store-shadow .*atomic-complete=[1-9][0-9]*' "$PRESSURE_LOG"
grep -Eq 'expert-store-shadow .*replacement-gate=[1-9][0-9]*' "$PRESSURE_LOG"
grep -Eq 'expert-store-shadow .*replacement-up=[1-9][0-9]*' "$PRESSURE_LOG"
grep -Eq 'expert-store-shadow .*replacement-down=[1-9][0-9]*' "$PRESSURE_LOG"

run_arm full_4096 "$((PORT + 1))" "$OUT/full-4096" compare "${FULL_ARGS[@]}"
FULL_LOG="$OUT/full-4096/server.log"
grep -Eq 'expert inventory model=[0-9]+ groups=16 bundles=1024 parts=48 .*rejected=0' "$FULL_LOG"
FULL_STATS=$(grep -E '\[moe-cache\].*prefill-probes=' "$FULL_LOG" | tail -1)
grep -Eq 'prefill-probes=[1-9][0-9]*.*prefill-admit=[1-9][0-9]*.*prefill-hits=[1-9][0-9]*' <<<"$FULL_STATS"
grep -Eq 'managed-ram=[1-9][0-9]*.*managed-gpu=[1-9][0-9]*' <<<"$FULL_STATS"

run_arm cache_off "$((PORT + 2))" "$OUT/cache-off" both "${OFF_ARGS[@]}"
! grep -q '\[moe-cache\] enabled:' "$OUT/cache-off/server.log"

for log in "$PRESSURE_LOG" "$FULL_LOG"; do
    ! grep -q 'bypassing .*token\|bypassing .*row' "$log"
    ! grep -q 'atomic expert-store shadow disabled' "$log"
done

python3 "$ROOT/pocs/exclusive-store/compare-prefill.py" \
    "$OUT/pressure-256" "$OUT/full-4096" \
    "$OUT/cache-off/scan" "$OUT/cache-off/compare" \
    "$OUT/prefill-comparison.json"

{
    echo "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "validated_inventory=groups:16,bundles:1024,parts:48,rejected:0"
    echo "pressure_arm=256_MiB_expected_scan_thrash_prefill_hits_0"
    echo "full_arm=4096_MiB_requires_positive_prefill_hits"
    echo "correctness=byte_and_token_exact_pressure_scan_vs_off_scan_and_full_vs_off_compare"
    echo "artifacts=manifest.txt,prefill-comparison.json,pressure-256/,full-4096/,cache-off/"
} >>"$OUT/manifest.txt"

echo "OLMoE managed shadow validation passed; results: $OUT"
