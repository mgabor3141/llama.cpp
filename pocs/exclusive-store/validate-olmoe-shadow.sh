#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${BIN:-$ROOT/build-exclusive-store-cuda/bin/llama-server}
MODEL=${MODEL:-/opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf}
PORT=${PORT:-8014}
OUT=${OUT:-/tmp/olmoe-atomic-shadow}
mkdir -p "$OUT"
rm -f "$OUT/server.log" "$OUT/process-ready.txt" "$OUT/process-after.txt"

if [[ ! -x "$BIN" || ! -f "$MODEL" ]]; then
    echo "missing BIN=$BIN or MODEL=$MODEL" >&2
    exit 1
fi
if [[ $(awk 'NR > 1 { count++ } END { print count + 0 }' /proc/swaps) != 0 ]]; then
    echo "validation requires a host with no active swap devices" >&2
    exit 1
fi

cleanup() {
    if [[ -n ${PID:-} ]] && kill -0 "$PID" 2>/dev/null; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES=0 GGML_CUDA_MOE_EXPERT_STORE_SHADOW=1 \
"$BIN" \
    --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --ctx-size 2048 --parallel 1 --batch-size 512 --ubatch-size 128 \
    --threads 16 --threads-batch 16 \
    --gpu-layers all --split-mode none --main-gpu 0 --fit off \
    --cpu-moe --moe-cache 128 --load-mode none --metrics --no-warmup \
    --cache-ram 0 --log-verbosity 4 --log-timestamps \
    >"$OUT/server.log" 2>&1 &
PID=$!

ready=0
for _ in $(seq 1 240); do
    if curl -fsS "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok; then
        ready=1
        break
    fi
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
done
if [[ $ready != 1 ]]; then
    echo "server did not become ready" >&2
    exit 1
fi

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

proc_snapshot "$OUT/process-ready.txt"
python3 "$ROOT/pocs/exclusive-store/olmoe-shadow-runner.py" "$PORT" "$OUT"
proc_snapshot "$OUT/process-after.txt"
kill -TERM "$PID"
wait "$PID" || true
PID=

after_value() {
    local field=$1 file=$2
    awk -F'[ =:]+' -v key="$field" '{
        for (i = 1; i < NF; i++) {
            if ($i == key) { print $(i + 1); exit }
        }
    }' "$file"
}
ready_major=$(after_value majflt "$OUT/process-ready.txt")
after_major=$(after_value majflt "$OUT/process-after.txt")
ready_reads=$(after_value read_bytes "$OUT/process-ready.txt")
after_reads=$(after_value read_bytes "$OUT/process-after.txt")
[[ $ready_major == "$after_major" ]] || { echo "post-readiness major faults increased" >&2; exit 1; }
[[ $ready_reads == "$after_reads" ]] || { echo "post-readiness disk reads increased" >&2; exit 1; }
grep -q '^VmSwap:[[:space:]]*0 kB' "$OUT/process-after.txt"
grep -q '^model_mappings=0$' "$OUT/process-after.txt"
grep -Eq 'expert inventory model=[0-9]+ groups=[1-9][0-9]* bundles=[1-9][0-9]*' "$OUT/server.log"
grep -Eq 'expert-store-shadow .*atomic-complete=[1-9][0-9]*' "$OUT/server.log"
grep -Eq 'expert-store-shadow .*replacement-release=[1-9][0-9]*' "$OUT/server.log"
grep -Eq '\[moe-cache\].*hits=[1-9][0-9]*/.*evictions=[1-9][0-9]*' "$OUT/server.log"
! grep -q 'atomic expert-store shadow disabled' "$OUT/server.log"

echo "OLMoE atomic shadow validation passed; results: $OUT"
