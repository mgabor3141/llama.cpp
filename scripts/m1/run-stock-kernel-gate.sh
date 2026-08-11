#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd); model=${1:?model}; build=${2:-build-m1-stock}; out=${3:-artifacts/m1-stock}
mkdir -p "$root/$out"
cmake -S "$root" -B "$root/$build" -DGGML_CUDA=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$root/$build" -j"${JOBS:-4}" --target m1-logits-dump
prompt="Explain why the sky is blue."
base=("$root/$build/bin/m1-logits-dump" "$model" "$root/$out/hole.bin" "$prompt")
if LLAMA_EXPERT_STORE=1 LLAMA_EXPERT_STORE_AUDIT_HOLE=15:* "${base[@]}" >"$root/$out/hole.out" 2>"$root/$out/hole.err";then echo "hole unexpectedly succeeded" >&2;exit 1;fi
grep -q "read plan pin failed\|failed to pin" "$root/$out/hole.err"
LLAMA_EXPERT_STORE=1 "$root/$build/bin/m1-logits-dump" "$model" "$root/$out/canonical.bin" "$prompt" >/dev/null
LLAMA_EXPERT_STORE=1 LLAMA_EXPERT_STORE_TEST_DEVICE_COPY=15:* "$root/$build/bin/m1-logits-dump" "$model" "$root/$out/device.bin" "$prompt" >/dev/null
cmp "$root/$out/canonical.bin" "$root/$out/device.bin"
sha256sum "$root/$out/"{canonical,device}.bin >"$root/$out/sha256.txt"
echo "stock kernel hole loud-fail and device-location bitwise read: PASS"
