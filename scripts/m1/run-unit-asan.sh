#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=${1:-build-m1-asan}
cmake -S "$root" -B "$root/$build" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_SANITIZE_ADDRESS=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build "$root/$build" -j"${JOBS:-4}" --target test-expert-store-v2 test-expert-store-m2-coordinator test-moe-expert-store
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$root/$build/bin/test-expert-store-v2"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$root/$build/bin/test-expert-store-m2-coordinator"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$root/$build/bin/test-moe-expert-store"
