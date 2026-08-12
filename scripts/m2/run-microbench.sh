#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-"$root/artifacts/m2-microbench.csv"}
device=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$(dirname "$out")" "$root/build-m2-tools"
/opt/cuda/bin/nvcc -O3 -std=c++17 "$root/tools/expert-store/m2-microbench.cu" -o "$root/build-m2-tools/m2-microbench"
CUDA_VISIBLE_DEVICES="$device" "$root/build-m2-tools/m2-microbench" 0 | tee "$out"
