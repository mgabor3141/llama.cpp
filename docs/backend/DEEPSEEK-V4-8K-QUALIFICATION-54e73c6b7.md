# DeepSeek V4 8K dynamic-exclusive qualification (54e73c6b7)

**Gate: FAIL (incomplete).** Run date: 2026-08-11. Exact source revision:
`54e73c6b72bde6e9a12a549eb382dc5b5038856e`.

The clean CUDA-86 build completed for `llama-server`, `llama-perplexity`, and
`test-moe-cache`; both executable version strings reported `54e73c6b7`. The
packed/full cache test executable completed successfully. The qualification ran
under `MemoryMax=124G`, `MemorySwapMax=0`, load mode `none`, THP opt-out, no
DSpark, split `26,7,5,5`, batch/ubatch 4096, parallel 1, and `--skip-long`.

The cache-off arm loaded and began its 8,033-token separated warmup, but
`llama-server` aborted after a CUDA device-1 illegal memory access. The kernel
reported NVIDIA Xid 31 (MMU virtual-read fault) for that server. The harness
therefore stopped before a measured control result, dynamic arm, quality stage,
or any long-context stage. Service peak memory was 106.3 GiB and swap was 0.
No OOM was reported.

Consequently, control/dynamic throughput, decode rate, quality tolerance,
prefill ratio, dynamic packed-wave/hit/chunk/timing counters, promotion and
residency counters, measured I/O/fault deltas, and real-model teardown authority
are unavailable and must not be inferred. This run cannot satisfy the two-arm,
zero-Xid, zero-measured-I/O/fault, quality, cache-metric, or restoration gates.
No 262K/250K or DSpark run occurred.

Evidence is retained in
`artifacts/deepseek-v4/qualification-54e73c6b7-8k-exclusive/`, including
`MANIFEST.sha256`, source/model/executable provenance, build and unit-test logs,
server log/backtrace, snapshots, environment, exact argv, and failure JSON.
