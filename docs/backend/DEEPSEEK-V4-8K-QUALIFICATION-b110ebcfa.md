# DeepSeek V4 8K stable-topology-A qualification (b110ebcfa)

**Decision: FAIL.** Run date: 2026-08-11. Qualified source revision:
`b110ebcfa7958fdbe694b252ed95d3a877eff272`.

The clean CUDA-86 rebuild produced `llama-server`, `llama-perplexity`, and
`test-moe-cache`; both executable version strings reported `b110ebcfa`. The
packed/full cache tests passed. The run used `MemoryMax=124G`, no swap, load
mode `none`, process THP disabled, no DSpark, split `1,1,1,1`, parallel 1,
batch/ubatch 4096, target-only `n-cpu-moe=30`, 1024 MiB/device dynamic budget,
4096 MiB reserve, decode threshold 8, and `--skip-long`. Both arms retained the
same explicit expert-layer routing and omitted only the token-embedding route.
No 262K stage ran.

The cache-off 8,033-token warmup completed in 274.190 s at 29.297 tok/s. Its
measured repeat prefill completed in 256.865 s at 31.273 tok/s, followed by 16
decode tokens in 9.546 s at 1.676 tok/s. Measured reads and major faults were
zero; first-use values were 9,580,544 bytes and 9 faults. Peak/steady RSS was
106,001,350,656 bytes and peak swap was zero.

The dynamic 8,033-token warmup completed in 1,950.439 s at 4.119 tok/s, within
the 3,600 s limit but only 0.141x control throughput, below the 0.8x gate. The
separated measured request timed out at 3,600 s, so it was cancelled and no
quality, log-probability, or perplexity comparison was run. First-use reads and
major faults were 49,717,248 bytes and 38; measured I/O/fault values are
unavailable. Dynamic peak RSS was 105,815,793,664 bytes; service peak memory was
120.4 GiB, with zero swap and no new OOM or NVIDIA Xid in the run interval.

All four dynamic devices reported capacity 79 and zero authority failures.
Shutdown restored 79/79 bundles per device with zero teardown failures and zero
remaining device authority. Worker peak was 4; prefill replacements were zero;
GPU-row maxima were 64; pin high-water values were 101, 99, 101, and 98. Packed
waves were 4,136/3,453/3,899/3,180 and GPU rows were
253,646/208,870/239,707/192,944. Transaction copy bytes exceeded transaction
bytes on every device (3,829,923,840>2,795,487,232;
3,301,441,536>2,290,868,224; 3,475,505,152>2,619,973,632;
2,741,501,952>2,118,017,024), independently failing the linear-copy gate.
Provider/checksum/restore/authority failure counters were zero.

The gate fails for measured-request timeout, dynamic warmup throughput, missing
measured I/O and quality/PPL results, and superlinear transaction-copy counters.
There was no authority defect. Full token IDs, responses, exact argv,
environments, source/model/executable provenance, timing diagnostics, process
snapshots, teardown records, kernel interval logs, and checksums are retained in
`artifacts/deepseek-v4/qualification-b110ebcfa-stable-a-no-embd/`. No retry or
long-context run was attempted.
