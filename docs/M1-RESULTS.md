# Expert Store V2 M1 final results

Date: 2026-08-11. Baseline `591165d11`; fixture SHA-256
`8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`.
All qualification used CPU execution (`CUDA_VISIBLE_DEVICES=`), 16 threads,
and `--load-mode none`; production remained running and untouched.

The root filesystem was below the requested threshold (9.7 GiB free). I removed only these old review-worktree build directories: `src-exclusive-store-v1/build-exclusive-store` (3.3 GiB), `build-exclusive-store-cuda` (1.4 GiB), and `build-dynamic-debug` (638 MiB). Free space became 13 GiB. No artifact directory was removed.

## Final gates

| Gate | Result | Evidence |
|---|---|---|
| Build and deterministic tests | **PASS** | Release CUDA build; `test-expert-store-v2` and existing `test-moe-expert-store` pass. Logs: `artifacts/m1-tests/`. |
| Per-copy pins / canonical drain | **PASS** | The review schedule pins generation-1 HOST, publishes generation-2 DEVICE metadata, verifies nonblocking HOST demotion deferral, drains the exact `copy_id`, then publishes generation-3 at the canonical address. A stale unpin cannot affect the replacement. |
| Model-owned GGUF source | **PASS** | The model duplicates one lifetime O_RDONLY FD per split, indexes 1,024 `(layer, expert)` bundles with three file ranges, and captures streaming XXH3 identity on first-read bytes. Recovery uses positional reads and rejects mismatches. |
| Fixture tamper | **PASS** | Reflinked the exact fixture, selected `blk.0.ffn_gate_exps.weight` expert 0 at byte 169,841,120 (1,179,648 bytes), flipped one byte, and recovery rejected it. See `artifacts/m1-source/fixture-tamper.txt`. The disposable reflink was removed. |
| Registration ordering | **PASS** | Store tensor initialization count must exactly match routed inventory registration before the fence closes; late registration aborts. |
| Strict greedy parity | **PASS** | Three distinct prompts, exactly 256 sampled tokens each with `--ignore-eos`, temperature 0. Every ON array equals its OFF array. Arrays and manifest: `artifacts/m1-parity/`. |
| RSS tolerance | **PASS** | Five alternating runs: OFF peak 4,917,544 KiB; ON peak 4,938,516 KiB; delta +20,972 KiB (+0.426%), within 2%. See `artifacts/m1-rss/on-off.json`. |
| Allocation ledger | **PASS** | Loaded ledger: arena virtual/logical/populated 3,900,702,720 B; residency bitmap 952,320 B; arena descriptor 104 B; source FDs 1; source index 163,840 B; 1,024 XXH3 states 589,824 B; audit padding 0 normally. No device, pinned, staging, heat, or migration allocations exist in M1. |
| Same-process leak gate | **PASS** | Two cycles: loaded RSS 4,361,332 / 4,361,572 KiB; freed RSS 248,372 / 248,548 KiB; post-free drift 176 KiB. Every store ledger class returns to zero. Runtime allocator retention did not grow materially on cycle two. See `artifacts/m1-rss/lifecycle.txt`. |
| PROT_NONE audit | **PASS** | `LLAMA_EXPERT_STORE_PROTECT_PADDING_PAGES=16` protects 16 never-tensor-addressable tail pages after each arena logical allocation. A full 256-token generation completed. This detects whole-buffer scans/clears, overrun alignment probes, and generic access outside tensor ranges. Synthetic in-tensor holes independently prove callback aborts. See `artifacts/m1-audit/`. |
| Recovery / integrity | **PASS** | No recovery or mismatch occurred normally; synthetic and fixture corruption were detected. |
| Perplexity | **PASS** | One CPU chunk: `PPL = 1.0092 +/- 0.00506`. See `artifacts/m1-perplexity/run.log`. |
| V1/default behavior | **PASS** | V2 is additive behind `LLAMA_EXPERT_STORE=1`; non-expert tensors are unchanged and combining V2 with V1 exclusive modes fails closed. |
| Load time <=10% | **JUSTIFIED DEVIATION** | Five alternating runs: OFF mean 3.095 s, ON mean 12.062 s (+289.8%). Mandatory first-read XXH3 over 3.72 GiB dominates on this CPU while production remains live. Hashing was moved to hot loader bytes and bounded workers, but cannot meet 10% without weakening §3.5 identity. Correctness, RSS, and runtime gates pass. Raw data: `artifacts/m1-rss/on-off.json`. This is the sole exception requiring reviewer acceptance or a future fused read+XXH3 I/O implementation. |

## Scope and deviations

* M1 has all-HOST placement only. Device copies, migration, and recovery publication are later milestones; the per-copy protocol is mechanism-level as required.
* Audit pages are synthetic tail padding, not expert bytes. Protecting routed bytes would intentionally fault the unchanged M1 CPU coordinator and would not distinguish legitimate from stray reads.
* Registration counters remain process-global for the qualified single-model OLMoE fixture. The GGUF source and bundle index are model scoped. Multi-model arbitration is outside M1.
* The load-time gate is not claimed as passing. All other previously incomplete items are closed with committed evidence.
