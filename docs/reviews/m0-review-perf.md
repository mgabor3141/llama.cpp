 or 0.252 ms per expert row, assuming ideal aggregate bandwidth.

 At an 80–87% hit rate, expected CPU rows/layer are only 0.78–1.2, hence:

 - 87% hit: 0.78 × 0.252 = 0.197 ms
 - 80% hit: 1.2 × 0.252 = 0.302 ms

 That 0.20–0.30 ms is the entire overlap window per node. Within it thread 0
 must:

 1. begin/snapshot/pin;
 2. classify and partition six rows;
 3. pack pointers/slots;
 4. submit pageable/pinned activation transfer;
 5. launch quantization/GEMV/gather work;
 6. publish CPU work;
 7. wait for the CPU barrier;
 8. synchronize the CUDA event;
 9. scatter results;
 10. unpin.

 A plausible decode GPU path of 75–150 µs can be worthwhile, but 43 independent
 node submissions imply roughly:

 - 43 × 75 µs = 3.2 ms/token
 - 43 × 150 µs = 6.5 ms/token

 before result scatter and planning. The crossover is approximately:

 dispatch fixed cost / 0.252 ms per avoided CPU row

 Thus:

 - 100 µs dispatch breaks even at 0.40 row;
 - 200 µs breaks even at 0.79 row;
 - 300 µs breaks even at 1.19 rows.

 The design has no measured enqueue/event/scatter latency and no rule allowing
 a host-readable resident expert to remain on CPU below crossover. Worse,
 DEVICE_ONLY placement makes dispatch mandatory even when a six-row node is
 slower on GPU.

 Required amendment: provide measured p50/p99 timings for plan, first enqueue,
 kernels, D2H, event wait, and scatter for 1, 5–6, 32, and 64 rows. Add
 dual-readable placement or a decode admission rule based on measured node
 cost, not only byte placement.

 ──────────────────────────────────────────────────────────────────────────────

 ### 3. M5 throughput is not projected from the actual achievable coverage

 Evidence: design :65-85, 455-467, 769-777

 The CPU-only routed-expert model gives:

 6 × 43 × 13.4 MiB = 3.38 GiB/token

 52 GB/s / 3.38 GiB ≈ 15.0 tok/s

 matching the known 15–16 tok/s ceiling.

 With device-row hit fraction h, the ideal residual CPU time is:

 Tcpu = 64.5 ms × (1-h)

 Examples:

 ┌──────────┬───────────────────┬───────────────────────────┐
 │ Hit rate │ Residual CPU time │ Ideal expert-only ceiling │
 ├──────────┼───────────────────┼───────────────────────────┤
 │ 50%      │ 32.3 ms           │ 31 tok/s                  │
 ├──────────┼───────────────────┼───────────────────────────┤
 │ 70%      │ 19.4 ms           │ 52 tok/s                  │
 ├──────────┼───────────────────┼───────────────────────────┤
 │ 80%      │ 12.9 ms           │ 78 tok/s                  │
 ├──────────┼───────────────────┼───────────────────────────┤
 │ 87%      │ 8.4 ms            │ 119 tok/s                 │
 └──────────┴───────────────────┴───────────────────────────┘

 Those are not end-to-end projections: they exclude 43-node dispatch, dense
 layers, routing, graph transitions, synchronization, NUMA loss, and DSpark.
 The empirical 80–87% hit result came from a duplicate 8 GiB cache and cannot
 simply be applied to an unspecified unified-store slot allocation after
 262K/DSpark reservations.

 A 1.5× improvement over 15.5 tok/s means at least 23.25 tok/s, or no more than
 43 ms/token. Pure bandwidth arithmetic only requires roughly 34% avoided
 expert traffic, but fixed per-node overhead may consume much of the 21.5 ms
 saving.

 Conclusion: the M5 win is not demonstrated, but the supplied evidence is
 insufficient to conclude it is necessarily below 1.5×. The document must
 publish a conservative end-to-end projection using the real VRAM ledger and
 measured node overhead.

 ──────────────────────────────────────────────────────────────────────────────

 ### 4. The design explicitly performs two-stage result placement and may also
 stage activations twice

 Evidence: design :411-444, 568-588

 Results follow:

 device output buffer → pinned host bounce buffer → dst rows

 That is necessarily:

 1. D2H into bounce;
 2. CPU scatter/memcpy into dst.

 For one decode token, an illustrative six-row, 2048-float output is:

 6 × 2048 × 4 = 48 KiB/node

 43 × 48 KiB ≈ 2.0 MiB/token

 per MUL_MAT_ID pass; gate/up/down topology may make the effective volume
 higher. The copies are small enough to be latency-, cache-, and
 barrier-sensitive rather than bandwidth-free.

 Activation handling is underspecified. src1 is ordinary CPU graph memory,
 while true asynchronous H2D requires pinned host memory. “Quantize/copy
 activations into a device activation buffer” therefore implies either:

 - pageable host → CUDA internal pinned staging → device; or
 - explicit host quantized/pinned bounce → device.

 Either is a second host-side copy unless the producer writes directly into
 pinned storage. The fixed ring description only names device activation and
 host output buffers, not a pinned activation source.

 Required amendment: draw exact buffer ownership and copy paths. Benchmark
 direct pageable H2D versus explicit pinned activation bounce. Consider writing
 D2H directly into final contiguous destinations or doing device-side
 composition before one compact D2H.

 ──────────────────────────────────────────────────────────────────────────────

 MEDIUM findings

 ### 5. The migration limiter cannot protect PCIe/copy-engine latency as
 specified

 Evidence: design :367-393, 447-454

 The token bucket limits average bytes/s, but W=4 permits bursts of:

 - MXFP4: 4 × 4.25 = 17 MiB/device
 - Q8: 4 × 13.4 = 53.6 MiB/device

 Low-priority CUDA streams do not preempt an already-issued DMA. Setting the
 rate to zero after session_enter cannot cancel copies already occupying a PCIe
 link or copy engine.

 On a 1950X, four GPUs may share CPU-root/fabric bandwidth and cross
 NUMA/Infinity-Fabric paths. Independent per-device buckets can all refill
 between tokens and issue simultaneously. With the known 1.5 ms exchange cost,
 four coincident exchanges can inject millisecond-scale foreground stalls even
 though each device satisfies its own budget.

 Failure modes include:

 - all four devices bursting immediately between tokens;
 - migration D2H contending with foreground result D2H;
 - migration H2D contending with activation H2D;
 - CPU hashing/memcpy traffic reducing the assumed 52 GB/s available to CPU
   experts;
 - session activity becoming visible only after a non-preemptible transfer
   starts.

 Required amendment: global root-complex/NUMA-aware admission, W=1 while decode
 is enabled, no new migration within a guard interval before expected
 next-token work, and p99 tests with synchronized four-GPU migration bursts.
 Average token buckets alone are insufficient.

 ──────────────────────────────────────────────────────────────────────────────

 ### 6. No NUMA placement mechanism preserves the 52 GB/s CPU model

 Evidence: design :374-378, 397-434, 559-567, 804-808

 The 1950X is a two-die NUMA system. The design says only “pageable anonymous
 mmap” and “chunked self-scheduling.” First-touch allocation can place most
 slab pages on the loader/context thread’s node, while self-scheduling may let
 workers on the other die consume remote expert rows.

 Consequences:

 - remote memory lowers bandwidth and adds fabric traffic;
 - a single global task queue destroys slab locality;
 - pinned staging allocation may attach to the wrong NUMA node for its GPU;
 - migration memcpy/hash threads can contend with foreground workers on the
   same node.

 If effective bandwidth falls from 52 to 35 GB/s, the baseline expert time
 becomes:

 3.38 GiB / 35 GB/s = 96.6 ms/token

 and an 80% cold tail becomes 19.3 ms, not 12.9 ms.

 Required amendment: bind each GPU, staging ring, migration/verifier thread,
 host slab pages, and CPU worker partition to its PCIe-local NUMA node. Use
 first-touch/interleave policy deliberately and steal work only after local
 queues drain. Report local/remote bytes and bandwidth under mixed execution.

 ──────────────────────────────────────────────────────────────────────────────

 ### 7. Phase tagging does not itself solve speculative-verify latency or
 hot-expert starvation

 Evidence: design :468-481, 603-629, 730-737

 For a 5–6 token verify graph there are 30–36 routed rows per layer. This
 improves GPU amortization, but cold CPU traffic scales directly:

 At 80% hits:

 6 tokens × 6 experts × 20% × 13.4 MiB = 96.5 MiB/layer

 96.5 MiB / 52 GB/s = 1.95 ms/layer

 Across 43 layers, the expert-bandwidth floor is about 84 ms per verify graph,
 before GPU/event/scatter overhead. This can still be attractive when all six
 speculative tokens are accepted, but poor acceptance turns it into latency
 amplification.

 The phase tag merely labels counters and policy input. The actual
 delayed-admission threshold, decay, and interaction between decode and
 spec-verify heat are unspecified. Repeated short verifies can either:

 - flood admission with speculative-only experts; or
 - fail delayed admission and starve experts that are genuinely hot but appear
   mainly in verify batches.

 Migration being disabled during graph execution further delays convergence
 when verify graphs dominate runtime.

 Required amendment: define separate demand signals for accepted decode,
 rejected speculative tokens, and verify frequency. Weight heat by acceptance
 or committed-token utility, and bound promotion delay in committed tokens.
 Qualify acceptance lengths 0/1/3/6, not only phase-classification correctness.

 ──────────────────────────────────────────────────────────────────────────────

 ### 8. The private store stream complicates graph/stream ordering and forfeits
 CUDA-graph amortization

 Evidence: design :445-454; CUDA backend
 ggml/src/ggml-cuda/ggml-cuda.cu:1898-1977, 2528-2550

 The CUDA backend explicitly disables graph capture for MUL_MAT_ID cases
 requiring stream synchronization. V2 places mixed MUL_MAT_ID on a CPU backend
 and uses a private store stream, so its work cannot be captured with the
 surrounding CUDA graph. Each routed layer therefore pays normal launch and
 event overhead.

 The document says this avoids ordering entanglement, but dependencies still
 exist between scheduler transfers, preceding GPU-produced activations, the CPU
 coordinator, and following CUDA nodes. A private stream requires explicit
 event edges; ownership alone does not establish them.

 Required amendment: specify all producer/store/consumer stream dependencies
 and show a trace proving no whole-backend synchronization. Evaluate a
 persistent or graph-captured packed decode kernel before accepting 43
 independent submissions/token.

 ──────────────────────────────────────────────────────────────────────────────

 LOW findings

 ### 9. Device-side xxh3 is preferable, but verifying every migration can still
 perturb decode

 Evidence: design :265-278, 348-360, 798-801

 For a 13.4 MiB Q8 bundle:

 - CPU xxh3 at an optimistic 20 GB/s:
   13.4 MiB / 20 GB/s ≈ 0.67 ms
 - At 10 GB/s on Zen 1:
   ≈1.34 ms
 - It also consumes 13.4 MiB of host bandwidth that otherwise serves CPU
   experts.

 A GPU hash at even 200 GB/s reads the bundle in:

 13.4 MiB / 200 GB/s ≈ 0.067 ms

 plus launch/atomic overhead. For a 4.25 MiB MXFP4 bundle it is about 0.021 ms.
 GPU verification is therefore much cheaper in elapsed time and avoids host
 traffic, but low stream priority does not prevent memory-bandwidth/SM
 interference after launch.

 CPU verification is appropriate for D2H destinations already entering host
 memory; copying a device bundle back merely to hash it would be wrong. For
 H2D, hash the pinned source while staged and optionally sample device-side
 verification rather than hashing every device copy during foreground decode.

 Required amendment: batch hashes only outside active decode/verify windows,
 cap verifier duty cycle globally, and compare CPU-source-hash, GPU-full-hash,
 and sampled verification under G-STALL.

 ──────────────────────────────────────────────────────────────────────────────

 Required design gates before M5

 1. Real 262K + ubatch-4096 + DSpark per-device VRAM ledger.
 2. Measured decode crossover for 0–6 GPU rows per node.
 3. Copy-path diagram and bytes copied per node.
 4. NUMA/GPU locality policy and counters.
 5. Four-GPU synchronized migration-contention test.
 6. DSpark acceptance-length matrix with committed-token throughput.
 7. Conservative M5 throughput projection including all measured fixed costs.

 Bottom line: a >1.5× M5 decode gain remains plausible, but this document does
 not currently prove it. Its central 20 GiB/device assumption is incompatible
 with the stated memory reservations, so the projected coverage and resulting
 throughput argument must be recomputed before implementation proceeds.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m0-review-perf
↑68k ↓6.1k R246k CH94.5% $0.644 (sub) 21.8%/272k (auto)        gpt-5.6-sol • low
