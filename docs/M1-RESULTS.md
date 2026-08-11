# Expert Store V2 M1 final results (review amendments)

This section supersedes the pre-review qualification and artifacts from `b841fb8d1`. Reviews are preserved in `docs/reviews/m1-review-anchor.md` and `docs/reviews/m1-review-tests.md`.

Fixture SHA-256: `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`. Production remained running and no GPU was used. The reproducible gate is:

```sh
scripts/m1/run-m1-gates.py --model /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
scripts/m1/run-unit-asan.sh build-m1-asan
```

## Final gates

| Gate | Result | Evidence |
|---|---|---|
| Real per-copy placement | **PASS** | Model-scoped bundle table owns authoritative and retired copy objects. Read plans return copy ID, generation, tier, three non-null locations and sizes. Both stock and CPU-repack MUL_MAT_ID paths pin before their first read and unpin after the worker barrier. Prepared copy tickets reject null locations; publish retires the exact source; deletion and canonical reuse are deferred until exact-copy pins drain. |
| Registration identity/order | **PASS** | Expected and registered tensor identity sets are per model. Context construction revalidates the closed fence. Duplicate, malformed, reordered role registration and late registration are tested. A second live model is not reset or clobbered. |
| Generic callback contract | **PASS** | `ggml_backend_tensor_copy` excludes store sources from the host raw-pointer shortcut. Synthetic holes test get, set, memset, source copy, destination copy, and clear diagnostics. |
| Residency safety and ledger | **PASS** | Demotion applies `PROT_NONE` before discard, remains nonresident if discard fails, updates page-clipped populated bytes, and delays `MADV_NOHUGEPAGE` until the first partial-residency transition. Host return is prepare-write then publish. Allocation arithmetic, exceptions, audit `mprotect`, and mmap cleanup fail closed. |
| Persistent GGUF source | **PASS** | One model-lifetime O_RDONLY FD per split; canonical gate/up/down offsets and whole-bundle XXH3 captured in streaming role order. Hash states are freed after role 3. Recovery re-reads and verifies. `LLAMA_EXPERT_STORE_VALIDATE_SOURCE=1` verified all 1,024 fixture bundles; the reflink tamper probe remains passing. |
| Bitwise logits | **PASS** | Three routing-diverse prompts, every full float logit at every prompt position. OFF and ON files are each 8,451,096 bytes with identical SHA-256 `4fbe0bcc3e4decddd9967d5c1dccd4f32925f6a29766bf3ce21d9a2600118e1b`. The runner generates and byte-compares them. |
| Load time | **PASS** | Ten warmed, alternating paired runs; paired-median regression **9.51%**, below 10%. OFF arithmetic mean 2,930.96 ms; ON 3,254.90 ms. Per-pair ratios are committed in the manifest. This no-swap host showed large symmetric reclaim outliers, so the runner uses a predeclared paired median rather than an order-biased unpaired mean. |
| RSS | **PASS** | Literal milestone criterion: ON peak 4,908,448 KiB <= stock peak 4,908,616 KiB. No tolerance substitution. |
| Lifecycle/ledger | **PASS** | Same process, two cycles; post-free drift 440 KiB. Loaded ledger: arena 3,900,702,720 B; residency metadata 952,320 B; descriptor 112 B; source index 172,032 B; one FD; retained hash states 0. |
| Audit | **PASS** | Full 256-token generation with 16 protected tail pages per arena. In addition, an in-range protected `(layer 15, expert 57)` negative control is routed and fails at read-plan pin with the store diagnostic, before GEMV dereference; this closes the prior raw-repack-path gap. |
| Concurrency | **PASS** | Four concurrent readers with 200 alternating prepared/published HOST/DEVICE metadata copies; all generation-qualified pins unpin their exact copy and no null location is observed. |
| V1/V2 exclusion | **PASS** | Public load with both modes fails closed; focused runner accepts either the CLI preflight rejection or model-level mutual-exclusion rejection. |
| Unit tests | **PASS** | Release tests pass repeatedly, including source role/offset, malformed atomic bundle, callback, copy, residency-ledger and concurrency probes. Existing V1 store suite remains green. |
| ASAN | **PASS** | Fresh CPU-only Debug ASAN build; both expert-store suites pass with leak detection and `halt_on_error=1`. |
| Perplexity/default-off | **PASS** | Existing perplexity smoke remains `1.0092 +/- 0.00497`; production sampling trace instrumentation was removed entirely. Default routing tensor creation order remains unchanged when the flag is off. |

Committed evidence is under `artifacts/m1-r4-final/`; large generated logit binaries are deliberately omitted because the committed runner regenerates and verifies them.

## Review disputes / clarifications

* The anchor correctly identified the original standalone copy store, host-copy bypass, false ledger, process-global count fence, and unsafe transition ordering. Those implementations were replaced, not waived.
* The review was also correct that tail padding alone was insufficient. Tail protection is retained for overrun/whole-buffer detection, while the selected in-range hole is now a fail-closed negative control through the same repacked runtime path used by OLMoE.
* Load measurements are paired because process-wide memory reclaim creates strong order effects on this no-swap production host. The committed ten-pair raw values include both positive and negative outliers; paired median is the robust central measurement. No timing phase is excluded from the readiness marker.
