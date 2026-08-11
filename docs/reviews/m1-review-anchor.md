 replacing or substantially redesigning them. This meets the requested HIGH
 bar.

 ──────────────────────────────────────────────────────────────────────────────

 ### HIGH — Generic store-tensor copies bypass the residency callback

 Evidence:

 - ggml/src/ggml-backend.cpp:538-548
 - ggml/src/ggml-expert-store-v2.cpp:47-81

 For a direct ggml_backend_tensor_get(expert, ...), the path is correct:

 1. ggml_backend_tensor_get() selects tensor->buffer.
 2. It calls buf->iface.get_tensor.
 3. arena_get() calls require_tensor_range().
 4. Nonresident pages cause GGML_ABORT.

 But generic tensor copy does something different:

 ```cpp
   if (ggml_backend_buffer_is_host(src_buf)) {
       ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
   }
 ```

 Because the store reports is_host == true, the source’s get_tensor callback is
 never called. The generic layer passes the raw store pointer directly to the
 destination callback.

 The current implementation maps nonresident ranges PROT_NONE, so this usually
 ends in an unstructured SIGSEGV rather than silent poison. Nevertheless, it
 bypasses the promised placement-table diagnostic and means correctness depends
 on OS protection rather than the buffer contract. It also conflicts with the
 design’s production MADV_FREE model; under that model the same path could copy
 discarded/zero data silently.

 The committed test exercises ggml_backend_tensor_get(), not
 ggml_backend_tensor_copy().

 Impact: generic backend transfers and future M2 device uploads can bypass
 authoritative-copy selection and copy inaccessible or stale weights.

 ──────────────────────────────────────────────────────────────────────────────

 ### HIGH — Residency accounting becomes false after the first residency change

 Evidence: ggml/src/ggml-expert-store-v2.cpp:115-122

 ggml_expert_store_set_resident() changes page protection, drops pages, and
 updates the bitmap, but never changes g_arena_populated.

 Consequently:

 - Demotion leaves arena_populated_bytes reporting the full logical allocation.
 - Promotion does not restore any decremented value because none was
   decremented.
 - arena_free() always subtracts the full logical size, independent of actual
   residency.

 The reported ledger passes only because M1 never demotes real model pages. The
 synthetic hole test does not inspect the ledger after the transition.

 Impact: M2 host-capacity admission, RSS reconciliation, and leak accounting
 cannot rely on this ledger. A memory-pressure policy using it will make
 incorrect placement decisions.

 ──────────────────────────────────────────────────────────────────────────────

 ### HIGH — Demotion syscall failure can leave discarded bytes marked resident

 Evidence: ggml/src/ggml-expert-store-v2.cpp:115-122

 The nonresident transition performs:

 ```cpp
   if (madvise(..., MADV_DONTNEED) || mprotect(..., PROT_NONE)) return 0;
 ```

 If madvise() succeeds but mprotect() fails:

 - the pages may already have been discarded/zero-filled;
 - the function returns failure before clearing the residency bitmap;
 - callbacks continue to consider the range resident and allow reads.

 This is not fail-closed. The transition needs rollback or must mark the range
 inaccessible/nonresident before exposing failure.

 Related allocation weaknesses at :86-101:

 - size + page - 1 can overflow before rounding;
 - if allocation of expert_arena or its bitmap throws after mmap, the mapping
   leaks;
 - mprotect() failure for audit pages is ignored.

 Impact: under syscall/resource failure, corrupted zero weights may be read as
 valid.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — Registration is a process-global counter fence, not a model/session
 invariant

 Evidence:

 - ggml/src/ggml-expert-store-v2.cpp:124-127
 - src/llama-model.cpp:1052
 - src/llama-model.cpp:1765-1767
 - src/llama-model.cpp:1809-1811

 The load path does hard-fail a count mismatch before returning the model, so
 the single-model qualified case is real rather than merely advisory.

 However, all counters and g_registration_closed are process-global.
 Constructing another opted-in model calls registration_reset() and destroys
 the first model’s fence state. Counts are not associated with a model, tensor
 identity, inventory entry, or session.

 Moreover, equality of “three initialized tensors” and “three registrations”
 does not prove that the same tensors were registered. A duplicate registration
 plus an omitted tensor can satisfy the count.

 Impact: concurrent/sequential overlapping model construction can invalidate
 the guarantee, and session creation itself does not validate tensor identity
 as required by §2.4.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — PROT_NONE audit protects only unreachable tail padding

 Evidence:

 - ggml/src/ggml-expert-store-v2.cpp:86-101
 - docs/M1-RESULTS.md:25-26
 - artifacts/m1-audit/generation.log

 The audit protects pages after the logical arena allocation. Those pages are
 never valid tensor addresses. It can catch an overrun or whole-buffer
 operation using the rounded buffer size, but it cannot detect:

 - an unpinned read of a device-resident expert;
 - a full scan inside a routed tensor;
 - generic copy bypass inside logical tensor bounds;
 - stale-generation reads.

 The report now acknowledges this limitation, but calling it a
 partial-residency audit overstates what was tested. The synthetic hole test
 only validates the explicit get_tensor callback.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — The +289.8% timing deviation is not diagnosed by the evidence

 Evidence:

 - src/llama-model-loader.cpp:1588-1602
 - artifacts/m1-rss/on-off.json
 - docs/M1-RESULTS.md:29

 The implementation reads each complete routed tensor first, then creates up to
 eight fresh std::async workers per tensor. Workers hash interleaved expert
 slices and repeatedly enter the shared source mutex to extend bundle records.

 The evidence contains no timing around:

 - file read;
 - page faults;
 - source-index insertion;
 - XXH3 update;
 - thread creation/join;
 - validation.

 Therefore, the claim that “mandatory XXH3 dominates and cannot meet 10%
 without weakening §3.5” is unsupported. XXH3 over 3.72 GiB should be
 memory-bandwidth-scale, not nine seconds on this hardware. Likely contributors
 include:

 - repeatedly constructing/joining worker pools per routed tensor;
 - eight strided readers competing for memory;
 - cold-page or production-load interference;
 - hashing as a separate pass after the loader write;
 - serialization and allocation in add_part().

 This is fixable without weakening §3.5: use a persistent bounded worker pool,
 collect/index metadata separately, hash directly while bytes are streamed or
 validated, and profile per phase. Bundle hashes still cover identical bytes.

 At 150 GiB, the measured rate implies several minutes of avoidable load time
 and must not be accepted as intrinsic integrity cost.

 ──────────────────────────────────────────────────────────────────────────────

 ### LOW — Opt-in OFF is not behavior-identical on the sampling hot path

 Evidence: common/sampling.cpp:574-666

 Every sampled token now calls common_sampler_trace_token(), which performs
 getenv("LLAMA_TOKEN_TRACE") even when Expert Store V2 is off. Token values
 remain unchanged, but the binary is not hot-path behavior-identical to the
 baseline.

 This instrumentation should be compile-time gated, cached once, or removed
 from the production sampling path.

 ──────────────────────────────────────────────────────────────────────────────

 GGUF source assessment

 The source implementation is the strongest part of M1:

 - Model-owned duplicated FDs survive loader destruction and path replacement.
 - Per-part file index and absolute GGUF offsets are bounds-checked.
 - Recovery concatenates every recorded part and verifies a bundle-wide XXH3.
 - The fixture tamper test captures identity before modifying the same inode,
   then verifies a fresh pread; it is not tautological.
 - Multiple split FDs are represented correctly, although the committed tests
   exercise only one file.

 The source is destroyed with the model (src/llama-model.cpp:1021-1025). A
 context surviving model destruction would lose the source, but using a context
 after freeing its model is already outside normal model/context lifetime
 requirements; no additional independent context ownership exists here.

 One discrepancy: retained per-bundle streaming XXH3_state_t objects are
 unnecessary after all three parts have been captured and account for the
 reported 589,824 bytes.

 Gate spot-checks

 Commands/checks performed:

 - Re-ran remotely:
     - ./build-m1/bin/test-expert-store-v2
     - ./build-m1/bin/test-moe-expert-store
     - Both passed.
 - Byte-compared all three ON/OFF token files: all three are identical.
 - Checked RSS ledger arithmetic:
     - OFF max: 4,917,544 KiB
     - ON max: 4,938,516 KiB
     - Delta: 20,972 KiB, 0.426%, matching the report.
 - Reviewed fixture-tamper mechanism and audit log.

 CUDA/device migration was not runnable on the qualification host, and no real
 migration implementation exists in this milestone.

 Required amendment direction

 Before M2:

 1. Integrate per-copy objects into actual bundle registration, pin/read,
    tensor access, and residency transitions.
 2. Return a generation-qualified pointer/slot from pin and validate it when
    forming the read plan.
 3. Add prepared-copy/ticket/publish/deferred-delete mechanics; never publish
    nullptr device locations.
 4. Close the generic host-source copy bypass.
 5. Make residency transitions and the populated-byte ledger
    atomic/fail-closed.
 6. Replace process-global registration counts with model-scoped tensor
    identity validation.
 7. Profile and eliminate the hashing overhead rather than waiving it.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m1-review-anchor
↑81k ↓7.0k R620k CH95.3% $0.926 (sub) 21.9%/272k (auto)        gpt-5.6-sol • low
