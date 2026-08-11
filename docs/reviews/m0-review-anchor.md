
 $ cd /tmp/expert-v2-review && rg -n "fused_begin|fused_"
 ggml/src/ggml-cpu/ggml-cpu.c ggml/src/ggml-backend-moe-cache.h
 src/llama-context.cpp | head -100

 ... (56 earlier lines, ctrl+o to expand)
 src/llama-context.cpp:576:        resolve(llm_fused_op_dsv4_hc_comb_probe,
 cparams.fused_dsv4_hc_comb);
 src/llama-context.cpp:577:        resolve(llm_fused_op_dsv4_hc_post_probe,
 cparams.fused_dsv4_hc_post);
 src/llama-context.cpp:711:    resolve_fused_ops(mctx.get(), n_seqs);

 Took 0.0s


 Investigating fused cache path specifics


 read /tmp/expert-v2-review/ggml/src/ggml-cpu/ggml-cpu.c:3420-3759


 Evaluating fusion impact with code evidence

 Analyzing custom buffer allocation and GPU synchronization

 Verdict: REJECT

 Reviewed revision 972b21e3f055b7501e622af1ec3692fcfd83df31.

 The design does not have a viable M5 load path, claims a late-allocation hook
 that occurs in the wrong order, and its placement state cannot preserve pinned
 readers during reverse migrations. Its DeepSeek memory target also contradicts
 the model’s actual expert size and the branch’s measured 4-GPU budget.

 HIGH findings

 ### HIGH — M5 pass-2 loading has no live loader or file handles

 Evidence

 - src/llama.cpp:303-352: llama_model_loader ml is a stack object inside
   llama_model_load; it is destroyed when model loading returns.
 - src/llama-model-loader.h:85-91: GGUF files and weights_map are owned by that
   loader.
 - src/llama-model.cpp:1270: the model stores this->ml = &ml, leaving a
   dangling pointer after llama_model_load returns.
 - src/llama-model.cpp:1658-1663: all load_all_data calls complete during model
   loading.
 - src/llama-model-loader.cpp:1413-1626: streaming uses loader-owned files,
   offsets, pinned buffers and events; there is no resumable/deferred-load
   object.
 - src/llama-context.cpp:85-482: context construction receives only a const
   llama_model &; it has no loader or GGUF reader.

 Failure

 The document says pass 2 at first context creation can use retained loader
 handles and weights_map. Actual code destroys both before a context can exist.
 The existing model->ml pointer cannot be used—it dangles.

 Implementing this requires a new model-owned persistent GGUF source/index,
 reopening policy, cancellation/error handling, split-file lifetime rules, and
 synchronization across contexts. It is not an extension of the cited
 load_all_data hook.

 Impact

 M5 cannot load DeepSeek under the stated host limit. The document itself
 correctly says the all-HOST fallback is impossible, so this kills the only
 claimed M5 loading path.

 ──────────────────────────────────────────────────────────────────────────────

 ### HIGH — “Late arena sizing” currently claims VRAM before compute buffers
 are reserved

 Evidence

 - src/llama-context.cpp:653-695: sched_reserve() creates a scheduler and
   immediately calls ggml_backend_sched_set_moe_cache.
 - ggml/src/ggml-backend.cpp:1991-2020: ggml_backend_sched_set_moe_cache
   immediately invokes session_create.
 - src/llama-context.cpp:703-751: only after session creation does context
   setup build and reserve the worst-case prompt/token-generation graphs.
 - ggml/src/ggml-backend.cpp:1652-1698: graph allocation can re-reserve and
   synchronize all backends when actual allocation does not fit.

 Failure

 The proposed mechanism says first session_create occurs when “scheduler exists
 ⇒ reservations done.” In actual code, session creation happens before
 graph_reserve allocates the ubatch-4096 compute buffers. A store that consumes
 “remaining VRAM minus 1 GiB” there can starve graph reservation or force later
 reallocation.

 Repeated sched_reserve() also destroys and recreates the session
 (ggml-backend.cpp:1998-2003), so a session-owned fixed arena would be
 repeatedly freed/reclaimed. A model-owned arena instead cannot infer a single
 context’s final budget, especially with multiple or differently configured
 sequential contexts.

 Impact

 M2’s advertised hook is not real as specified, and M5 cannot guarantee
 KV/compute/DSpark-first placement. A new post-reservation ownership and
 multi-context arbitration design is required.

 ──────────────────────────────────────────────────────────────────────────────

 ### HIGH — The pin scheme cannot preserve old readers through a reverse
 migration

 Evidence

 The proposed record has only pin_host and pin_dev, while the CPU path requires
 host data at the canonical address:

 - ggml/src/ggml-cpu/ggml-cpu.c:2013-2048: every CPU worker derives src0_cur =
   src0->data + expert * nb02 and reads it directly.
 - ggml/src/ggml-cpu/ggml-cpu.c:2075-2093: all workers must finish before the
   provider releases the source token.
 - ggml/src/ggml-cpu/ggml-cpu.c:1638-1658: managed eligibility accepts a host
   weight buffer but provides no per-row pointer to the stock CPU kernel.

 Breaking schedule

 1. Reader R pins generation 10 at canonical HOST offset H.
 2. Upload publishes generation 11 on DEVICE; H is retained for R.
 3. Before R drains, policy requests DEVICE→HOST.
 4. The new generation must either:
     - overwrite H, violating R’s immutable generation-10 pin; or
     - allocate H2 elsewhere, which the stock CPU path cannot address because
       it always computes the natural offset.
 5. A single pin_host count also cannot distinguish old H readers from new H2
    readers for deferred deletion.

 A u64 generation does not prevent this ABA-by-location reuse. Deferred
 deletion needs per-copy objects and generation-qualified pins, plus either
 indirection in the CPU kernel or a rule forbidding return to a tier until its
 old copy drains. The latter contradicts I5 and can stall policy convergence.

 Impact

 Use-after-free, stale/wrong expert bytes, or foreground blocking under
 ordinary promotion/demotion churn.

 ──────────────────────────────────────────────────────────────────────────────

 ### HIGH — The DeepSeek Q8 M5 memory target does not fit the stated envelope

 Evidence

 - docs/backend/CUDA-MOE-CACHE.md:67-71: each of gate/up/down is exactly
   4,456,448 bytes per expert.
 - Therefore one bundle is 13,369,344 bytes, and:
     - one 256-expert layer = 3.188 GiB;
     - 43 routed layers = 137.06 GiB;
     - 30 host layers = 95.63 GiB;
     - 13 fully device-resident layers = 41.44 GiB.
 - docs/backend/CUDA-MOE-CACHE.md:73-87: the measured 4-GPU DSpark
   configuration projected only 53,636 MiB target cache capacity after sidecar
   reservations and allocated 57,671 MiB of pools, with a recommended 3,072 MiB
    reserve.
 - docs/backend/DEEPSEEK-V4-8K-QUALIFICATION-54e73c6b7.md:10-24: even the
   incomplete 8K, no-DSpark run peaked at 106.3 GiB host; no 262K or DSpark
   qualification occurred.

 Recalculation

 To meet the document’s <60 GiB host-expert target, at least:

 137.06 - 60 = 77.06 GiB

 of experts must reside in VRAM, or 19.27 GiB/GPU before staging,
 activation/output rings, verifier scratch, non-expert target weights, compute
 buffers, KV, CUDA overhead, or DSpark.

 The branch’s measured DSpark target-cache capacity is only about 13.1 GiB/GPU,
 roughly 24.7 GiB short in aggregate, and that measurement was not at 262K.
 Increasing from 8K to 262K cannot improve the budget.

 The document’s “~100+ GB” hides a routed total of approximately 147.2 decimal
 GB / 137.1 GiB. Its 1 GiB/device default reserve is also below the branch’s
 measured recommendation of 3 GiB/device.

 Impact

 The stated <60 GiB host target and 262K+ubatch4096+DSpark end state are
 mutually unsupported and, against existing measurements, infeasible. M5 needs
 a measured byte ledger with actual KV types and per-device placement—not a
 coexistence assertion.

 ──────────────────────────────────────────────────────────────────────────────

 MEDIUM findings

 ### MED — “One GPU sync per node” is possible only after a major coordinator
 rewrite, not via the claimed unchanged machinery

 Evidence

 - ggml/src/ggml-cpu/ggml-cpu.c:1698-1930: thread 0 performs classification,
   all wave calls and managed_wave_commit before the first worker barrier.
 - ggml/src/ggml-cpu/ggml-cpu.c:1932-1960: managed collection currently
   completes before any RAM worker mutates output.
 - ggml/src/ggml-cpu/ggml-cpu.c:1997-2070: after the barrier, all threads,
   including thread 0, participate in per-expert chunk work.
 - ggml/src/ggml-cpu/ggml-cpu.c:2075-2105: a second barrier is required before
   thread 0 releases pins/end, followed by another barrier.

 A nonblocking enqueue can be placed before the first barrier, so overlap is
 not impossible. But completion must be moved after CPU work while maintaining
 error semantics and output transactional behavior. The current contract
 explicitly prevents CPU output mutation before managed collection can fail.

 Thus “single event sync” requires redefining failure semantics: after CPU rows
 have modified dst, a GPU failure can no longer preserve the current
 transactional guarantee. It also still requires the existing CPU barriers;
 “one sync” applies only to CUDA, not node synchronization.

 Impact

 M2’s parity and graph-fatal behavior are underspecified. The design must state
 whether partial dst is acceptable after GPU error and provide a concrete
 threadpool/barrier protocol.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — Deleting the fused managed path silently removes a current DeepSeek
 optimization/consumer

 Evidence

 - ggml/src/ggml-cpu/ggml-cpu.c:3468-3545: eligible gate/up MUL_MAT_ID nodes
   are fused when fused_begin exists.
 - ggml/src/ggml-cpu/ggml-cpu.c:3698-3720: inventory-managed tensors
   specifically require managed_fused_begin; missing it turns the managed
   operation into a graph failure when fusion is entered.
 - src/llama-context.cpp:255-264: multiple fused paths, including DeepSeek V4
   fusion, default enabled.
 - src/llama-context.cpp:505-577: fusion is actively probed during reserve.

 The document says fused_begin is deleted and assumes the coordinator is the
 sole consumer. It does not specify clearing every provider callback
 atomically, disabling the CPU MoE fusion probe, or preserving
 managed_fused_begin. Leaving stale eligibility/callback combinations can
 graph-fail; disabling it can invalidate M5 throughput comparisons.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — Generic backend APIs remain semantically unsafe despite a
 structurally valid pointer

 Evidence

 - ggml/src/ggml-backend.cpp:304-313, 321-352, 361-391: tensor set/get APIs
   assert tensor->data and pass tensor->data + offset to the buffer callbacks.
 - ggml/src/ggml-backend.cpp:65-72: custom buffer allocation size must report
   at least full ggml_nbytes(tensor).
 - src/llama-model.cpp:1560-1597: model allocation allocates whole buft
   contexts and marks them as weight buffers.
 - src/llama-model-loader.cpp:1496-1508: host buffers are read directly through
   cur->data.
 - src/llama-model-loader.cpp:1576-1579: validation traverses the whole logical
   tensor.

 A reserved sparse virtual range can satisfy allocation structurally, but
 generic tensor get/set, validation, save, quantization, or copies still
 traverse poisoned/device-only slices. The document lists some as “out of
 scope” but does not define buffer callbacks that reject partial ranges or
 materialize data from GGUF/device. Reporting the buft as host tells CPU and
 scheduler code that ordinary host access is supported.

 This is not primarily a graph allocator problem—the scheduler has a
 managed-MoE exception at ggml-backend.cpp:978-993 and 1141-1176. It is a
 public buffer-contract violation outside that special case.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — Scheduler compatibility depends on inventory registration, not
 merely “host-flavored buft”

 Evidence

 - ggml/src/ggml-backend.cpp:978-993: managed recognition is an inventory
   lookup by tensor->data.
 - ggml/src/ggml-backend.cpp:1162-1177: only recognized inventory tensors are
   forced onto CPU and protected from generic copying.
 - src/llama-model.cpp:1667-1775: inventory registration currently occurs only
   after every load_all_data call.
 - ggml/src/ggml-backend.cpp:1509-1527: unrecognized incompatible inputs are
   duplicated and copied through the generic scheduler.

 Any PENDING_LOAD, registration failure, unsupported architecture, sidecar
 scale tensor, or graph built before registration loses the protection and may
 copy a full sparse tensor. The design says registration “folds into” loading
 but does not define the required ordering or a hard failure when registration
 is incomplete.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — Qualification gates are circular or gameable

 - G-RSS: “≤ budget ledger +2%” passes if allocations are omitted from the
   ledger; M5 separately limits only the “expert path,” not total host RSS.
 - G-STALL: migration can be configured to zero during decode, so “while
   migration active” can mean between-token work and fail to test I5. “Forced
   heavy migration” has no minimum committed bytes/token.
 - G-PARITY: “3 seeds” adds nothing to greedy decode. M1 alternates between
   token parity and “bitwise logits,” which are materially different gates.
 - Throughput: “≥ stock” and “≥ V1” do not pin prompt, context occupancy, CPU
   affinity, cache warmth, CUDA clocks, or confidence interval.
 - M5 coexistence: no per-device byte ceilings or minimum remaining arena
   capacity are specified, so a tiny/zero store arena could satisfy “KV + store
   coexist.”
 - Recovery count zero: detects observed recovery, not silent wrong reads
   during the accepted unverified window.

 LOW findings

 ### LOW — “Unverified is readable” is incompatible with the strongest
 parity/correctness language

 The design intentionally allows corrupted destination bytes to affect outputs
 before verification. Rollback can repair future generations but cannot retract
 emitted logits/tokens. A zero-failure qualification run does not prove the
 optimistic window safe; fault injection should assert that no corrupted
 generation is consumed, or the design must explicitly downgrade correctness to
 detection-after-use.

 ### LOW — Host decommit terminology obscures retained virtual-memory
 constraints

 The design deletes loader-memory MADV_DONTNEED but reintroduces arena
 MADV_FREE. Because CPU access requires canonical natural offsets, the full
 logical tensor address range must remain reserved and stable for model
 lifetime. It is sparse physical ownership, not a compact “host slab sized to
 host bundles.” Address-space reservation, alignment, huge-page behavior, and
 MADV_FREE contents-before-repopulation need explicit invariants.

 Required redesign before reconsideration

 1. Make deferred GGUF loading model-owned, with durable split-file indexes and
    handles; remove the dangling model->ml.
 2. Move store sizing after successful KV, worst-case graph, DSpark, and
    CUDA-overhead reservation, with defined multi-context ownership.
 3. Replace tier counters with generation/copy-owned pin objects, or forbid
    tier reuse until old generations drain and acknowledge the resulting
    stalls.
 4. Produce an actual 4×3090 byte ledger for Q8: target non-experts, 262K KV by
    type, ubatch-4096 compute buffers, DSpark, staging/verifier/activation
    rings, CUDA reserve, and resulting expert capacity.
 5. Specify scheduler registration ordering and hard-fail every generic access
    to partially resident expert tensors.
 6. Define the post-overlap GPU-error contract and rework or explicitly disable
    all fused managed consumers.

 Review method: read-only source inspection at the exact commit; no repository
 modifications and no runtime/model execution.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m0-review-anchor
↑113k ↓6.8k R873k CH95.3% $1.204 (sub) 38.3%/272k (auto)       gpt-5.6-sol • low
