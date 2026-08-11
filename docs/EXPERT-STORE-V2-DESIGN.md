# Expert Store V2: Unified RAM/VRAM Routed-Expert Memory (M0 Design, r3)

Status: M0 design r3 — r2 amended per the b6eb4dc87 re-review (AMEND, three
findings: DSpark-first ordering enforcement §6.1, per-GPU ledger minima
§7.5, GGUF source integrity §3.5). r2 addressed adversarial reviews
`docs/reviews/m0-review-anchor.md` (verdict REJECT) and
`docs/reviews/m0-review-perf.md` (verdict AMEND). All review findings were
re-verified against the tree at 972b21e3f before amendment; every HIGH finding
was confirmed and is resolved below. Appendix B maps findings → resolutions.
No implementation in this document.
Scope: Linux, CUDA, `parallel=1`, explicit opt-in (`LLAMA_EXPERT_STORE=1` or
equivalent CLI flag). Branch baseline: `poc/exclusive-store-v1`.

---

## 0. Problem statement and constraints

### 0.1 What V1 got right and where it breaks

The current tree implements a *duplicate/exclusive expert cache* layered on top
of loader-owned host memory:

- `ggml/src/ggml-cuda/moe-cache.cu` (7362 lines): per-device slab pools
  (`moe_cache_pool`, L240), a dynamic-exclusive slot machine
  (`moe_cache_dynamic_slot_state {free, resident, exchanging, commit_pending}`,
  L335-341; `moe_cache_dynamic_slot`, L342-350), an exchange worker
  (`moe_cache_dynamic_worker`, L2224) that performs D2H victim eviction +
  H2D candidate upload on a dedicated low-priority `transfer_stream` with an
  8 MiB `cudaMallocHost` staging buffer, FNV checksums
  (`moe_cache_static_checksum`, L1351), `madvise(MADV_DONTNEED)` host-page
  decommit for exclusive residents (L6590, L6740), and a teardown-restore
  obligation (`moe_cache_static_restore_all`, L1640;
  `moe_cache_log_dynamic_teardown_restore`, L3659) because the loader-owned
  host buffer must be byte-identical at model free.
- A metadata-only bundle state machine in `ggml/src/ggml-moe-expert-store.h/.cpp`
  (locations `HOST/UPLOADING/SHADOW/RELEASING_HOST/DEVICE/DOWNLOADING/
  RELEASING_DEVICE`, transition tickets, host/device pins,
  `allow_host_release` gate).
- A model-owned inventory (`ggml_moe_expert_inventory_register`, registered
  from `src/llama-model.cpp:1671-1815` after `create_tensor`) that binds routed
  gate/up/down tensors into atomic bundles keyed by
  `ggml_moe_expert_key {owner, expert}`.
- A CPU-side MUL_MAT_ID coordinator in `ggml/src/ggml-cpu/ggml-cpu.c`
  (~L1698-1893): thread 0 classifies every routed row via `managed_plan`,
  packs GPU-resident rows into waves of `MOE_CACHE_MAX_TOPK` (64) and calls
  `managed_wave`/`managed_wave_commit`, while RAM rows fall into the stock
  `mmid_row_mapping` matrix-row path.

Measured on the target rig, this architecture hits three walls:

1. **RSS wall.** The loader materializes *all* routed experts in host RAM
   before the cache can claim any (DeepSeek V4 Flash Q8 routed experts total
   137.06 GiB > 125 GiB RAM; today only survivable because 13 layers are
   frozen GPU-static (13 × 3.187 GiB = 41.4 GiB), leaving 30 CPU layers
   (97,920 MiB measured CPU model buffer) and service peak RSS 106.3 GiB
   measured, no headroom, no swap). madvise decommit claws pages back *after* the fact and creates
   the teardown-restore obligation.
2. **Synchronous exchange wall.** `moe_cache_dynamic_worker` holds
   `session->mu` around commit and the planner *blocks inference* waiting for
   in-flight exchanges (`dynamic_exchange_inflight`, L2535, and the
   `commit_pending` reader-drain wait at L2391-2400). Prefill parity failed:
   4.12 vs 31.3 tok/s at 4% coverage. Every 4.25 MiB exchange costs ~1.5 ms
   D2H+H2D on the foreground path.
3. **No CPU/GPU overlap.** Waves are dispatched by thread 0 inside the
   `ith == 0` serial section of the CPU coordinator; other CPU threads wait at
   the barrier instead of chewing RAM rows concurrently. Decode is therefore
   min(CPU ceiling, GPU path) instead of a true split. CPU decode ceiling is
   bandwidth-bound at ~15-16 tok/s (top6 × 43 layers × 13,369,344 B =
   3.449 GB/token against ~52 GB/s quad-channel ⇒ 66.3 ms ⇒ 15.1 tok/s,
   matching measurement; at NUMA-degraded 35 GB/s it is 98.6 ms ⇒ 10.1 tok/s
   — the two-die 1950X can and will degrade toward this without explicit
   binding, §6.4).

### 0.2 Hardware envelope (design targets)

| Resource | Value |
|---|---|
| GPUs | 4× RTX 3090 24 GB, patched P2P |
| CPU | Threadripper 1950X (16C/32T, 2 NUMA dies) |
| RAM | 125 GiB, ~52 GB/s effective, **no swap** |
| Model | DeepSeek V4 Flash Q8: 43 layers (all routed) × 256 experts, top-6 |
| Bundle | gate+up+down atomic; Q8 = 3 × 4,456,448 B = 13,369,344 B (12.75 MiB); MXFP4 ≈ 4.25 MiB |
| Routed total (Q8) | 43 × 256 × 13,369,344 B = **137.06 GiB** — host cannot hold all experts |
| Measured host peak today | 106.3 GiB (8K qualification, `DEEPSEEK-V4-8K-QUALIFICATION-54e73c6b7.md`) |
| Known-good | 8 GiB duplicate cache → 80-87 % hit rate |
| Exchange | 4.25 MiB H2D+D2H ≈ 1.5 ms |

The 80-87 % hit rate at 8 GiB/device is the central empirical fact: expert
reuse is heavy-tailed, so a modest VRAM slice per layer captures most traffic,
and the residual RAM traffic is what the CPU must absorb *concurrently*.

### 0.3 V2 thesis

Invert ownership. The **store owns all routed expert memory** (host slabs and
device slots). The loader streams bundles from GGUF directly into their initial
placement. Model tensors become *handles* into the store. There is no
duplicate copy, no decommit, no restore obligation, and the GGUF file is the
recovery source of truth. Migration becomes background convergence toward a
policy-computed desired placement; the compute path only ever snapshots and
pins.

---

## 1. Architecture overview

```
                 ┌─────────────────────────────────────────────┐
                 │              expert-store core               │
                 │  placement table (bundle → locations,        │
                 │  authority, generation, pins)                │
                 │  host slabs (pageable)   device slot arenas  │
                 │  pinned staging ring     migration engine    │
                 └───────┬───────────────┬─────────────┬────────┘
   loader ───stream────►│               │             │
   (GGUF → placement)    │ snapshot+pin  │ desired map │ ticket/commit
                         ▼               ▼             ▼
                 ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
                 │ CPU MUL_MAT_ │ │ policy engine │ │ migration    │
                 │ ID coordina- │ │ (heat/LRU,   │ │ workers      │
                 │ tor (overlap)│ │ phase-aware) │ │ (per device) │
                 └──────────────┘ └──────────────┘ └──────────────┘
```

Five components, strictly layered:

1. **Store core** (`ggml/src/ggml-moe-expert-store.{h,cpp}`, heavily evolved):
   placement table + memory arenas + pin/ticket protocol. Mechanism only.
2. **Loader integration** (`src/llama-model.cpp`, `src/llama-model-loader.cpp`):
   routed expert tensors are created as store handles; bytes stream from GGUF
   into initial placement.
3. **Execution** (`ggml/src/ggml-cpu/ggml-cpu.c` coordinator +
   `ggml/src/ggml-cuda/moe-cache.cu` successor `expert-store.cu`): mixed
   CPU/GPU MUL_MAT_ID with true overlap.
4. **Migration engine**: async prepared moves, atomic publish, deferred verify
   and delete, bounded in-flight window, foreground-yielding rate limiter.
5. **Policy engine**: computes desired placement from heat/LRU with phase
   awareness; persists heat across runs. Never touches memory directly.

---

## 2. (a) The tensor-handle seam

This is the highest-risk integration surface. Everything in ggml assumes
`tensor->data` is a stable pointer into a `ggml_backend_buffer_t` for the
tensor's whole lifetime. Routed expert tensors in V2 violate that: a 3D
`ffn_*_exps` tensor (`[n_in, n_out, n_expert]`) no longer has one contiguous
allocation — each expert-slice lives wherever the placement table says.

### 2.1 Design: split the tensor into "descriptor" and "payload"

**Decision: keep `tensor->data` non-NULL and pointing at a store-owned host
descriptor region, but make it semantically a handle, valid only through the
store API for per-expert access.** Concretely:

- The store reserves, per routed tensor, the **full logical address range**
  (`ggml_nbytes(tensor)`) as anonymous `PROT_READ|PROT_WRITE` mmap, plus a
  small **descriptor page**. `tensor->data` points at the range base;
  `tensor->buffer` is a new buffer type
  `ggml_backend_expert_store_buffer_type()` (usage
  `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`).
- **Honest virtual-memory model (r2).** This is *sparse physical ownership of
  a fully reserved virtual range*, not a compact "slab sized to host
  bundles". Invariants:
  - The virtual reservation is created once at tensor creation and is
    immutable (address, length) for the model lifetime. Expert `i`'s host
    address is always `base + i*nb02` — the **canonical address** — because
    the stock CPU kernel computes exactly that (`ggml-cpu.c:2013-2048`).
  - Physical pages exist only under host-resident bundles. Device-resident
    bundles' ranges are released with `MADV_FREE` (contents undefined until
    rewritten; the store never reads a range it has freed — repopulation is
    always a full-bundle write from staging before publish).
  - THP/hugepages: the arena is `MADV_NOHUGEPAGE` in V1. A 12.75 MiB bundle
    spans 2 MiB THP boundaries unaligned; letting khugepaged collapse pages
    would make `MADV_FREE` granularity and RSS accounting unpredictable.
    Bundle ranges are not page-aligned in general; `MADV_FREE` is applied to
    the interior page-aligned subrange, and the ≤1 boundary page at each end
    stays resident (≤8 KiB/bundle overhead, accounted in the ledger).
  - RSS accounting therefore counts *populated bundle bytes + boundary
    pages*, and gate G-RSS audits it against `/proc/self/smaps` (§7.1).
- All access to expert `i` goes through
  `expert_store_pin_read(key) → {tier, ptr_or_slot, generation}`. The stock
  offset arithmetic is only legal after a HOST-tier pin.

Why not `tensor->data = NULL` + pure handle? Because too many generic code
paths touch `tensor->data` for non-compute reasons: `llama_model_loader::
load_all_data` (`src/llama-model-loader.cpp:1557`,
`GGML_ASSERT(buf_mmap || cur->data)`), `ggml_backend_tensor_get` for
`check_tensors`, quantize/dequant tooling, and the graph allocator's aliasing
checks. A real address range with lazily-populated pages satisfies all of them
structurally, while the store controls which pages exist.

Why not mmap the GGUF file itself as the host tier? Considered and rejected
for V1 scope: (1) page-cache eviction of file-backed pages makes latency
unpredictable relative to the 15-16 tok/s ceiling budget; (2) MXFP4/repacked
types can require transform-on-load (the current `make_cpu_buft_list` extra
buffer types path, `src/llama-model.cpp:899-957`); (3) mmap already conflicts
with expert overrides today (loader warning at
`src/llama-model-loader.cpp:1178`). Store mode therefore forces
`use_mmap = false` for routed expert tensors only (other tensors keep their
normal path). Revisit in a post-V1 "mmap host tier" experiment (§10, Q7).

### 2.2 Concrete integration points

| Site | Today | V2 change |
|---|---|---|
| `src/llama-model.cpp:1150-1215` (loader buft selection incl. `tensor_buft_overrides`) | `--n-cpu-moe`/`-ot` regex (`common/arg.cpp:2668-2690`, `llm_ffn_exps_cpu_override`) maps `ffn_*_exps` to CPU buft | When store mode is on, routed `ffn_{gate,up,down}_exps` tensors resolve to the expert-store buft *regardless* of overrides; overrides instead become **policy hints** (initial placement bias, §6.3). Non-routed tensors unchanged. |
| `src/llama-model.cpp:1671-1815` (inventory registration + `static_model_validate`) | Registers gate/up/down parts per layer after tensors are created | Kept, becomes the store's bundle-registration call: `expert_store_register_bundle(key, parts, initial_placement)`. Shape/role validation logic in `ggml_moe_expert_inventory_make_part` carries over. |
| `src/llama-model-loader.cpp:1413` `load_all_data` | Reads whole tensor into `cur->data` (or mmap / async `upload_backend` at L1447-1626) | For store tensors: iterate experts within the tensor read, `read_raw` each bundle-part into a pinned staging chunk, then commit to host slab (memcpy) or device slot (`cudaMemcpyAsync` on the upload stream) per the initial-placement map. §6. |
| `ggml/src/ggml-cpu/ggml-cpu.c:1698-1893` coordinator | `managed_begin/plan/wave` against loader-owned `src0->data` | Same provider seam retained; `src0->data` is the arena base and `managed_plan` answers from the placement snapshot. RAM rows use natural offsets (valid because HOST placement ⇒ pages populated at natural offset). |
| `ggml/src/ggml-cuda/ggml-cuda.cu` MUL_MAT_ID (GPU-driven layers) | operates on device-resident weight buffer | Layers whose experts are 100 % device-resident-by-policy ("frozen" layers) get a store-owned device arena the CUDA backend addresses directly via per-expert slot table; graph nodes stay on the CPU backend for mixed layers (as today — V1's scheme where MUL_MAT_ID for cached layers is a CPU op with GPU dispatch inside is retained). |
| `ggml_backend_sched` | weight buffers pre-exist scheduling | Store buft reports host; scheduling unchanged. `ggml_backend_sched_set_moe_cache` (`ggml/src/ggml-backend-moe-cache.h:200`) seam retained for session wiring. |
| Teardown (`llama_model::~impl`, `src/llama-model.cpp:1059`) | inventory unregister + restore-to-host + checksum audit | Unregister only. No restore: store frees arenas. Model buffer for routed tensors *is* the store arena. |

### 2.3 Riskiest assumptions (explicit)

1. **Nothing outside the MUL_MAT_ID path dereferences per-expert slices of
   `ffn_*_exps` at runtime.** Known exceptions to audit: `check_tensors`
   validation reads full tensors at load (`load_all_data` L1576+ path) — must
   run *during streaming*, per-bundle, before placement commit;
   `llama_model_quantize`; LoRA application to expert tensors (out of V1
   scope, must hard-fail); `ggml_backend_tensor_get` from user API.
   Mitigation: the arena's unpopulated pages are `PROT_NONE`-mapped in debug
   builds so any stray dereference faults loudly instead of reading zeros.
2. **The CPU coordinator (unfused + fused, §2.5) remains the only runtime
   consumer** of routed expert bytes on the host. If any other path (e.g. a
   repack path) reads outside the pin protocol, it reads garbage for
   device-resident bundles. Mitigation: the provider
   `classify` hook (`ggml-backend-moe-cache.h:113`) is kept and becomes
   mandatory — unmanaged fallback to raw pointers is removed for store tensors
   (ERROR is graph-fatal, never fall back; this contract already exists:
   header L57-59).
3. **`ggml_nbytes`/graph size accounting stays truthful.** The descriptor
   region reports full logical size; tools that sum buffer sizes will
   over-report host usage. Accepted; observability (§7) reports real RSS.
4. **Graph reuse / `view_src`**: routed tensors must never be views
   (`src0->view_src` check already exists in the coordinator, ggml-cpu.c
   ~L1708). Enforced at registration.

### 2.4 Buffer contract and registration ordering (r2, review-mandated)

The anchor review is correct that a "host-flavored buft" alone is a public
buffer-contract violation: `ggml_backend_tensor_get/set` assert
`tensor->data` and pass `data + offset` straight to buffer callbacks
(`ggml-backend.cpp:304-391`), and scheduler protection for managed tensors is
an **inventory lookup by `tensor->data`** (`ggml-backend.cpp:978-993`,
1162-1177), not a buft property. Unregistered store tensors would be silently
copied through the generic path (`ggml-backend.cpp:1509-1527`). V2 therefore
specifies:

1. **Loud-fail buffer callbacks.** The expert-store buffer implements
   `get_tensor`/`set_tensor`/`cpy_tensor`/`memset_tensor` callbacks that
   consult the placement table. Any access overlapping a byte range that is
   not host-resident-and-verified **aborts with a diagnostic**
   (`GGML_ABORT`), never reads poison, never silently materializes.
   `check_tensors` validation runs per-bundle during streaming (before
   placement commit), so it never hits this path. `llama_model_quantize`,
   model save, and LoRA on expert tensors hard-fail at entry when store mode
   is on (documented limitation).
2. **Registration-before-graph guarantee.** Bundle registration for *every*
   routed tensor completes inside `load_tensors` (pass 1, §6.1), i.e.
   strictly before `llama_context` construction and thus before any
   `ggml_backend_sched` graph build. `session_create` verifies the invariant:
   if any tensor with the store buft is absent from the inventory, session
   creation fails hard (no fallback). `PENDING_LOAD` bundles are *registered*
   (visible to the scheduler's managed-tensor exception) even though their
   bytes arrive in pass 2; only reads block.
3. **`ggml_backend_buffer_is_host()` returns true** — required so the
   scheduler assigns MUL_MAT_ID to the CPU backend — but the callbacks above
   make every non-coordinator access either correct (fully host-resident
   range) or fatal. The coordinator itself accesses bytes only through pins.

### 2.5 Fused CPU MoE path (r2, review-mandated)

M0 said `fused_begin` is deleted; the review showed this breaks a live
consumer: `ggml_moe_cache_can_fuse` (ggml-cpu.c:3468+) fuses eligible
gate/up MUL_MAT_ID+GLU groups whenever `fused_begin` is set, and
inventory-managed tensors entering fusion **require** `managed_fused_begin`
or the node graph-fails (ggml-cpu.c:3698-3720). DeepSeek V4 fusion is default
on (`llama-context.cpp:255-264`, probed during reserve at L505-577), and it
is worth a measured 2.18 % (target-only) / 5.37 % (DSpark multi-token)
isolated gain (`CUDA-MOE-CACHE.md`).

Resolution: **the store keeps supporting fused managed ops.** The provider
publishes `managed_fused_begin` implemented on the same snapshot/pin plan as
the unfused path (one plan covering the gate+up pair; both bundles pinned
together — they are the same bundle by construction, gate/up/down are
atomic). The overlap structure of §5 applies unchanged: fused waves enqueue
non-blocking, CPU rows compute the fused gate×up×GLU on host bytes.
If M2 profiling shows fused-managed overlap is not ready in time, the
fallback is to **atomically disable CPU MoE fusion for store-managed tensors
at registration** (clear `fused_begin` eligibility for those tensors before
any graph build — same ordering guarantee as §2.4(2), so no stale
callback/eligibility combination can exist), and every M5 throughput
comparison must then carry the measured fusion penalty (≈2-5 %) explicitly
in both arms.

---

## 3. (b) Bundle lifecycle state machine

Unit of state: the **bundle** (gate+up+down for one `(layer, expert)`),
identified by `ggml_moe_expert_key {owner, expert}` as today. Parts move
atomically — a bundle is never split across tiers (V1 invariant retained;
prevents partial-authority reads).

### 3.1 Per-bundle record (placement table entry)

```
bundle_copy {                          // r2: per-copy object, NOT a tier counter
    copy_id         u64                // unique for the life of the store
    tier            HOST | DEVICE(device_id)
    loc             canonical host offset | device slot
    generation      u64                // generation that published this copy
    pins            u32                // readers pinned on THIS copy
    verified        bool
    retired         bool               // no new pins; awaiting drain + delete
}

bundle_entry {
    key             {model_serial, layer, expert}
    parts[3]        {role, bytes, type}          // gate/up/down
    copies[]        bundle_copy (≤3 live: authoritative + ≤2 retired draining)
    authority       copy_id                      // exactly one, invariant I1
    state           see §3.2
    generation      u64, bumped on every authority/location change
    xxh3            u64 content hash (whole bundle, computed at load)
    heat            policy-owned signals (§6.5: decode/spec/verify split)
    flags           {verify_pending, recovery_count}
    file_ref        {file_idx, offs, size}       // durable GGUF index, §3.5
}
```

**r2 pin/ABA redesign (review HIGH).** M0's `pin_host/pin_dev` tier counters
could not distinguish readers of an old host copy from readers of a new host
copy after a DEVICE→HOST return, enabling ABA-by-location. Rules now:

- Pins attach to a `bundle_copy` (`copy_id`), never to a tier. Unpin
  decrements that copy's count; deferred delete requires *that copy's* pins
  to reach zero. Generation is recorded in the pin token for audit.
- **A tier location may not be reused while any pins remain on the retired
  copy that occupied it.** For device slots this is per-slot bookkeeping
  (slot stays out of the free list until drain).
- **Canonical-host-address rule.** The CPU kernel reads
  `base + i*nb02` unconditionally, so a bundle's HOST copy has exactly one
  possible address. A bundle demoted back to HOST **reoccupies its canonical
  address**, and that address must be fully drained (old host copy retired,
  pins == 0, `MADV_FREE`d) before the DOWNLOADING write may begin. A
  DEVICE→HOST migration that cannot drain yet is **deferred** (requeued by
  the engine on its next cycle), never blocked-on — preserving I5.
- **Policy stall case (acknowledged).** Under churn (promote e, then demote e
  while a long node still pins the old host copy) the demotion is deferred
  for the duration of that node. Convergence bound: pins are node-scoped
  (taken at plan, released at end, gate G-PIN asserts zero at node end), so a
  deferral lasts at most one node execution (~ms) plus one engine cycle;
  desired-map convergence is delayed, never deadlocked. A `deferred_returns`
  counter is exported and G-STALL runs include forced promote/demote churn.
- ≤3 live copies per bundle bounds memory: one authoritative + at most one
  retired per tier still draining.

This evolves the existing `ggml-moe-expert-store.cpp` records (locations enum,
tickets, pins). Differences from V1: (1) `authority` is explicit rather than
implied by location; (2) an unverified-copy state exists; (3) checksums are
xxh3 (vendored, ~1 file) instead of FNV — FNV at L1351 is fine for tests but
too collision-weak and too slow per-byte to verify 12.75 MiB bundles on the
background path.

### 3.2 States and transitions

```
        register(load)                       ┌──────────────┐
  ──────────────────────►  HOST_ONLY ◄──────┤ RECOVERING   │◄─ verify fail /
        register(load)          │            └──────▲───────┘   lost copy
  ──────────────────────►  DEV_ONLY             (re-read GGUF,
                                │                 counted event)
   HOST_ONLY ──begin_upload──► HOST+DEV_UNVERIFIED
                                │ copy done, publish (atomic)
                                ▼
                       DEV_AUTH+HOST_STALE      ── async verify ok ──►
                                │                    DEV_ONLY (host slab freed
                                │                    when pin_host==0, deferred)
                                │ verify FAIL ──► rollback: authority=HOST,
                                │                 dev slot reset, retry or
                                ▼                 RECOVERING if host also bad
   DEV_ONLY ──begin_download─► DEV+HOST_UNVERIFIED ── publish ──►
                       HOST_AUTH+DEV_STALE ── verify ok ──► HOST_ONLY
```

Formal state set:

| State | host copy | dev copy | authority | readable tiers |
|---|---|---|---|---|
| `HOST_ONLY` | valid | — | HOST | host |
| `DEV_ONLY` | — | valid | DEVICE | device |
| `UPLOADING` | valid | writing | HOST | host |
| `DEV_PUBLISHED_UNVERIFIED` | stale-pending-delete | valid (unverified vs xxh3) | DEVICE | device (host allowed for pins taken pre-publish) |
| `DOWNLOADING` | writing | valid | DEVICE | device |
| `HOST_PUBLISHED_UNVERIFIED` | valid (unverified) | stale-pending-delete | HOST | host (+old-gen device pins) |
| `RECOVERING` | — | — | GGUF file | none (readers block or take ERROR per phase, §3.4) |

Key properties:

- **Optimistic commit**: publish happens when the copy engine signals
  completion (cudaEvent for H2D/D2H, memcpy return for host-host), *before*
  checksum verification. Verification runs on a background verifier thread
  (device-side xxh3 kernel for device copies, CPU xxh3 for host copies) and
  is throughput-batched. Rationale: verify latency (12.75 MiB hash) must not
  sit on the migration critical path; corruption is expected-zero and handled
  by rollback.
- **Deferred delete**: the stale source copy is freed only after (1) verify
  passes AND (2) its pin count drains to zero. Readers pinned on the old
  generation keep a valid copy by construction. This replaces V1's
  `commit_pending` reader-drain *blocking wait inside the worker holding
  session->mu* (moe-cache.cu L2391-2400) with a non-blocking deferred-free
  list scanned by the migration engine.
- **Unverified is readable — explicit correctness stance (r2).** An
  unverified published copy may serve reads. The correctness claim for this
  window is **detection with bounded blast radius, not prevention**: if the
  copy engine corrupts bytes while reporting success, tokens emitted between
  publish and verify-fail may have been influenced by corrupt weights and
  cannot be retracted. On verify-fail the store (1) rolls back authority,
  (2) records the affected `(key, generation)` and the token-position window
  during which it was pinned, (3) marks the run tainted — the qualifier and
  the stats line surface this, and server mode logs it per request. Blast
  radius is bounded by verify latency (duty-cycled, §4.5; bound enforced by
  gate G-VERIFY-LAT: p99 publish→verify ≤ a configured token budget).
  Anyone needing strict pre-read verification can set
  `--expert-store-verify=strict` (verify before publish; costs migration
  latency, not decode latency). Parity gates (G-PARITY) are claims about the
  *absence* of corruption events, not about behavior under corruption; the
  fault-injection gate (G-FAULT, §7.4) asserts detection-after-use works and
  is honest about being detection.

### 3.3 Failure transitions

| Failure | Transition |
|---|---|
| H2D/D2H `cudaMemcpyAsync`/event error | `fail(ticket)` → source-authority state restored, destination slot reset (like `moe_cache_slot_reset`, moe-cache.cu L1835), migration retried later by engine |
| Verify mismatch on destination | rollback to source authority; if source already deleted (must be impossible by deferred delete — assert), or source verify also fails → `RECOVERING` |
| Host page corruption detected (verify of host source before delete of dev copy) | authority flips to the surviving good copy; if none → `RECOVERING` |
| `RECOVERING` | read the bundle from the **persistent GGUF source** (§3.5) into staging, place per current desired map, verify against load-time xxh3, increment `recovery_count`. **Qualification gate: recovery_count == 0** over the full test matrix; nonzero means a real bug. |
| Device lost / CUDA fatal | session fatal (as today: `moe_cache_fail` semantics, ERROR is graph-fatal). No silent degradation in V1. |

### 3.4 Reader interaction with `RECOVERING`

Decode: plan-time `pin_read` on a `RECOVERING` bundle blocks the planner up to
a bounded wait (default 50 ms) then graph-fatal. Prefill: same. Recovery is a
never-in-steady-state event; we do not design a fast path for it.

### 3.5 Persistent GGUF source (r2, review HIGH)

M0 claimed pass-2/recovery could use "loader file handles + weights_map".
Confirmed false: `llama_model_loader ml` is a stack object inside
`llama_model_load` (`src/llama.cpp:303-352`) destroyed before any context
exists; `model->ml = &ml` (`src/llama-model.cpp:1270`) dangles after load;
GGUF files and `weights_map` are loader-owned (`llama-model-loader.h:85-91`).
There is no resumable-load object. V2 therefore introduces a **model-owned
persistent source**, `llama_expert_gguf_source`, built during `load_tensors`
from loader state and owned by `llama_model` (freed in `~impl`):

- **Durable index.** For every registered bundle: `{file_idx, offs, size}`
  per part, copied out of `weights_map` at load time (offsets are into the
  *data section* of the split file, stable for the file's lifetime). Plus
  per-split-file: path, size, mtime, and first-KB hash captured at load.
- **Stable handles (r3).** The source keeps one O_RDONLY FD per split file
  **open for the model lifetime** (a handful of FDs; the DeepSeek model is 5
  shards). FD identity survives rename/replace/unlink of the path, so reads
  through these FDs always hit the load-time inode — the primary defense
  against file substitution. Only if an FD is lost (e.g. EBADF after an
  external event) does the source reopen by path, and a reopened file is
  validated by size+mtime+first-KB hash **as a diagnostic only**; it can
  never establish trust by itself (see content identity below). Validation
  mismatch is fatal for the requesting operation — recovery reports
  `SOURCE_INVALID` and the session goes graph-fatal; pass-2 load aborts model
  use. No silent re-read of changed bytes.
- **Durable content identity (r3).** Size+mtime+hash of a reopened file is
  spoofable and is not the trust root. Every bundle's xxh3 is captured at
  its **first read of the actual bytes**: pass-1 staging for host-placed
  bundles, pass-2 staging for `PENDING_LOAD` bundles (whose bytes are
  deliberately never read in pass 1). From that moment the load-time hash is
  the truth: every later read of that bundle (recovery, re-run of pass 2
  after session recreate) is verified against it before publish. The
  unavoidable residual is that a pass-2 first read itself has no prior
  hash — it is protected by the stable-FD property above (same inode as
  pass 1), not by content comparison.
- **API**: `read_bundle(key, staging_buf) -> ok | io_error | source_invalid`.
  Synchronous positional `pread`; callers (pass-2 streamer, recovery) run on
  background threads. I/O errors follow §3.3 (bounded retry, then fatal).
- **Lifetime & multi-context semantics.** The source lives exactly as long as
  the model. It is context-independent: pass-2 streaming (§6.2) is triggered
  by the *first* context's post-reserve callback but reads only model-owned
  state; concurrent contexts serialize on the source's mutex; a second
  `sched_reserve` never re-runs pass 2 (a `pass2_done` latch in the model).
- The stack `llama_model_loader` is used only within `llama_model_load`, as
  today. Nothing in V2 references it afterwards.

---

## 4. (c) Migration protocol: commit/linearization vs pinned readers

### 4.1 Invariants

- **I1 (single authority):** at every instant exactly one copy is
  authoritative; `generation` increments precisely when authority or location
  changes.
- **I2 (pin validity):** a pin taken against `(key, generation, tier)` keeps
  the bytes of *that* copy valid and immutable until unpin, even across a
  concurrent authority change (deferred delete).
- **I3 (snapshot isolation for compute):** a MUL_MAT_ID node plans against one
  placement snapshot; every row it computes reads the copy its pin captured.
  Migrations committed after plan-time are invisible to that node.
- **I4 (bundle atomicity):** gate/up/down publish together under one table
  lock acquisition (V1's "atomic gate/up/down bundle" and per-role atomic
  eviction, cf. `ggml_moe_cache_test_per_role_atomic_eviction`).
- **I5 (no foreground blocking):** no inference thread ever waits on a
  migration copy, verify, or delete. The only foreground-visible cost is table
  lock hold times (microseconds) and PCIe bandwidth sharing (rate-limited).

### 4.2 Protocol (one migration)

```
1. PREPARE   engine picks (key, src_tier → dst_tier) from desired-map diff.
             Acquire table lock: check state stable (HOST_ONLY/DEV_ONLY),
             reserve dst (device slot from free/victim list, or host arena
             range), set state=UPLOADING/DOWNLOADING, issue ticket
             {key, generation, serial}. Release lock.
2. COPY      async on the per-device migration stream (low priority, like
             V1's transfer_stream, moe-cache.cu L2230) through the pinned
             staging ring; record cudaEvent. No table lock held.
3. PUBLISH   on event completion (polled by engine, not stream-synced by
             foreground): acquire table lock; if ticket stale (generation
             moved — only possible via recovery, which cancels tickets) →
             abort, reset dst. Else: swap authority+location, generation++,
             state=*_PUBLISHED_UNVERIFIED, move old copy to
             deferred_delete list with its residual pin count. Release lock.
             ⇒ Linearization point = this table-lock critical section.
4. VERIFY    background, placement per §4.5: H2D copies are hashed on the
             PINNED SOURCE during staging (CPU, bytes already in cache; no
             device readback); device-side full-bundle hash is optional/
             sampled. D2H copies are hashed on the host destination.
             Pass → clear verify_pending. Fail → §3.3 rollback (re-acquire
             lock, swap authority back if source still on deferred list — it
             always is, delete requires verify-pass).
5. DELETE    when verify passed AND old-copy pins == 0: free slot / arena
             range (host arena: MADV_FREE the range — this is arena-internal
             bookkeeping, NOT the V1 decommit-of-loader-memory pattern; no
             restore obligation because the store owns the arena).
```

### 4.3 Reader (planner) side

```
plan(node):
    lock table (shared/striped by layer)
    for each routed row: e = table[key]
        pin e at its authoritative tier (or at readable published-unverified copy)
        record {tier, dev_slot | host_ptr, generation}
    unlock
compute … (no table access)
end(node): unpin all (batched, one lock acquisition per layer)
```

Pins are taken at plan time in the `ith == 0` section (exactly where
`managed_plan` runs today) and released in `end` (today's
`moe_cache_end`/pin release, moe-cache.cu L5460). The existing pin-guard test
concept (`ggml_moe_cache_test_mixed_route_bundle_pin_guard`) carries over.

### 4.4 Ordering, bounding, rate limiting

- **Global admission (r2, review-mandated).** Per-device token buckets are
  insufficient on this platform: the four GPUs share CPU root-complex /
  Infinity-Fabric paths on the 1950X, and four per-device buckets can all
  refill between tokens and burst simultaneously (4 × 12.75 MiB ≈ 51 MiB of
  coincident DMA). Admission is therefore a **single global admitter** that
  models shared paths: per-direction global byte budget, per-NUMA-node
  budget, and per-device budget must all admit before a copy is issued.
- **Non-preemptible DMA risk (acknowledged).** Low-priority CUDA streams do
  not preempt an issued DMA; setting rate to zero after `session_enter`
  cannot recall a transfer already occupying a link or copy engine. The
  limiter therefore controls *issue*, and issues are sized so the worst
  in-flight residue is one bundle per device (≈1.5 ms class). Rules:
  - **W = 1 in-flight migration per device while a decode session is
    active**; W may rise (default 4) only when no session is active
    (idle/between requests) or during explicit bulk phases (pass-2 load,
    prefill-frozen windows where policy permits).
  - **Guard interval:** no new copy is issued within `T_guard` (default:
    EWMA of inter-token gap minus expected copy time, floor 2 ms) before the
    expected next `session_enter`; the engine predicts token cadence from the
    session enter/leave stream.
  - **No new transfer once `session_enter` is observed**, per device and
    globally, until `session_leave`.
  - Migration D2H shares direction with foreground result D2H, and migration
    H2D with activation H2D — the global admitter accounts both against the
    decode-window prohibition above.
  - Gate: M3 adds a **synchronized 4-GPU burst p99 test** (§9 M3) that forces
    all four devices' queues full and asserts decode p99 inter-token time
    under the G-STALL bound.
- **Bounded staging:** at most `B` bytes in staging (default 64 MiB ring per
  device). One prepared-but-uncopied queue of bounded length; policy re-diffs
  rather than queueing deep.
- **Victim selection** never blocks: only unpinned `*_ONLY`-state bundles are
  eligible (same as `select_slot` contract in ggml-moe-expert-store.h L169).
  Pinned victims are skipped, not waited for — the desired map will be
  reconverged next cycle.

### 4.5 Verify placement and duty cycle (r2)

- **H2D (host→device promote):** hash the pinned staging copy on the CPU
  while the bytes are cache-hot from the staging memcpy — near-free versus a
  separate pass, no device readback, no SM interference. The device copy is
  additionally verified by an optional **sampled** device-side xxh3 kernel
  (default: 1-in-16 promotions, plus always on first promotion of a bundle),
  bounding silent-PCIe-corruption exposure without hashing every 12.75 MiB on
  the GPU during decode.
- **D2H (demote):** hash the host destination on CPU (bytes just landed).
  Never copy a device bundle back merely to hash it.
- **Scheduling:** verification work is batched **outside active decode/verify
  windows** (same session-enter/leave signal as the limiter) and capped by a
  global verifier duty cycle (default ≤10 % of one core, ≤256 MiB/s of host
  bandwidth) so CPU hashing never competes with the expert-row bandwidth
  budget mid-token. G-VERIFY-LAT bounds the resulting publish→verify delay.

### 4.6 Why not transactional multi-bundle moves

Policy may want "swap A out, B in" but the mechanism deliberately supports
only single-bundle moves; a swap is two moves ordered by the engine (evict
first when slot-constrained). Simpler failure model; the 512 MiB transaction
apparatus (`moe_cache_dynamic_reserve_transaction`, L5264) is deleted.

---

## 5. (d) Overlap execution design (performance-critical)

### 5.1 Model

For each mixed-layer MUL_MAT_ID node (CPU-backend op, as in V1):

```
thread 0 (ith==0):                          other CPU threads (ith>0):
  managed_begin → snapshot+pin (plan)          wait on plan-published flag
  partition rows: GPU set / CPU set            (spin+futex, ~µs)
  enqueue GPU waves on compute stream        ──► immediately start CPU rows
  (async, no sync)                              (chunked self-scheduling over
  join CPU row work itself                       the CPU-set rows)
           … all CPU rows done (atomic counter) …
  single cudaEventSynchronize(done_event)
  scatter/compose GPU wave outputs into dst
  unpin, end
```

Contrast with V1: today thread 0 runs plan **and** all `managed_wave` calls
to completion *before* the worker threads start the RAM rows (the wave loop at
ggml-cpu.c L1793-1845 executes inside the serial `ith == 0` block, and
`managed_wave` internally synchronizes). V2 changes both sides:

1. **GPU side becomes fire-and-forget until one event.** `managed_wave`
   becomes `store_wave_enqueue`: quantize/copy activations into a per-node
   device activation buffer (async H2D on the layer's device compute stream),
   launch the packed-wave MUL_MAT_ID kernel(s) over slot indices, and launch
   the output-gather kernel writing to a per-node device output buffer.
   No `cudaStreamSynchronize` inside. `store_wave_finalize` records one
   `cudaEvent` after the last wave plus one D2H of the packed output block
   into a pinned host bounce buffer.
2. **CPU side starts as soon as row partition is published.** The existing
   `mmid_row_mapping`/`matrix_row_counts` machinery (built in the same
   `ith == 0` block, L1858-1867) is retained unchanged for CPU rows; the only
   requirement is that the plan section is short — it no longer contains any
   CUDA work besides async enqueues.
3. **Single sync point:** after the CPU barrier for row work, thread 0 does
   `cudaEventSynchronize(done_event)` (typically already signaled if CPU rows
   dominated) and scatters the pinned bounce buffer into `dst` rows
   (this is today's collect path, `moe_cache_collect`, L5145, minus the
   per-wave synchronization). Then output composition (weighted expert sum)
   proceeds as stock ggml ops.

### 5.1a Threadpool/barrier protocol against ggml-cpu.c reality (r2)

The review is right that today's coordinator completes classification, all
wave calls, `managed_wave_commit`, *and* managed collection inside the
`ith == 0` serial section before the first worker barrier
(ggml-cpu.c:1698-1960), then all threads (incl. thread 0) chunk the CPU rows
(L1997-2070), then a second barrier precedes pin release (L2075-2105).
"Single sync" in V2 means **one CUDA synchronization per node; the existing
CPU barriers remain** — they are threadpool structure, not GPU waits. The
restructured sequence, stated against that code:

```
ith==0 serial section (before barrier 1):
    managed_begin: snapshot + pin (per-copy pins, §3.1)
    classify rows; build mmid_row_mapping for CPU set (stock, L1858-1867)
    write activations for GPU rows into the PINNED activation staging ring
    enqueue: H2D(act) → quantize → wave kernels → device-side compose
             → one compact D2H into pinned result bounce; record done_event
    publish plan flag (futex)              // workers may already be spinning
barrier 1 (existing threadpool barrier)
all threads: chunked CPU-row work into dst (stock kernel, natural offsets)
barrier 2 (existing)
ith==0: cudaEventSynchronize(done_event)   // the ONE CUDA sync
        scatter bounce → dst rows for GPU set
        unpin, end
barrier 3 (existing, before next node)
```

Thread 0 both enqueues (it alone touches CUDA — no cross-thread stream use)
and joins CPU-row work between barriers 1 and 2. The CUDA event wait sits
after barrier 2, i.e. after all CPU rows are complete, so it overlaps the
entire CPU-row window.

### 5.1b Post-overlap GPU failure contract (r2, review-mandated)

V1's transactional guarantee (managed collection completes or rolls back
before any RAM worker mutates `dst`) is **explicitly abandoned**. In V2, CPU
rows write `dst` concurrently with in-flight GPU work; if the GPU path then
fails (enqueue error, event error, async CUDA error at sync), `dst` is
partially mutated and **the node is graph-fatal fail-closed**: thread 0 sets
`threadpool->ec = GGML_STATUS_FAILED`, the graph aborts, no token is emitted,
the session is dead (same terminal semantics as today's ERROR contract,
ggml-backend-moe-cache.h L57-59). Justification: rollback would require
buffering every CPU row's output (V1's 512 MiB transaction apparatus, whose
cost is one reason V1 failed), to protect against an event we already treat
as fatal at session level — a rollback into a dead session buys nothing.
Partial `dst` is never observable: graph failure prevents any consumer of
`dst` from running.

### 5.1c Buffer ownership and copy paths (r2, review-mandated)

Exact ownership of every buffer a decode node touches, and the copies:

```
 src1 activations (graph memory, pageable)
   │ (a) thread 0 quantizes/copies GPU-set rows
   ▼
 pinned ACTIVATION STAGING ring   [store-owned, per device, PCIe-local NUMA]
   │ (b) async H2D, compute stream
   ▼
 device ACTIVATION ring ─► wave kernels ─► device OUTPUT ring
                                             │ (c) device-side COMPOSE kernel
                                             ▼  (weighted sum / row pack)
                                    device compact result block
   ▲                                         │ (d) one D2H, compute stream
   └ expert weights: store slot arenas       ▼
                              pinned RESULT BOUNCE ring [store-owned]
                                             │ (e) thread-0 scatter memcpy
                                             ▼
                                        dst rows (graph memory)
```

- (a) exists because true async H2D requires pinned memory; the producer
  (previous graph op) writes pageable graph memory, so one host-side copy is
  unavoidable unless the quantize step *is* the copy — and it is: activation
  quantization (f32 → q8_1) writes its output directly into the pinned ring,
  so (a) is the quantize pass, not an extra memcpy. No double staging.
- Bytes per decode node (top-6, one token, DeepSeek shapes, h = hit
  fraction): H2D ≈ 6h rows × 4096 × q8_1 (≈4.25 KiB/row) ≤ 25.5 KiB;
  D2H = one compact block ≤ 6h × 2048 × 4 B = 48 KiB (gate/up fused output
  composed on device; down-projection output 2048 f32/row). Per token across
  43 nodes: ≤ ~1 MiB H2D + ~2 MiB D2H — latency-sensitive, not
  bandwidth-sensitive, hence (c): **composition happens on device** so
  exactly one D2H of the final block occurs per node, rather than per-wave
  transfers. The M2 microbenchmark (§5.4a) measures (a)-(e) individually.

### 5.1d Stream/graph ordering (r2)

The store's private compute stream needs explicit edges, not just ownership:
the coordinator runs on the CPU backend, so scheduler-level ordering already
guarantees the activations in `src1` are complete host-side before the node
executes (backend sync on split boundaries), and `dst` consumers run only
after the node returns — the CPU op is the synchronization domain; no
whole-backend `cudaDeviceSynchronize` is introduced. The cost accepted:
mixed-layer MUL_MAT_ID work is not CUDA-graph-capturable (stock CUDA backend
already declines capture for these shapes, ggml-cuda.cu:1898-1977), so each
routed layer pays real launch overhead — this is exactly the fixed per-node
cost the §5.4a crossover gate measures; a persistent/graph-captured packed
decode kernel is the designated M3+ mitigation if measurements demand it.
nsys evidence of no whole-backend sync is part of the M2 gate.

### 5.2 Thread & stream model

- **Per layer-owning device** (layer→device affinity retained, one GPU per
  layer, cf. `session->layer_devices`, moe-cache.cu L477 and the authority
  route checks at L4177/L4702):
  - 1 **compute stream** (high priority): activation H2D, wave kernels,
    output D2H, done_event. Owned by the store, not by ggml-cuda's stream
    pool, to avoid ordering entanglement with graph ops on frozen layers.
  - 1 **migration stream** (low priority): §4 copies. Distinct from compute
    stream so migration never orders behind wave kernels.
  - 1 **verifier stream** (low priority): xxh3 kernels.
- **CPU threads:** the ggml threadpool as-is. No new CPU threads on the hot
  path. Background threads: migration engine (1), verifier (1), both nice’d.
- **Activation/output buffers:** per-device, per-node-depth ring (graph has
  ≤1 node in flight per device with parallel=1, so 2 buffers suffice:
  current + next-layer prefetch headroom). Sized:
  `max_waves × 64 × (n_in quantized act + n_out f32)`.

### 5.3 Adapting packed-wave dispatch

Carries over conceptually, reshaped:

- Wave packing (chunks of ≤64 logical rows → dense hit waves, ggml-cpu.c
  L1795-1841 memmove ring) moves **out of the provider and stays in the
  coordinator**, but the provider callback becomes non-blocking enqueue.
- The V1 wave-output transaction buffer (`wave_values`,
  `wave_destinations`, geometric growth under the 512 MiB cap,
  `moe_cache_node` L525-533) is replaced by the fixed pinned bounce ring —
  bounded by construction, no cap accounting, no
  rollback (`moe_cache_dynamic_rollback_wave`, L5336, deleted): on any GPU
  error after enqueue the node is graph-fatal (contract unchanged: ERROR
  never falls back, ggml-backend-moe-cache.h L57).
- `MOE_CACHE_MAX_TOPK = 64` wave width retained (validated by
  `test_dynamic_packed_waves` lineage).

### 5.4 Load-balance policy inside a node: measured-cost admission (r2)

The perf review's crossover arithmetic is accepted: with one decode token the
CPU cost of a single cold row is `12.75 MiB / 52 GB/s ≈ 0.257 ms`, so a GPU
dispatch with fixed cost `C_fix` (plan+enqueue+kernel+D2H+event+scatter) only
pays off when it avoids ≥ `C_fix / 0.257 ms` CPU rows (≈0.4 rows at 100 µs,
≈1.2 rows at 300 µs). Byte placement alone must therefore not force
dispatch. Rules:

- **Dual-readable / host-preferred execution.** A bundle in
  `UPLOADING`/`DEV_PUBLISHED_UNVERIFIED`-with-live-host-copy, or whose
  retired host copy has not yet been deleted, is readable on both tiers; the
  planner may execute it on CPU at its canonical address. Policy can
  additionally mark hot bundles `KEEP_HOST_COPY` (device copy for large
  nodes, host copy for small nodes) at the price of double residency — a
  policy knob, bounded by the host arena ledger.
- **Admission rule (decode):** per node, dispatch the GPU set only if
  `n_gpu_rows × 0.257 ms × (52/BW_eff) > C_fix(n_gpu_rows)` where `C_fix` is
  a **measured** per-device table (§5.4a), not a constant. Otherwise, rows
  with a readable host copy run on CPU; rows that are DEVICE-only (no host
  copy) force dispatch regardless — this residual forcing is why policy
  should keep `KEEP_HOST_COPY` for small-node-frequent experts. Prefill
  nodes (large n_rows) always dispatch.
- M2 ships placement-driven partitioning **plus** this admission check; the
  desired-placement policy owns the longer-term balance knob
  (`vram_share(layer)` targeting `t_gpu ≈ t_cpu`).

### 5.4a M2 microbenchmark gate (r2, review-mandated; precedes ALL policy work)

Before any M3 policy code, M2 must produce, per device, p50/p99 of: plan
(snapshot+pin), first enqueue latency, kernel time, D2H, event-wait residue
after CPU barrier, and host scatter — at **1, 6, 32, 64 rows** — plus
pageable-vs-pinned activation source comparison. Output: the `C_fix` table
consumed by §5.4 admission, committed with the milestone report. Gate
G-XOVER: the admission rule reproduces measured best-of-both within 10 % on a
synthetic row-count sweep. This gate is a hard prerequisite: no policy
tuning may cite unmeasured dispatch costs.

### 5.5 Where synchronization lives (exhaustively)

1. Placement table striped mutex — plan (pin) and publish only. µs-scale.
2. Plan-published futex — worker threads wait for thread 0's partition.
3. CPU row-completion barrier — existing ggml threadpool barrier.
4. `done_event` sync by thread 0 — the *only* GPU sync per node.
5. Migration engine internal waits — never shared with inference threads.

Explicitly absent: V1's `dispatch_mu`/`acquire_dispatch` global device lock
(L3875), `idle_cv` reader-drain waits inside workers, and
`dynamic_workers_exchanging` planner stalls.

### 5.6 Prefill (M4)

Prefill uses the same node structure with large `n_rows`. Differences:
activations for GPU rows batch into fewer, larger H2D transfers; waves become
per-expert grouped GEMMs (rows grouped by expert like the stock CUDA
MUL_MAT_ID path) rather than 64-row GEMV waves. Migration is frozen during
prefill (policy: prefill phase pins the desired map; V1's prefill
no-exchange invariant, `prefill_exchanges` counter L2410, carries over as a
qualification counter). Parity target: ≥ stock `--n-cpu-moe` prefill
(31.3 tok/s baseline case) since GPU rows strictly add capacity.

---

## 6. (e) Load-time flow

### 6.1 Sequence

```
1. llama_model_load: create_tensor for ffn_*_exps resolves to expert-store
   buft (src/llama-model.cpp:1150-1215 override block extended).
2. Store sizing (r2, two-stage; review HIGH). M0 claimed arenas could be
   claimed at first `session_create` because "scheduler exists ⇒ reservations
   done". Confirmed false: in `llama_context::sched_reserve()`
   (src/llama-context.cpp) the scheduler is created and
   `ggml_backend_sched_set_moe_cache` — which fires `session_create`
   immediately (ggml-backend.cpp:1991-2020) — runs **before** KV init
   (`memory->init_full()`), fused-op resolution, and the worst-case
   pp/tg/pp `graph_reserve` sequence that allocates the ubatch-4096 compute
   buffers. Claiming "remaining VRAM" there would starve graph reservation.
   Design:
   - **Stage 1 — session created early, arenas NOT claimed.** `session_create`
     at its current call site creates the session object, validates
     registration (§2.4), wires provider callbacks, and claims **zero** device
     memory. Any plan/pin activity before stage 2 sees device quota 0 (all
     rows HOST) — this covers the reserve-phase probe graphs, which must not
     depend on placement anyway.
   - **Stage 2 — deferred post-reserve claim.** `sched_reserve()` invokes a
     new explicit callback `ggml_backend_sched_moe_cache_post_reserve(sched)`
     at its end, strictly AFTER: KV allocation succeeded and worst-case pp+tg
     graph_reserve succeeded (including the re-reserve retry paths). Only
     this callback claims per-device slot arenas = `free VRAM − reserve −
     outstanding registered reservations` (default reserve **3 GiB/device**,
     per the measured recommendation in CUDA-MOE-CACHE.md; M0's 1 GiB
     default is withdrawn). Arenas are then fixed for the session.
   - **DSpark / external-reservation ordering (r3, review HIGH).** The
     drafter is a separate `llama_context` owned by the server/fit layer;
     the target's `sched_reserve` cannot observe it, so `sched_reserve`
     placement alone does NOT order DSpark before the claim. Enforcement is
     via a process-global **arena coordinator** (one per process, keyed by
     device): before the target model's store session may claim, the
     server/fit layer **pre-registers** each dependent per-device
     reservation `{owner_tag, device, bytes}` — for DSpark, the measured
     per-device maximum it already computes before fitting
     (CUDA-MOE-CACHE.md "reserves the per-device maximum before fitting").
     Registration must happen before target context creation; the server
     owns this ordering. Target `post_reserve` then (a) subtracts all
     registered-but-incomplete reservations from claimable bytes and (b)
     **blocks (bounded, default 60 s) until every registered reservation
     reports `complete` (bytes actually allocated) or `cancelled`; timeout
     or `failed` ⇒ the target claim fails closed** (no arena, session
     unusable, clear error) rather than claiming memory a drafter needs.
     Teardown: a reservation owner that fails/cancels after target claim
     releases its registration; the store does NOT grow into freed bytes
     (arena stays fixed) — reclaim requires session recreate. Standalone
     (non-server) use has zero registrations and claims immediately.
   - **Repeated `sched_reserve` / session recreate.** `sched_reserve` destroys
     and recreates the session (ggml-backend.cpp:1998-2003). Semantics:
     session destroy releases the arenas (device copies are dropped;
     authority for every bundle must be HOST or re-readable via §3.5 — the
     store demotes-by-forget: any DEVICE-authority bundle is re-marked
     `PENDING_LOAD` against the persistent source, so no D2H flush storm);
     the new session re-claims at its own stage 2. Heat persists (model-owned),
     so re-promotion converges quickly.
   - **Multi-context arbitration: V1 scope pins to a single context.** The
     store admits one session at a time; a second concurrent
     `llama_context` over the same model **fails closed at session_create**
     with a clear error (no silent arena splitting). Sequential contexts are
     supported via the destroy/re-claim path above. Post-V1 may add explicit
     arena leasing.
   Host arena: the full-range sparse reservation of §2.1 (populated bytes =
   Σ host-placed bundles); pageable anonymous mmap (NOT pinned — ~90 GiB of
   pinned memory is untenable). Pinned memory: staging rings only
   (64 MiB/device) + activation/result rings (§5.1c).
3. load_all_data (src/llama-model-loader.cpp:1413): for each expert tensor,
   stream per-bundle-part: read_raw file range → staging → destination:
     - HOST placement: memcpy into arena at natural offset (i*nb02).
     - DEVICE placement: cudaMemcpyAsync into reserved slot via upload
       stream (reuse the existing upload_backend pinned double-buffer
       pattern, L1583-1626).
   Compute xxh3 per bundle during the staging pass (bytes are in cache).
   Build the persistent GGUF source index (§3.5) in the same pass.
   ORDERING NOTE: device slots aren't claimable until step 2's late sizing;
   loader therefore streams device-placed bundles into a host-side spill
   region ONLY if load order precedes context init. Resolution: bundles
   destined for device are loaded LAST (two-pass over weights_map), after a
   store callback confirms arena availability; if the embedding API order
   makes that impossible (model load strictly before context creation), the
   fallback is: place ALL bundles HOST at load, and let the migration engine
   bulk-promote to the desired map at first context creation (measured cost:
   ~20 GB/device over PCIe ≈ few seconds, one-time). M1 uses the fallback
   unconditionally; M2 decides whether two-phase load is worth it. The
   fallback requires host to hold... NOT all experts. See 6.2.
4. Bundle registration → placement table live; inventory registration
   (llama-model.cpp:1671) folds into the same call.
```

### 6.2 Host-capacity-constrained loading (the real constraint)

Because host cannot hold all experts (137.06 GiB routed vs 125 GiB total with
~8-10 GiB other residents), the "load all to host then promote" fallback is
**not viable for DeepSeek**; it is only the M1/OLMoE simplification. For
DeepSeek (M5), device-destined bundles MUST stream directly to VRAM.
Therefore M5 requires the two-phase order: llama.cpp's public flow does allow
deferred weight loading in principle (`load_all_data` is called from
`llm.load(...)` inside `llama_model_load`), so the design mandates:

- **Split load**: pass 1 loads all non-expert tensors + host-placed bundles
  and builds the persistent GGUF source (§3.5); expert-store marks
  device-placed bundles `PENDING_LOAD` (registered, no bytes). Pass 2 runs
  from the **stage-2 post-reserve callback** of the first context (§6.1(2)):
  a background streamer reads `PENDING_LOAD` bundles via
  `llama_expert_gguf_source::read_bundle` → pinned staging → device slot,
  hashing in staging (§4.5). No loader object is involved — the M0 reliance
  on `llama_model_loader` beyond `llama_model_load` is removed. A
  `PENDING_LOAD` bundle touched by inference before pass 2 completes blocks
  like `RECOVERING` (bounded wait) — in practice pass 2 (≈50 GiB over 4
  × PCIe, a few seconds) finishes before warmup decode.
- Accounting must show host RSS never exceeds
  `host_arena_populated + staging + non-expert weights` at any instant
  (gate G-M5-RSS, ledger in §7.5).

### 6.3 Initial placement without heat data

Priority order:

1. **Persisted heat file** if present (§7.3): place top-heat bundles on their
   layer's device until slot arena full; rest host.
2. Else **uniform prior**: per layer, fill the device slot quota with the
   lowest-index experts (arbitrary but deterministic), because with no
   information any subset is equally good and the migration engine converges
   within a few hundred tokens (measured V1 duplicate-cache warm-up supports
   this; 8 GiB reached 80-87 % steady hit rate).
3. `--n-cpu-moe N` / `-ot` overrides act as **layer-level priors**: an
   overridden-to-CPU layer starts with device quota 0 (policy may still
   promote later unless the user passes the strict flag
   `--expert-store-honor-overrides=strict`).
4. Frozen-layer designation (today's 13 GPU-static layers) becomes a policy
   input: layers whose full expert set fits the device quota are marked
   `frozen` (no migration, no per-token planning cost beyond slot lookup).

### 6.4 NUMA binding policy (r2, review-mandated)

The 52 GB/s model only holds if bindings are explicit; first-touch by a
single loader thread would land most slab pages on one die and remote access
drops effective bandwidth toward 35 GB/s (⇒ the §7.5 projection includes
this sensitivity). Policy:

- **Host arena pages: first-touch by partitioned workers.** The expert index
  space of each layer is statically partitioned across the two NUMA nodes;
  pass-1 staging memcpys for a bundle are executed by a worker bound to the
  bundle's assigned node, so first-touch places pages deliberately.
  Repopulation (demote-to-host) preserves the assignment.
- **CPU-row work: local-first stealing.** The coordinator's chunked
  self-scheduling consumes rows whose bundle pages are node-local first;
  cross-node stealing is allowed only after the local queue drains.
- **Per-GPU pinned staging/activation/result rings** are allocated on the
  NUMA node local to that GPU's PCIe root port (topology from sysfs).
- **Migration engine + verifier threads** are bound to the node of the
  memory they touch (staging ring's node for H2D hash, destination node for
  D2H hash).
- **Counters:** per-node local/remote byte counters for expert reads,
  staging traffic, and verify traffic are part of the stats line; the M3
  NUMA gate (§9) requires remote-byte fraction < 15 % under mixed execution.

### 6.5 Speculative-verify heat and admission (r2, review-mandated)

Phase tagging alone does not decide policy. Signals are split per bundle:

- `heat_decode` — accesses from accepted (committed) decode tokens;
- `heat_spec_rejected` — accesses attributable to speculative tokens later
  rejected (DSpark integration reports acceptance outcome per verify batch;
  attribution is post-hoc: verify-graph accesses start as provisional and
  are folded into `heat_decode` or `heat_spec_rejected` on acceptance);
- `verify_freq` — how often the bundle appears in verify graphs at all.

Admission is **acceptance-weighted**: promotion score ∝
`heat_decode + α · accepted_fraction · heat_spec_rejected` (default α = 0.5)
so speculative-only traffic cannot flood admission, while experts that are
genuinely hot but appear mainly in verify batches still accumulate committed
credit through accepted tokens. **Bounded promotion delay:** any bundle whose
score crosses the admission threshold must be promoted within `K` committed
tokens (default K = 256) regardless of decode-window migration freezes — the
limiter's idle windows must provide at least this much throughput (checked by
G-STALL's minimum committed-bytes clause, §7.4). M5 qualifies the acceptance
matrix explicitly (§9 M5).

---

## 7. (f) Memory accounting, observability, qualification

### 7.1 Accounting (hard budgets, checked at claim time)

Per device: `slot_arena + staging_ring + act/out rings + verifier scratch`,
claimed once, logged once, never grown (V1's grow/trim/budget-reallocation
complexity — `moe_cache_grow_device` L1893, `moe_cache_budget_reallocation`
L888, `ggml_moe_cache_trim` — is deleted). Host: `host_arena + pinned rings`.
Every allocation tagged; a `store_memory_report()` dump prints the ledger and
asserts ledger == cudaMemGetInfo delta within tolerance in debug.

### 7.2 Observability

Retain and rename V1's stats line (`moe_cache_log_stats`, L3264) with:

- per-layer: hit rate (device-row fraction), rows_cpu/rows_gpu, node wall
  time split (plan / cpu / gpu-wait / compose).
- migration: moves attempted/committed/rolled-back, bytes/s per direction,
  verify pass/fail, deferred-delete queue depth, **recovery_count**.
- store: `ggml_moe_expert_store_snapshot` (header L117-146) extended with
  authority-by-tier byte totals and unverified-bytes gauge.
- phase tags: every counter bucketed by {prefill, decode, spec-verify}. Phase
  is signaled explicitly by the caller (llama_context sets phase on the
  session around `llama_decode`; spec-verify set by the DSpark integration),
  **never inferred from n_tokens** — DSpark verify nodes are small
  multi-token and V1's `moe_cache_dynamic_prefill(session, n_tokens)`
  heuristic (L4647) is deleted.

### 7.3 Heat persistence

`~/.cache/llama.cpp/expert-heat-<model_hash>.bin`: per-bundle decayed access
counts, written at session destroy, versioned, best-effort (corrupt/missing →
uniform prior). Model hash = GGUF file identity (size + mtime + first-KB
hash), not model pointer.

### 7.4 Qualification gates (run on every milestone)

r2: gates tightened per the anchor review's circularity findings.

| Gate | Requirement |
|---|---|
| G-PARITY | **One definition per milestone, fixed up front.** M1: bitwise-identical logits vs stock CPU. M2+: token-identical greedy decode over 512 tokens × 3 distinct prompts (seeds are irrelevant under greedy; prompts vary routing instead). The milestone table states which definition applies; switching definitions mid-milestone is a gate failure. |
| G-RECOVERY | `recovery_count == 0` across the whole matrix |
| G-VERIFY | verify failures == 0 in normal runs; G-VERIFY-LAT: p99 publish→verify ≤ configured bound (§3.2) |
| G-FAULT | fault-injection matrix: corrupted copy engine (bit-flip in staging post-hash, bit-flip in dst pre-verify), injected cudaMemcpy error, injected verify mismatch. Asserts: every corruption is *detected*, rollback/RECOVERING works, the tainted-window record names the affected tokens. Honest scope: this is **detection-after-use** (§3.2), except under `--expert-store-verify=strict` where it asserts no corrupted copy is ever readable. |
| G-RSS | **Enumerated ledger**: every allocation class (host arena populated bytes + boundary pages, pinned rings, staging, descriptor pages, heat file buffers, non-expert weights, KV-host, ggml contexts, CUDA host-side allocs) is itemized; peak RSS ≤ Σ ledger + 2 %, AND absolute ceiling: total process RSS ≤ configured cap (DeepSeek M5: 110 GiB) at all times incl. load. Audited vs `/proc/self/smaps`. An allocation not in the ledger is a gate failure, not slack. |
| G-LEAK | store teardown returns VRAM/RSS to pre-load ± noise; ASAN/compute-sanitizer clean on OLMoE matrix |
| G-STALL | p99 decode inter-token time ≤ 1.5× median **while the run sustains ≥ a configured minimum of committed migration bytes/token** (default ≥ 1 bundle per 8 tokens, i.e. ≥1.6 MiB/token averaged); a run that achieves p99 by migrating nothing fails the gate. Includes the forced promote/demote churn of §3.1. |
| G-PIN | pin high-water bounded (V1 `pin-high-water` counter retained); zero pins at node end; `deferred_returns` bounded |
| G-XOVER | §5.4a admission-rule fidelity (M2+) |
| Throughput gates | every throughput comparison pins: exact prompt set, context occupancy, `--threads`/affinity mask, warm-up protocol, locked GPU clocks (`nvidia-smi -lgc`), governor, and reports mean ± 95 % CI over ≥5 runs; both arms same build flags. "≥ stock" means CI lower bound ≥ stock CI upper bound. |

Unit tests: the model-free invariant-probe pattern
(`ggml_moe_cache_test_*`, moe-cache.cuh L18-37) is retained; new probes for
publish-vs-pin linearization, per-copy deferred delete incl. canonical-address
drain (§3.1), unverified rollback, PENDING_LOAD blocking, buffer-callback
loud-fail (§2.4), and phase/acceptance attribution (§6.5).

### 7.5 DeepSeek Q8 M5 byte ledger and honest projection (r2, review HIGH)

All numbers below are measured on this branch or derived from measured
anchors; sources cited. M0's "host < 60 GiB" target and "~20 GB/device
slots" assumption are **withdrawn as infeasible** — the anchor review's
arithmetic is confirmed.

Inputs (measured):
- Bundle = 3 × 4,456,448 B = 13,369,344 B; layer = 3.187 GiB; routed total
  43×256 bundles = 137.06 GiB (`CUDA-MOE-CACHE.md`).
- 8K qualification run (Q8, split 26,7,5,5, ubatch 4096, q8_0 KV, no DSpark):
  GPU model buffers 20,579/12,744/11,203/11,920 MiB (includes 13 static
  routed layers ≈ 42,435 MiB; dense/attn/shared remainder ≈ 14,011 MiB total
  ≈ 3,503 MiB/device avg); KV total 240.25 MiB @8K; compute buffers
  1,580-1,622 MiB/device; CPU model buffer 97,920 MiB; host peak 106.3 GiB.
- 4-GPU DSpark measured fit: 53,636 MiB projected pool capacity, 57,671 MiB
  allocated, 3,072 MiB/device reserve recommended (`CUDA-MOE-CACHE.md`).

Per-GPU VRAM ledger (r3, no averages), 262K + ubatch 4096, **explicit layer
split 12/11/11/9, DSpark sidecar on CUDA3** (draft device carries fewer
layers; V2 does not need the 8K run's 26/7/5/5 skew, which existed to pack
static routed layers). Per-layer unit costs seeded from the measured 8K
breakdown: dense/attn/shared ≈ 14,011/43 = 326 MiB/layer
(layer-proportional; embed/output amortized in), KV @262K ≈ 240.25×32/43 =
178.8 MiB/layer (measured 8K KV skew 150.25/38.25/29.25/22.5 MiB is
layer-proportional, confirming linearity); compute buffers measured
1,622/1,584/1,615/1,580 MiB ≈ split-independent, budget 1,600 + rounding.

| Item (MiB) | CUDA0 (12L) | CUDA1 (11L) | CUDA2 (11L) | CUDA3 (9L + draft) |
|---|---:|---:|---:|---:|
| Physical VRAM | 24,576 | 24,576 | 24,576 | 24,576 |
| CUDA context/fragmentation | −600 | −600 | −600 | −600 |
| Dense/attn/shared (326/layer) | −3,915 | −3,589 | −3,589 | −2,936 |
| KV @262K q8_0 (178.8/layer) | −2,145 | −1,967 | −1,967 | −1,609 |
| Compute buffers (ubatch 4096) | −1,622 | −1,584 | −1,615 | −1,580 |
| DSpark sidecar | 0 | 0 | 0 | −2,048 |
| Reserve | −3,072 | −3,072 | −3,072 | −3,072 |
| Staging + rings + verifier | −160 | −160 | −160 | −160 |
| **Slot arena (ledger)** | **13,062** | **13,604** | **13,573** | **12,571** |
| per-layer arena | 1,089 | 1,237 | 1,234 | 1,397 |

Ledger total ≈ 52,810 MiB (51.6 GiB). Cross-check against measurement:
53,636 MiB measured pool capacity at 8K minus KV growth 240.25×31 =
7,448 MiB ⇒ **45.1 GiB** — the measured autofit is ≈6.5 GiB more
pessimistic than the ledger (real-world overheads the ledger's 600 MiB line
understates). **Plan with the measured-anchored number: 45 GiB total**,
i.e. apply the 45.1/51.6 ≈ 0.874 haircut per device: minima ≈
11,417/11,890/11,863/10,987 MiB ⇒ worst device ≈ 10.7 GiB, worst per-layer
arena ≈ 952 MiB ≈ 74 bundles/layer (29 %).

Coverage (from the haircut minima, not averages): 45 GiB / 137.06 GiB =
**32.8 % of routed bytes VRAM-resident** (≈3,614 of 11,008 bundles). Host
must hold the remainder: **≈92.1 GiB of experts; host expert target
92-97 GiB** (the extra is `KEEP_HOST_COPY` double residency, §5.4). Total
host RSS target ≤ 105 GiB (experts + staging + non-expert host residents),
ceiling 110 GiB (G-RSS) — comparable to today's measured 106.3 GiB peak;
the win is ownership and 262K/DSpark coexistence, not an RSS cut.

Decode projection (conservative, per token):
- Routed traffic if all-CPU: 258 bundles × 13,369,344 B = 3.449 GB ⇒ 66.3 ms
  @52 GB/s (15.1 tok/s — matches the measured ceiling) or 98.6 ms @35 GB/s
  NUMA-degraded.
- Hit fraction h is NOT byte coverage: reuse is heavy-tailed (8 GiB/device
  duplicate cache measured 80-87 %). At 32.8 % byte coverage with
  heat-optimal placement, h = 60 % is the conservative planning number,
  h = 75 % plausible; **must be measured in M3, not assumed**.
- Fixed costs: 43 nodes × 150 µs dispatch class (upper bound pending §5.4a
  measurement) = 6.5 ms; dense/attention/routing/sync ≈ 8 ms.
- Projection = residual CPU + fixed:

| BW | h=0.60 | h=0.75 |
|---|---|---|
| 52 GB/s | 26.5+6.5+8 = 41.0 ms → **24.4 tok/s** | 16.6+14.5 = 31.1 ms → 32.2 tok/s |
| 35 GB/s (NUMA-degraded) | 39.4+14.5 = 53.9 ms → **18.6 tok/s** | 24.6+14.5 = 39.1 ms → 25.6 tok/s |

M5 gate floor is set at the conservative corner: **≥ 18 tok/s** non-spec
decode (vs 15-16 today), target 24 tok/s at h=0.60/52 GB/s. DSpark
multiplies on top per acceptance (measured 70 t/s class at high acceptance
today); the M5 acceptance matrix (§9) qualifies that separately. No number
above is aspirational: each cell is arithmetic over measured anchors, and
every unmeasured input (h, C_fix, BW_eff) has a designated milestone that
measures it before the projection is trusted.

---

## 8. (g) Code carry-over vs deletion

### Carries over (adapted)

| Asset | Disposition |
|---|---|
| `ggml-moe-expert-store.{h,cpp}` ticket/pin/state core | Evolves into placement table (§3); API keeps create/register/pin/ticket shape; add authority, unverified states, deferred-delete |
| Inventory (`ggml_moe_expert_inventory_*`) + model registration (llama-model.cpp:1671-1815) | Kept; becomes bundle registration; shape/role validation reused |
| Provider seam `ggml_moe_cache_api` + CPU coordinator (ggml-cpu.c 1698-1893) | Kept structurally; `managed_wave` becomes non-blocking enqueue; `plan` answers from snapshot; legacy non-managed `begin/plan/dispatch/collect` duplicate-cache path **kept for M1 only** then deleted |
| Packed-wave packing loop + `MOE_CACHE_MAX_TOPK` ring | Kept in coordinator |
| Per-device worker/stream skeleton (`moe_cache_dynamic_worker` stream setup, staging alloc, L2224-2245) | Reused as migration-engine worker skeleton |
| Layer→device topology builder (`moe_cache_dynamic_build_topology_locked`, L2718) | Reused for layer affinity map |
| Session enter/leave scoping + scheduler wiring (`ggml_backend_sched_set_moe_cache`) | Kept |
| Stats/logging frames (L3264-3413) | Kept, re-fielded |
| Test-probe harness pattern | Kept, new probes |

### Deleted (with reason)

| Asset | Reason |
|---|---|
| madvise decommit of loader memory (`MADV_DONTNEED` at L6590/L6740, shadow trackers, `inject_madvise_failure_role`) | store owns memory; nothing to decommit-behind |
| Teardown restore (`moe_cache_static_restore_all` L1640, restore logging L3659) + full-byte-restore tests | no restore obligation |
| FNV checksums (`moe_cache_static_checksum` L1351) | replaced by xxh3 |
| Static-exclusive authority machinery (`static_model_validate` heavy path, `g_static_models`, pageable-range checks L567) | authority is a table field now |
| Synchronous exchange transactions (`moe_cache_dynamic_reserve_transaction` L5264, 512 MiB cap, `wave_values` growth, rollback L5336) | replaced by fixed rings + async migration |
| Blocking commit_pending reader-drain in worker (L2391) and `dynamic_exchange_inflight` planner stalls | replaced by deferred delete |
| Budget grow/trim/reallocation (`moe_cache_grow_device`, `moe_cache_budget_*`, `ggml_moe_cache_trim`) | fixed late-claimed arenas |
| `n_tokens>1`-style prefill heuristic (`moe_cache_dynamic_prefill` L4647) | explicit phase signal |
| Duplicate-cache LRU pools as runtime path (`moe_cache_lookup_or_queue_locked` L4358, `moe_cache_select_replacement` L4330) | subsumed by unified store (removed after M2) |

r2 correction: the fused begin path (`fused_begin` L5527 /
`managed_fused_begin`) is **no longer deleted** — it has live consumers and
measured value; see §2.5 for the keep-or-atomically-disable contract.

---

## 9. (h) Milestones

### M1 — Store-owned loading, zero behavior change (OLMoE)

- Expert-store buft; arenas; streaming load (all-HOST placement); handles;
  placement table (states `HOST_ONLY` + `RECOVERING` only); xxh3 at load;
  recovery path implemented and fault-injected.
- Runtime path unchanged: coordinator sees host pointers at natural offsets;
  existing cache modes forced off under store mode.
- **Gates:** G-PARITY (OLMoE, store vs stock, bitwise logits), G-RSS (no
  double-buffering spike during load: peak ≤ stock peak), G-LEAK, G-RECOVERY,
  load-time regression ≤ 10 %.

### M2 — GPU-resident experts + overlap decode (OLMoE, 1 GPU)

- Device slot arenas (late sizing), static initial placement (uniform prior),
  no migration; upload at pass-2 load. Pin/snapshot planning; non-blocking
  waves; single-event sync; bounce-buffer collect.
- **Gates (r2):** G-PARITY (token-identical greedy, mixed placement), G-PIN;
  **§5.4a microbenchmark gate + G-XOVER (hard prerequisite for M3 policy
  work)**; decode throughput ≥ stock CPU and ≥ V1 duplicate cache at equal
  VRAM under the pinned-conditions throughput protocol (§7.4); nsys evidence
  of CPU rows executing during GPU wave window AND of no whole-backend sync
  (§5.1d); G-STALL trivially (no migration).

### M3 — Async migration + policy (OLMoE, then 2 GPUs)

- Migration engine (§4), unverified states, deferred delete, verifier,
  rate limiter; heat/LRU policy + delayed admission; heat persistence;
  desired-map convergence loop; phase signaling plumbed (decode only active).
- **Gates (r2):** G-STALL with its minimum committed-bytes/token clause and
  forced promote/demote churn; **synchronized 4-GPU (2-GPU at this stage,
  4-GPU repeated in M5) migration-burst p99 test** (§4.4); **NUMA gate:**
  remote-byte fraction < 15 % under mixed execution, local/remote counters
  published (§6.4); G-VERIFY + G-FAULT incl. injected corruption rollback;
  G-VERIFY-LAT; hit rate ≥ V1's 80-87 % at 8 GiB equivalent; **measured h
  vs slot-bytes curve published (feeds §7.5 projection)**; cold-start
  convergence < 500 tokens to within 5 % of steady-state hit rate;
  warm-start (heat file) ≥ 95 % of steady-state hit rate in first 50 tokens.

### M4 — Prefill participation

- Grouped-GEMM prefill waves; migration freeze during prefill; explicit
  prefill phase from llama_context.
- **Gates:** prefill ≥ stock `--n-cpu-moe` baseline on the parity scenario
  that V1 failed (≥ 31.3 tok/s class, never the 4.12 regression);
  `prefill_exchanges == 0`; G-PARITY on mixed prefill+decode.

### M5 — DeepSeek V4 Flash, 4 GPUs, 262K context + DSpark

- Split load (§6.2) with direct-to-device streaming; 4-device layer
  affinity; DSpark drafter static VRAM reserved before store claim;
  spec-verify phase tag; frozen-layer policy replicating today's 13 static
  layers as a starting map.
- **Gates (r2, per §7.5 ledger):** G-M5-RSS: peak host RSS ≤ 110 GiB total
  process ceiling with the fully enumerated ledger (host expert bytes
  92-97 GiB; the M0 "< 60 GiB" target is withdrawn as infeasible);
  per-GPU VRAM ledger published and, consistent with the §7.5 12/11/11/9 +
  CUDA3-draft layout: **every device claims ≥ 10.5 GiB slot arena, total
  ≥ 44 GiB, and every layer's arena share ≥ 900 MiB (≥70 bundles/layer)**
  after KV(262K) + ubatch-4096 compute + DSpark + 3 GiB reserve
  (coexistence with a tiny/zero arena is a FAIL, closing the review's
  gameability hole); end-to-end non-spec decode ≥ 18 tok/s floor (target
  24, §7.5) under the pinned throughput protocol; synchronized 4-GPU
  migration-burst p99 test at 262K; **DSpark acceptance-length matrix at
  0/1/3/6 accepted tokens** reporting committed-token throughput, promotion
  delay ≤ K committed tokens, and acceptance-weighted admission behavior
  (§6.5); DSpark verify parity and no phase/acceptance misattribution
  (counter check); G-FAULT on the real model; 24 h soak: G-RECOVERY, G-LEAK,
  G-STALL, G-VERIFY-LAT.

Each milestone lands behind the opt-in flag; `main` behavior without the flag
is byte-identical throughout.

---

## 10. (i) Open questions, ranked by risk

1. **Q1 (high) — Hidden dereferences of expert tensor data.** Is the audit in
   §2.3(1) complete? Unknowns: third-party tools in `tools/`, server slot
   save/restore, `llama_model_save`. Mitigation: PROT_NONE debug mapping in
   M1 and a repo-wide audit task; any hit before M2 is cheap to fix.
2. **Q2 (high, narrowed in r2) — Split-load ordering vs public API.** The
   loader-lifetime problem is resolved by the persistent source (§3.5) and
   the two-stage claim (§6.1(2)); multi-context is fail-closed single-context
   in V1. Residual question: embedders that create a context on a different
   thread than the model load (pass-2 streamer must be thread-safe vs that)
   — decision memo in M1.
3. **Q3 (high) — Overlap gains on a 1950X.** The design assumes CPU rows
   proceed usefully while thread 0's GPU waves are in flight; NUMA (2 dies)
   and the coordinator's thread-0-does-plan serial section could eat the win.
   M2's nsys gate exists precisely to falsify early. Fallback lever: move
   wave enqueue to a dedicated enqueue thread so thread 0 joins row work
   sooner.
4. **Q4 (resolved in r2, §4.5)** — verify placement: hash pinned source
   during staging for H2D, host destination for D2H, sampled device-side
   hash, batched outside decode windows, duty-cycle capped. M3 compares
   the sampled-rate settings under G-STALL data.
5. **Q5 (medium) — Policy oscillation / heat decay constants.** Delayed
   admission thresholds and decay must not thrash 12.75 MiB bundles at
   1.5 ms+verify each. Needs the M3 convergence experiments; mechanism is
   insulated (rate limiter bounds damage).
6. **Q6 (medium) — P2P device↔device migration.** Patched P2P enables
   dev→dev moves (rebalancing between layers' devices is useless under strict
   layer affinity, but affinity *changes* across runs). V1 explicitly refused
   cross-device authority (L2738). Defer: host-transit only; revisit post-M5.
7. **Q7 (low) — mmap/page-cache host tier.** Could replace explicit recovery
   and cut load time; interacts badly with latency predictability (§2.1).
   Post-V1 experiment.
8. **Q8 (low) — Quantized activation format per wave vs per prefill GEMM
   group.** Reuse ggml-cuda's quantize kernels; only a perf question.
9. **Q9 (low) — Heat-file portability across quantizations of the same
   model.** Key by tensor-layout hash too; cheap to get wrong safely.

---

## Appendix A — Symbol cross-reference (V1 baseline, poc/exclusive-store-v1)

| Symbol | Location | Fate |
|---|---|---|
| `moe_cache_dynamic_worker` | moe-cache.cu:2224 | skeleton → migration worker |
| `moe_cache_dynamic_slot_state` | moe-cache.cu:335 | superseded by §3.2 states |
| `moe_cache_static_checksum` (FNV) | moe-cache.cu:1351 | deleted → xxh3 |
| `moe_cache_static_restore_all` | moe-cache.cu:1640 | deleted |
| madvise decommit | moe-cache.cu:6590,6740 | deleted |
| `moe_cache_dynamic_reserve_transaction` | moe-cache.cu:5264 | deleted |
| `moe_cache_managed_wave` / `_commit` | moe-cache.cu:5343/5437 | → non-blocking enqueue/finalize |
| `moe_cache_dynamic_prefill` (n_tokens heuristic) | moe-cache.cu:4647 | deleted → explicit phase |
| `moe_cache_budget_*`, `moe_cache_grow_device`, `ggml_moe_cache_trim` | moe-cache.cu:818-975,1893; moe-cache.cuh:16 | deleted → late fixed claim |
| CPU coordinator plan/wave loop | ggml-cpu.c:~1698-1893 | kept, overlap-restructured |
| `ggml_moe_expert_store_*` state machine | ggml-moe-expert-store.h | evolves into placement table |
| inventory registration | llama-model.cpp:1671-1815 | folds into bundle registration |
| buft override block | llama-model-loader.cpp:1150-1215 | extended: store buft + policy hints |
| `load_all_data` streaming | llama-model-loader.cpp:1413-1626 | extended: per-bundle placement |
| `--cpu-moe`/`--n-cpu-moe` | common/arg.cpp:2668-2690 | reinterpreted as policy hints |
| `ggml_backend_sched_set_moe_cache` | ggml-backend-moe-cache.h:200 | kept (session wiring) |

---

## Appendix B — r2 review disposition

All findings were re-verified against the tree at 972b21e3f before amendment.

| Review finding | Verified? | Disposition |
|---|---|---|
| Anchor HIGH: pass-2 has no live loader/handles (`llama.cpp:303-352`, dangling `model->ml` at `llama-model.cpp:1270`) | Confirmed | §3.5 persistent model-owned GGUF source; §6.2 pass-2 rewritten against it; loader used only inside `llama_model_load` |
| Anchor HIGH: `session_create` fires in `sched_reserve` before `graph_reserve`/KV | Confirmed in `llama-context.cpp::sched_reserve` (set_moe_cache precedes `memory->init_full()` and all `graph_reserve` calls) | §6.1(2) two-stage design: early session, deferred post-reserve arena claim; session-recreate + single-context fail-closed semantics defined |
| Anchor HIGH: tier pin counters allow ABA-by-location on DEVICE→HOST return | Confirmed (CPU kernel reads `base + i*nb02` unconditionally) | §3.1 per-copy pin objects, canonical-address drain rule, deferred (not blocked) returns, stall case + convergence bound documented |
| Anchor HIGH: <60 GiB host / 20 GB-device-slots infeasible for Q8 at 262K | Confirmed by measured anchors (137.06 GiB routed; 53,636 MiB measured pools at 8K; 3 GiB reserve) | §7.5 per-GPU ledger (r3: explicit 12/11/11/9 split, CUDA3 draft, minima not averages); target changed: 45 GiB VRAM slots (32.8 % coverage), host experts 92-97 GiB, RSS ceiling 110 GiB; ≥18 tok/s floor |
| Anchor MED: one-sync overlap contradicts current coordinator transactional contract | Confirmed (ggml-cpu.c:1698-2105) | §5.1a barrier protocol; §5.1b fail-closed partial-dst contract, rollback abandoned with justification |
| Anchor MED: deleting fused path breaks `managed_fused_begin` consumers | Confirmed (ggml-cpu.c:3468-3720; fusion default-on in llama-context.cpp:255-264) | §2.5: fused managed ops kept; atomic-disable fallback with accounted 2-5 % penalty |
| Anchor MED: generic tensor get/set unsafe on partially resident tensors | Confirmed (ggml-backend.cpp:304-391) | §2.4(1) loud-fail buffer callbacks |
| Anchor MED: scheduler protection depends on inventory registration ordering | Confirmed (ggml-backend.cpp:978-993, 1509-1527) | §2.4(2) registration-before-graph hard guarantee; PENDING_LOAD registered |
| Anchor MED: gates circular/gameable | Confirmed | §7.4 rewritten (enumerated G-RSS + absolute ceiling, G-STALL min committed bytes, one parity definition per milestone, pinned throughput protocol, M5 minimum arena bytes, G-FAULT) |
| Anchor LOW: unverified-readable vs parity language | Confirmed | §3.2 explicit detection-after-use stance, tainted-window record, strict mode, G-FAULT honest scope |
| Anchor LOW: sparse VA reservation obscured | Confirmed | §2.1 honest virtual-memory model (full-range reservation, MADV_FREE semantics, THP opt-out, boundary pages) |
| Perf 1-2: no measured dispatch cost; DEVICE_ONLY forces dispatch below crossover | Confirmed | §5.4 dual-readable/host-preferred + measured-cost admission rule; §5.4a M2 microbenchmark gate before policy work |
| Perf 3: M5 throughput not projected from achievable coverage | Confirmed | §7.5 conservative projection incl. 35 GB/s NUMA sensitivity, fixed costs subtracted |
| Perf 4: two-stage result placement / double activation staging | Partially — double activation staging does NOT occur as feared: quantization pass writes directly into the pinned ring (the "copy" is the quantize). Two-stage results confirmed | §5.1c ownership diagram, bytes/node counted, device-side composition → single compact D2H |
| Perf 5: per-device token buckets insufficient; non-preemptible DMA | Confirmed | §4.4 global admission, W=1 during decode, guard interval, no-issue after session_enter, M3/M5 synchronized burst p99 gates |
| Perf 6: no NUMA mechanism | Confirmed | §6.4 binding policy + local/remote counters + M3 gate |
| Perf 7: phase tag ≠ spec-verify policy | Confirmed | §6.5 split heat signals, acceptance weighting, bounded promotion delay, M5 acceptance matrix 0/1/3/6 |
| Perf 8: private stream ordering / CUDA-graph loss | Confirmed | §5.1d explicit ordering domain, capture loss accepted and measured by §5.4a; persistent kernel as designated mitigation |
| Perf 9: verify-every-migration perturbs decode | Confirmed | §4.5 staging-hash for H2D, sampled device hash, batching outside decode, duty-cycle cap |

Numeric rebuttal note: both reviews use "13.4 MiB" per bundle; the exact
value is 13,369,344 B = **12.75 MiB** (13.37 decimal MB). This *lowers*
per-token traffic to 3.449 GB (66.3 ms @52 GB/s), slightly relaxing the
reviews' arithmetic; all r2 numbers use exact bytes. No other finding was
found to be incorrect.

r3 re-review disposition (all three confirmed against code/artifacts):
(1) DSpark-first ordering was unenforceable from `sched_reserve` alone —
global arena coordinator with pre-registered dependent reservations and
fail-closed claim added in §6.1(2); (2) §7.5 averaged ledger replaced by a
per-GPU ledger (12/11/11/9 split, CUDA3 draft) with minima-derived coverage,
and the cross-check corrected: 53,636 MiB − 240.25×31 MiB = 45.1 GiB (r2's
46.4/48 GiB were overstated) ⇒ plan 45 GiB; (3) §3.5 now holds split-file
FDs for the model lifetime and roots trust in first-read content hashes;
reopen validation is diagnostic only.
