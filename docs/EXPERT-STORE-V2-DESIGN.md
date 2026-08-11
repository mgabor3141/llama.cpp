# Expert Store V2: Unified RAM/VRAM Routed-Expert Memory (M0 Design)

Status: M0 design, approved-for-review. No implementation in this document.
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
   ~100+ GB > 125 GiB RAM; today only survivable because 13 layers are frozen
   GPU-static, ~44.6 GB, leaving 30 CPU layers and RSS ~105 GB, no headroom,
   no swap). madvise decommit claws pages back *after* the fact and creates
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
   bandwidth-bound at ~15-16 tok/s (top6 × 43 layers × 13.4 MiB ≈ 3.4 GB/token
   against ~52 GB/s quad-channel).

### 0.2 Hardware envelope (design targets)

| Resource | Value |
|---|---|
| GPUs | 4× RTX 3090 24 GB, patched P2P |
| CPU | Threadripper 1950X (16C/32T, 2 NUMA dies) |
| RAM | 125 GiB, ~52 GB/s effective, **no swap** |
| Model | DeepSeek V4 Flash Q8: 43 routed layers × 256 experts, top-6 |
| Bundle | gate+up+down atomic, ~13.4 MiB (Q8), 4.25 MiB (MXFP4) |
| Routed total | ~100+ GB — **host cannot hold all experts** |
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

- The store allocates, per routed tensor, a **host slab arena** sized to the
  bundles whose initial placement is HOST, plus a small **descriptor page**.
  `tensor->data` points at the arena base *as if* the tensor were fully
  resident; `tensor->buffer` is a new buffer type
  `ggml_backend_expert_store_buffer_type()` (host-flavored:
  `ggml_backend_buffer_is_host() == true`,
  usage `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`).
- **Expert slices that are host-resident are at their natural offset**
  (`i * nb02`, exactly what the stock CPU path computes). Slices that are
  device-resident are *unmapped or poisoned* in the arena — the pages are
  never populated, so RSS only pays for host-resident bundles.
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
2. **The CPU coordinator remains the single runtime consumer** of routed
   expert bytes on the host. If a future fused path (`fused_begin`,
   `moe-cache.cu:5527`) or a repack path reads outside the pin protocol, it
   reads garbage for device-resident bundles. Mitigation: the provider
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

---

## 3. (b) Bundle lifecycle state machine

Unit of state: the **bundle** (gate+up+down for one `(layer, expert)`),
identified by `ggml_moe_expert_key {owner, expert}` as today. Parts move
atomically — a bundle is never split across tiers (V1 invariant retained;
prevents partial-authority reads).

### 3.1 Per-bundle record (placement table entry)

```
bundle_entry {
    key             {model_serial, layer, expert}
    parts[3]        {role, bytes, type}          // gate/up/down
    host_loc        {arena_id, offset} | NONE
    dev_loc         {device, slot}     | NONE
    authority       HOST | DEVICE                // which copy is truth
    state           see §3.2
    generation      u64, bumped on every authority/location change
    pin_host, pin_dev  u32 reader counts
    xxh3            u64 content hash (whole bundle, computed at load)
    heat            decayed access counter (policy-owned field)
    flags           {verify_pending, recovery_count}
}
```

This evolves the existing `ggml-moe-expert-store.cpp` records (locations enum,
tickets, pins). Differences from V1: (1) `authority` is explicit rather than
implied by location; (2) an unverified-copy state exists; (3) checksums are
xxh3 (vendored, ~1 file) instead of FNV — FNV at L1351 is fine for tests but
too collision-weak and too slow per-byte to verify 13.4 MiB bundles on the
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
  is throughput-batched. Rationale: verify latency (13.4 MiB hash) must not
  sit on the migration critical path; corruption is expected-zero and handled
  by rollback.
- **Deferred delete**: the stale source copy is freed only after (1) verify
  passes AND (2) its pin count drains to zero. Readers pinned on the old
  generation keep a valid copy by construction. This replaces V1's
  `commit_pending` reader-drain *blocking wait inside the worker holding
  session->mu* (moe-cache.cu L2391-2400) with a non-blocking deferred-free
  list scanned by the migration engine.
- **Unverified is readable.** An unverified published copy may serve reads.
  If verify later fails, affected generations are recorded and the qualifier
  flags the run (§7). We accept the window because the copy engine
  (cudaMemcpy) failing silently while reporting success is not a failure mode
  we design the hot path around; verify exists to detect it, count it, and
  recover, not to prevent the first read.

### 3.3 Failure transitions

| Failure | Transition |
|---|---|
| H2D/D2H `cudaMemcpyAsync`/event error | `fail(ticket)` → source-authority state restored, destination slot reset (like `moe_cache_slot_reset`, moe-cache.cu L1835), migration retried later by engine |
| Verify mismatch on destination | rollback to source authority; if source already deleted (must be impossible by deferred delete — assert), or source verify also fails → `RECOVERING` |
| Host page corruption detected (verify of host source before delete of dev copy) | authority flips to the surviving good copy; if none → `RECOVERING` |
| `RECOVERING` | re-open GGUF (loader keeps file handles + per-bundle `{file_idx, offs, size}` from `llama_model_loader::weights_map`), `read_raw` into staging, place per current desired map, verify against load-time xxh3, increment `recovery_count`. **Qualification gate: recovery_count == 0** over the full test matrix; nonzero means a real bug. |
| Device lost / CUDA fatal | session fatal (as today: `moe_cache_fail` semantics, ERROR is graph-fatal). No silent degradation in V1. |

### 3.4 Reader interaction with `RECOVERING`

Decode: plan-time `pin_read` on a `RECOVERING` bundle blocks the planner up to
a bounded wait (default 50 ms) then graph-fatal. Prefill: same. Recovery is a
never-in-steady-state event; we do not design a fast path for it.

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
4. VERIFY    background: hash dst, compare to bundle xxh3. Pass → clear
             verify_pending. Fail → §3.3 rollback (re-acquire lock, swap
             authority back if source still on deferred list — it always is,
             delete requires verify-pass).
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

- **Bounded in-flight window:** per device, at most `W` migrations
  outstanding (default `W=4`) and at most `B` bytes in staging (default
  64 MiB ring). One prepared-but-uncopied queue of bounded length; policy
  re-diffs rather than queueing deep.
- **Rate limit / foreground yield:** engine tracks a token bucket in
  bytes/sec per PCIe direction per device. During an active MUL_MAT_ID window
  on that device (signaled by session enter/exit, cf. `session_enter/leave`,
  ggml-backend-moe-cache.h L164-168), the bucket rate drops to a decode-safe
  trickle (default: 0 during decode graph execution, refill between tokens;
  configurable to a small nonzero for long decodes). This replaces V1's
  `moe_cache_dynamic_yield_to_dispatch_waiter` (L2216) with an explicit
  budget rather than lock-fairness heuristics.
- **Victim selection** never blocks: only unpinned `*_ONLY`-state bundles are
  eligible (same as `select_slot` contract in ggml-moe-expert-store.h L169).
  Pinned victims are skipped, not waited for — the desired map will be
  reconverged next cycle.

### 4.5 Why not transactional multi-bundle moves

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

### 5.4 Load-balance policy inside a node

Row partition is placement-driven (GPU-resident → GPU), not
performance-driven, in M2. M3+ may add *spill*: if the CPU set is small and
the GPU idle, nothing changes (GPU rows are pure win); if the GPU set is so
large that the event sync dominates, the planner can demote excess GPU rows
to CPU (they're readable only on device though — demotion requires host copy,
so **demotion is not allowed**; instead policy must not over-promote).
Consequence: the desired-placement policy owns the balance knob:
`vram_share(layer)` targets `t_gpu ≈ t_cpu` where
`t_cpu ≈ (rows_cpu × bundle_bytes)/52 GB/s` and
`t_gpu ≈ kernel + H2D activations`. With 80-87 % hit rates and per-device
~20 GB of slots, the expected regime is GPU-dominant with CPU absorbing the
cold tail — precisely the concurrency V1 lacked.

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
2. Store sizing (LATE device slots): model load completes tensor creation and
   non-expert allocation; llama_context init reserves KV + graph/compute
   buffers + DSpark drafter VRAM first. Only then does the store claim
   per-device slot arenas from remaining VRAM minus a configured reserve
   (default 1 GiB/device). Mechanism: the store defers device arena
   allocation until first session_create (scheduler exists ⇒ reservations
   done), mirroring V1's budget claim (moe_cache_budget_claim, L947) but
   without the growth/trim machinery (ggml_moe_cache_trim deleted; arena is
   fixed for the run).
   Host arena: sized to Σ host-placed bundles + slack (default 2 GiB);
   pageable anonymous mmap (NOT pinned — 100 GB of pinned memory is
   untenable). Pinned memory: staging rings only (64 MiB/device) +
   activation/output rings.
3. load_all_data (src/llama-model-loader.cpp:1413): for each expert tensor,
   stream per-bundle-part: read_raw file range → staging → destination:
     - HOST placement: memcpy into arena at natural offset (i*nb02).
     - DEVICE placement: cudaMemcpyAsync into reserved slot via upload
       stream (reuse the existing upload_backend pinned double-buffer
       pattern, L1583-1626).
   Compute xxh3 per bundle during the staging pass (bytes are in cache).
   Record {file_idx, offs, size} per bundle for recovery.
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

Because host cannot hold all experts (~100+ GB routed vs 125 GiB total with
~20 GB other residents), the "load all to host then promote" fallback is
**not viable for DeepSeek**; it is only the M1/OLMoE simplification. For
DeepSeek (M5), device-destined bundles MUST stream directly to VRAM.
Therefore M5 requires the two-phase order: llama.cpp's public flow does allow
deferred weight loading in principle (`load_all_data` is called from
`llm.load(...)` inside `llama_model_load`), so the design mandates:

- **Split load**: pass 1 loads all non-expert tensors + host-placed bundles;
  expert-store marks device-placed bundles `PENDING_LOAD`. Pass 2 runs at
  first `llama_context` creation (store arena ready): stream `PENDING_LOAD`
  bundles file→staging→device directly. A `PENDING_LOAD` bundle touched by
  inference before pass 2 completes blocks like `RECOVERING` (bounded wait) —
  in practice pass 2 finishes before warmup decode.
- Accounting must show host RSS never exceeds
  `host_arena + staging + non-expert weights` at any instant (gate G-M5-RSS).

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

| Gate | Requirement |
|---|---|
| G-PARITY | Token-identical output vs stock CPU (`--n-cpu-moe` all) for greedy decode, 3 seeds × 512 tokens, per milestone model |
| G-RECOVERY | `recovery_count == 0` across the whole matrix |
| G-VERIFY | verify failures == 0; injected-fault test proves rollback works (carry over the fault-injection style of `moe_cache_fail`, L1132) |
| G-RSS | peak RSS ≤ budget ledger + 2 % at all times incl. load (DeepSeek: never near 125 GiB) |
| G-LEAK | store teardown returns VRAM/RSS to pre-load ± noise; ASAN/compute-sanitizer clean on OLMoE matrix |
| G-STALL | p99 decode inter-token time ≤ 1.5× median while migration active (proves I5) |
| G-PIN | pin high-water bounded (V1 `pin-high-water` counter retained); zero pins at node end |

Unit tests: the model-free invariant-probe pattern
(`ggml_moe_cache_test_*`, moe-cache.cuh L18-37) is retained; new probes for
publish-vs-pin linearization, deferred delete, unverified rollback,
PENDING_LOAD blocking, and phase-tag routing.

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
| Fused begin path (`fused_begin` L5527) | out of V1 scope; re-add post-M5 if profiling justifies |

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
- **Gates:** G-PARITY (mixed placement), G-PIN; decode throughput ≥ stock CPU
  and ≥ V1 duplicate cache at equal VRAM; profiler evidence of CPU rows
  executing during GPU wave window (nsys trace attached to milestone report);
  G-STALL trivially (no migration).

### M3 — Async migration + policy (OLMoE, then 2 GPUs)

- Migration engine (§4), unverified states, deferred delete, verifier,
  rate limiter; heat/LRU policy + delayed admission; heat persistence;
  desired-map convergence loop; phase signaling plumbed (decode only active).
- **Gates:** G-STALL (p99 ≤ 1.5× median with forced heavy migration),
  G-VERIFY incl. injected corruption rollback, hit rate ≥ V1's 80-87 % at
  8 GiB equivalent, cold-start convergence < 500 tokens to within 5 % of
  steady-state hit rate, warm-start (heat file) ≥ 95 % of steady-state hit
  rate in first 50 tokens.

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
- **Gates:** loads within RSS budget (G-M5-RSS: peak host < 60 GiB for expert
  path); end-to-end decode > best current config (≥ 16 tok/s floor, target
  set after M3 data); 262K-context KV + store coexist (late sizing proof);
  DSpark verify parity and no phase misclassification (counter check);
  24 h soak: G-RECOVERY, G-LEAK, G-STALL.

Each milestone lands behind the opt-in flag; `main` behavior without the flag
is byte-identical throughout.

---

## 10. (i) Open questions, ranked by risk

1. **Q1 (high) — Hidden dereferences of expert tensor data.** Is the audit in
   §2.3(1) complete? Unknowns: third-party tools in `tools/`, server slot
   save/restore, `llama_model_save`. Mitigation: PROT_NONE debug mapping in
   M1 and a repo-wide audit task; any hit before M2 is cheap to fix.
2. **Q2 (high) — Split-load ordering vs public API.** Does deferring pass-2
   to context creation violate any embedder expectation (e.g. model loaded
   then context on a different thread, or two contexts)? parallel=1 scope
   helps; needs a decision memo in M1 (design spike, no code dependency until
   M5, but the placement-table shape depends on `PENDING_LOAD` existing).
3. **Q3 (high) — Overlap gains on a 1950X.** The design assumes CPU rows
   proceed usefully while thread 0's GPU waves are in flight; NUMA (2 dies)
   and the coordinator's thread-0-does-plan serial section could eat the win.
   M2's nsys gate exists precisely to falsify early. Fallback lever: move
   wave enqueue to a dedicated enqueue thread so thread 0 joins row work
   sooner.
4. **Q4 (medium) — Device-side xxh3 verify cost/interference.** Hashing
   13.4 MiB on low-priority streams may still steal SM time during decode.
   Alternatives: verify-on-D2H-only (hash on CPU when bytes pass through
   staging; device-resident copies trusted after upload-path hash), sampled
   verification. Decide in M3 with G-STALL data.
5. **Q5 (medium) — Policy oscillation / heat decay constants.** Delayed
   admission thresholds and decay must not thrash 13.4 MiB bundles at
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
