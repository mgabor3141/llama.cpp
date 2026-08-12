# Expert Store V2 — M2.5 Design: Immutable Exclusive Placement

Status: revised design. Governing design: `docs/EXPERT-STORE-V2-DESIGN.md` r3.

## 1. Goal

DeepSeek's routed experts do not fit entirely in host RAM. M2.5 tests whether
VRAM can replace part of that host capacity while preserving mixed CPU/GPU
execution within each routed layer.

M2.5 implements static placement only:

- the operator declares an expert-slot budget for each GPU;
- hotter expert bundles are loaded into VRAM;
- remaining bundles are loaded into host RAM;
- placement is immutable for the model lifetime;
- no runtime migration or eviction is allowed.

Qualification proceeds in order: single-GPU OLMoE, coordinator correctness,
four-GPU binding, then an 8K DeepSeek smoke.

## 2. Placement model

The placement unit is one bundle:

```
(layer, expert) = gate + up + down
```

All three parts share one tier, representation, authority, and transaction.
After model load, every bundle has exactly one live copy:

- `HOST`: CPU-readable, in the CPU's required form;
- `DEVICE(d)`: GPU-readable, in original GGUF form, on the GPU assigned to
  that layer.

A layer may contain both host and device bundles. Routed rows selecting host
bundles execute on CPU; rows selecting device bundles execute on the assigned
GPU; their outputs are combined by the existing M2 coordinator model.

VRAM is primary storage in this mode, not a cache above a complete host copy.
Consequently, a device-exclusive bundle has no CPU fallback.

## 3. Opt-in and operator-declared budgets

Exclusive mode is off by default and is enabled only by the pair
`--expert-store-exclusive --expert-store-budget DEV=MiB[,DEV=MiB...]`, for
example:

```
--expert-store-exclusive --expert-store-budget 0=13000,1=13600,2=13500,3=10500
```

`DEV` is the zero-based visible-device ordinal after `CUDA_VISIBLE_DEVICES`
remapping. Entries must be unique non-negative decimal ordinals and MiB values;
every device owning a routed layer must have an entry. An omitted budget,
duplicate, unknown device, empty list, malformed value, or a list whose values
are all zero fails model load. A zero entry explicitly disables placement on
that device and is allowed only when it owns no routed layer. CLI values are
authoritative; no environment variable or legacy M2 slot setting supplements
or overrides them. The exact byte cap is `MiB * 1024 * 1024`, with overflow
rejected.

Each per-device cap includes the slot arena **and all model-derived fixed
rings**. Ring widths are computed before claiming from the loaded model's
`n_embd`, `n_expert_used`, element types, alignment, and the fixed maximum rows
per chunk; no DeepSeek/OLMoE constants are permitted. The ledger reports arena,
staging, activation, ID, result, event/metadata padding, and total charged
bytes separately. Placement uses only the remainder after these charges and
fails if fixed charges alone exceed the cap.

The multi-device claim is invoked by model loading after routed tensors have
been registered and `llama_model::dev_layer` placement is final, but before any
routed tensor data write. It reserves all per-device resources atomically.
Context creation never makes the initial claim: its post-reserve hook only
verifies the existing claim and current free-memory condition, and cannot
resize, allocate, or change placement.

If later context allocation does not fit, context creation fails with the
per-device Expert Store ledger and available VRAM. The store does not shrink
or retry automatically. Changing the expert budget requires a model reload;
reducing context or ubatch may permit context creation against the loaded
model.

Automatic sizing, 262K fitting, and DSpark reservation coordination are out
of scope.

## 4. Layer affinity and placement selection

Each routed layer uses the device already selected by
`llama_model::dev_layer`. That completed model-loader table, indexed by the
canonical transformer block index parsed/classified by the model tensor
registry (not graph order, tensor name reparsing, or a backend-local counter),
is the authoritative layer identity and device source. The identity is stored
with each registered bundle and propagated unchanged to coordinator nodes.
Heat determines which bundles within that layer are placed on that device; it
never selects another GPU. CPU-assigned layers have no device quota.

Slots are apportioned among a device's layers using deterministic per-layer
quotas:

1. If slots are fewer than eligible layers, assign one slot to the
   highest-heat layers.
2. Otherwise assign one slot to every eligible layer, then distribute the
   remainder by largest remainder of layer heat mass.
3. Within each layer, choose experts by descending heat.
4. Break ties by lower layer index, then lower expert index.

Malformed, non-finite, negative, or out-of-range heat rejects the whole file.
Without valid heat, quotas are distributed as evenly as possible and the
lowest expert indices are selected.

`--n-cpu-moe` and routed-expert `-ot` overrides are ignored with a warning in
this mode. Non-routed tensors retain their normal behavior.

## 5. Weight representations

CPU repacking changes the byte layout of eligible tensors. GPU slots consume
original GGUF bytes. Therefore:

- host bundles contain CPU-repacked bytes when repacking is eligible;
- device bundles contain original GGUF bytes;
- representation is recorded in bundle metadata.

The relevant Q4_K, Q6_K, and MXFP4 repack transforms operate independently on
expert planes. M2.5 adds a plane-local repack hook and verifies, for every
eligible type, that repacking experts separately is bit-identical to
whole-tensor repacking.

If a tensor cannot be safely repacked plane-by-plane, that tensor remains in
original host form and uses the stock CPU kernel. The fallback and its measured
cost must be reported.

Raw device bytes must never be published as repacked host bytes. This also
means M3's canonical D2H restore is forbidden for repacked tensors.

## 6. Loader and publication protocol

The loader first registers bundle geometry and source ranges, then computes
placement before writing routed weights.

For a host bundle:

```
GGUF source -> prepare host pages -> plane-local repack/copy
            -> publish host write -> publish HOST authority
```

For a device bundle:

```
GGUF source -> bounded pinned staging -> verify against load-time hash
            -> asynchronous H2D -> completion -> publish DEVICE authority
```

Device bundles never pass through the host arena. In exclusive mode every
registration creates `PENDING_LOAD` with **no authority**; registration itself
may not inherit or publish host authority. Pins and generic buffer access fail
closed while a bundle is pending. The first successful bundle-atomic publish,
after its bytes are complete and verified, establishes either `HOST` or
`DEVICE(d)` authority.

A final loader validation, immediately before the model can be returned,
requires every expected gate/up/down bundle to be registered, published once,
and non-pending, with exactly one authority and the planned representation.
Any missing or pending bundle is a load failure.

Publication is bundle-atomic. A load succeeds only after every host and device
bundle is verified and published. Before any exclusive publication, failure
releases the whole multi-device claim. After the first exclusive publication,
any read, hash, allocation, upload, publication, or final-validation failure
runs the ordinary **whole failed-model teardown**: drain work, destroy every
per-device state, unpublish/release all bundles and claims, then fail model
load. Rollback never demotes a device bundle, creates a host fallback, or
returns a partial/degraded model.

## 7. Host arena residency

The host arena reserves virtual address space but starts non-resident. Pages
become resident only when a host bundle is written and published.

Generic set/get/copy/clear operations over non-resident ranges abort. Ledger
accounting tracks committed pages rather than logical arena size. Qualification
must compare the ledger with the arena VMAs in `/proc/<pid>/smaps`.

If natural tensor layout causes host and device bundles to share boundary
pages, those pages are explicitly accounted as boundary overhead. Interior
pages belonging only to device bundles must remain uncommitted before and
after decode. Page alignment may be used if compatible with tensor strides.

## 8. Coordinator requirements

The M2 mixed CPU/GPU coordinator is retained, but device-exclusive rows must
execute on their assigned GPU. Shape refusal, inactive dispatch, or hidden CPU
fallback is graph-fatal for those rows.

The maximum rows per chunk is fixed at 512, but ring byte widths are derived
from model geometry as specified in §3. GPU row sets larger than 512 are
**forcibly admitted** and split into consecutive chunks; oversize is not a
shape-refusal or CPU-fallback reason. Each chunk completes:

```
node_begin -> enqueue -> sync/scatter -> node_end
```

before the depth-one rings are reused. While GPU chunk `k` runs, the CPU may
compute only the disjoint host-authority rows for that same node; it may not
compute device-authority rows or advance/reuse the node's rings. Scatter and
`node_end` wait for both sides, preserving one output per input row. Both stock
and repack coordinators implement this loop.

Backend hooks return distinguishable outcomes: `INACTIVE` (exclusive mode does
not own this node), `HANDLED` (including forced/chunked execution), and `FATAL`
(contract, enqueue, sync, or scatter failure). Callers may use the stock path
only for `INACTIVE`; `FATAL` fails the graph and emits no token. In exclusive
mode, refusal of an owned device row for shape/capacity reasons is `FATAL`,
never `INACTIVE`.

## 9. Four-device state

The current single `es2_state` becomes one state per used GPU, each owning:

- slot arena and geometry;
- upload/compute stream and completion event;
- staging, activation, ID, and result rings;
- lifecycle, fatal state, and counters.

The coordinator passes the authoritative stored layer identity from §4. The
backend resolves that identity through the immutable model placement table,
rejects disagreement with graph metadata, validates every device pointer
against that device's arena, and dispatches only there. Cross-GPU and P2P
expert access are out of scope.

## 10. Migration is hard-off

Exclusive static mode cannot coexist with M3 or any migration option. The
conflict fails during model load before an engine or worker is created.
Keep-host publication, canonical-host restoration, demotion, and engine
registration are guarded while the mode is active.

Placement generations and authorities remain unchanged from successful model
load through teardown.

Independently of M2.5/M3 compilation or runtime flags, the common publication
API must unconditionally reject retiring the last valid representation of a
live bundle: device authority cannot be removed unless a verified compatible
host representation already exists, and repacked host authority cannot be
synthesized from raw device bytes. This is a forward-safety invariant in the
shared state machine, not migration support; M2.5 does not import an M3 engine,
worker, policy, demotion, or restore path.

## 11. Implementation sequence

1. **Single-GPU OLMoE exclusive loading**
   - pending-load state and exclusive publication;
   - non-resident host arena;
   - plane-local repack;
   - transactional rollback and no-migration guards.
2. **Coordinator correctness**
   - all-device and all-host layer extremes;
   - mandatory device execution;
   - <=512-row chunking in stock and repack paths.
3. **Four-GPU plumbing**
   - per-device states and budgets;
   - layer-to-device binding;
   - all-device rollback.
4. **DeepSeek MXFP4 enablement**
   - all 43 routed layers store-managed;
   - 8K load, prefill, and decode smoke.

Each stage must pass its preregistered gates before work proceeds to the next.

## 12. Acceptance and non-coverage

Binding criteria live in `docs/M2.5-GATES-PREREGISTERED.md`. At minimum they
cover:

- OLMoE parity using M2's calibration/held-out definition unchanged;
- proof that device-exclusive host pages are not committed;
- immutable placement and absence of migration;
- load/hash/OOM/budget/heat failure injection;
- chunking and four-device binding;
- rerun of all M1 and M2 gates unchanged;
- an exact 8K DeepSeek load, prefill, and decode smoke.

M2.5 makes no claim about 262K context, DSpark, migration, dynamic policy,
P2P movement, multi-context concurrency, prefill throughput parity, or
production readiness.

## 13. Future dynamic placement

A later milestone may use available RAM for selective duplication:

- cold: HOST only;
- warm: HOST + DEVICE;
- constrained hot: DEVICE only.

The migration protocol remains:

```
prepare destination -> copy/re-read and repack -> verify -> complete
-> atomically publish -> drain old readers -> retain or reclaim old copy
```

Dual-resident bundles can demote by switching to their valid host copy.
Device-only bundles require a verified host-form replacement before device
authority is retired. Async transfer and generation-qualified atomic
publication remain the intended foundation, but no part of that runtime
policy is delivered by M2.5.
