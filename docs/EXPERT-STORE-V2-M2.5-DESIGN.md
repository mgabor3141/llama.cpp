# Expert Store V2 — M2.5 Design: Exclusive Static Placement with Declared Budget

Status: design r1 — owner-commissioned milestone inserted between M3 (shipped,
`docs/M3-RESULTS.md`) and M4. Governing design: `docs/EXPERT-STORE-V2-DESIGN.md`
(r3). No implementation in this document. Branch baseline: `poc/expert-store-v2`
@ `20b690132`.

Scope: Linux, CUDA, `parallel=1`, opt-in. Static placement only. **Migration is
OFF and provably so (§6).** Targets: OLMoE (parity/regression fixture) and
DeepSeek V4 Flash Q8 (load-and-decode smoke on the 4×3090/125 GiB rig).

---

## 0. Problem and the approved shortcut

M2 shipped dual-readable residency only: every device copy is published with
`publish_copy_keep_host` (`ggml/src/ggml-cuda/expert-store-v2.cu:531`,
`ggml/src/ggml-expert-store-v2.h` "M2 dual-readable publish"), so the host
arena holds **100 %** of routed experts and device slots are duplicates.
DeepSeek V4 Flash Q8 has 43 × 256 × 13,369,344 B = **137.06 GiB** of routed
experts against ~110 GiB usable host RAM (r3 §7.5); it cannot load under M2/M3
semantics. r3's answer — §6.2 pass-2 streaming with `PENDING_LOAD` after a
post-reserve auto-sized claim — is M5 scope because auto-sizing requires
KV + graph reservation to have happened, i.e. a live context.

M2.5 takes the owner-approved shortcut: the operator **declares** the
per-device slot budget up front (exactly the way `--tensor-split` is
hand-tuned), which makes the placement decision computable **before the load
loop**. Device-destined bundles then stream GGUF → pinned staging → VRAM and
never occupy host pages; residency becomes **exclusive** (a bundle's bytes
exist on exactly one tier).

Target end state on the rig: ~45 GiB of experts exclusively in VRAM across 4
devices, ~92 GiB exclusively in host, **all 43 routed layers store-managed**
(the current 13 GPU-static layers included), process RSS ~92–97 GiB.

What M2.5 deliberately gives up (the tradeoff, stated once): r3 §6.1(2)'s
ordering guarantee — "the store claims only what remains after KV + worst-case
graph reservation" — is **inverted**. The store claims first (at model load,
from a declared number); KV/compute/DSpark must fit in what is left. Fail-
closed behavior and operator feedback for that inversion are specified in §1.3.

---

## 1. Declared-budget interface and the claim-time inversion

### 1.1 Interface

- Env: `LLAMA_EXPERT_STORE_BUDGET_MIB=13000,13600,13500,10500` — one entry per
  visible CUDA device, in device order (post `CUDA_VISIBLE_DEVICES`
  remapping, same convention as `--tensor-split`). A single value applies to
  all devices. `0` = no slots on that device.
- CLI: `--expert-store-budget <csv-MiB>` in `common/arg.cpp`, writing the same
  configuration (env wins if both set, with a warning — matches how
  `LLAMA_EXPERT_STORE_COVERAGE` behaves today).
- The budget is a **cap on the slot arena + fixed rings**, not a target: the
  claim allocates `min(budget, bytes needed for the placed slot count)`
  (§2.4). `LLAMA_EXPERT_STORE_COVERAGE` (percent, `expert-store-v2.cu:242`)
  remains supported for OLMoE single-device runs and is translated into an
  equivalent budget; when both are present, budget wins.
- Validation at parse time: entry count ≤ device count (missing entries = 0);
  non-negative integers; at least one entry > 0 or the mode is refused
  (declared-exclusive with zero budget everywhere is indistinguishable from
  M1 and is treated as such: pure-host exclusive load, still valid — this is
  in fact the degenerate case that must work, §5).
- Validation at claim time (per device): `budget + reserve ≤ free VRAM` with
  `reserve` = `LLAMA_EXPERT_STORE_RESERVE_MIB` (default 3 GiB, as today at
  `expert-store-v2.cu:327-339`). Violation ⇒ **model load fails** with a
  message naming the device, free bytes, and the maximum admissible budget.

New mode flag: `LLAMA_EXPERT_STORE_EXCLUSIVE=1` (CLI
`--expert-store-exclusive`). Exclusive placement is opt-in and orthogonal to
the budget (a declared budget with exclusive off keeps M2 keep-host semantics
for A/B measurement — this is required by gate G-25-RSS, §9).

### 1.2 When the arena is claimed, and coexistence with the M2 post-reserve path

Under M2.5 the device arenas are claimed **inside `llama_model_load`**, from a
new entry point invoked in `llama_model::load_tensors` immediately after
registration validation succeeds (`src/llama-model.cpp:1833`,
`ggml_expert_store_registration_validate_model`) and after the loader's data
pass has populated host placements (§4 ordering):

```
ggml_expert_store_v2_claim_declared(model, n_layers, n_experts, source, budgets[])
```

This is a renamed/parameterized `es2_post_reserve`
(`ggml/src/ggml-cuda/expert-store-v2.cu:222`): the transactional
stage/upload/publish machinery (rollback lambda at cu:394–410, `flush()` at
cu:412–427, publish phase at cu:522–545) is reused as-is, with three changes:
per-device iteration (§8.4), sizing from the declared budget instead of
`cudaMemGetInfo`-derived coverage, and `publish_copy_exclusive` instead of
`publish_copy_keep_host` (§3).

**No double-claim.** The existing post-reserve callback chain stays in place —
`llama_context::sched_reserve` still calls
`ggml_expert_store_v2_post_reserve` (`src/llama-context.cpp:826-830`).
`es2_post_reserve` already returns 1 idempotently when
`s.claimed && s.model == model` (`expert-store-v2.cu:229-231`); M2.5 extends
that check to the declared-claim state, so the context-creation callback
degenerates into a **validator**: it asserts the claim exists for this model,
re-checks `cudaMemGetInfo` against the configured reserve on each device
(diagnostic log only), and returns success. When *no* declared budget is
configured, the callback behaves exactly as in M2/M3 (auto claim at context
creation, keep-host) — the two paths are mutually exclusive by configuration,
never additive.

### 1.3 The §6.1(2) inversion: fail-closed behavior and operator feedback

r3 §6.1(2) ordered the claim strictly after KV allocation and worst-case
`graph_reserve` so the store could never starve them. M2.5 inverts this:
KV, compute buffers, and any DSpark drafter are now allocated **after** the
store's arena exists. Consequences, specified:

1. **Context creation can now fail because of the store.** If
   `memory->init_full()` or `graph_reserve` in `sched_reserve` throws/fails
   after a declared claim, that failure propagates as it does today (context
   creation throws). M2.5 adds a diagnostic hook: on any reservation failure
   in a process with a declared claim, the store prints its per-device ledger
   (arena bytes, rings, reserve) plus current `cudaMemGetInfo`, and the
   advisory line:
   `expert-store: reduce --expert-store-budget on device N by at least X MiB`
   where X = shortfall estimated from the failed allocation size when the
   backend reports it, else "unknown; retry with a smaller budget". The store
   does **not** auto-shrink and retry — fail-closed, operator decides. (Auto
   -shrink would require dropping published DEVICE-exclusive authority whose
   only other copy is the GGUF file, i.e. a partial re-load; explicitly out of
   M2.5 scope.)
2. **How the operator learns the right number.** Two supported procedures,
   documented in the results doc:
   (a) *ledger-first*: run once with budget 0; the context-creation log
   already prints KV + compute buffer sizes per device
   (`llama-context.cpp` reserve logging) and the DSpark fit layer prints its
   per-device reservation; budget = free − those − reserve. This is the same
   arithmetic as the r3 §7.5 per-GPU ledger, whose measured-anchored answer
   for the DeepSeek 262K target is ≈10.5–13.6 GiB/device; for the M2.5 8K
   smoke the KV line shrinks accordingly.
   (b) *probe*: `--expert-store-budget-probe` runs the full context-creation
   reservation with budget 0, prints the residual free VRAM per device minus
   reserve as the recommended budget, and exits. This is M2.5's cheap stand-in
   for M5's auto-sizing and reuses only code that already runs.
3. **DSpark ordering.** The r3 §6.1(2) arena-coordinator pre-registration is
   NOT built in M2.5. A declared budget subsumes it operationally: the
   operator subtracts the drafter's known per-device maximum when choosing the
   number. M2.5 records this as an accepted manual burden; the smoke gate
   (§9) runs without DSpark.

---

## 2. Pre-load placement decision

### 2.1 Inputs and timing

The placement decision runs once, inside `load_tensors`, after
`pimpl->dev_layer` is built (`src/llama-model.cpp:1367-1369`) and after bundle
registration (`src/llama-model.cpp:1788`) — i.e. all part sizes and layer
device assignments are known — and **before** the device upload pass (§4).
Inputs: heat file (`LLAMA_EXPERT_STORE_HEAT`, parser `es2_load_heat`,
`expert-store-v2.cu:130`), per-device budgets, layer→device affinity, per-
bundle part sizes from registration metadata.

Note the current geometry probe uses `pin_read` on expert 0
(`expert-store-v2.cu:271-292`); under exclusive placement a device-destined
bundle may have **no pinnable copy** at probe time depending on ordering, so
M2.5 switches the probe to registration metadata (`part_bytes` and role types
are stored at `ggml_expert_store_register_bundle`; `bundle_types` already
exposes them). This removes the only claim-path dependency on host residency.

### 2.2 Layer→device affinity

A layer's experts must live on the device that computes that layer's
MUL_MAT_ID node (the dispatch hooks own one stream/ring set per device and the
kernel reads arena-local slots). Affinity is **read from
`llama_model::dev_layer(il)`** (`src/llama-model.cpp:2178-2180`), which is the
same `splits`/`i_gpu_start` computation the graph uses
(`src/llama-model.cpp:1316-1362`, driven by `--tensor-split` /
`-ngl`). No re-derivation, no drift: whatever `-ts`/`-ngl`/`-ot` did to the
dense layer assignment, the store follows it. Layers assigned to the CPU
device get device quota 0 (all experts host) — with `-ngl 99` on DeepSeek all
43 routed layers map to one of the 4 GPUs.

Caveat handled explicitly: under M2/V1 semantics the routed MUL_MAT_ID node
for store-managed tensors runs on the **CPU backend** with GPU dispatch inside
(r3 §2.2 table, ggml-cuda row). The store's per-layer device is therefore not
"where the node is scheduled" but "which device's arena/stream the hooks use
for that layer" — M2.5 threads the layer index through `node_begin` (today the
single-device `s.device` is chosen by env, `expert-store-v2.cu:254-259`; §8.4).

### 2.3 Per-device selection from heat

For each device `d` with budget `B_d`:

1. Compute `slots_d = floor((B_d·MiB − fixed_rings_d − staging_d) / slot_stride_d)`
   where `slot_stride_d` is computed from the per-role maxima over **that
   device's layers only** (per-layer quant mixes, cf. commit `03a4378f8`;
   restricting the maxima to the device's layers avoids cross-device stride
   inflation).
2. Distribute `slots_d` across the device's layers as **per-layer quotas**
   proportional to per-layer heat mass `H_l = Σ_e heat(l,e)`, floored so no
   layer with nonzero heat gets 0 while others get >0 twice their share
   (largest-remainder apportionment; quota capped at `n_experts`).
3. Within a layer, fill the quota with the top-heat experts (the existing
   `stable_sort` at `expert-store-v2.cu:432-440`).

**Why per-layer quotas rather than one global top-K per device:** with
migration OFF, a placement mistake is permanent for the run. A global top-K
lets one hot layer consume the whole device and leaves sibling layers at 0 %
coverage — every token then pays those layers' full CPU cost, and the
per-node admission rule (§5.4) can never dispatch them. Heat-proportional
per-layer quotas bound the worst layer's residual CPU traffic. This is also
the shape M3's policy converges to (per-layer `slots_per_layer`,
`ggml_expert_store_policy_cfg`), so heat files produced by M3 runs transfer.

**The imbalance problem (one device's layers collectively colder):** budgets
are per-device and hand-declared; the store does not rebalance across devices
(that would violate affinity). If CUDA2's layers are colder than CUDA0's, the
correct response is a smaller declared budget on CUDA2 — the operator knob
already exists. The claim log prints per-device `Σ H_placed / Σ H_layer`
(placed heat coverage) precisely so the operator can see the imbalance and
retune, the same feedback loop as hand-tuning `--tensor-split`.

### 2.4 No heat file: default and rationale

Without a heat file (or with a rejected one, §7): **even per-layer fill,
lowest-index experts first** — each layer of device `d` gets
`floor(slots_d / n_layers_d)` slots (remainder to the lowest-index layers),
filled with experts `0..q-1`. This is r3 §6.3(2) extended with the even-fill
guarantee. Defense: with zero information every expert subset is equally
likely to be hot, so expected hit rate is coverage-proportional regardless of
which experts are picked; what *is* controllable is variance across layers —
even fill minimizes the worst layer's expected residual CPU bytes, which is
what bounds token latency (the per-token cost is a sum over all 43 nodes;
r3 §7.5 decode arithmetic). Unlike M3, no migration will repair a skewed
start, so determinism + uniformity beats any unfounded cleverness. The claim
log states `placement=uniform` loudly so nobody mistakes a heat-less DeepSeek
run for a tuned one.

Slot shrink rule: if the heat file plus quotas place fewer bundles than
`slots_d` (e.g. tiny model, huge budget), the arena is allocated for the
**placed** count only — budget is a cap (§1.1). With migration off, unfilled
slots are dead VRAM; do not allocate them.

### 2.5 What `--n-cpu-moe` / `-ot` become

Explicit: **ignored for routed expert tensors, with a loud one-line warning at
load.** Today the store buft already preempts overrides
(`src/llama-model-loader.cpp:1177-1189`: the store branch runs before the
`tensor_buft_overrides` loop). r3 §6.3(3) wanted them as layer-level priors
for *policy*; M2.5 has no policy engine in the loop, and honoring
`--n-cpu-moe N` as "device quota 0 for the first N layers" while the same
flag no longer changes the buft would silently double the meaning of one flag.
They keep full effect on non-routed tensors and (via `-ts`, `-ngl`) on layer
affinity. Revisit as priors when M5's policy owns placement.

---

## 3. Exclusive publish semantics

### 3.1 Placement-table semantics

New publish flavor `ggml_expert_store_publish_copy_exclusive(model, ticket)`:
valid for a DEVICE-tier ticket over a bundle that has **no live copy at all**
(the exclusive-load case: registered, host pages never populated) or whose
only live copy is HOST (the OLMoE A/B case: host copy is retired-and-reclaimed
after publish, see below). Post-state: exactly one live copy, tier DEVICE,
authority = that copy, `n_live_host == 0` (observable via
`ggml_expert_store_debug_bundle`). Contrast with the two existing flavors:
`publish_copy` retires the previous authority (M1 host-relocate),
`publish_copy_keep_host` keeps the host copy live (M2).

For the pure exclusive-load path there is deliberately **no transient host
copy to retire**: the bundle goes `registered(no bytes) → prepare_copy(DEVICE)
→ publish_exclusive`. This requires relaxing the current invariant that
`prepare_copy` operates on a bundle with a live authority — M2.5 introduces
the registered-no-authority state (r3 §6.2's `PENDING_LOAD` in all but name;
call it `PENDING_LOAD` for continuity). Rules for `PENDING_LOAD`:
`pin_read`/`pin_tensor_read` **fail** (return 0 — the stock-kernel plan
already treats pin failure as fatal, `ggml-cpu.c:2016`,
`repack.cpp:4488`); buffer callbacks over its canonical range abort (§3.2);
the only legal exits are `publish_copy_exclusive` (load succeeds) or model
teardown. The window is entirely inside `llama_model_load` — no graph can
exist yet (`llama_context` creation checks
`ggml_expert_store_registration_is_complete`, `src/llama-context.cpp:118`, and
M2.5 adds the analogous `no PENDING_LOAD remains` check there, fail-closed).

### 3.2 Host pages: never committed

Device-authoritative bundles must never commit host pages in the sparse VA
arena. Mechanism, against the M1 code:

- The arena residency bitmap and populated-bytes ledger already exist:
  per-page `resident` vector + `g_arena_populated`
  (`ggml/src/ggml-expert-store-v2.cpp:35,40`), maintained by
  `set_resident`/`prepare_host_write`/`publish_host_write`
  (`ggml-expert-store-v2.cpp:130-141`). Under exclusive load, the loader
  simply **never writes** device-destined expert slices (§4), so their pages
  are never faulted in and never marked resident. No `MADV_FREE` claw-back is
  needed on this path (r3 §2.1's demote story); the pages were never touched.
  Belt-and-braces: after the publish phase the claim asserts, per device
  bundle, `ggml_expert_store_range_resident(...) == 0` for all three parts
  and `MADV_DONTNEED`s the interior page-aligned subrange anyway (idempotent,
  covers any accidental fault-in by a stray read of a *resident-marked
  neighbor page* at bundle boundaries — the ≤1 boundary page per end stays,
  accounted as in r3 §2.1).
- **Generic access loud-fails — existing mechanism confirmed sufficient.**
  `arena_set`/`arena_get`/`cpy`/`clear` all funnel through
  `require_tensor_range` → `resident_locked` → `GGML_ABORT` on any byte
  overlapping a non-resident page (`ggml-expert-store-v2.cpp:48-66,80,90`).
  A device-exclusive bundle's range is non-resident by construction, so
  `ggml_backend_tensor_get` on it aborts with the tensor name and offsets.
  One extension: the abort message should distinguish "device-exclusive"
  from "hole/corruption" by consulting the placement table — diagnostic
  only, same fail-closed behavior. The M1 audit-hole test machinery
  (`ggml_expert_store_audit_hole`, `ggml-expert-store-v2.cpp:219`) already
  exercises exactly this path and is reused for the gate (§9).
- **RSS accounting.** `g_arena_populated` therefore equals Σ host-placed
  bundle bytes (+ boundary pages) and *excludes* device-exclusive bundles;
  `ggml_expert_store_memory_report_get` (`ggml-expert-store-v2.h`) is the
  ledger the G-25-RSS gate audits against `/proc/self/smaps` for the arena
  VMA. One correction required: `arena_alloc` currently pre-marks the whole
  logical range resident (`g_arena_populated += size`,
  `ggml-expert-store-v2.cpp:110`) because M1 loads everything to host.
  M2.5 flips the initial state to **non-resident**, with residency published
  per-slice as the loader writes (`publish_host_write` per expert slice, §4).
  This is a real behavior change to M1's buffer (clear()/full-tensor set
  paths assert full residency, `ggml-expert-store-v2.cpp:90`) and gets its
  own increment + rerun of M1 gates (§10).

### 3.3 Dual-readable interaction

Exclusive and keep-host copies coexist in one table (OLMoE A/B, and any
future partial policy): the admission rule already distinguishes them —
`device_only` rows force dispatch, dual-readable rows may run host
(`ggml_expert_store_admit_gpu_rows`, r3 §5.4; coordinator safety net at
`ggml-cpu.c:2108-2119` fails closed when a CPU-bound row is device-only).
M2.5 changes no admission semantics; it changes how often `device_only` is
true (always, for device-placed bundles).

---

## 4. Loader flow rewrite

### 4.1 Ordering inside `llama_model_load`

```
load_tensors:
  1. dev_layer built (llama-model.cpp:1367)            [affinity known]
  2. create_tensor → store buft (llama-model-loader.cpp:1177)
  3. bundle registration (llama-model.cpp:1788)        [sizes/types known]
  4. PLACEMENT DECISION (§2)  → per-bundle verdict {HOST, DEVICE(d)}
     device-destined bundles marked PENDING_LOAD
  5. load_all_data (llama-model-loader.cpp:1413+):
       per routed tensor: capture source mapping + hash workers (M1,
       loader:1440-1449,1624-1628) — UNCHANGED: hashing reads the transient
       source mapping, not the arena; every bundle's first-read xxh3 is
       captured regardless of placement.
       HOST slices: write into arena at natural offset, per expert (§4.2)
       DEVICE slices: skipped entirely (no arena write, no page commit)
  6. registration validation (llama-model.cpp:1833)
  7. DECLARED CLAIM + DEVICE UPLOAD PASS (§4.3): per device, transactional
     stage/upload/verify/publish-exclusive; PENDING_LOAD count drops to 0
  8. model ready; context creation later validates (§1.2) and reserves
     KV/compute in the remaining VRAM (§1.3)
```

### 4.2 Host path: per-expert, and the repack resolution

Today the store branch of `load_all_data` writes the **whole tensor** in one
`ggml_backend_tensor_set` (`llama-model-loader.cpp:1626`), which the buffer
routes through the repack hook when `tensor->extra` is set — and the hook
rejects partial writes (`o||n!=ggml_nbytes(t)` aborts,
`ggml-expert-store-v2.cpp:80`; hook impl `expert_store_repack_set`,
`ggml/src/ggml-cpu/repack.cpp:4849-4850`). M2 papered over the format split by
keeping both forms (host repacked + device original from GGUF, commit
`21babd05e`). Under exclusive placement a bundle exists in exactly **one**
form, so the split becomes a per-expert property, not a per-tensor one:

- **Host-placed experts hold REPACKED bytes; device-placed experts hold
  ORIGINAL bytes (in VRAM, sourced from GGUF).** A layer whose experts are
  split between the two is the normal case and is coherent because the two
  consumers never cross: CPU kernels read only HOST pins (repacked, repack
  coordinator `repack.cpp:4437-4544`), GPU kernels read only DEVICE slots
  (original, mmvq). The bundle-atomic invariant (r3 §3) is preserved — all
  three parts of one bundle share one tier and one form.
- **Required new mechanism: per-expert repack.** ggml's repack transforms are
  plane-local for 3D MoE tensors — each expert plane `[ne00,ne01]` at offset
  `i·nb02` repacks independently (the row-block interleave never crosses
  planes). M2.5 adds `repack_set_slice(tensor, expert, data, bytes)` beside
  the existing hooks (`ggml_expert_store_set_repack_hooks`,
  `ggml-expert-store-v2.h`), implemented in `repack.cpp` by invoking the
  traits repack with plane-local src/dst. The loader's store branch becomes a
  per-expert loop: for HOST experts, `prepare_host_write` →
  `repack_set_slice` (or plain memcpy when repack is off/ineligible) →
  `publish_host_write` for that slice's range; DEVICE experts: skip.
- **Fallback if a type's repack cannot be made plane-local** (audit during
  implementation; expected empty set): repack is disabled *for that tensor*
  (original bytes to host, stock kernel path — M1's stock-kernel gate proved
  this correct, `docs/M1-RESULTS.md` stock-kernel section), never disabled
  globally, and the results doc must carry the measured penalty.
- Note `arena_init_tensor` sets `tensor->extra` to the repack traits
  unconditionally (`ggml-expert-store-v2.cpp:78`, `repack.cpp:4849`);
  eligibility per tensor is decided there and must now also record the
  chosen *host form* in the registration record so the coordinators and the
  D2H-restore prohibition (§6) can check it.

### 4.3 Device path

Per device, reusing the M2 transactional claim loop verbatim in structure
(`expert-store-v2.cu:379-546`):

```
for each (layer,expert) with verdict DEVICE(d), grouped by layer:
  recovery_read(source, layer, expert) → pinned staging   [pread from the
      model-owned FDs; re-hashes staged bytes against the first-read xxh3 —
      this IS the verify step, same as M3 promote]
  cudaMemcpyAsync staging → arena slot (3 parts)          [upload stream]
  prepare_copy(DEVICE) ticket; slot_txn reserve/upload_begin
periodic flush(): stream sync = completion event; slot_txn upload_complete(verified)
after ALL uploads verified: publish phase — slot_txn publish +
  publish_copy_exclusive per ticket; any failure cancels the pending tail and
  rolls back the published prefix (rollback lambda), then FAILS THE MODEL LOAD
```

Differences from M2's claim: (a) it runs during model load — rollback
unwinds to a clean "model load failed" throw instead of "context creation
failed" (§7); (b) rollback of a *published* exclusive copy cannot
`demote_device_authority` to a host copy (there is none) — it reverts the
bundle to `PENDING_LOAD`, which then fails the load anyway (rollback exists
only to leave the table consistent for teardown); (c) staging is the same
32 MiB pinned ring per device (`expert-store-v2.cu:323`), so peak extra host
memory during the device pass is `n_devices × 32 MiB` — this is what keeps
DeepSeek's load under the RSS ceiling: at no instant does the process hold
device-destined bundle bytes beyond staging.

Ordering note: the device pass runs **after** `load_all_data` (host bytes and
hashes complete) rather than interleaved per-tensor. Rationale: a bundle
spans three tensors that arrive at different times in the tensor loop;
interleaving would need per-bundle tri-state tracking for a few seconds of
load-time win (~45 GiB over 4 links ≈ 3–4 s of PCIe, overlappable later; not
worth the complexity in M2.5). GGUF read for device bundles happens twice
(hash-capture mapping in step 5, pread in step 7); the M1 load-time gate
budget absorbs this — see gate G-25-LOAD.

### 4.4 `check_tensors`

`ggml_validate_row_data` currently validates the full tensor from the source
mapping (`llama-model-loader.cpp:1596-1601` mmap path / store branch). It
keeps validating from the **source mapping**, not the arena — placement-
independent, unchanged.

---

## 5. Coordinator implications (0 % and 100 % device layers)

Both extremes exist per-layer under declared budgets and must work:

- **0 % device (no GPU dispatch).** `m2_admit` sees no DEVICE-tier pins,
  returns host plan; hooks may be globally active but the node dispatches
  nothing. This is exactly M1/M3-at-coverage-0 behavior, already exercised
  (`docs/M2-RESULTS.md` throughput table row 0 %). No change.
- **100 % device (no CPU rows).** All routed rows of the node are DEVICE-only:
  `m2_admit` forces dispatch (device_only rule), the CPU row set is empty —
  `mmid_row_mapping` has zero rows, workers pass straight through the chunked
  loop to the barrier (the chunk self-scheduler handles zero counts), thread 0
  syncs and scatters. The M2 coordinator suite's device-only forced-dispatch
  case covers the admission side; M2.5 adds an explicit all-rows-GPU
  coordinator test (fake hooks) because no M2 runtime arm ever hit it.
- **The real gap: ring capacity on forced dispatch.** Today a GPU set larger
  than `GGML_EXPERT_STORE_V2_MAX_GPU_ROWS` (512) falls back to host copies,
  and a device-only bundle in that situation is **graph-fatal**
  (`ggml-cpu.c:2056-2063` "oversized GPU set with device-only bundle";
  `m2_admit` returns −1). Under M2.5 exclusive placement, any prefill batch
  (ubatch 512+, top-6/top-8 routing) over a device-heavy layer exceeds 512
  rows with no host copies ⇒ every prefill would abort. **M2.5 therefore must
  add ring chunking**: the coordinator splits the GPU set into ≤512-row
  chunks and loops `node_enqueue`/`node_sync_scatter` per chunk (serialized
  chunks, one event each; depth-1 rings stay sufficient because each chunk
  quiesces before the next). This costs prefill overlap efficiency (accepted;
  prefill performance is M4 scope) but converts a correctness cliff into a
  slowdown. The −1 fail-closed path remains for the impossible residue
  (chunking failure).
- **Admission rule at the extremes:** unchanged. Device-only rows force
  dispatch regardless of crossover (r3 §5.4 residual-forcing clause) — under
  exclusive placement this forcing is now the *common* case, which is
  precisely why placement quality (heat) matters more in M2.5 than in M2. The
  C_fix table and `LLAMA_EXPERT_STORE_CPU_GBPS` machinery are untouched; they
  still govern dual-readable rows in mixed A/B configurations.

Fused path (§2.5 of r3): unchanged — fusion for store-managed tensors is
already refused (`ggml-cpu.c:3664`); M2.5 does not attempt to enable it.

---

## 6. Invariants and fail-closed rules (migration provably OFF)

- **I-M25-1 (exclusivity):** every bundle has exactly one live copy after
  load; `debug_bundle.n_live == 1` and (`tier==DEVICE ⇒ n_live_host==0`).
  Asserted post-claim over all bundles (cheap table walk) and by gate.
- **I-M25-2 (migration OFF):** in exclusive mode, `LLAMA_EXPERT_STORE_M3`
  set ⇒ **hard-fail at claim** with an explicit message. Enforcement point:
  the declared-claim entry checks the env before creating any engine (the M3
  engine is only ever created inside the claim, `expert-store-v2.cu:549-604`,
  so refusing there is complete: no engine ⇒ no worker thread ⇒ no
  promote/demote/limiter path can run; `ggml_expert_store_m3_engine()` stays
  NULL and every `session_enter/commit_tokens` call is a no-op by existing
  contract). Additionally `publish_copy_keep_host`,
  `try_prepare_canonical_host` and `demote_device_authority` gain an
  exclusive-mode guard that aborts loudly — no eviction/demote path is
  *reachable*, not merely unused.
- **I-M25-3 (no host-format confusion):** a DEVICE-exclusive bundle whose
  layer uses repacked host form must never be written to the host arena in
  original form. This is why M3-style demote is forbidden outright rather
  than "allowed but discouraged": M3's D2H restore
  (`try_prepare_canonical_host` + destination hash) writes **original** GGUF
  bytes to the canonical host address, which the repack CPU kernel would then
  read as repacked garbage. (This is a latent format hazard in M3 itself
  whenever keep-host copies are absent — flagged for r3, see report.)
- **Future M3-on-exclusive (recommendation, requested):** when migration
  returns for exclusive bundles (M5), eviction must be **drop-and-re-read**:
  demote = discard the device copy (after pin drain) and mark `PENDING_LOAD`;
  re-promotion or CPU need re-reads from the verified GGUF source
  (`recovery_read`), exactly the §3.5 machinery, with the repack-slice write
  (§4.2) when the destination is host. Recommend drop-and-re-read over
  demote-to-host D2H for three reasons: (1) the format problem above — D2H
  delivers original bytes, host wants repacked; a repack-on-demote CPU pass
  adds a foreground-adjacent CPU cost per demote; (2) the GGUF source is
  already the trust root with per-bundle hashes — re-read is verified by
  construction, D2H needs its own hash pass; (3) demote bandwidth moves
  12.75 MiB over PCIe D2H + host write vs. an NVMe/page-cache pread that
  doesn't touch the PCIe direction shared with activations. Until that
  lands: hard-fail (I-M25-2).
- **I-M25-4 (single-context):** unchanged from r3 §6.1(2) — but note session
  recreate semantics simplify: the arena is model-scoped now (claimed at
  load), so a second sequential context does NOT destroy/re-claim; the
  validator path (§1.2) accepts it. A second *concurrent* model claim still
  fails closed (`expert-store-v2.cu:232-235`).

---

## 7. Failure modes

All device-pass failures reuse M2's transactional claim semantics
(`docs/M2-RESULTS.md` "Anchor HIGH — transactional arena claim",
injections `LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL[_AFTER]`,
`..._CLAIM_PUBLISH_FAIL_AFTER`) — with the one systemic change that they now
run during **model load**: the unwound state is "no model", not "no context".

| Failure | Behavior |
|---|---|
| GGUF pread error / short read mid-device-pass | `recovery_read` fails → rollback (cancel pending, revert published to `PENDING_LOAD`, free arenas/rings) → `llama_model_load` throws. No partial model. |
| xxh3 mismatch vs first-read hash (staging verify) | same as pread error; additionally logs `(layer,expert)` and file identity — this is the tamper/corruption detection path proven by the M1 fixture-tamper test. |
| device OOM during claim (`cudaMalloc` fails despite budget check — fragmentation) | `es2_free_all_locked`-class rollback on that device unwinds **all** devices' claims (all-or-nothing across devices; a partially-device-placed model with migration off would silently run degraded forever) → load fails with per-device ledger printed. |
| budget > free−reserve | fail-closed before any allocation, message names admissible maximum (§1.1). |
| partial device fill (heat places fewer than slots) | not a failure: arena shrinks to placed count (§2.4); log states placed/budgeted. |
| heat file unreadable/empty | warn + uniform prior (existing behavior, `expert-store-v2.cu:369-373`). |
| heat file mismatched model (any entry with `layer ≥ n_layers` or `expert ≥ n_experts`, or non-finite heat) | **reject the whole file** (loud warning naming the offending line) → uniform prior. Rationale: a partially-valid file from a different model silently produces adversarially bad *permanent* placement; with migration off, uniform is strictly safer than plausible-but-wrong. (Today's parser clamps nothing — this is a required hardening, `es2_load_heat`, cu:130-149.) |
| heat file stale (right model, old workload) | undetectable by construction and harmless to correctness; hit rate suffers, gates measure it. The claim log's placed-heat-coverage line (§2.3) is the operator's staleness signal. |
| context creation cannot fit after claim | context creation throws; store prints ledger + advisory (§1.3). Model remains loaded and valid: the operator may retry context creation with smaller `-c`/ubatch without reloading, since the claim is model-scoped. |
| crash/kill mid-load | process death; no persistent state exists outside the process (heat file is written on clean teardown only). |

---

## 8. DeepSeek-specific concerns

### 8.1 Scale: 256 experts/layer, 12.75 MiB bundles

Workspace sizing is already `n_as`-proportional after the M1 rereview fix
(pins/roles/valid sized by `n_as`, `ggml-cpu.c:1616-1617`,
`repack.cpp:4184,4437`; ">64-expert workspace safety PASS",
`docs/M1-RESULTS.md`). Slot count per device ≈ 10.5–13.6 GiB / 12.75 MiB ≈
840–1090 slots; the claim loop's per-bundle work (pread + hash + H2D) at
≈3,600 bundles totals ≈45 GiB read+hashed+uploaded — dominated by disk unless
page-cached; the load-time gate (G-25-LOAD) budgets this honestly rather than
pretending it is free.

### 8.2 Mixed quant types per layer

DeepSeek Q8 routed experts are uniform q8_0 in the target GGUF, but the
mechanism must not assume it: per-role maxima + LCM stride alignment already
handle per-layer type mixes (commit `03a4378f8`, `expert-store-v2.cu:263-297`).
M2.5 computes geometry per **device** over that device's layers (§2.3(1)).
The mmvq slot kernel's `slot_stride % type_size == 0` requirement is preserved
by the same LCM computation.

### 8.3 Arch gating

The store buft is currently OLMoE-only (`llama-model-loader.cpp:1177`,
`llama-model.cpp:1888`). M2.5 extends the gate to the DeepSeek arch of V4
Flash, keyed the same way (routed `ffn_{gate,up,down}_exps` only; shared
expert and dense tensors untouched). Bundle registration at
`llama-model.cpp:1776-1815` is arch-generic already (driven by the inventory
status), so the extension is the buft predicate plus fixture-free validation
that DeepSeek's shexp tensors are NOT captured.

### 8.4 Four devices, asymmetric budgets

The single-device `es2_state` (`s.device`, `s.arena`, one stream/ring set,
`LLAMA_EXPERT_STORE_DEVICE` env, cu:254-259) becomes `es2_dev_state[4]`
(arena, rings, staging, compute stream, done event, slot geometry — per
device), plus a per-layer `layer_device[]` table filled from
`llama_model::dev_layer` at claim. `node_begin` takes the layer (or the
coordinator passes the tensor and the store maps tensor→layer via
registration) and binds the node to that device's state. This is the largest
mechanical change in M2.5 and is its own increment (§10). Decode-node
concurrency stays 1 (CPU-backend serial graph), so per-device depth-1 rings
remain sufficient; four devices never have concurrent nodes under
`parallel=1`.

### 8.5 What the 13 GPU-static layers become

They cease to exist as a special case: **all 43 routed layers are
store-managed**, their tensors resolve to the store buft, and the ~41.4 GiB
they used to pin as frozen GPU-static buffers returns to the free pool that
the operator re-declares as budget. Their experts compete for slots through
heat like everyone else. Expected consequence, stated honestly: a formerly
static layer at <100 % coverage now pays CPU rows for its cold experts —
whether the global heat-directed placement beats "13 layers frozen + 30
layers CPU" is exactly what the DeepSeek smoke measures; M2.5's gate is a
floor (≥ today's 15 tok/s class), not a projection win. Re-freezing
full-coverage layers (r3 §6.3(4)) is a policy feature deferred to M5.

### 8.6 `--n-cpu-moe`/`-ot`

Ignored for routed experts with a warning (§2.5). The operator's current
DeepSeek recipe (13 static + `--n-cpu-moe`-style overrides) is replaced by:
`-ngl 99 -ts <as today>` + `--expert-store-budget ...` + optional heat file.

---

## 9. Acceptance gates

Gate-authorship rule for M2.5: gates are **pre-registered by a reviewer**
before the implementer measures. Accordingly this section defines falsifiable
criteria with thresholds and required evidence; the reviewer fixes the final
numbers/prompts/seeds in a signed pre-registration file
(`docs/reviews/m2.5-gates-prereg.md`) before any gate run, and the
implementer may not alter them. Where a threshold below says "reviewer sets
X", the stated value is this design's recommended default.

- **G-25-PARITY (OLMoE exclusive parity).** OLMoE, exclusive mode,
  ≥50 % coverage, heat placement: the M2 re-baselined criteria with the M2
  thresholds verbatim — (i) mixed p99/max |Δlogit| ≤ 2× the CPU-vs-CPU
  control envelope on held-out prompts, (ii) all top-1 divergences within the
  rounding-class margin rule with ≥7/8 top-8 overlap, (iii) paired-NLL PPL
  ratio 95 % CI within [1/1.02, 1.02]. Additionally: the M1 **bitwise** gate
  reruns at budget 0 (exclusive mode, no device slots ⇒ pure host exclusive
  must be bit-identical to M1). Evidence: manifest + per-position npz as in
  `artifacts/m2-gates/`.
- **G-25-RSS (RSS actually drops).** Same model, same coverage C, same heat
  file, two arms: M2 keep-host vs M2.5 exclusive. Criterion:
  `peakRSS(exclusive) ≤ peakRSS(keep-host) − 0.90 × device_placed_bytes`,
  peak from `/proc/self/status` VmHWM sampled by the harness, AND the store
  ledger shows `arena_populated(exclusive) = arena_populated(keep-host) −
  device_placed_bytes ± boundary-page allowance (≤ 8 KiB × bundles)`.
  Reviewer sets C (recommended 50 %; OLMoE 50 % ⇒ device_placed ≈ 2.0 GiB, so
  the effect is far above noise).
- **G-25-NOPAGES (ledger / no host pages for device bundles).** After load,
  for **every** device-exclusive bundle: (a)
  `ggml_expert_store_range_resident == 0` for all three part ranges
  (harness walks the table); (b) `/proc/self/smaps` Rss of the arena VMA ≤
  `arena_populated + boundary_pages + 2 %`; (c) `ggml_backend_tensor_get`
  overlapping a device-exclusive range aborts (subprocess test, exact
  diagnostic asserted); (d) a full decode run never faults those pages in:
  smaps Rss delta of the arena VMA over the run ≤ 2 % (this falsifies any
  hidden host materialization at runtime, not just at load).
- **G-25-DSK-SMOKE (DeepSeek load-and-decode).** DeepSeek V4 Flash Q8, 4
  devices, declared budgets totaling ≥ 40 GiB (reviewer fixes the exact
  vector from the §1.3 probe), all 43 routed layers store-managed
  (log-asserted), 8K-class context: (a) model loads and a context is created
  (fail-closed events = gate FAIL); (b) peak process RSS ≤ **100 GiB**
  throughout load and decode (reviewer may tighten toward the 92–97 target;
  the ceiling must be below today's measured 106.3 GiB peak by a margin that
  cannot be noise); (c) ≥ 512 greedy decode tokens complete with
  `recovery_count == 0`, zero verify failures, zero graph-fatal events;
  (d) decode throughput ≥ **15 tok/s** (today's CPU-ceiling class — the
  smoke proves no regression; it does NOT claim the §7.5 18–24 projection,
  which stays an M5 gate); (e) one prefill of ≥ 2048 tokens completes
  (exercises §5 ring chunking on device-heavy layers). Evidence: manifest
  with RSS timeline, store claim log, toktimes.
- **G-25-FAILCLOSED.** (a) budget > free ⇒ load fails pre-allocation with the
  admissible-maximum message; (b) injected mid-claim and publish-phase
  failures (existing envs) during a DeepSeek-class multi-device claim unwind
  to zero ledger (memory report identical before/after, all devices);
  (c) `LLAMA_EXPERT_STORE_M3=1` + exclusive ⇒ load fails with the I-M25-2
  message; (d) heat file with out-of-range entries ⇒ rejected, uniform prior
  logged, run proceeds.
- **G-25-LOAD.** OLMoE load-time regression of exclusive mode vs M1 store
  mode ≤ 10 % point / 15 % upper bound (the M1 estimator, pre-committed);
  DeepSeek load time is *reported* with a breakdown (host pass / device pass)
  but has no threshold in M2.5 — reviewer pre-registers it as report-only.
- **M1/M2 regression:** full M1 gate battery and the M2 gate battery (keep-
  host mode) rerun green — M2.5 must not break the modes it coexists with.

**Honest non-coverage statement (part of the gate doc):** M2.5 proves nothing
about 262K context (KV at 8K-class only), nothing about DSpark coexistence
(no drafter in any arm; the §6.1(2) coordinator remains unbuilt), nothing
about migration/eviction (OFF by construction), nothing about prefill
*throughput* (chunked dispatch is correctness-only), and does not validate
the §7.5 18–24 tok/s projection. Placement quality under a stale or absent
heat file is measured only incidentally (smoke floor), not gated.

---

## 10. Work breakdown (reviewable increments)

1. **Store core: exclusive semantics.** `PENDING_LOAD` state,
   `publish_copy_exclusive`, exclusive-mode guards on
   keep_host/canonical-host/demote (I-M25-2/3), non-resident-by-default arena
   init + per-slice residency publish (§3.2), diagnostic split in the abort
   message. Unit tests: state machine, guard aborts, ledger accounting,
   pin_read-fails-on-PENDING_LOAD. Rerun M1 unit + gate battery.
2. **Repack slice hook.** `repack_set_slice` in `repack.cpp`, plane-local
   audit of eligible types, per-tensor fallback recording. Unit test:
   slice-repacked layer bit-identical to whole-tensor repack for every
   OLMoE type mix.
3. **Loader rewrite.** Placement-decision module (§2, incl. heat-file
   hardening), per-expert host path, `PENDING_LOAD` marking, dev_layer
   affinity plumbing, `--n-cpu-moe`/`-ot` warning. Gate: G-25-NOPAGES (a)(b)
   on OLMoE, M1 bitwise at budget 0.
4. **Multi-device claim + device pass.** `es2_dev_state[]`, per-device
   geometry, declared-budget sizing, load-time transactional upload with
   publish-exclusive, all-or-nothing cross-device rollback, post-reserve
   callback demoted to validator (§1.2), probe flag (§1.3). Injection tests
   ported (G-25-FAILCLOSED).
5. **Coordinator: ring chunking + extremes.** ≤512-row chunk loop in both
   coordinators, all-rows-GPU and zero-rows-GPU fake-hook tests, layer→device
   node binding.
6. **OLMoE qualification.** G-25-PARITY, G-25-RSS, G-25-NOPAGES(c)(d),
   G-25-LOAD, M2 keep-host battery rerun.
7. **DeepSeek enablement + smoke.** Arch gate, heat-trace generation on the
   real model (host-only run), budget probe, G-25-DSK-SMOKE +
   G-25-FAILCLOSED(b) at scale. Results doc.

### What M2.5 does NOT deliver (M5 scope stays)

- Auto-sized arenas / post-reserve claiming of "remaining VRAM" (§6.1(2)
  stage-2 as designed) and the DSpark arena-coordinator pre-registration.
- Pass-2 background streaming with inference-concurrent `PENDING_LOAD`
  blocking (§6.2): in M2.5 `PENDING_LOAD` never survives model load.
- Migration, eviction, demote, drop-and-re-read, re-freezing, policy of any
  kind at runtime; heat is a load-time input only.
- 262K context, DSpark, spec-verify phase behavior, prefill throughput
  parity (M4), the ≥18 tok/s DeepSeek floor, NUMA gate on a multi-node BIOS
  config, 24 h soak.
- Multi-context concurrency, P2P moves, mmap host tier.

---

## Appendix — decisions where r3 was silent or conflicting

| # | Point | Decision |
|---|---|---|
| D1 | r3 has no declared-budget concept; §6.1(2) mandates post-reserve claim | Claim at model load from declared budget; post-reserve callback becomes validator; inversion + fail-closed + probe (§1) |
| D2 | §6.3 heat placement is per-layer quota-less | Heat-proportional per-layer quotas with largest-remainder floor (§2.3); no-heat default = even fill (§2.4), replacing "uniform lowest-index over a global quota" |
| D3 | §6.2 says device bundles "MUST stream directly to VRAM" but only in the pass-2/post-reserve frame | Same streaming, moved inside model load; end-of-load single device pass rather than interleaved per-tensor (§4.3) |
| D4 | r3 never reconciles repack with exclusive placement (M2 discovered the conflict) | Per-expert form split: host=repacked, device=original; new plane-local repack hook; per-tensor fallback (§4.2) |
| D5 | r3 §5.4 assumes oversized GPU sets can fall back to host copies | Impossible under exclusive; ring chunking added as a correctness requirement (§5) |
| D6 | r3 demote path is D2H-to-canonical-host | Forbidden in M2.5 (format hazard I-M25-3); future eviction recommended as drop-and-re-read via recovery_read (§6) |
| D7 | §6.3(3) makes `--n-cpu-moe`/`-ot` policy priors | Ignored-with-warning in M2.5 (§2.5) |
| D8 | heat-file trust unspecified | Whole-file rejection on any out-of-range entry (§7) |
