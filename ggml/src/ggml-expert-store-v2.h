#pragma once

#include "ggml-backend.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// M1 store-owned host arena. The entire logical range has a stable virtual
// address; residency is tracked at OS-page granularity.
GGML_API ggml_backend_buffer_type_t ggml_backend_expert_store_buffer_type(void);
typedef enum ggml_status (*ggml_expert_store_repack_init_fn)(struct ggml_tensor * tensor);
typedef int (*ggml_expert_store_repack_set_fn)(struct ggml_tensor * tensor, const void * data, size_t size);
GGML_API void ggml_expert_store_set_repack_hooks(ggml_expert_store_repack_init_fn init_fn, ggml_expert_store_repack_set_fn set_fn);
GGML_API int ggml_expert_store_v2_enabled(void);
GGML_API int ggml_expert_store_is_buffer(const ggml_backend_buffer_t buffer);
GGML_API int ggml_expert_store_set_resident(ggml_backend_buffer_t buffer, size_t offset, size_t size, int resident);
GGML_API int ggml_expert_store_prepare_host_write(ggml_backend_buffer_t buffer, size_t offset, size_t size);
GGML_API int ggml_expert_store_publish_host_write(ggml_backend_buffer_t buffer, size_t offset, size_t size);
GGML_API int ggml_expert_store_range_resident(const ggml_backend_buffer_t buffer, size_t offset, size_t size);
GGML_API size_t ggml_expert_store_page_size(void);
struct ggml_expert_store_memory_report {
    size_t arena_virtual_bytes;
    size_t arena_logical_bytes;
    size_t arena_populated_bytes;
    size_t residency_metadata_bytes;
    size_t descriptor_bytes;
    size_t protected_audit_bytes;
    size_t source_fd_count;
    size_t source_index_bytes;
    size_t source_hash_state_bytes;
};
GGML_API void ggml_expert_store_memory_report_get(struct ggml_expert_store_memory_report * report);

// Model-scoped identity fence and real bundle placement table.
GGML_API size_t ggml_expert_store_model_count(void);
GGML_API int  ggml_expert_store_model_begin(const void * model);
GGML_API void ggml_expert_store_model_end(const void * model);
GGML_API int  ggml_expert_store_expect_tensor(const void * model, const void * tensor);
GGML_API int  ggml_expert_store_register_bundle(const void * model, int32_t layer, int64_t expert,
        const int roles[3], const void * const tensors[3], void * const canonical_parts[3], const size_t part_bytes[3], const ggml_backend_buffer_t buffers[3], const size_t buffer_offsets[3]);
GGML_API int  ggml_expert_store_registration_validate_model(const void * model);
GGML_API int ggml_expert_store_audit_hole(const void * model, int32_t layer, int64_t expert);
GGML_API int  ggml_expert_store_registration_is_complete(const void * model);

struct ggml_expert_source;
struct ggml_expert_source_identity {
    uint64_t size;
    int64_t mtime_sec;
    uint64_t first_kb_xxh3;
};
GGML_API struct ggml_expert_source * ggml_expert_source_open(const char * path);
GGML_API void ggml_expert_source_close(struct ggml_expert_source * source);
GGML_API int ggml_expert_source_identity_get(const struct ggml_expert_source * source, struct ggml_expert_source_identity * out);
GGML_API int ggml_expert_source_read(struct ggml_expert_source * source, uint64_t offset, void * dst, size_t size, uint64_t * first_read_xxh3);

// Model-owned, split-aware source. File descriptors are duplicated and remain
// open until destroy. Bundle parts are read in registration order and hashed
// as one logical gate/up/down bundle.
struct ggml_expert_model_source;
GGML_API struct ggml_expert_model_source * ggml_expert_model_source_create(const int * fds, size_t n_files);
GGML_API void ggml_expert_model_source_destroy(struct ggml_expert_model_source * source);
GGML_API int ggml_expert_model_source_add_bundle_ranges(struct ggml_expert_model_source * source, uint64_t owner, int64_t expert, const size_t file_indices[3], const uint64_t offsets[3], const size_t bytes[3]);
GGML_API int ggml_expert_model_source_mark_range_hashed(struct ggml_expert_model_source * source, size_t file_index, uint64_t offset, size_t bytes);
GGML_API int ggml_expert_model_source_wait_release_range(struct ggml_expert_model_source * source, size_t file_index, uint64_t offset, size_t bytes);
GGML_API const void * ggml_expert_model_source_capture_data(struct ggml_expert_model_source * source, size_t file_index, uint64_t offset, size_t bytes);
GGML_API int ggml_expert_model_source_finish_capture(struct ggml_expert_model_source * source);
GGML_API int ggml_expert_model_source_add_part(struct ggml_expert_model_source * source, uint64_t owner, int64_t expert,
        int role, size_t file_idx, uint64_t offset, size_t size, const void * first_read_data);
GGML_API int ggml_expert_model_source_recovery_read(struct ggml_expert_model_source * source, uint64_t owner, int64_t expert,
        void * dst, size_t capacity, size_t * bytes_read);
GGML_API int ggml_expert_model_source_validate_all(struct ggml_expert_model_source * source, size_t * validated);
GGML_API size_t ggml_expert_model_source_bundle_count(const struct ggml_expert_model_source * source);

enum ggml_expert_store_tier { GGML_EXPERT_STORE_HOST = 0, GGML_EXPERT_STORE_DEVICE = 1 };
struct ggml_expert_store_pin {
    int32_t layer; int64_t expert; uint64_t copy_id; uint64_t generation;
    enum ggml_expert_store_tier tier; void * parts[3]; size_t part_bytes[3];
};
struct ggml_expert_store_ticket { int32_t layer; int64_t expert; uint64_t generation; uint64_t serial; enum ggml_expert_store_tier tier; void * parts[3]; };
GGML_API int ggml_expert_store_pin_tensor_read(const void * tensor, int64_t expert, struct ggml_expert_store_pin * pin, int * role);
GGML_API int ggml_expert_store_pin_read(const void * model, int32_t layer, int64_t expert, struct ggml_expert_store_pin * pin);
GGML_API int ggml_expert_store_unpin_read(const void * model, const struct ggml_expert_store_pin * pin);
GGML_API int ggml_expert_store_prepare_copy(const void * model, int32_t layer, int64_t expert,
        enum ggml_expert_store_tier tier, void * const parts[3], struct ggml_expert_store_ticket * ticket);
GGML_API int ggml_expert_store_publish_copy(const void * model, const struct ggml_expert_store_ticket * ticket);
GGML_API int ggml_expert_store_cancel_copy(const void * model, const struct ggml_expert_store_ticket * ticket);
GGML_API int ggml_expert_store_try_reclaim(const void * model, int32_t layer, int64_t expert);
GGML_API int ggml_expert_store_try_prepare_canonical_host(const void * model, int32_t layer, int64_t expert,
        struct ggml_expert_store_ticket * ticket);
// ggml types of the three registered role tensors (gate/up/down).
GGML_API int ggml_expert_store_bundle_types(const void * model, int32_t layer, int64_t expert, int32_t types[3]);
// Transactional-claim rollback: demote a published DEVICE authority back to
// the live HOST copy (removes the device copy). Fails when the device copy
// is pinned or no live host copy exists.
GGML_API int ggml_expert_store_demote_device_authority(const void * model, int32_t layer, int64_t expert);
// Debug/test introspection of one bundle's placement state.
struct ggml_expert_store_bundle_debug {
    uint32_t n_copies, n_live, n_retired, n_authority_live, pins_total;
    uint64_t authority_copy_id, generation;
    int32_t  authority_tier; // -1 when the authority copy is missing
    int32_t  preparing;
    uint32_t n_live_host;    // live (non-retired) verified HOST copies
};
GGML_API int ggml_expert_store_debug_bundle(const void * model, int32_t layer, int64_t expert,
        struct ggml_expert_store_bundle_debug * out);

// Dispatcher lifecycle guard: establishes the missing happens-before edge
// between node execution (coordinator thread 0) and release/teardown (any
// thread). release_drain blocks new nodes and waits for the in-flight node.
struct ggml_expert_store_lifecycle;
GGML_API struct ggml_expert_store_lifecycle * ggml_expert_store_lifecycle_init(void);
GGML_API void ggml_expert_store_lifecycle_free(struct ggml_expert_store_lifecycle * lc);
GGML_API int  ggml_expert_store_lifecycle_node_begin(struct ggml_expert_store_lifecycle * lc);
GGML_API void ggml_expert_store_lifecycle_node_end(struct ggml_expert_store_lifecycle * lc);
GGML_API void ggml_expert_store_lifecycle_release_drain(struct ggml_expert_store_lifecycle * lc);
GGML_API int  ggml_expert_store_lifecycle_released(const struct ggml_expert_store_lifecycle * lc);
GGML_API void ggml_expert_store_lifecycle_reset(struct ggml_expert_store_lifecycle * lc);

// Slot-reuse ordering contract (M3 scaffolding, used by the M2 initial
// upload): reservation -> async upload -> completion event (verified) ->
// publish -> pin drain -> old-slot reuse. Every out-of-order transition
// fails closed.
enum ggml_expert_store_slot_stage {
    GGML_EXPERT_STORE_SLOT_FREE = 0,
    GGML_EXPERT_STORE_SLOT_RESERVED,
    GGML_EXPERT_STORE_SLOT_UPLOADING,
    GGML_EXPERT_STORE_SLOT_UPLOADED,   // completion event observed, verified
    GGML_EXPERT_STORE_SLOT_PUBLISHED,
    GGML_EXPERT_STORE_SLOT_DRAINING,   // retired, waiting for pin drain
};
struct ggml_expert_store_slot_txn { int32_t stage; int32_t verified; };
GGML_API void ggml_expert_store_slot_txn_reset(struct ggml_expert_store_slot_txn * t);
GGML_API int ggml_expert_store_slot_txn_reserve(struct ggml_expert_store_slot_txn * t);
GGML_API int ggml_expert_store_slot_txn_upload_begin(struct ggml_expert_store_slot_txn * t);
GGML_API int ggml_expert_store_slot_txn_upload_complete(struct ggml_expert_store_slot_txn * t, int verified);
GGML_API int ggml_expert_store_slot_txn_publish(struct ggml_expert_store_slot_txn * t);
GGML_API int ggml_expert_store_slot_txn_retire(struct ggml_expert_store_slot_txn * t);
GGML_API int ggml_expert_store_slot_txn_reuse(struct ggml_expert_store_slot_txn * t, uint32_t outstanding_pins);

// M2 measured-cost dispatch admission.
struct ggml_expert_store_admission_costs { double fixed_us[4]; };
GGML_API int ggml_expert_store_admit_gpu_rows(int rows, int prefill, int device_only, double cpu_row_us, const struct ggml_expert_store_admission_costs * costs);
// Environment-configured admission inputs (LLAMA_EXPERT_STORE_CFIX_US,
// LLAMA_EXPERT_STORE_CPU_GBPS) with measured defaults; parsed once.
GGML_API void ggml_expert_store_admission_env(struct ggml_expert_store_admission_costs * costs, double * cpu_gbps);

// M2 dual-readable publish: publish a DEVICE copy while keeping the live
// HOST copy pinnable (KEEP_HOST_COPY, design r3 §5.4). keep_host is only
// valid for a DEVICE-tier ticket over a HOST-authority bundle.
GGML_API int ggml_expert_store_publish_copy_keep_host(const void * model, const struct ggml_expert_store_ticket * ticket);
// Pin a live (non-retired, verified) copy of the requested tier; fails when
// the bundle has no such copy. Used for host-preferred execution below the
// measured dispatch crossover.
GGML_API int ggml_expert_store_pin_tensor_read_tier(const void * tensor, int64_t expert,
        enum ggml_expert_store_tier tier, struct ggml_expert_store_pin * pin, int * role);

// M2 store-owned GPU dispatch seam. A CUDA provider registers hooks once at
// backend load; all node_* entries are called by CPU coordinator thread 0
// only. Failure after enqueue is graph-fatal fail-closed (design §5.1b).
#define GGML_EXPERT_STORE_V2_MAX_GPU_ROWS 512
struct ggml_expert_store_gpu_hooks {
    // Claims the per-device slot arena + fixed pinned rings and uploads the
    // static placement. Returns 0 on fail-closed claim failure.
    int  (*post_reserve)(const void * model, int32_t n_layers, int64_t n_experts);
    void (*release)(const void * model);
    // Nonzero when a claimed arena with at least one device slot exists.
    int  (*active)(const void * model);
    int  (*node_begin)(const void * model, int wtype, int64_t n_in, int64_t n_out, int n_rows, void ** node);
    // Async: pinned-staging activation copy, H2D, quantize, slot-indexed
    // matvec, D2H into the pinned result bounce, one recorded event.
    int  (*node_enqueue)(void * node, int n_rows, const void * const * dev_parts, const float * const * acts);
    // The single CUDA sync per node: event wait + bounce scatter into dst.
    int  (*node_sync_scatter)(void * node, int n_rows, float * const * dst_rows);
    void (*node_end)(void * node);
};
GGML_API void ggml_expert_store_set_gpu_hooks(const struct ggml_expert_store_gpu_hooks * hooks);
GGML_API const struct ggml_expert_store_gpu_hooks * ggml_expert_store_gpu_hooks_get(void);
// The persistent GGUF source supplies original-format bundle bytes for device
// upload (the host arena may hold repacked bytes).
GGML_API int ggml_expert_store_v2_post_reserve(const void * model, int32_t n_layers, int64_t n_experts,
        struct ggml_expert_model_source * source);
// Valid only during a post_reserve hook invocation.
GGML_API struct ggml_expert_model_source * ggml_expert_store_v2_gpu_source(void);

// Shared M2 coordinator helpers (thread 0 only). m2_admit applies the
// measured admission rule to the DEVICE-tier experts of one node: returns 1
// when the device set must dispatch (pins stay DEVICE), 0 when every routed
// expert is CPU-executable via live HOST pins, -1 when a CPU-bound expert has
// no readable host copy (graph-fatal for the caller). m2_host_plan demotes
// any remaining DEVICE-tier pins with CPU rows to host pins (safety net).
GGML_API int ggml_expert_store_m2_admit(const void * tensor, int n_as,
        const int64_t * matrix_row_counts, struct ggml_expert_store_pin * pins,
        int * roles, const unsigned char * valid, size_t expert_bytes, int prefill,
        int64_t * out_gpu_rows);
GGML_API int ggml_expert_store_m2_host_plan(const void * tensor, int n_as,
        const int64_t * matrix_row_counts, struct ggml_expert_store_pin * pins,
        int * roles, const unsigned char * valid);

// ==== M3: async migration engine + placement policy (design r3 §4, §6.4, §6.5) ====

// Load-time first-read xxh3 of one bundle (verify anchor for D2H demotes).
GGML_API int ggml_expert_model_source_bundle_hash(const struct ggml_expert_model_source * source,
        uint64_t owner, int64_t expert, uint64_t * xxh3);

// Phase is signaled explicitly by the caller (llama_context sets DECODE for
// n_tokens==1; PREFILL/SPEC only when the caller says so — never inferred
// from n_tokens>1, design §7.2).
enum ggml_expert_store_phase {
    GGML_EXPERT_STORE_PHASE_DECODE  = 0,
    GGML_EXPERT_STORE_PHASE_PREFILL = 1,
    GGML_EXPERT_STORE_PHASE_SPEC    = 2,
};
GGML_API void    ggml_expert_store_set_phase(int32_t phase);
GGML_API int32_t ggml_expert_store_get_phase(void);

// Global root-complex-aware rate limiter (§4.4). Pure state machine over an
// explicit clock: admission controls ISSUE only; non-preemptible DMA residue
// is bounded by sizing issues to one bundle (see design §4.4 risk note).
struct ggml_expert_store_limiter;
struct ggml_expert_store_limiter_cfg {
    double  bytes_per_sec;   // global per-direction byte budget
    double  burst_bytes;     // token-bucket capacity
    int32_t w_decode;        // in-flight per device while decode cadence active (design: 1)
    int32_t w_idle;          // in-flight per device when idle (design: 4)
    int64_t guard_floor_us;  // guard-interval floor before expected next session_enter
    int64_t idle_after_us;   // no session_enter for this long => idle (bulk) windows
    int32_t n_devices;
};
struct ggml_expert_store_limiter_counters {
    long long admitted, refused_session, refused_window, refused_guard, refused_budget, forced;
    long long admitted_bytes;
};
GGML_API void ggml_expert_store_limiter_cfg_default(struct ggml_expert_store_limiter_cfg * cfg);
GGML_API struct ggml_expert_store_limiter * ggml_expert_store_limiter_create(const struct ggml_expert_store_limiter_cfg * cfg);
GGML_API void ggml_expert_store_limiter_free(struct ggml_expert_store_limiter * l);
GGML_API void ggml_expert_store_limiter_session_enter(struct ggml_expert_store_limiter * l, int64_t t_us);
GGML_API void ggml_expert_store_limiter_session_leave(struct ggml_expert_store_limiter * l, int64_t t_us);
// force!=0 bypasses session/guard/budget refusals (bounded-promotion-delay
// clause, §6.5) but still honors the per-device in-flight window.
GGML_API int  ggml_expert_store_limiter_admit(struct ggml_expert_store_limiter * l, int64_t t_us,
        int32_t device, size_t bytes, int64_t expected_copy_us, int force);
GGML_API void ggml_expert_store_limiter_complete(struct ggml_expert_store_limiter * l, int32_t device, size_t bytes);
GGML_API void ggml_expert_store_limiter_counters_get(const struct ggml_expert_store_limiter * l,
        struct ggml_expert_store_limiter_counters * out);

// Heat/LRU policy with delayed admission (§6.5). Phase-weighted decayed heat
// per bundle; eviction candidate = coldest resident; promotion requires the
// candidate to stay above margin×victim for admit_delay committed tokens and
// becomes overdue (limiter-forcing) after max_promote_delay more.
struct ggml_expert_store_policy;
struct ggml_expert_store_policy_cfg {
    int32_t n_layers, n_experts, slots_per_layer;
    double  decay;             // per committed token multiplicative decay
    double  w_decode, w_prefill, w_spec; // phase weights (accepted decode > spec > prefill)
    double  admit_margin;      // candidate heat must exceed margin×victim heat
    int64_t admit_delay;       // committed tokens above threshold before promote
    int64_t max_promote_delay; // K: promote within K once eligible (§6.5)
};
GGML_API void ggml_expert_store_policy_cfg_default(struct ggml_expert_store_policy_cfg * cfg);
GGML_API struct ggml_expert_store_policy * ggml_expert_store_policy_create(const struct ggml_expert_store_policy_cfg * cfg);
GGML_API void ggml_expert_store_policy_free(struct ggml_expert_store_policy * p);
GGML_API void ggml_expert_store_policy_touch(struct ggml_expert_store_policy * p, int32_t layer, int32_t expert, int64_t rows, int32_t phase);
GGML_API void ggml_expert_store_policy_commit_tokens(struct ggml_expert_store_policy * p, int32_t n);
GGML_API void ggml_expert_store_policy_set_resident(struct ggml_expert_store_policy * p, int32_t layer, int32_t expert, int resident);
GGML_API int  ggml_expert_store_policy_resident(const struct ggml_expert_store_policy * p, int32_t layer, int32_t expert);
GGML_API double  ggml_expert_store_policy_heat(const struct ggml_expert_store_policy * p, int32_t layer, int32_t expert);
GGML_API int64_t ggml_expert_store_policy_tokens(const struct ggml_expert_store_policy * p);
// One migration suggestion for one layer: returns 1 and fills promote (and
// demote, or -1 when a free slot suffices); overdue out is the committed
// tokens the candidate has waited beyond eligibility (>= max_promote_delay
// => the engine must force). skip_demote excludes one (pinned) victim.
GGML_API int ggml_expert_store_policy_suggest(struct ggml_expert_store_policy * p, int32_t layer,
        int32_t free_slots, int32_t skip_demote, int32_t * promote, int32_t * demote, int64_t * overdue);
GGML_API long long ggml_expert_store_policy_overdue_max(const struct ggml_expert_store_policy * p);
// Heat persistence: text "layer expert heat" lines — the same format the M2
// static-placement loader consumes, so warm start reuses the M2 path.
GGML_API int ggml_expert_store_policy_save(const struct ggml_expert_store_policy * p, const char * path);
GGML_API int ggml_expert_store_policy_load(struct ggml_expert_store_policy * p, const char * path);

// Migration copy backend seam. The engine owns ordering (slot_txn contract),
// verification and rollback; hooks only move bytes / manage slots.
struct ggml_expert_store_migrate_hooks {
    void * backend;
    int  (*slot_acquire)(void * backend, void * dev_parts[3], void ** slot);
    void (*slot_release)(void * backend, void * slot);
    // pinned staging region (engine partitions it across in-flight ops)
    void * (*staging)(void * backend, size_t * bytes);
    // async copies; return 0 on issue failure, else set *op (freed by poll)
    int  (*h2d_begin)(void * backend, void * slot, const void * staging, const size_t part_bytes[3], void ** op);
    int  (*d2h_begin)(void * backend, void * const dev_parts[3], const size_t part_bytes[3], void * staging, void ** op);
    int  (*poll)(void * backend, void * op); // <0 error, 0 pending, >0 complete (op freed on != 0)
};

struct ggml_expert_store_engine;
struct ggml_expert_store_engine_cfg {
    int32_t n_layers, n_experts;
    int32_t max_inflight;   // bounded in-flight migration window (engine cap; limiter W also applies)
    int64_t cycle_us;       // background worker cadence
    int64_t churn_period;   // forced promote/demote churn: every N committed tokens…
    int32_t churn_bundles;  // …demote this many hottest residents (G-STALL clause)
};
struct ggml_expert_store_engine_counters {
    long long promotes, demotes_drop, demotes_restore, rolled_back, verify_fail,
              deferred_drain, deferred_limiter, forced_promotes;
    long long bytes_promoted, bytes_demoted, bytes_local, bytes_remote;
    long long inflight, pending_free;
};
GGML_API void ggml_expert_store_engine_cfg_default(struct ggml_expert_store_engine_cfg * cfg);
GGML_API struct ggml_expert_store_engine * ggml_expert_store_engine_create(const void * model,
        struct ggml_expert_model_source * source, struct ggml_expert_store_policy * policy,
        struct ggml_expert_store_limiter * limiter, const struct ggml_expert_store_migrate_hooks * hooks,
        const struct ggml_expert_store_engine_cfg * cfg);
GGML_API void ggml_expert_store_engine_free(struct ggml_expert_store_engine * e); // stops + drains first
GGML_API void ggml_expert_store_engine_start(struct ggml_expert_store_engine * e); // background worker (NUMA-bound, §6.4)
GGML_API void ggml_expert_store_engine_stop(struct ggml_expert_store_engine * e);
// Deterministic single step for tests (also what the worker calls).
GGML_API int  ggml_expert_store_engine_step(struct ggml_expert_store_engine * e, int64_t t_us);
// Registers an initially-placed bundle (claim-time upload) with its slot.
GGML_API int  ggml_expert_store_engine_note_resident(struct ggml_expert_store_engine * e, int32_t layer, int32_t expert, void * slot);
GGML_API int  ggml_expert_store_engine_resident(const struct ggml_expert_store_engine * e, int32_t layer, int32_t expert);
GGML_API int  ggml_expert_store_engine_converged(struct ggml_expert_store_engine * e);
GGML_API void ggml_expert_store_engine_counters_get(const struct ggml_expert_store_engine * e,
        struct ggml_expert_store_engine_counters * out);

// Global M3 runtime registry: the claimed backend registers its engine so the
// coordinators and llama_context can signal it without a model pointer.
GGML_API void ggml_expert_store_m3_set_engine(struct ggml_expert_store_engine * e);
GGML_API struct ggml_expert_store_engine * ggml_expert_store_m3_engine(void);
GGML_API void ggml_expert_store_session_enter(int64_t t_us); // no-op without an engine
GGML_API void ggml_expert_store_session_leave(int64_t t_us);
GGML_API void ggml_expert_store_commit_tokens(int32_t n);
// Thread-0 heat/hit plumbing from the coordinators: touches policy heat with
// the current phase and accumulates device-row hit counters.
GGML_API void ggml_expert_store_m3_touch(const struct ggml_expert_store_pin * pins,
        const unsigned char * valid, const int64_t * counts, int n_as);
GGML_API void ggml_expert_store_m3_hit_counters(int64_t * rows_total, int64_t * rows_device);

#ifdef __cplusplus
}
#endif
