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

#ifdef __cplusplus
}
#endif
