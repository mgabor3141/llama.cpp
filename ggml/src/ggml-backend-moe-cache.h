#pragma once

#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_moe_cache_config {
    size_t budget_bytes;
    size_t reserve_bytes;
    size_t minimum_slab_bytes;
    size_t min_expert_bytes;
    // 0 lets each selected device raise or lower the admission floor.
    int32_t min_expert_explicit;
    int32_t max_batch;
    int32_t min_compute_capability;
    int32_t min_devices;
    // -1 selects the provider policy; 0..8 is a fixed total per node.
    int32_t overlap_cpu_rows;
};

struct ggml_moe_cache_device_caps {
    int32_t logical_device;
    int32_t physical_device;
    int32_t compute_capability;
    // Effective admission floor for this device and configuration.
    size_t min_expert_bytes;
};

struct ggml_moe_cache_shape_caps {
    size_t scratch_bytes;
    size_t pool_bytes;
    size_t minimum_bytes;
};

struct ggml_moe_cache_tensor_desc {
    const char * name;
    const void * data;
    size_t expert_size;
    int64_t n_in;
    int64_t n_out;
    int64_t n_expert;
    int32_t type;
};

enum ggml_moe_cache_mode {
    GGML_MOE_CACHE_MODE_UNSPECIFIED = -1,
    GGML_MOE_CACHE_MODE_OFF = 0,
    GGML_MOE_CACHE_MODE_AUTO = 1,
    GGML_MOE_CACHE_MODE_ON = 2,
};

// Managed-provider contract. UNMANAGED preserves the stock/raw path. READY
// makes the provider authoritative for row classification. ERROR is fatal to
// the graph and must never fall back to the raw weight pointer.
enum ggml_moe_provider_status {
    GGML_MOE_PROVIDER_UNMANAGED = 0,
    GGML_MOE_PROVIDER_READY = 1,
    GGML_MOE_PROVIDER_ERROR = 2,
    // Valid only for an optional fused optimization. The caller must retry
    // through the authoritative managed, unfused coordinator.
    GGML_MOE_PROVIDER_NOT_APPLICABLE = 3,
};

enum ggml_moe_provider_row_location {
    GGML_MOE_PROVIDER_ROW_RAM = 0,
    GGML_MOE_PROVIDER_ROW_GPU = 1,
};

struct ggml_moe_provider_row {
    enum ggml_moe_provider_row_location location;
    int32_t slot;
};

struct ggml_moe_static_part_desc {
    const void * data;
    size_t bytes;
    int32_t type;
    int32_t pageable_cpu_buffer;
};

struct ggml_moe_static_model_desc {
    const void * model;
    int32_t inventory_arch;
    int32_t load_mode;
    const struct ggml_moe_static_part_desc * parts;
    size_t part_count;
    size_t expected_groups;
    size_t registered_groups;
    size_t expert_bundles;
    size_t rejected_groups;
};

struct ggml_moe_cache_api {
    const void * owner;
    // Called before a dynamic provider is unloaded. Implementations remove
    // process-global callbacks after all sessions have been destroyed; an
    // implementation must not return if live device authority prevents unload.
    void (*shutdown)(void);

    int (*query_config)(int automatic, size_t budget_mib, struct ggml_moe_cache_config * config);
    int (*query_device)(void * device, const struct ggml_moe_cache_config * config, struct ggml_moe_cache_device_caps * caps);
    int (*query_shape)(int wtype, int64_t n_in, int64_t n_out, int64_t n_expert, size_t expert_size, struct ggml_moe_cache_shape_caps * caps);

    // Classifies a MUL_MAT_ID weight through the model-owned inventory.
    // READY guarantees canonical host rows remain valid in this shadow slice.
    enum ggml_moe_provider_status (*classify)(
            const struct ggml_moe_cache_tensor_desc * weight);

    // Validates the complete model/allocation contract before static-exclusive
    // mode may reach inference. Returns 1 when disabled or fully validated.
    int (*static_model_validate)(
            const struct ggml_moe_static_model_desc * model);

    // Acquire the authoritative operation/source token for a managed node.
    // READY always returns a non-NULL node; any inability to do so is ERROR.
    enum ggml_moe_provider_status (*managed_begin)(
            const struct ggml_moe_cache_tensor_desc * weight,
            int64_t n_tokens, int64_t n_rows, void ** node);

    // Tri-state wrappers for managed rows. plan reports an explicit RAM/GPU
    // location for every row. dispatch/collect ERROR is graph-fatal.
    enum ggml_moe_provider_status (*managed_plan)(
            void * node, const int32_t * ids, int n_ids,
            struct ggml_moe_provider_row * rows);
    enum ggml_moe_provider_status (*managed_dispatch)(
            void * node, int wtype, int64_t n_in, int64_t n_out, int n_hits,
            const int32_t * slot_idx, const float * const * act_rows);
    enum ggml_moe_provider_status (*managed_collect)(
            void * node, int n_hits, float * const * dst_rows, int64_t n_out);
    // Dynamic-exclusive planning remains in logical chunks of at most 64 rows;
    // sparse GPU rows are packed across chunks into waves of at most 64 actual
    // hits. Unpublished output grows geometrically under a cumulative 512 MiB
    // provider-owned transaction cap; exceeding it is graph-fatal. Each wave
    // consumes the FIFO prefix that was dispatched, leaving lookahead pins in
    // order. Outputs and destinations remain private until commit; any error
    // releases all remaining pins and prevents publication.
    int (*managed_multiwave)(void * node);
    enum ggml_moe_provider_status (*managed_wave)(
            void * node, int wtype, int64_t n_in, int64_t n_out,
            int n_hits, const int32_t * slot_idx,
            const float * const * act_rows, float * const * dst_rows);
    enum ggml_moe_provider_status (*managed_wave_commit)(void * node);
    // READY returns a non-NULL node. NOT_APPLICABLE requests the managed
    // unfused coordinator. ERROR is graph-fatal and never falls back.
    enum ggml_moe_provider_status (*managed_fused_begin)(
            const struct ggml_moe_cache_tensor_desc * up,
            const struct ggml_moe_cache_tensor_desc * gate,
            int glu_op, float up_min, float up_max,
            float gate_min, float gate_max,
            const int32_t * ids, int n_rows, int64_t n_tokens,
            const float * const * act_rows, uint64_t * hit_mask,
            void ** node);

    // The scheduler owns one cache session. backends contains the scheduler's actual backend set, so the provider can use only selected CUDA devices.
    void * (*session_create)(void * const * backends, int n_backends, const struct ggml_moe_cache_config * config);
    // Called exactly after KV and worst-case graph reservations. Failure makes the context unusable.
    int    (*session_post_reserve)(void * session);
    void   (*session_destroy)(void * session);
    // NULL and dormant sessions still create a suppressing thread-local scope.
    void   (*session_enter)(void * session);
    void   (*session_leave)(void * session);

    // Begin one CPU MUL_MAT_ID node. Returns an opaque plan, or NULL when the stock CPU path should handle the complete node.
    void * (*begin)(const char * tensor_name, const void * host_base, size_t expert_size,
                    int64_t n_in, int64_t n_out, int wtype, int64_t n_expert,
                    int64_t n_tokens, int64_t n_rows);

    // Mark cache hits and enqueue bounded demand fills for misses. A nonnegative slot index means that the row may be omitted from CPU work only if dispatch subsequently succeeds.
    int (*plan)(void * node, const int32_t * ids, int n_ids, int32_t * slot_idx);

    // Dispatch all planned hit rows. Returns 1 only after the complete GPU operation has been accepted.
    // On 0, the caller must restore every row to the normal CPU mapping before worker threads start.
    int (*dispatch)(void * node, int wtype, int64_t n_in, int64_t n_out, int n_hits,
                    const int32_t * slot_idx, const float * const * act_rows);

    // Copy GPU results into dst_rows. On 0, the caller must recompute every skipped row on the CPU.
    int (*collect)(void * node, int n_hits, float * const * dst_rows, int64_t n_out);

    // Releases slot pins and all per-node ownership. Must be called exactly once for every non-NULL begin result, on every success or failure path.
    void (*end)(void * node);

    // Dispatch one fused up * GLU(gate) operation over experts resident for both tensors. This is used only after the CPU backend proves that the two MUL_MAT_ID nodes and GLU form an elidable subgraph. ids and act_rows contain n_rows flattened token-major routed rows. Returns a regular node accepted by collect/end and marks the skipped logical rows in hit_mask.
    void * (*fused_begin)(const struct ggml_moe_cache_tensor_desc * up,
                          const struct ggml_moe_cache_tensor_desc * gate,
                          int glu_op, float up_min, float up_max,
                          float gate_min, float gate_max,
                          const int32_t * ids, int n_rows, int64_t n_tokens,
                          const float * const * act_rows, uint64_t * hit_mask);

    // Host buffer mutation or teardown notification. Sessions cancel or finish any fill that still reads the supplied range before this call returns.
    void (*invalidate)(const void * base, size_t size);
};

GGML_API struct ggml_moe_cache_api ggml_moe_cache;
GGML_API void ggml_moe_cache_unregister(const void * owner);
GGML_API void ggml_backend_sched_set_moe_cache(
        ggml_backend_sched_t sched, enum ggml_moe_cache_mode mode, size_t budget_mib);
GGML_API int ggml_backend_sched_moe_cache_post_reserve(ggml_backend_sched_t sched);

#ifdef __cplusplus
}
#endif
