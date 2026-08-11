#pragma once

// MoE expert cache registration entry point, called from ggml_backend_cuda_reg().
// Populates ggml_moe_cache (see ggml-backend-moe-cache.h).

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void ggml_moe_cache_register(const void * owner);

// Surrender the device's cache VRAM under allocator pressure; returns bytes freed.
size_t ggml_moe_cache_trim(int device);

// Deterministic model-free invariant probe used by test-moe-cache.
int ggml_moe_cache_test_mixed_route_bundle_pin_guard(void);
int ggml_moe_cache_test_per_role_atomic_eviction(void);
int ggml_moe_cache_test_static_exclusive_pages(void);
int ggml_moe_cache_test_mxfp4_full_byte_restore(void);
int ggml_moe_cache_test_static_slab_failure(void);
int ggml_moe_cache_test_static_authorize_model(const void * tensor_data);
int ggml_moe_cache_test_static_reader_barrier(void);
int ggml_moe_cache_test_static_partial_madvise(void);
int ggml_moe_cache_test_dynamic_contention_guard(void);
int ggml_moe_cache_test_dynamic_worker_fairness(void);
int ggml_moe_cache_test_dynamic_unregister_isolation(void);
int ggml_moe_cache_test_dynamic_tracker_stress(void);
int ggml_moe_cache_test_dynamic_lru_order(void);
int ggml_moe_cache_test_dynamic_wave_cap(void);
int ggml_moe_cache_test_dynamic_packed_waves(void);
int ggml_moe_cache_test_dynamic_decode_tokens(void);
int ggml_moe_cache_test_dynamic_prefill_phase_policy(void);
int ggml_moe_cache_test_dynamic_device_isolation(void);
size_t ggml_moe_cache_test_validated_model_count(void);

#ifdef __cplusplus
}
#endif
