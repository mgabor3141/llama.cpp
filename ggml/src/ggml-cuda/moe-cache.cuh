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
int ggml_moe_cache_test_static_slab_failure(void);
int ggml_moe_cache_test_static_authorize_model(const void * tensor_data);
int ggml_moe_cache_test_static_reader_barrier(void);
int ggml_moe_cache_test_static_partial_madvise(void);

#ifdef __cplusplus
}
#endif
