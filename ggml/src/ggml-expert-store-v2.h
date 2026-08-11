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
GGML_API int ggml_expert_store_v2_enabled(void);
GGML_API int ggml_expert_store_is_buffer(const ggml_backend_buffer_t buffer);
GGML_API int ggml_expert_store_set_resident(ggml_backend_buffer_t buffer, size_t offset, size_t size, int resident);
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

// Registration fence used by session creation. Store tensors are counted at
// init_tensor and must be registered before a graph/session can be created.
GGML_API void ggml_expert_store_registration_reset(void);
GGML_API void ggml_expert_store_registration_note(size_t tensors);
GGML_API int  ggml_expert_store_registration_complete(void);
GGML_API int  ggml_expert_store_registration_validate(void);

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
GGML_API int ggml_expert_model_source_add_part(struct ggml_expert_model_source * source, uint64_t owner, int64_t expert,
        size_t file_idx, uint64_t offset, size_t size, const void * first_read_data);
GGML_API int ggml_expert_model_source_add_bundle(struct ggml_expert_model_source * source, uint64_t owner, int64_t expert, const size_t file_idx[3], const uint64_t offset[3], const size_t size[3], const void * const first_read_data[3]);
GGML_API int ggml_expert_model_source_recovery_read(struct ggml_expert_model_source * source, uint64_t owner, int64_t expert,
        void * dst, size_t capacity, size_t * bytes_read);
GGML_API size_t ggml_expert_model_source_bundle_count(const struct ggml_expert_model_source * source);

// Per-copy pin mechanism used by M1 tests and by later migration milestones.
struct ggml_expert_copy_store;
struct ggml_expert_copy_pin { uint64_t copy_id; uint64_t generation; int tier; };
GGML_API struct ggml_expert_copy_store * ggml_expert_copy_store_create(void);
GGML_API void ggml_expert_copy_store_destroy(struct ggml_expert_copy_store * store);
GGML_API int ggml_expert_copy_store_register_host(struct ggml_expert_copy_store * store, uint64_t key, void * canonical);
GGML_API int ggml_expert_copy_store_pin(struct ggml_expert_copy_store * store, uint64_t key, struct ggml_expert_copy_pin * pin);
GGML_API int ggml_expert_copy_store_unpin(struct ggml_expert_copy_store * store, uint64_t key, const struct ggml_expert_copy_pin * pin);
GGML_API int ggml_expert_copy_store_publish_device(struct ggml_expert_copy_store * store, uint64_t key);
// Returns 0 while a retired canonical HOST copy is pinned, 1 after a new HOST
// copy may safely occupy that address. This operation never waits.
GGML_API int ggml_expert_copy_store_try_demote_host(struct ggml_expert_copy_store * store, uint64_t key);
GGML_API uint64_t ggml_expert_copy_store_generation(struct ggml_expert_copy_store * store, uint64_t key);

#ifdef __cplusplus
}
#endif
