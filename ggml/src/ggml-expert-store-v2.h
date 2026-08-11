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

#ifdef __cplusplus
}
#endif
