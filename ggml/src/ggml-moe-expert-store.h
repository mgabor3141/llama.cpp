#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Metadata-only state machine for one routed expert bundle. The store never
// allocates, copies, or releases weight memory; callers perform those actions
// and acknowledge their completion through transition tickets.
struct ggml_moe_expert_store;

struct ggml_moe_expert_key {
    uint64_t owner;
    int64_t expert;
};

enum ggml_moe_expert_part_role {
    GGML_MOE_EXPERT_PART_OTHER = 0,
    GGML_MOE_EXPERT_PART_GATE  = 1,
    GGML_MOE_EXPERT_PART_UP    = 2,
    GGML_MOE_EXPERT_PART_DOWN  = 3,
};

struct ggml_moe_expert_part {
    enum ggml_moe_expert_part_role role;
    size_t bytes;
};

enum ggml_moe_expert_location {
    GGML_MOE_EXPERT_LOCATION_HOST = 0,
    GGML_MOE_EXPERT_LOCATION_UPLOADING,
    GGML_MOE_EXPERT_LOCATION_SHADOW,
    GGML_MOE_EXPERT_LOCATION_RELEASING_HOST,
    GGML_MOE_EXPERT_LOCATION_DEVICE,
    GGML_MOE_EXPERT_LOCATION_DOWNLOADING,
    GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE,
};

enum ggml_moe_expert_tier {
    GGML_MOE_EXPERT_TIER_HOST   = 0,
    GGML_MOE_EXPERT_TIER_DEVICE = 1,
};

enum ggml_moe_expert_transition {
    GGML_MOE_EXPERT_TRANSITION_UPLOAD = 0,
    GGML_MOE_EXPERT_TRANSITION_RELEASE_HOST,
    GGML_MOE_EXPERT_TRANSITION_DOWNLOAD,
    GGML_MOE_EXPERT_TRANSITION_RELEASE_DEVICE,
};

enum ggml_moe_expert_store_status {
    GGML_MOE_EXPERT_STORE_OK = 0,
    GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT,
    GGML_MOE_EXPERT_STORE_NOT_FOUND,
    GGML_MOE_EXPERT_STORE_ALREADY_EXISTS,
    GGML_MOE_EXPERT_STORE_WRONG_STATE,
    GGML_MOE_EXPERT_STORE_BUSY,
    GGML_MOE_EXPERT_STORE_SLOT_OCCUPIED,
    GGML_MOE_EXPERT_STORE_CAPACITY,
    GGML_MOE_EXPERT_STORE_STALE,
    GGML_MOE_EXPERT_STORE_UNSAFE,
    GGML_MOE_EXPERT_STORE_NO_MEMORY,
};

struct ggml_moe_expert_store_config {
    size_t slot_count;
    size_t slot_capacity;

    // False is the safe integration mode: host-release transitions are
    // rejected, so device copies remain shadows of authoritative host bytes.
    // True enables metadata validation of exclusive transitions only. It does
    // not release memory and must not be enabled until the caller proves every
    // execution and fallback path can run from the selected tier.
    int allow_host_release;
};

struct ggml_moe_expert_store_ticket {
    struct ggml_moe_expert_key key;
    uint64_t generation;
    // Store-wide serial for this active transition. Unlike per-bundle
    // generation, this is never reused after unregister/re-register.
    uint64_t serial;
    int32_t slot;
    enum ggml_moe_expert_transition transition;
};

struct ggml_moe_expert_store_pin {
    struct ggml_moe_expert_key key;
    uint64_t generation;
    uint64_t serial;
    int32_t slot;
    enum ggml_moe_expert_tier tier;
};

struct ggml_moe_expert_store_selection {
    int32_t slot;
    int occupied;
    struct ggml_moe_expert_key victim;
};

struct ggml_moe_expert_store_info {
    enum ggml_moe_expert_location location;
    uint64_t generation;
    size_t bytes;
    int32_t slot;
    uint32_t part_count;
    uint32_t host_pins;
    uint32_t device_pins;
    int exclusive_eligible;
};

struct ggml_moe_expert_store_snapshot {
    size_t bundle_count;
    size_t logical_bytes;
    size_t host_valid_bytes;
    size_t device_valid_bytes;
    size_t duplicate_bytes;
    size_t slot_payload_bytes;
    size_t slot_capacity_bytes;
    size_t occupied_slots;
    size_t transitional_bundles;
    size_t host_pins;
    size_t device_pins;

    uint64_t registrations;
    uint64_t unregisters;
    uint64_t uploads_started;
    uint64_t uploads_completed;
    uint64_t uploads_rolled_back;
    uint64_t host_releases_started;
    uint64_t host_releases_completed;
    uint64_t host_releases_rolled_back;
    uint64_t downloads_started;
    uint64_t downloads_completed;
    uint64_t downloads_rolled_back;
    uint64_t device_releases_started;
    uint64_t device_releases_completed;
    uint64_t device_releases_rolled_back;
};

GGML_API struct ggml_moe_expert_store * ggml_moe_expert_store_create(
        const struct ggml_moe_expert_store_config * config);

// Shadow-only stores can always discard metadata because host bytes remain
// authoritative. Exclusive-capable stores are destroyed only from a drained
// state: no pins, no transition in progress, and no device-only authority.
// BUSY/UNSAFE leaves the store alive so the caller can drain and retry.
// As with releasing the underlying memory, the caller must serialize destroy
// against all store calls and external transfers.
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_destroy(
        struct ggml_moe_expert_store * store);

GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_register(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        const struct ggml_moe_expert_part * parts,
        size_t part_count);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_unregister(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_query(
        const struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        struct ggml_moe_expert_store_info * info);

// Selects a free fixed slot, or the least-recently-used unpinned stable victim.
// Selection does not mutate state. A returned victim must be moved to HOST
// before begin_upload can reserve its slot.
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_select_slot(
        const struct ggml_moe_expert_store * store,
        size_t bytes,
        struct ggml_moe_expert_store_selection * selection);

GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_begin_upload(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        int32_t slot,
        struct ggml_moe_expert_store_ticket * ticket);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_begin_host_release(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        struct ggml_moe_expert_store_ticket * ticket);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_begin_download(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        struct ggml_moe_expert_store_ticket * ticket);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_begin_device_release(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        struct ggml_moe_expert_store_ticket * ticket);

// complete acknowledges that the destination copy or requested release
// finished. fail rolls back to the last state with a proven valid source copy.
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_complete(
        struct ggml_moe_expert_store * store,
        const struct ggml_moe_expert_store_ticket * ticket);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_fail(
        struct ggml_moe_expert_store * store,
        const struct ggml_moe_expert_store_ticket * ticket);

GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_pin(
        struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_key key,
        enum ggml_moe_expert_tier tier,
        struct ggml_moe_expert_store_pin * pin);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_unpin(
        struct ggml_moe_expert_store * store,
        const struct ggml_moe_expert_store_pin * pin);

GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_store_snapshot(
        const struct ggml_moe_expert_store * store,
        struct ggml_moe_expert_store_snapshot * snapshot);
GGML_API const char * ggml_moe_expert_store_status_name(
        enum ggml_moe_expert_store_status status);

// Stable model-owned inventory used to bind routed gate/up/down tensors before
// any cache session observes them. Shared experts are intentionally absent.
enum ggml_moe_expert_inventory_arch {
    GGML_MOE_EXPERT_INVENTORY_ARCH_TEST = 0,
    GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE,
    GGML_MOE_EXPERT_INVENTORY_ARCH_DEEPSEEK4,
};

enum ggml_moe_expert_inventory_field {
    GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_GATE_EXPS = 0,
    GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_UP_EXPS,
    GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_DOWN_EXPS,
};

struct ggml_moe_expert_inventory_part {
    enum ggml_moe_expert_part_role role;
    const void * tensor;
    const void * data;
    size_t tensor_bytes;
    size_t expert_size;
    int64_t n_in;
    int64_t n_out;
    int64_t n_expert;
    int32_t type;
};

// Classifies a loader-owned tensor field into its role and, when a non-empty
// tensor name is available, verifies that the name agrees with the field.
// This catches accidental gate/up/down field swaps before registration.
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_inventory_make_part(
        enum ggml_moe_expert_inventory_field field,
        const void * tensor,
        const void * data,
        const char * tensor_name,
        size_t tensor_bytes,
        size_t expert_size,
        int64_t n_in,
        int64_t n_out,
        int64_t n_expert,
        int32_t type,
        struct ggml_moe_expert_inventory_part * result);

struct ggml_moe_expert_inventory_group {
    const void * model;
    enum ggml_moe_expert_inventory_arch arch;
    int32_t layer;
    const struct ggml_moe_expert_inventory_part * parts;
    size_t part_count;
};

struct ggml_moe_expert_inventory_lookup {
    struct ggml_moe_expert_key key;
    uint64_t model_serial;
    enum ggml_moe_expert_inventory_arch arch;
    int32_t layer;
    int32_t expert;
    enum ggml_moe_expert_part_role role;
    int32_t type;
    int64_t n_expert;
    size_t expert_size;
    size_t bundle_bytes;
    const void * part_data[3];
    size_t part_bytes[3];
    int32_t part_types[3];
};

struct ggml_moe_expert_inventory_snapshot {
    uint64_t model_serial;
    size_t groups;
    size_t expert_bundles;
    size_t parts;
    size_t tensor_bytes;
    size_t bundle_bytes;
    size_t rejected_groups;
};

// A group is exclusive-eligible only when it contains exactly one gate, up,
// and down tensor with matching expert count, matching gate/up shape, and a
// transposed down shape. Types and per-expert byte strides are role-specific.
// Invalid groups are rejected without partial binding.
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_inventory_register(
        const struct ggml_moe_expert_inventory_group * group);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_inventory_unregister_model(
        const void * model);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_inventory_lookup(
        const void * tensor_data,
        int32_t expert,
        struct ggml_moe_expert_inventory_lookup * result);
GGML_API enum ggml_moe_expert_store_status ggml_moe_expert_inventory_snapshot(
        const void * model,
        struct ggml_moe_expert_inventory_snapshot * result);

struct ggml_moe_expert_inventory_range {
    const void * data;
    size_t bytes;
};

typedef void (*ggml_moe_expert_inventory_unregister_callback)(
        uint64_t model_serial,
        const struct ggml_moe_expert_inventory_range * ranges,
        size_t range_count,
        void * user_data);

// Installs the process-wide backend cleanup callback. Unregister removes all
// lookup bindings first, then invokes the callback synchronously before model
// buffers may be destroyed. Passing NULL removes the callback.
GGML_API void ggml_moe_expert_inventory_set_unregister_callback(
        ggml_moe_expert_inventory_unregister_callback callback,
        void * user_data);

#ifdef __cplusplus
}
#endif
