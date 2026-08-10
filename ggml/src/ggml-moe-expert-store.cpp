#include "ggml-moe-expert-store.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct key_hash {
    size_t operator()(const ggml_moe_expert_key & key) const {
        uint64_t value = key.owner;
        value ^= value >> 33;
        value *= UINT64_C(0xff51afd7ed558ccd);
        value ^= (uint64_t)key.expert + UINT64_C(0x9e3779b97f4a7c15) +
                 (value << 6) + (value >> 2);
        value ^= value >> 29;
        return (size_t)value;
    }
};

struct key_equal {
    bool operator()(const ggml_moe_expert_key & lhs,
                    const ggml_moe_expert_key & rhs) const {
        return lhs.owner == rhs.owner && lhs.expert == rhs.expert;
    }
};

struct bundle_state {
    ggml_moe_expert_location location = GGML_MOE_EXPERT_LOCATION_HOST;
    uint64_t generation = 1;
    uint64_t active_transition = 0;
    uint64_t last_use = 0;
    size_t bytes = 0;
    int32_t slot = -1;
    uint32_t part_count = 0;
    uint32_t roles = 0;
    uint32_t host_pins = 0;
    uint32_t device_pins = 0;
    bool exclusive_eligible = false;
};

struct slot_state {
    bool occupied = false;
    ggml_moe_expert_key key = {};
};

struct active_pin {
    ggml_moe_expert_key key = {};
    uint64_t generation = 0;
    ggml_moe_expert_tier tier = GGML_MOE_EXPERT_TIER_HOST;
};

bool host_valid(ggml_moe_expert_location location) {
    switch (location) {
        case GGML_MOE_EXPERT_LOCATION_HOST:
        case GGML_MOE_EXPERT_LOCATION_UPLOADING:
        case GGML_MOE_EXPERT_LOCATION_SHADOW:
        case GGML_MOE_EXPERT_LOCATION_RELEASING_HOST:
        case GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE:
            return true;
        case GGML_MOE_EXPERT_LOCATION_DEVICE:
        case GGML_MOE_EXPERT_LOCATION_DOWNLOADING:
            return false;
    }
    return false;
}

bool device_valid(ggml_moe_expert_location location) {
    switch (location) {
        case GGML_MOE_EXPERT_LOCATION_SHADOW:
        case GGML_MOE_EXPERT_LOCATION_RELEASING_HOST:
        case GGML_MOE_EXPERT_LOCATION_DEVICE:
        case GGML_MOE_EXPERT_LOCATION_DOWNLOADING:
        case GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE:
            return true;
        case GGML_MOE_EXPERT_LOCATION_HOST:
        case GGML_MOE_EXPERT_LOCATION_UPLOADING:
            return false;
    }
    return false;
}

bool transitional(ggml_moe_expert_location location) {
    return location == GGML_MOE_EXPERT_LOCATION_UPLOADING ||
           location == GGML_MOE_EXPERT_LOCATION_RELEASING_HOST ||
           location == GGML_MOE_EXPERT_LOCATION_DOWNLOADING ||
           location == GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE;
}

} // namespace

struct ggml_moe_expert_store {
    ggml_moe_expert_store_config config = {};
    mutable std::mutex mutex;
    std::unordered_map<ggml_moe_expert_key, bundle_state, key_hash, key_equal> bundles;
    std::vector<slot_state> slots;
    std::unordered_map<uint64_t, active_pin> pins;
    size_t logical_bytes = 0;
    uint64_t clock = 0;
    uint64_t next_pin = 0;
    uint64_t next_transition = 0;
    struct ggml_moe_expert_store_snapshot totals = {};
};

static uint64_t expert_store_touch(ggml_moe_expert_store & store, bundle_state & bundle) {
    if (store.clock == std::numeric_limits<uint64_t>::max()) {
        store.clock = 0;
        for (auto & item : store.bundles) {
            item.second.last_use = 0;
        }
    }
    bundle.last_use = ++store.clock;
    return bundle.last_use;
}

static void expert_store_count_transition(
        struct ggml_moe_expert_store_snapshot & totals,
        ggml_moe_expert_transition transition,
        bool completed) {
    switch (transition) {
        case GGML_MOE_EXPERT_TRANSITION_UPLOAD:
            completed ? totals.uploads_completed++ : totals.uploads_rolled_back++;
            break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_HOST:
            completed ? totals.host_releases_completed++ : totals.host_releases_rolled_back++;
            break;
        case GGML_MOE_EXPERT_TRANSITION_DOWNLOAD:
            completed ? totals.downloads_completed++ : totals.downloads_rolled_back++;
            break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_DEVICE:
            completed ? totals.device_releases_completed++ : totals.device_releases_rolled_back++;
            break;
    }
}

static ggml_moe_expert_store_status expert_store_begin(
        ggml_moe_expert_store & store,
        ggml_moe_expert_key key,
        bundle_state & bundle,
        ggml_moe_expert_location expected,
        ggml_moe_expert_location next,
        ggml_moe_expert_transition transition,
        ggml_moe_expert_store_ticket * ticket) {
    if (!ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    if (bundle.location != expected) {
        return GGML_MOE_EXPERT_STORE_WRONG_STATE;
    }
    if (bundle.host_pins != 0 || bundle.device_pins != 0) {
        return GGML_MOE_EXPERT_STORE_BUSY;
    }
    if (store.next_transition == std::numeric_limits<uint64_t>::max()) {
        return GGML_MOE_EXPERT_STORE_CAPACITY;
    }
    bundle.location = next;
    bundle.generation++;
    bundle.active_transition = ++store.next_transition;
    *ticket = {key, bundle.generation, bundle.active_transition,
               bundle.slot, transition};
    switch (transition) {
        case GGML_MOE_EXPERT_TRANSITION_UPLOAD:         store.totals.uploads_started++; break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_HOST:   store.totals.host_releases_started++; break;
        case GGML_MOE_EXPERT_TRANSITION_DOWNLOAD:       store.totals.downloads_started++; break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_DEVICE: store.totals.device_releases_started++; break;
    }
    return GGML_MOE_EXPERT_STORE_OK;
}

static ggml_moe_expert_store_status expert_store_validate_ticket(
        ggml_moe_expert_store & store,
        const ggml_moe_expert_store_ticket * ticket,
        bundle_state *& bundle) {
    if (!ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    auto found = store.bundles.find(ticket->key);
    if (found == store.bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    bundle = &found->second;
    if (ticket->serial == 0 ||
        bundle->generation != ticket->generation ||
        bundle->active_transition != ticket->serial ||
        bundle->slot != ticket->slot) {
        return GGML_MOE_EXPERT_STORE_STALE;
    }
    return GGML_MOE_EXPERT_STORE_OK;
}

static void expert_store_clear_slot(
        ggml_moe_expert_store & store, bundle_state & bundle) {
    if (bundle.slot >= 0 && (size_t)bundle.slot < store.slots.size()) {
        slot_state & slot = store.slots[(size_t)bundle.slot];
        slot.occupied = false;
        slot.key = {};
    }
    bundle.slot = -1;
    bundle.last_use = 0;
}

ggml_moe_expert_store * ggml_moe_expert_store_create(
        const ggml_moe_expert_store_config * config) {
    if (!config || config->slot_count == 0 || config->slot_capacity == 0 ||
        config->slot_count > (size_t)std::numeric_limits<int32_t>::max() ||
        (config->allow_host_release != 0 && config->allow_host_release != 1) ||
        config->slot_count > std::numeric_limits<size_t>::max() / config->slot_capacity) {
        return nullptr;
    }

    ggml_moe_expert_store * store = new (std::nothrow) ggml_moe_expert_store();
    if (!store) {
        return nullptr;
    }
    try {
        store->config = *config;
        store->slots.resize(config->slot_count);
    } catch (...) {
        delete store;
        return nullptr;
    }
    return store;
}

ggml_moe_expert_store_status ggml_moe_expert_store_destroy(
        ggml_moe_expert_store * store) {
    if (!store) {
        return GGML_MOE_EXPERT_STORE_OK;
    }
    if (store->config.allow_host_release) {
        {
            std::lock_guard<std::mutex> lock(store->mutex);
            for (const auto & item : store->bundles) {
                const bundle_state & bundle = item.second;
                if (bundle.host_pins != 0 || bundle.device_pins != 0 ||
                    transitional(bundle.location)) {
                    return GGML_MOE_EXPERT_STORE_BUSY;
                }
                if (!host_valid(bundle.location)) {
                    return GGML_MOE_EXPERT_STORE_UNSAFE;
                }
            }
        }
    }
    delete store;
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_register(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        const ggml_moe_expert_part * parts,
        size_t part_count) {
    if (!store || !parts || part_count == 0 || part_count > 3 || key.expert < 0) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }

    size_t bytes = 0;
    uint32_t roles = 0;
    for (size_t index = 0; index < part_count; index++) {
        const int role = (int)parts[index].role;
        if (role < GGML_MOE_EXPERT_PART_OTHER || role > GGML_MOE_EXPERT_PART_DOWN ||
            parts[index].bytes == 0 || parts[index].bytes > store->config.slot_capacity - bytes) {
            return parts[index].bytes > store->config.slot_capacity - bytes
                ? GGML_MOE_EXPERT_STORE_CAPACITY
                : GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
        }
        const uint32_t bit = UINT32_C(1) << (uint32_t)role;
        if ((roles & bit) != 0) {
            return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
        }
        roles |= bit;
        bytes += parts[index].bytes;
    }

    std::lock_guard<std::mutex> lock(store->mutex);
    if (bytes > std::numeric_limits<size_t>::max() - store->logical_bytes) {
        return GGML_MOE_EXPERT_STORE_CAPACITY;
    }
    try {
        const auto inserted = store->bundles.emplace(key, bundle_state{});
        if (!inserted.second) {
            return GGML_MOE_EXPERT_STORE_ALREADY_EXISTS;
        }
        inserted.first->second.bytes = bytes;
        inserted.first->second.part_count = (uint32_t)part_count;
        inserted.first->second.roles = roles;
        const uint32_t exclusive_roles =
            (UINT32_C(1) << GGML_MOE_EXPERT_PART_GATE) |
            (UINT32_C(1) << GGML_MOE_EXPERT_PART_UP) |
            (UINT32_C(1) << GGML_MOE_EXPERT_PART_DOWN);
        inserted.first->second.exclusive_eligible =
            part_count == 3 && roles == exclusive_roles;
        store->logical_bytes += bytes;
        store->totals.registrations++;
    } catch (...) {
        return GGML_MOE_EXPERT_STORE_NO_MEMORY;
    }
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_unregister(
        ggml_moe_expert_store * store, ggml_moe_expert_key key) {
    if (!store) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    const bundle_state & bundle = found->second;
    if (bundle.location != GGML_MOE_EXPERT_LOCATION_HOST) {
        return GGML_MOE_EXPERT_STORE_WRONG_STATE;
    }
    if (bundle.host_pins != 0 || bundle.device_pins != 0) {
        return GGML_MOE_EXPERT_STORE_BUSY;
    }
    store->logical_bytes -= bundle.bytes;
    store->bundles.erase(found);
    store->totals.unregisters++;
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_query(
        const ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        ggml_moe_expert_store_info * info) {
    if (!store || !info) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    const bundle_state & bundle = found->second;
    *info = {bundle.location, bundle.generation, bundle.bytes, bundle.slot,
             bundle.part_count, bundle.host_pins, bundle.device_pins,
             bundle.exclusive_eligible ? 1 : 0};
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_select_slot(
        const ggml_moe_expert_store * store,
        size_t bytes,
        ggml_moe_expert_store_selection * selection) {
    if (!store || !selection || bytes == 0) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    if (bytes > store->config.slot_capacity) {
        return GGML_MOE_EXPERT_STORE_CAPACITY;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    for (size_t index = 0; index < store->slots.size(); index++) {
        if (!store->slots[index].occupied) {
            *selection = {(int32_t)index, 0, {}};
            return GGML_MOE_EXPERT_STORE_OK;
        }
    }

    const bundle_state * victim = nullptr;
    ggml_moe_expert_key victim_key = {};
    for (const auto & item : store->bundles) {
        const bundle_state & candidate = item.second;
        if (candidate.slot < 0 || candidate.host_pins != 0 ||
            candidate.device_pins != 0 ||
            (candidate.location != GGML_MOE_EXPERT_LOCATION_SHADOW &&
             candidate.location != GGML_MOE_EXPERT_LOCATION_DEVICE)) {
            continue;
        }
        if (!victim || candidate.last_use < victim->last_use) {
            victim = &candidate;
            victim_key = item.first;
        }
    }
    if (!victim) {
        return GGML_MOE_EXPERT_STORE_BUSY;
    }
    *selection = {victim->slot, 1, victim_key};
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_begin_upload(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        int32_t slot,
        ggml_moe_expert_store_ticket * ticket) {
    if (!store || !ticket || slot < 0 || (size_t)slot >= store->slots.size()) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    bundle_state & bundle = found->second;
    if (bundle.location != GGML_MOE_EXPERT_LOCATION_HOST) {
        return GGML_MOE_EXPERT_STORE_WRONG_STATE;
    }
    if (bundle.host_pins != 0 || bundle.device_pins != 0) {
        return GGML_MOE_EXPERT_STORE_BUSY;
    }
    slot_state & target = store->slots[(size_t)slot];
    if (target.occupied) {
        return GGML_MOE_EXPERT_STORE_SLOT_OCCUPIED;
    }
    if (store->next_transition == std::numeric_limits<uint64_t>::max()) {
        return GGML_MOE_EXPERT_STORE_CAPACITY;
    }
    target.occupied = true;
    target.key = key;
    bundle.slot = slot;
    bundle.location = GGML_MOE_EXPERT_LOCATION_UPLOADING;
    bundle.generation++;
    bundle.active_transition = ++store->next_transition;
    store->totals.uploads_started++;
    *ticket = {key, bundle.generation, bundle.active_transition,
               slot, GGML_MOE_EXPERT_TRANSITION_UPLOAD};
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_begin_host_release(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        ggml_moe_expert_store_ticket * ticket) {
    if (!store || !ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    if (!store->config.allow_host_release) {
        return GGML_MOE_EXPERT_STORE_UNSAFE;
    }
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    if (!found->second.exclusive_eligible) {
        return GGML_MOE_EXPERT_STORE_UNSAFE;
    }
    return expert_store_begin(*store, key, found->second,
            GGML_MOE_EXPERT_LOCATION_SHADOW,
            GGML_MOE_EXPERT_LOCATION_RELEASING_HOST,
            GGML_MOE_EXPERT_TRANSITION_RELEASE_HOST, ticket);
}

ggml_moe_expert_store_status ggml_moe_expert_store_begin_download(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        ggml_moe_expert_store_ticket * ticket) {
    if (!store || !ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    return expert_store_begin(*store, key, found->second,
            GGML_MOE_EXPERT_LOCATION_DEVICE,
            GGML_MOE_EXPERT_LOCATION_DOWNLOADING,
            GGML_MOE_EXPERT_TRANSITION_DOWNLOAD, ticket);
}

ggml_moe_expert_store_status ggml_moe_expert_store_begin_device_release(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        ggml_moe_expert_store_ticket * ticket) {
    if (!store || !ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    return expert_store_begin(*store, key, found->second,
            GGML_MOE_EXPERT_LOCATION_SHADOW,
            GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE,
            GGML_MOE_EXPERT_TRANSITION_RELEASE_DEVICE, ticket);
}

ggml_moe_expert_store_status ggml_moe_expert_store_complete(
        ggml_moe_expert_store * store,
        const ggml_moe_expert_store_ticket * ticket) {
    if (!store || !ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    bundle_state * bundle = nullptr;
    ggml_moe_expert_store_status status = expert_store_validate_ticket(*store, ticket, bundle);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        return status;
    }

    switch (ticket->transition) {
        case GGML_MOE_EXPERT_TRANSITION_UPLOAD:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_UPLOADING) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            bundle->location = GGML_MOE_EXPERT_LOCATION_SHADOW;
            expert_store_touch(*store, *bundle);
            break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_HOST:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_RELEASING_HOST) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            bundle->location = GGML_MOE_EXPERT_LOCATION_DEVICE;
            expert_store_touch(*store, *bundle);
            break;
        case GGML_MOE_EXPERT_TRANSITION_DOWNLOAD:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_DOWNLOADING) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            bundle->location = GGML_MOE_EXPERT_LOCATION_SHADOW;
            expert_store_touch(*store, *bundle);
            break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_DEVICE:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            expert_store_clear_slot(*store, *bundle);
            bundle->location = GGML_MOE_EXPERT_LOCATION_HOST;
            break;
        default:
            return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    expert_store_count_transition(store->totals, ticket->transition, true);
    bundle->active_transition = 0;
    bundle->generation++;
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_fail(
        ggml_moe_expert_store * store,
        const ggml_moe_expert_store_ticket * ticket) {
    if (!store || !ticket) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    bundle_state * bundle = nullptr;
    ggml_moe_expert_store_status status = expert_store_validate_ticket(*store, ticket, bundle);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        return status;
    }

    switch (ticket->transition) {
        case GGML_MOE_EXPERT_TRANSITION_UPLOAD:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_UPLOADING) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            expert_store_clear_slot(*store, *bundle);
            bundle->location = GGML_MOE_EXPERT_LOCATION_HOST;
            break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_HOST:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_RELEASING_HOST) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            bundle->location = GGML_MOE_EXPERT_LOCATION_SHADOW;
            expert_store_touch(*store, *bundle);
            break;
        case GGML_MOE_EXPERT_TRANSITION_DOWNLOAD:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_DOWNLOADING) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            bundle->location = GGML_MOE_EXPERT_LOCATION_DEVICE;
            expert_store_touch(*store, *bundle);
            break;
        case GGML_MOE_EXPERT_TRANSITION_RELEASE_DEVICE:
            if (bundle->location != GGML_MOE_EXPERT_LOCATION_RELEASING_DEVICE) {
                return GGML_MOE_EXPERT_STORE_WRONG_STATE;
            }
            bundle->location = GGML_MOE_EXPERT_LOCATION_SHADOW;
            expert_store_touch(*store, *bundle);
            break;
        default:
            return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    expert_store_count_transition(store->totals, ticket->transition, false);
    bundle->active_transition = 0;
    bundle->generation++;
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_pin(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key key,
        ggml_moe_expert_tier tier,
        struct ggml_moe_expert_store_pin * pin) {
    if (!store || !pin ||
        (tier != GGML_MOE_EXPERT_TIER_HOST && tier != GGML_MOE_EXPERT_TIER_DEVICE)) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto found = store->bundles.find(key);
    if (found == store->bundles.end()) {
        return GGML_MOE_EXPERT_STORE_NOT_FOUND;
    }
    bundle_state & bundle = found->second;
    const bool valid = tier == GGML_MOE_EXPERT_TIER_HOST
        ? host_valid(bundle.location) : device_valid(bundle.location);
    if (!valid || transitional(bundle.location)) {
        return GGML_MOE_EXPERT_STORE_WRONG_STATE;
    }
    if (store->next_pin == std::numeric_limits<uint64_t>::max()) {
        return GGML_MOE_EXPERT_STORE_CAPACITY;
    }
    if ((tier == GGML_MOE_EXPERT_TIER_HOST &&
         bundle.host_pins == std::numeric_limits<uint32_t>::max()) ||
        (tier == GGML_MOE_EXPERT_TIER_DEVICE &&
         bundle.device_pins == std::numeric_limits<uint32_t>::max())) {
        return GGML_MOE_EXPERT_STORE_CAPACITY;
    }
    const uint64_t serial = ++store->next_pin;
    try {
        store->pins.emplace(serial, active_pin{key, bundle.generation, tier});
    } catch (...) {
        return GGML_MOE_EXPERT_STORE_NO_MEMORY;
    }
    if (tier == GGML_MOE_EXPERT_TIER_HOST) {
        bundle.host_pins++;
    } else {
        bundle.device_pins++;
        expert_store_touch(*store, bundle);
    }
    *pin = {key, bundle.generation, serial, bundle.slot, tier};
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_unpin(
        ggml_moe_expert_store * store,
        const struct ggml_moe_expert_store_pin * pin) {
    if (!store || !pin || pin->serial == 0) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    auto active = store->pins.find(pin->serial);
    if (active == store->pins.end()) {
        return GGML_MOE_EXPERT_STORE_STALE;
    }
    if (!key_equal{}(active->second.key, pin->key) ||
        active->second.generation != pin->generation ||
        active->second.tier != pin->tier) {
        return GGML_MOE_EXPERT_STORE_STALE;
    }
    auto found = store->bundles.find(pin->key);
    if (found == store->bundles.end() || found->second.generation != pin->generation) {
        return GGML_MOE_EXPERT_STORE_STALE;
    }
    bundle_state & bundle = found->second;
    if (pin->tier == GGML_MOE_EXPERT_TIER_HOST) {
        if (bundle.host_pins == 0) {
            return GGML_MOE_EXPERT_STORE_STALE;
        }
        bundle.host_pins--;
    } else {
        if (bundle.device_pins == 0) {
            return GGML_MOE_EXPERT_STORE_STALE;
        }
        bundle.device_pins--;
    }
    store->pins.erase(active);
    return GGML_MOE_EXPERT_STORE_OK;
}

ggml_moe_expert_store_status ggml_moe_expert_store_snapshot(
        const ggml_moe_expert_store * store,
        struct ggml_moe_expert_store_snapshot * snapshot) {
    if (!store || !snapshot) {
        return GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(store->mutex);
    struct ggml_moe_expert_store_snapshot result = store->totals;
    result.bundle_count = store->bundles.size();
    result.logical_bytes = store->logical_bytes;
    result.slot_capacity_bytes = store->config.slot_count * store->config.slot_capacity;
    for (const auto & item : store->bundles) {
        const bundle_state & bundle = item.second;
        const bool host = host_valid(bundle.location);
        const bool device = device_valid(bundle.location);
        if (host) {
            result.host_valid_bytes += bundle.bytes;
        }
        if (device) {
            result.device_valid_bytes += bundle.bytes;
        }
        if (host && device) {
            result.duplicate_bytes += bundle.bytes;
        }
        if (bundle.slot >= 0) {
            result.slot_payload_bytes += bundle.bytes;
            result.occupied_slots++;
        }
        if (transitional(bundle.location)) {
            result.transitional_bundles++;
        }
        result.host_pins += bundle.host_pins;
        result.device_pins += bundle.device_pins;
    }
    *snapshot = result;
    return GGML_MOE_EXPERT_STORE_OK;
}

const char * ggml_moe_expert_store_status_name(ggml_moe_expert_store_status status) {
    switch (status) {
        case GGML_MOE_EXPERT_STORE_OK:               return "ok";
        case GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT: return "invalid-argument";
        case GGML_MOE_EXPERT_STORE_NOT_FOUND:        return "not-found";
        case GGML_MOE_EXPERT_STORE_ALREADY_EXISTS:   return "already-exists";
        case GGML_MOE_EXPERT_STORE_WRONG_STATE:      return "wrong-state";
        case GGML_MOE_EXPERT_STORE_BUSY:             return "busy";
        case GGML_MOE_EXPERT_STORE_SLOT_OCCUPIED:    return "slot-occupied";
        case GGML_MOE_EXPERT_STORE_CAPACITY:         return "capacity";
        case GGML_MOE_EXPERT_STORE_STALE:            return "stale";
        case GGML_MOE_EXPERT_STORE_UNSAFE:           return "unsafe";
        case GGML_MOE_EXPERT_STORE_NO_MEMORY:        return "no-memory";
    }
    return "unknown";
}
