#include "moe-cache.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

extern "C" size_t ggml_moe_cache_trim(int device) {
    (void) device;
    return 0;
}

extern "C" int ggml_moe_cache_test_mixed_route_bundle_pin_guard(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_per_role_atomic_eviction(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_static_exclusive_pages(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_mxfp4_full_byte_restore(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_contention_guard(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_worker_fairness(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_unregister_isolation(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_tracker_stress(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_lru_order(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_wave_cap(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_packed_waves(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_decode_tokens(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_prefill_phase_policy(void) {
    return 0;
}

extern "C" int ggml_moe_cache_test_dynamic_device_isolation(void) {
    return 0;
}

extern "C" size_t ggml_moe_cache_test_validated_model_count(void) {
    return 0;
}

void ggml_moe_cache_register(const void * owner) {
    (void) owner;
}

#else

#include "common.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "../ggml-backend-moe-cache.h"
#include "../ggml-moe-expert-store.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#define MOE_CACHE_LOG(...) GGML_LOG_INFO(__VA_ARGS__)

static constexpr int    moe_cache_cc_forced_min               = 700;
static constexpr int    moe_cache_cc_ampere                   = 800;
static constexpr size_t moe_cache_expert_bytes_ampere_min     = 512u << 10;
static constexpr size_t moe_cache_expert_bytes_pre_ampere_min = 1u << 20;
static constexpr int    moe_cache_batch_max                   = 8;
static constexpr int    moe_cache_pool_slots_min              = 64;
static constexpr size_t moe_cache_slab_bytes_auto_min         = 1ull << 30;
static constexpr int    moe_cache_node_rows_max               = 64;
static constexpr size_t moe_cache_overlap_bytes_per_token     = 8u << 20;
static constexpr size_t moe_cache_transaction_bytes_max        = 512u << 20;

enum class moe_cache_slot_state : uint8_t {
    free,
    copying,
    valid,
};

enum class moe_cache_slot_reset_reason : uint8_t {
    other,
    replacement,
    injected_insert_failure,
};

struct moe_cache_key {
    const void * tensor = nullptr;
    int32_t expert = -1;

    bool operator==(const moe_cache_key & other) const {
        return tensor == other.tensor && expert == other.expert;
    }
};

struct moe_cache_key_hash {
    size_t operator()(const moe_cache_key & key) const {
        uint64_t value = (uint64_t)(uintptr_t)key.tensor;
        value ^= value >> 33;
        value *= 0xff51afd7ed558ccdULL;
        value ^= (uint64_t)(uint32_t)key.expert * 0x9e3779b97f4a7c15ULL;
        value ^= value >> 29;
        return (size_t)value;
    }
};

struct moe_cache_shadow_key_hash {
    size_t operator()(const ggml_moe_expert_key & key) const {
        uint64_t value = key.owner;
        value ^= value >> 33;
        value *= UINT64_C(0xff51afd7ed558ccd);
        value ^= (uint64_t)key.expert * UINT64_C(0x9e3779b97f4a7c15);
        value ^= value >> 29;
        return (size_t)value;
    }
};

struct moe_cache_shadow_key_equal {
    bool operator()(const ggml_moe_expert_key & lhs,
                    const ggml_moe_expert_key & rhs) const {
        return lhs.owner == rhs.owner && lhs.expert == rhs.expert;
    }
};

struct moe_cache_pool;

struct moe_cache_static_part {
    void * host = nullptr;
    size_t bytes = 0;
    void * released_begin = nullptr;
    size_t released_bytes = 0;
    uint64_t checksum = 0;
    moe_cache_pool * pool = nullptr;
    int slot = -1;
};

struct moe_cache_shadow_bundle {
    uint8_t resident_parts = 0;
    uint32_t readers = 0;
    bool host_released = false;
    bool release_failed = false;
    bool release_pending = false;
    moe_cache_static_part parts[3];
};

struct moe_cache_shadow_tracker {
    ~moe_cache_shadow_tracker() {
        (void) ggml_moe_expert_store_destroy(store);
    }

    std::unordered_map<ggml_moe_expert_key, moe_cache_shadow_bundle,
        moe_cache_shadow_key_hash, moe_cache_shadow_key_equal> bundles;
    ggml_moe_expert_store * store = nullptr;
    uint64_t replacement_releases[3] = {};
    uint64_t insert_failure_rollbacks = 0;
    uint64_t bundle_pin_skips = 0;
    uint64_t model_cleanups = 0;
    bool static_exclusive = false;
    bool dynamic_exclusive = false;
    bool static_failed = false;
    int logical_device = -1;
    uint64_t static_bundles_released = 0;
    uint64_t static_restore_attempts = 0;
    uint64_t static_bundles_restored = 0;
    uint64_t static_restore_failures = 0;
    size_t static_logical_bytes = 0;
    size_t static_released_bytes = 0;
    size_t static_residual_bytes = 0;
    int inject_madvise_failure_role = -1;
    bool inject_restore_failure = false;
    bool static_dry_run = false;
    std::string static_arm_file;
};

struct moe_cache_slot {
    moe_cache_key key;
    uint64_t generation = 0;
    int prev = -1;
    int next = -1;
    int readers = 0;
    moe_cache_slot_state state = moe_cache_slot_state::free;
    bool shadow_managed = false;
    uint8_t shadow_part = 0;
    ggml_moe_expert_key shadow_bundle = {};
};

struct moe_cache_pool {
    size_t expert_size = 0;
    int wtype = -1;
    char * slab = nullptr;
    int n_slots = 0;
    bool covers_all_entries = false;

    std::vector<moe_cache_slot> slots;
    std::vector<int> free_slots;
    std::unordered_map<moe_cache_key, int, moe_cache_key_hash> map;
    moe_cache_shadow_tracker * shadow = nullptr;
    int lru_head = -1;
    int lru_tail = -1;
};

struct moe_cache_shape {
    size_t expert_size = 0;
    int wtype = -1;
    uint64_t n_entries = 0;
    int64_t n_tensors = 0;
    int pool = -1;
    bool finished = false;
};

struct moe_cache_seen_tensor {
    size_t bytes = 0;
    size_t expert_size = 0;
    int wtype = -1;
    int64_t n_expert = 0;
};

struct moe_cache_job {
    int pool = -1;
    int slot = -1;
    uint64_t generation = 0;
    moe_cache_key key;
    const void * source = nullptr;
    size_t bytes = 0;
    uint64_t model_serial = 0;
};

struct moe_cache_demand {
    uint16_t count = 0;
    size_t expert_size = 0;
};

struct moe_cache_config {
    bool enabled = true;
    bool automatic = true;
    size_t budget_mb = 0;
    size_t reserve_mb = 3072;
    size_t minimum_slab_bytes = moe_cache_slab_bytes_auto_min;
    size_t min_expert_bytes = moe_cache_expert_bytes_pre_ampere_min;
    bool min_expert_explicit = false;
    int max_batch = moe_cache_batch_max;
    bool max_batch_explicit = false;
    int inserts_per_plan = 8;
    int admit_after = 2;
    bool admit_after_explicit = false;
    int readmit_after = 8;
    int queue_max = 128;
    size_t queue_mb = 512;
    int stats_every = 0;
    int max_devices = INT_MAX;
    int min_compute_capability = moe_cache_cc_forced_min;
    bool serial_fill = true;
    bool serial_fill_explicit = false;
    bool force_dedicated_mmv = false;
    bool expert_store_shadow = false;
    bool static_exclusive = false;
    bool dynamic_exclusive = false;
    int dynamic_decode_tokens = 8;
    bool static_dry_run = false;
    std::string static_arm_file;
    int overlap_cpu_rows = -1;
    bool overlap_cpu_rows_explicit = false;
    std::string fail_stage;
};

struct moe_cache_session;

struct moe_cache_scratch {
    size_t input = 0;
    size_t q8 = 0;
    size_t out = 0;
};

struct moe_cache_dynamic_bundle_spec {
    ggml_moe_expert_key key = {};
    const void * tensor[3] = {};
    const void * host[3] = {};
    size_t bytes[3] = {};
    int32_t type[3] = {};
};

enum class moe_cache_dynamic_slot_state : uint8_t {
    free,
    resident,
    exchanging,
    commit_pending,
};

struct moe_cache_dynamic_slot {
    moe_cache_dynamic_slot_state state = moe_cache_dynamic_slot_state::free;
    ggml_moe_expert_key key = {};
    ggml_moe_expert_key candidate = {};
    uint64_t generation = 0;
    uint64_t last_use = 0;
    int pool[3] = {-1, -1, -1};
    int slot[3] = {-1, -1, -1};
};

struct moe_cache_device {
    moe_cache_device(int logical, int physical) : logical(logical), physical(physical) {}

    int logical;
    int physical;
    std::atomic<bool> dead{false};
    std::atomic<int> dispatch_waiters{0};
    std::mutex dispatch_mu;

    std::vector<std::unique_ptr<moe_cache_pool>> pools;
    std::unique_ptr<moe_cache_shadow_tracker> shadow;
    std::vector<moe_cache_shape> shapes;
    std::unordered_map<const void *, moe_cache_seen_tensor> seen_tensors;
    std::unordered_map<moe_cache_key, moe_cache_demand, moe_cache_key_hash> demand_count;
    size_t visits_since_new_tensor = 0;
    bool budget_ready = false;
    bool budget_registered = false;
    bool budget_claimed = false;
    size_t budget_reserve_bytes = 0;
    size_t budget_limit = 0;
    size_t coordinator_allocated_bytes = 0;
    size_t allocated_bytes = 0;
    moe_cache_scratch scratch_reserve;

    std::deque<moe_cache_job> queue;
    size_t queued_bytes = 0;
    std::vector<moe_cache_dynamic_slot> dynamic_slots;
    std::unordered_map<ggml_moe_expert_key, int,
        moe_cache_shadow_key_hash, moe_cache_shadow_key_equal> dynamic_map;
    std::unordered_map<ggml_moe_expert_key, moe_cache_dynamic_bundle_spec,
        moe_cache_shadow_key_hash, moe_cache_shadow_key_equal> dynamic_specs;
    std::deque<ggml_moe_expert_key> dynamic_queue;
    std::unordered_set<ggml_moe_expert_key,
        moe_cache_shadow_key_hash, moe_cache_shadow_key_equal> dynamic_queued;
    // Requests discovered by a multi-token node may consume a free logical
    // slot, but may never select a resident victim. A later decode request for
    // the same key removes it from this set and upgrades the queued request.
    std::unordered_set<ggml_moe_expert_key,
        moe_cache_shadow_key_hash, moe_cache_shadow_key_equal> dynamic_prefill_queued;
    // Once a prefill request observes a full compatible pool, suppress repeat
    // queue traffic for that key. Decode explicitly clears this marker.
    std::unordered_set<ggml_moe_expert_key,
        moe_cache_shadow_key_hash, moe_cache_shadow_key_equal> dynamic_prefill_rejected;
    size_t dynamic_queued_bytes = 0;
    uint64_t dynamic_clock = 0;
    uint64_t dynamic_model_serial = 0;
    bool dynamic_topology_ready = false;
    bool dynamic_exchange_inflight = false;
    cudaStream_t transfer_stream = nullptr;
    uint64_t dynamic_promotions = 0;
    uint64_t dynamic_exchanges = 0;
    uint64_t dynamic_failures = 0;
    size_t dynamic_capacity_bytes = 0;
    bool worker_started = false;
    bool inflight = false;
    const void * inflight_source = nullptr;
    size_t inflight_bytes = 0;
    uint64_t inflight_model_serial = 0;
    std::thread worker;

    cudaStream_t compute_stream = nullptr;
    char * h_input = nullptr;
    char * d_input = nullptr;
    size_t h_input_cap = 0;
    size_t d_input_cap = 0;
    void * d_act_q8 = nullptr;
    size_t act_q8_cap = 0;
    float * d_out = nullptr;
    size_t d_out_cap = 0;
    float * h_out = nullptr;
    size_t h_out_cap = 0;

    // hits and misses count tensor-expert probes; fusion counters count row pairs.
    long long hits = 0;
    long long misses = 0;
    long long inserts = 0;
    long long fills = 0;
    long long fill_failures = 0;
    long long evictions = 0;
    long long insert_skips = 0;
    long long admission_skips = 0;
    long long dispatch_failures = 0;
    long long collect_failures = 0;
    long long activation_dedup = 0;
    long long overlap_rows = 0;
    long long fused_rows = 0;
    long long fused_candidates = 0;
    long long pair_both = 0;
    long long pair_up_only = 0;
    long long pair_gate_only = 0;
    long long pair_neither = 0;
    long long fused_attempts = 0;
    long long fused_nodes = 0;
    long long nodes = 0;
    long long collect_calls = 0;
    long long prefill_probes = 0;
    long long prefill_admissions = 0;
    long long prefill_hits = 0;
    long long prefill_chunks = 0;
    long long logical_chunks = 0;
    long long prefill_exchange_skips = 0;
    long long prefill_exchanges = 0;
    long long packed_waves = 0;
    long long packed_gpu_rows = 0;
    long long packed_gpu_rows_max = 0;
    long long pin_high_water = 0;
    long long transaction_reallocations = 0;
    uint64_t transaction_bytes = 0;
    uint64_t transaction_copy_bytes = 0;
    std::atomic<uint64_t> exchange_d2h_ns{0};
    std::atomic<uint64_t> exchange_h2d_ns{0};
    std::atomic<uint64_t> exchange_checksum_ns{0};
    std::atomic<uint64_t> dispatch_ns{0};
    std::atomic<uint64_t> collect_ns{0};
    std::atomic<uint64_t> planner_wait_ns{0};
    long long managed_ram_rows = 0;
    long long managed_gpu_rows = 0;
    long long managed_all_host_nodes = 0;
    long long managed_all_gpu_nodes = 0;
    long long managed_mixed_nodes = 0;
    std::atomic<int> error_logs{0};
};

struct moe_cache_session {
    moe_cache_config config;
    std::vector<std::unique_ptr<moe_cache_device>> devices;
    std::unordered_map<int, int> layer_devices;
    std::unordered_map<const void *, int> tensor_devices;
    bool dynamic_assignments_frozen = false;

    std::mutex mu;
    std::mutex fill_mu;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::atomic<bool> stopping{false};
    std::atomic<bool> dormant{false};
    std::atomic<bool> config_announced{false};
    std::atomic<bool> enabled_announced{false};
    std::atomic<bool> batch_bypass_announced{false};
    std::atomic<bool> row_bypass_announced{false};
    std::atomic<bool> test_source_hold_done{false};
    std::atomic<bool> static_capacity_failed{false};
    std::atomic<int> dynamic_workers_exchanging{0};
    std::atomic<int> dynamic_workers_peak{0};
    int active_scopes = 0;
    int active_nodes = 0;
    struct active_source {
        size_t bytes = 0;
        int references = 0;
    };
    std::unordered_map<const void *, active_source> active_sources;
};

struct moe_cache_pin {
    moe_cache_pool * pool = nullptr;
    int slot = -1;
};

struct moe_cache_node {
    moe_cache_session * session = nullptr;
    moe_cache_device * device = nullptr;
    moe_cache_pool * pool = nullptr;
    int pool_index = -1;
    const void * host_base = nullptr;
    const void * host_base2 = nullptr;
    size_t expert_size = 0;
    int64_t n_in = 0;
    int64_t n_out = 0;
    int64_t n_expert = 0;
    int64_t n_tokens = 0;
    int wtype = -1;
    std::unique_lock<std::mutex> dispatch_lock;
    moe_cache_pin pins[2 * moe_cache_node_rows_max];
    int n_pins = 0;
    int inserts_remaining = -1;
    int64_t managed_ram_rows = 0;
    int64_t managed_gpu_rows = 0;
    std::vector<float> wave_values;
    std::vector<float *> wave_destinations;
    int64_t wave_n_out = 0;
    int wave_count = 0;
    size_t wave_reallocations = 0;
    size_t wave_copy_bytes = 0;
    bool wave_committed = false;
    bool managed_planned = false;
    bool planned = false;
    bool dispatched = false;
    int wave_dispatched_hits = 0;
};

static std::mutex g_registry_mu;
static std::mutex g_inventory_callback_mu;
static std::unordered_set<moe_cache_session *> g_sessions;
static std::atomic<int> g_session_count{0};
struct moe_cache_physical_budget {
    int participants = 0;
    int prepared = 0;
    std::multiset<size_t> reserves;
    size_t outstanding_bytes = 0;
};
static std::mutex g_budget_mu;
static std::unordered_map<int, moe_cache_physical_budget> g_physical_budgets;
struct moe_cache_scope_frame {
    moe_cache_session * requested = nullptr;
    moe_cache_session * active = nullptr;
};
static thread_local std::vector<moe_cache_scope_frame> g_session_stack;
static std::mutex g_static_models_mu;
static std::unordered_set<uint64_t> g_static_models;
static std::unordered_map<uint64_t, std::vector<moe_cache_dynamic_bundle_spec>>
    g_dynamic_models;

static void moe_cache_update_inventory_callback();

#if defined(__linux__)
static bool moe_cache_static_range_is_pageable(
        const void * data, size_t bytes) {
    if (!data || bytes == 0 ||
        (uintptr_t)data > UINTPTR_MAX - bytes) {
        return false;
    }
    const uintptr_t wanted_begin = (uintptr_t)data;
    const uintptr_t wanted_end = wanted_begin + bytes;
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    uintptr_t covered = wanted_begin;
    uintptr_t block_begin = 0;
    uintptr_t block_end = 0;
    bool block_relevant = false;
    bool block_suitable = false;
    bool failed = false;
    auto finish_block = [&] {
        if (!block_relevant) {
            return;
        }
        if (!block_suitable || block_begin > covered) {
            failed = true;
            return;
        }
        covered = std::max(covered, std::min(block_end, wanted_end));
    };
    while (std::getline(smaps, line)) {
        unsigned long begin = 0;
        unsigned long end = 0;
        char perms[5] = {};
        if (sscanf(line.c_str(), "%lx-%lx %4s", &begin, &end, perms) == 3) {
            finish_block();
            block_begin = begin;
            block_end = end;
            block_relevant = block_end > wanted_begin && block_begin < wanted_end;
            block_suitable = false;
            if (!block_relevant) {
                continue;
            }
            std::istringstream fields(line);
            std::string range, permissions, offset, device, inode, path;
            fields >> range >> permissions >> offset >> device >> inode;
            std::getline(fields, path);
            const size_t first = path.find_first_not_of(" \t");
            path = first == std::string::npos ? "" : path.substr(first);
            block_suitable = permissions == "rw-p" &&
                (path.empty() || path == "[heap]");
            continue;
        }
        if (block_relevant && line.rfind("VmFlags:", 0) == 0) {
            std::istringstream flags(line.substr(8));
            std::string flag;
            while (flags >> flag) {
                if (flag == "lo" || flag == "io" || flag == "pf") {
                    block_suitable = false;
                }
            }
        }
    }
    finish_block();
    return !failed && covered >= wanted_end;
}
#endif

static int moe_cache_static_model_validate(
        const ggml_moe_static_model_desc * model) {
    const char * static_mode =
        getenv("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE");
    const char * dynamic_mode =
        getenv("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE");
    const bool static_requested =
        static_mode && strcmp(static_mode, "1") == 0;
    const bool dynamic_requested =
        dynamic_mode && strcmp(dynamic_mode, "1") == 0;
    if (!static_requested && !dynamic_requested) {
        return 1;
    }
    if (static_requested && dynamic_requested) {
        MOE_CACHE_LOG("[moe-cache] exclusive modes are mutually exclusive\n");
        return 0;
    }
#if !defined(__linux__)
    MOE_CACHE_LOG("[moe-cache] static-exclusive rejected: Linux is required\n");
    return 0;
#else
    const char * no_pinned = getenv("GGML_CUDA_NO_PINNED");
    const bool load_mode_ok = model &&
        (model->load_mode == 0 || (dynamic_requested && model->load_mode == 4));
    if (!model || !model->model || !model->parts || model->part_count == 0 ||
        !load_mode_ok || !no_pinned || strcmp(no_pinned, "1") != 0 ||
        model->expected_groups == 0 ||
        model->expected_groups != model->registered_groups ||
        model->rejected_groups != 0 ||
        model->registered_groups > SIZE_MAX / 3 ||
        model->part_count != model->registered_groups * 3) {
        MOE_CACHE_LOG("[moe-cache] exclusive model rejected: require a complete managed host inventory, no-mmap load mode, and GGML_CUDA_NO_PINNED=1\n");
        return 0;
    }
    const bool olmoe_model =
        model->inventory_arch == GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE;
    const bool deepseek4_model =
        model->inventory_arch == GGML_MOE_EXPERT_INVENTORY_ARCH_DEEPSEEK4;
    const bool olmoe_census = olmoe_model &&
        model->expected_groups == 16 && model->expert_bundles == 1024 &&
        model->part_count == 48;
    const bool deepseek4_census = deepseek4_model && dynamic_requested &&
        model->expected_groups <= 43 &&
        model->expected_groups <= SIZE_MAX / 256 &&
        model->expert_bundles == model->expected_groups * 256;
    if ((static_requested && !olmoe_census) ||
        (dynamic_requested && !olmoe_census && !deepseek4_census)) {
        MOE_CACHE_LOG("[moe-cache] exclusive model rejected: unsupported architecture/census arch=%d groups=%zu bundles=%zu parts=%zu\n",
                model->inventory_arch, model->expected_groups,
                model->expert_bundles, model->part_count);
        return 0;
    }
    uint64_t serial = 0;
    size_t static_pool_bytes = 0;
    for (size_t index = 0; index < model->part_count; index++) {
        const ggml_moe_static_part_desc & part = model->parts[index];
        const int role = (int)(index % 3);
        const bool olmoe_type = role < 2
            ? part.type == GGML_TYPE_Q4_K
            : part.type == GGML_TYPE_Q4_K || part.type == GGML_TYPE_Q6_K;
        const bool type_ok = olmoe_model ? olmoe_type
            : deepseek4_model && part.type == GGML_TYPE_MXFP4;
        const bool mapping_ok =
            moe_cache_static_range_is_pageable(part.data, part.bytes);
        if (!part.pageable_cpu_buffer || !type_ok || !mapping_ok) {
            MOE_CACHE_LOG("[moe-cache] exclusive model rejected: part=%zu buffer=%d type=%s mapping=%d data=%p bytes=%zu\n",
                    index, part.pageable_cpu_buffer,
                    ggml_type_name((ggml_type)part.type), mapping_ok,
                    part.data, part.bytes);
            return 0;
        }
        struct ggml_moe_expert_inventory_lookup inventory = {};
        if (ggml_moe_expert_inventory_lookup(part.data, 0, &inventory) !=
                GGML_MOE_EXPERT_STORE_OK ||
            inventory.arch != model->inventory_arch ||
            inventory.type != part.type ||
            (deepseek4_model &&
             (inventory.n_expert != 256 ||
              inventory.expert_size != 4456448 ||
              inventory.part_types[0] != GGML_TYPE_MXFP4 ||
              inventory.part_types[1] != GGML_TYPE_MXFP4 ||
              inventory.part_types[2] != GGML_TYPE_MXFP4)) ||
            (serial != 0 && serial != inventory.model_serial)) {
            MOE_CACHE_LOG("[moe-cache] exclusive model rejected: inventory mismatch part=%zu\n", index);
            return 0;
        }
        serial = inventory.model_serial;
        if (part.bytes > SIZE_MAX - static_pool_bytes) {
            return 0;
        }
        static_pool_bytes += part.bytes;
    }
    // Static V1 reserves 256 MiB of the required 4096 MiB fixed budget for
    // bounded coordinator scratch. Dynamic-exclusive never requires complete
    // routed-layer residency.
    if (serial == 0 ||
        (static_requested && static_pool_bytes > (3840ull << 20))) {
        MOE_CACHE_LOG("[moe-cache] static-exclusive rejected: complete pools exceed the V1 3840 MiB limit\n");
        return 0;
    }
    std::vector<moe_cache_dynamic_bundle_spec> dynamic_specs;
    if (dynamic_requested) {
        try {
            for (size_t group = 0; group < model->part_count; group += 3) {
                struct ggml_moe_expert_inventory_lookup first = {};
                if (ggml_moe_expert_inventory_lookup(
                        model->parts[group].data, 0, &first) !=
                        GGML_MOE_EXPERT_STORE_OK) {
                    return 0;
                }
                for (int32_t expert = 0; expert < first.n_expert; expert++) {
                    struct ggml_moe_expert_inventory_lookup item = {};
                    if (ggml_moe_expert_inventory_lookup(
                            model->parts[group].data, expert, &item) !=
                            GGML_MOE_EXPERT_STORE_OK) {
                        return 0;
                    }
                    moe_cache_dynamic_bundle_spec spec;
                    spec.key = item.key;
                    for (int role = 0; role < 3; role++) {
                        spec.tensor[role] = item.part_data[role];
                        spec.host[role] = (const char *)item.part_data[role] +
                            (size_t)expert * item.part_bytes[role];
                        spec.bytes[role] = item.part_bytes[role];
                        spec.type[role] = item.part_types[role];
                    }
                    dynamic_specs.push_back(spec);
                }
            }
        } catch (...) {
            return 0;
        }
        if (dynamic_specs.size() != model->expert_bundles) {
            return 0;
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        g_static_models.insert(serial);
        if (dynamic_requested) {
            g_dynamic_models[serial] = std::move(dynamic_specs);
        }
    }
    // Validation can precede context/session creation. Keep model cleanup
    // subscribed across a context-before-model lifetime so serial-owned specs
    // cannot outlive inventory unregister.
    moe_cache_update_inventory_callback();
    MOE_CACHE_LOG("[moe-cache] %s-exclusive model validated: model=%llu arch=%s managed-layers=%zu bundles=%zu parts=%zu page=%ld\n",
            static_requested ? "static" : "dynamic",
            (unsigned long long)serial,
            olmoe_model ? "olmoe" : "deepseek4",
            model->registered_groups, model->expert_bundles,
            model->part_count, sysconf(_SC_PAGESIZE));
    return 1;
#endif
}

static void moe_cache_inventory_unregister(
        uint64_t model_serial,
        const ggml_moe_expert_inventory_range * ranges,
        size_t range_count,
        void * user_data);

static void moe_cache_update_inventory_callback() {
    // Never hold g_registry_mu here: callback replacement waits for an active
    // callback, and that callback must be able to acquire the registry. Once
    // exclusive model validation publishes serial-owned specs, the callback
    // intentionally remains installed until backend lifetime ends: the last
    // session may disappear before the owning model does.
    std::lock_guard<std::mutex> lock(g_inventory_callback_mu);
    ggml_moe_expert_inventory_set_unregister_callback(
        moe_cache_inventory_unregister, nullptr);
}
static thread_local int g_session_suppressed = 0;

static size_t moe_cache_trim_session(
        moe_cache_session & session, int physical_device);

static void moe_cache_budget_remove_participant(
        moe_cache_physical_budget & state, size_t reserve_bytes) {
    auto reserve = state.reserves.find(reserve_bytes);
    if (reserve != state.reserves.end()) {
        state.reserves.erase(reserve);
    }
    state.participants = std::max(state.participants - 1, 0);
}

static bool moe_cache_budget_register(moe_cache_session & session) {
    std::lock_guard<std::mutex> lock(g_budget_mu);
    std::vector<moe_cache_device *> registered;
    try {
        registered.reserve(session.devices.size());
        for (const auto & device_ptr : session.devices) {
            moe_cache_device & device = *device_ptr;
            moe_cache_physical_budget & state = g_physical_budgets[device.physical];
            const size_t reserve_bytes = session.config.reserve_mb << 20;
            state.reserves.insert(reserve_bytes);
            state.participants++;
            device.budget_registered = true;
            device.budget_reserve_bytes = reserve_bytes;
            registered.push_back(&device);
        }
        return true;
    } catch (...) {
        for (moe_cache_device * device : registered) {
            auto found = g_physical_budgets.find(device->physical);
            if (found != g_physical_budgets.end()) {
                moe_cache_budget_remove_participant(
                        found->second, device->budget_reserve_bytes);
                if (found->second.participants == 0) {
                    g_physical_budgets.erase(found);
                }
            }
            device->budget_registered = false;
            device->budget_reserve_bytes = 0;
        }
        for (auto found = g_physical_budgets.begin();
             found != g_physical_budgets.end();) {
            if (found->second.participants == 0) {
                found = g_physical_budgets.erase(found);
            } else {
                ++found;
            }
        }
        return false;
    }
}

static void moe_cache_budget_allocation(
        moe_cache_device & device, size_t bytes, bool allocated) {
    if (!device.budget_registered || !device.budget_claimed || bytes == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_budget_mu);
    auto found = g_physical_budgets.find(device.physical);
    if (found == g_physical_budgets.end()) {
        return;
    }
    moe_cache_physical_budget & state = found->second;
    if (allocated) {
        const size_t remaining = device.budget_limit > device.coordinator_allocated_bytes
            ? device.budget_limit - device.coordinator_allocated_bytes : 0;
        const size_t tracked = std::min(bytes, remaining);
        device.coordinator_allocated_bytes += tracked;
        state.outstanding_bytes = tracked <= state.outstanding_bytes
            ? state.outstanding_bytes - tracked : 0;
    } else {
        const size_t tracked = std::min(bytes, device.coordinator_allocated_bytes);
        device.coordinator_allocated_bytes -= tracked;
        if (tracked <= SIZE_MAX - state.outstanding_bytes) {
            state.outstanding_bytes += tracked;
        } else {
            state.outstanding_bytes = SIZE_MAX;
        }
    }
}

static void moe_cache_budget_reallocation(
        moe_cache_device & device, size_t old_bytes, size_t new_bytes) {
    if (!device.budget_registered || !device.budget_claimed || old_bytes == new_bytes) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_budget_mu);
    auto found = g_physical_budgets.find(device.physical);
    if (found == g_physical_budgets.end()) {
        return;
    }

    moe_cache_physical_budget & state = found->second;
    const size_t tracked_old = std::min(old_bytes, device.coordinator_allocated_bytes);
    const size_t base = device.coordinator_allocated_bytes - tracked_old;
    const size_t remaining = device.budget_limit > base
        ? device.budget_limit - base : 0;
    const size_t tracked_new = std::min(new_bytes, remaining);
    device.coordinator_allocated_bytes = base + tracked_new;

    if (tracked_new >= tracked_old) {
        const size_t consumed = tracked_new - tracked_old;
        state.outstanding_bytes = consumed <= state.outstanding_bytes
            ? state.outstanding_bytes - consumed : 0;
    } else {
        const size_t released = tracked_old - tracked_new;
        state.outstanding_bytes = released <= SIZE_MAX - state.outstanding_bytes
            ? state.outstanding_bytes + released : SIZE_MAX;
    }
}

static void moe_cache_budget_unregister(moe_cache_device & device) {
    if (!device.budget_registered) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_budget_mu);
    auto found = g_physical_budgets.find(device.physical);
    if (found != g_physical_budgets.end()) {
        moe_cache_physical_budget & state = found->second;
        if (device.budget_claimed) {
            const size_t unallocated = device.budget_limit > device.coordinator_allocated_bytes
                ? device.budget_limit - device.coordinator_allocated_bytes : 0;
            state.outstanding_bytes = unallocated <= state.outstanding_bytes
                ? state.outstanding_bytes - unallocated : 0;
            state.prepared = std::max(state.prepared - 1, 0);
        }
        moe_cache_budget_remove_participant(
                state, device.budget_reserve_bytes);
        if (state.participants == 0) {
            g_physical_budgets.erase(found);
        }
    }
    device.budget_registered = false;
    device.budget_claimed = false;
    device.budget_ready = false;
    device.budget_reserve_bytes = 0;
    device.budget_limit = 0;
    device.coordinator_allocated_bytes = 0;
}

static size_t moe_cache_budget_claim(
        moe_cache_session & session, moe_cache_device & device,
        size_t free_memory, size_t & reserve_bytes) {
    std::lock_guard<std::mutex> lock(g_budget_mu);
    reserve_bytes = 0;
    auto found = g_physical_budgets.find(device.physical);
    if (found == g_physical_budgets.end() || !device.budget_registered) {
        return 0;
    }
    moe_cache_physical_budget & state = found->second;
    reserve_bytes = state.reserves.empty()
        ? 0 : *state.reserves.rbegin();
    const size_t available_after_reserve = free_memory > reserve_bytes
        ? free_memory - reserve_bytes : 0;
    const size_t unclaimed = available_after_reserve > state.outstanding_bytes
        ? available_after_reserve - state.outstanding_bytes : 0;
    const int remaining_participants = std::max(
            state.participants - state.prepared, 1);
    size_t claim = unclaimed / (size_t)remaining_participants;
    if (session.config.budget_mb > 0) {
        claim = std::min(claim, session.config.budget_mb << 20);
    }
    state.prepared++;
    state.outstanding_bytes += claim;
    device.budget_claimed = true;
    return claim;
}

static bool moe_cache_env_i64(
        const char * name, int64_t min_value, int64_t max_value, int64_t & value) {
    const char * text = getenv(name);
    if (!text || !text[0]) {
        return false;
    }

    char * end = nullptr;
    errno = 0;
    const long long parsed = strtoll(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < min_value || parsed > max_value) {
        MOE_CACHE_LOG("[moe-cache] ignoring invalid %s=%s\n", name, text);
        return false;
    }

    value = parsed;
    return true;
}

static int moe_cache_min_compute_capability(bool automatic) {
    int result = automatic ? moe_cache_cc_ampere : moe_cache_cc_forced_min;
    int64_t value = 0;
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_MIN_CC", 0, 999, value)) {
        result = (int)value;
    }
    return result;
}

static size_t moe_cache_default_min_expert_bytes(int compute_capability) {
    return compute_capability >= moe_cache_cc_ampere
        ? moe_cache_expert_bytes_ampere_min
        : moe_cache_expert_bytes_pre_ampere_min;
}

static void moe_cache_apply_mode_defaults(moe_cache_config & config) {
    config.minimum_slab_bytes = config.automatic
        ? moe_cache_slab_bytes_auto_min : 0;
    if (!config.min_expert_explicit) {
        config.min_expert_bytes = config.automatic
            ? moe_cache_expert_bytes_ampere_min
            : moe_cache_expert_bytes_pre_ampere_min;
    }
    if (!config.max_batch_explicit) {
        config.max_batch = moe_cache_batch_max;
    }
    if (!config.overlap_cpu_rows_explicit) {
        config.overlap_cpu_rows = -1;
    }
}

static moe_cache_config moe_cache_read_config() {
    moe_cache_config config;
    int64_t value = 0;
    bool mode_off = false;
    bool mode_valid = false;

    if (const char * mode = getenv("GGML_CUDA_MOE_CACHE_MODE")) {
        if (strcmp(mode, "auto") == 0) {
            config.automatic = true;
            mode_valid = true;
        } else if (strcmp(mode, "on") == 0) {
            config.automatic = false;
            mode_valid = true;
        } else if (strcmp(mode, "off") == 0) {
            config.enabled = false;
            mode_off = true;
            mode_valid = true;
        } else {
            MOE_CACHE_LOG("[moe-cache] ignoring invalid GGML_CUDA_MOE_CACHE_MODE=%s\n", mode);
        }
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE", 0, 1, value)) {
        config.enabled = value != 0 && !mode_off;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_BUDGET_MB", 1, 1024 * 1024, value)) {
        config.budget_mb = (size_t)value;
        if (!mode_valid) {
            config.automatic = false;
        }
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_RESERVE_MB", 0, 1024 * 1024, value)) {
        config.reserve_mb = (size_t)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB", 1, 1024 * 1024, value)) {
        config.min_expert_bytes = (size_t)value << 10;
        config.min_expert_explicit = true;
    }
    if (moe_cache_env_i64(
            "GGML_CUDA_MOE_CACHE_MAX_BATCH", 1, moe_cache_batch_max, value)) {
        config.max_batch = (int)value;
        config.max_batch_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_INSERTS", 1, 1024, value)) {
        config.inserts_per_plan = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_ADMIT_AFTER", 1, 255, value)) {
        config.admit_after = (int)value;
        config.admit_after_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_THROTTLE", 1, 1024, value)) {
        config.readmit_after = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_QUEUE", 1, 65536, value)) {
        config.queue_max = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_QUEUE_MB", 1, 1024 * 1024, value)) {
        config.queue_mb = (size_t)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_STATS", 0, INT_MAX, value)) {
        config.stats_every = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_NDEV", 1, INT_MAX, value)) {
        config.max_devices = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_SERIAL_FILL", 0, 1, value)) {
        config.serial_fill = value != 0;
        config.serial_fill_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_DEDICATED_MMV", 0, 1, value)) {
        config.force_dedicated_mmv = value != 0;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_EXPERT_STORE_SHADOW", 0, 1, value)) {
        config.expert_store_shadow = value != 0;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", 0, 1, value)) {
        config.static_exclusive = value != 0;
        config.expert_store_shadow |= config.static_exclusive;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", 0, 1, value)) {
        config.dynamic_exclusive = value != 0;
        config.expert_store_shadow |= config.dynamic_exclusive;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", 1, 64, value)) {
        config.dynamic_decode_tokens = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_EXPERT_STORE_STATIC_DRY_RUN", 0, 1, value)) {
        config.static_dry_run = value != 0;
    }
    if (const char * arm = getenv("GGML_CUDA_MOE_EXPERT_STORE_STATIC_ARM_FILE")) {
        config.static_arm_file = arm;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS", 0, 8, value)) {
        config.overlap_cpu_rows = (int)value;
        config.overlap_cpu_rows_explicit = true;
    }
    moe_cache_apply_mode_defaults(config);
    if (config.static_exclusive || config.dynamic_exclusive) {
        config.overlap_cpu_rows = 0;
    }
    config.min_compute_capability = moe_cache_min_compute_capability(config.automatic);
    if (const char * fail = getenv("GGML_CUDA_MOE_CACHE_FAIL")) {
        config.fail_stage = fail;
    }

    return config;
}

static bool moe_cache_fail(const moe_cache_session & session, const char * stage) {
    const std::string & value = session.config.fail_stage;
    if (value.empty()) {
        return false;
    }
    if (value == "all" || value == stage) {
        return true;
    }

    size_t begin = 0;
    while (begin < value.size()) {
        size_t end = value.find(',', begin);
        if (end == std::string::npos) {
            end = value.size();
        }
        if (value.compare(begin, end - begin, stage) == 0) {
            return true;
        }
        begin = end + 1;
    }
    return false;
}

static bool moe_cache_ranges_overlap(
        const void * lhs, size_t lhs_size, const void * rhs, size_t rhs_size) {
    if (!lhs || !rhs || lhs_size == 0 || rhs_size == 0) {
        return false;
    }
    const uintptr_t l = (uintptr_t)lhs;
    const uintptr_t r = (uintptr_t)rhs;
    return (l <= r ? r - l < lhs_size : l - r < rhs_size);
}

static uint64_t moe_cache_name_hash(const char * text) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    while (*text) {
        hash ^= (unsigned char)*text++;
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

static bool moe_cache_layer_number(const char * name, int & layer) {
    const char * marker = strstr(name, "blk.");
    if (!marker) {
        return false;
    }

    const char * first = marker + 4;
    char * end = nullptr;
    errno = 0;
    const long parsed = strtol(first, &end, 10);
    if (errno != 0 || end == first || parsed < 0 || parsed > INT_MAX) {
        return false;
    }
    if (*end != '.' && *end != '\0') {
        return false;
    }
    layer = (int)parsed;
    return true;
}

static bool moe_cache_tensor_name_supported(const char * name) {
    return strstr(name, "_exps") || strstr(name, "_chexps");
}

static bool moe_cache_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static void moe_cache_lru_remove(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    if (slot.prev >= 0) {
        pool.slots[slot.prev].next = slot.next;
    } else {
        pool.lru_head = slot.next;
    }
    if (slot.next >= 0) {
        pool.slots[slot.next].prev = slot.prev;
    } else {
        pool.lru_tail = slot.prev;
    }
    slot.prev = -1;
    slot.next = -1;
}

static void moe_cache_lru_push_back(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    slot.prev = pool.lru_tail;
    slot.next = -1;
    if (pool.lru_tail >= 0) {
        pool.slots[pool.lru_tail].next = index;
    } else {
        pool.lru_head = index;
    }
    pool.lru_tail = index;
}

static void moe_cache_map_erase(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    auto it = pool.map.find(slot.key);
    if (it != pool.map.end() && it->second == index) {
        pool.map.erase(it);
    }
}

static int moe_cache_shadow_part_index(ggml_moe_expert_part_role role) {
    switch (role) {
        case GGML_MOE_EXPERT_PART_GATE: return 0;
        case GGML_MOE_EXPERT_PART_UP:   return 1;
        case GGML_MOE_EXPERT_PART_DOWN: return 2;
        case GGML_MOE_EXPERT_PART_OTHER: break;
    }
    return -1;
}

static void moe_cache_shadow_disable(
        moe_cache_pool & pool, const char * operation,
        ggml_moe_expert_store_status status) {
    if (!pool.shadow || !pool.shadow->store) {
        return;
    }
    MOE_CACHE_LOG("[moe-cache] atomic expert-store shadow disabled during %s: %s\n",
            operation, ggml_moe_expert_store_status_name(status));
    if (pool.shadow->static_exclusive) {
        pool.shadow->static_failed = true;
        return;
    }
    (void) ggml_moe_expert_store_destroy(pool.shadow->store);
    pool.shadow->store = nullptr;
    pool.shadow->bundles.clear();
}

static void moe_cache_shadow_bind_slot(
        moe_cache_pool & pool, moe_cache_slot & slot,
        const void * host_base, int32_t expert,
        size_t expert_size, int wtype) {
    if (!pool.shadow || !pool.shadow->store) {
        return;
    }
    moe_cache_shadow_tracker & shadow = *pool.shadow;
    struct ggml_moe_expert_inventory_lookup inventory = {};
    ggml_moe_expert_store_status status =
        ggml_moe_expert_inventory_lookup(host_base, expert, &inventory);
    if (status == GGML_MOE_EXPERT_STORE_NOT_FOUND) {
        return;
    }
    if (status != GGML_MOE_EXPERT_STORE_OK ||
        inventory.type != wtype || inventory.expert_size != expert_size ||
        inventory.bundle_bytes < expert_size) {
        moe_cache_shadow_disable(pool, "inventory lookup",
                status == GGML_MOE_EXPERT_STORE_OK
                    ? GGML_MOE_EXPERT_STORE_UNSAFE : status);
        return;
    }
    const int part_index = moe_cache_shadow_part_index(inventory.role);
    if (part_index < 0) {
        moe_cache_shadow_disable(
                pool, "inventory role", GGML_MOE_EXPERT_STORE_UNSAFE);
        return;
    }

    auto found = shadow.bundles.find(inventory.key);
    if (found == shadow.bundles.end()) {
        const ggml_moe_expert_part parts[] = {
            {GGML_MOE_EXPERT_PART_GATE, inventory.part_bytes[0]},
            {GGML_MOE_EXPERT_PART_UP,   inventory.part_bytes[1]},
            {GGML_MOE_EXPERT_PART_DOWN, inventory.part_bytes[2]},
        };
        status = ggml_moe_expert_store_register(
                shadow.store, inventory.key, parts, 3);
        if (status == GGML_MOE_EXPERT_STORE_OK) {
            try {
                found = shadow.bundles.emplace(
                        inventory.key, moe_cache_shadow_bundle{}).first;
            } catch (...) {
                (void) ggml_moe_expert_store_unregister(
                        shadow.store, inventory.key);
                status = GGML_MOE_EXPERT_STORE_NO_MEMORY;
            }
        }
        if (status != GGML_MOE_EXPERT_STORE_OK) {
            moe_cache_shadow_disable(pool, "atomic bundle registration", status);
            return;
        }
    }

    slot.shadow_managed = true;
    slot.shadow_part = (uint8_t)part_index;
    slot.shadow_bundle = inventory.key;
}

static uint64_t moe_cache_static_checksum(const void * data, size_t bytes) {
    const uint8_t * input = (const uint8_t *)data;
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t index = 0; index < bytes; index++) {
        hash = (hash ^ input[index]) * UINT64_C(1099511628211);
    }
    return hash;
}

static bool moe_cache_static_is_armed(
        const moe_cache_shadow_tracker & shadow) {
    return shadow.static_arm_file.empty() ||
        access(shadow.static_arm_file.c_str(), F_OK) == 0;
}

static bool moe_cache_static_try_release(
        moe_cache_shadow_tracker & shadow,
        ggml_moe_expert_key key,
        moe_cache_shadow_bundle & bundle,
        const moe_cache_session * session = nullptr) {
    if (!shadow.static_exclusive || shadow.static_dry_run ||
        !moe_cache_static_is_armed(shadow) ||
        shadow.static_failed || bundle.host_released || bundle.release_failed ||
        bundle.resident_parts != UINT8_C(0x7)) {
        return !shadow.static_failed;
    }
    if (bundle.readers != 0) {
        bundle.release_pending = true;
        return true;
    }
#if !defined(__linux__)
    shadow.static_failed = true;
    return false;
#else
    struct ggml_moe_expert_inventory_lookup inventory = {};
    const int32_t inventory_expert =
        bundle.parts[0].pool->slots[bundle.parts[0].slot].key.expert;
    if (ggml_moe_expert_inventory_lookup(
            bundle.parts[0].pool->slots[bundle.parts[0].slot].key.tensor,
            inventory_expert, &inventory) != GGML_MOE_EXPERT_STORE_OK) {
        shadow.static_failed = true;
        return false;
    }
    const bool olmoe_types =
        inventory.arch == GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE &&
        inventory.part_types[0] == GGML_TYPE_Q4_K &&
        inventory.part_types[1] == GGML_TYPE_Q4_K &&
        (inventory.part_types[2] == GGML_TYPE_Q4_K ||
         inventory.part_types[2] == GGML_TYPE_Q6_K);
    const bool deepseek4_types = shadow.dynamic_exclusive &&
        inventory.arch == GGML_MOE_EXPERT_INVENTORY_ARCH_DEEPSEEK4 &&
        inventory.part_types[0] == GGML_TYPE_MXFP4 &&
        inventory.part_types[1] == GGML_TYPE_MXFP4 &&
        inventory.part_types[2] == GGML_TYPE_MXFP4;
    if (!olmoe_types && !deepseek4_types) {
        shadow.static_failed = true;
        return false;
    }
    const long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0 || (page_value & (page_value - 1)) != 0) {
        shadow.static_failed = true;
        return false;
    }
    const uintptr_t page = (uintptr_t)page_value;
    size_t logical = 0;
    for (int role = 0; role < 3; role++) {
        moe_cache_static_part & part = bundle.parts[role];
        if (!part.pool || part.slot < 0 || part.slot >= part.pool->n_slots ||
            (!part.pool->covers_all_entries && !shadow.dynamic_exclusive)) {
            return true; // Full static capacity is not available yet.
        }
        moe_cache_slot & resident = part.pool->slots[part.slot];
        if (resident.state != moe_cache_slot_state::valid ||
            resident.readers != 0 || !resident.shadow_managed ||
            resident.shadow_bundle.owner != key.owner ||
            resident.shadow_bundle.expert != key.expert) {
            bundle.release_pending = true;
            return true;
        }
        part.host = const_cast<char *>(
            (const char *)inventory.part_data[role]) +
            (size_t)inventory.expert * inventory.part_bytes[role];
        part.bytes = inventory.part_bytes[role];
        const uintptr_t begin = ((uintptr_t)part.host + page - 1) & ~(page - 1);
        const uintptr_t end = ((uintptr_t)part.host + part.bytes) & ~(page - 1);
        part.released_begin = (void *)begin;
        part.released_bytes = end > begin ? end - begin : 0;
        if (!moe_cache_static_range_is_pageable(part.host, part.bytes)) {
            MOE_CACHE_LOG("[moe-cache] release range is not pageable role=%d host=%p bytes=%zu\n",
                    role, part.host, part.bytes);
            shadow.static_failed = true;
            return false;
        }
        logical += part.bytes;
    }
    // active_sources is protected by session.mu. Every managed operation holds
    // a tensor-range reference until its RAM worker barrier and provider end.
    // Callers pass session only while holding that mutex.
    if (session) {
        for (const auto & active : session->active_sources) {
            if (active.second.references <= 0) {
                continue;
            }
            for (const moe_cache_static_part & part : bundle.parts) {
                if (moe_cache_ranges_overlap(
                        active.first, active.second.bytes,
                        part.host, part.bytes)) {
                    bundle.release_pending = true;
                    return true;
                }
            }
        }
    }
    for (moe_cache_static_part & part : bundle.parts) {
        part.checksum = moe_cache_static_checksum(part.host, part.bytes);
    }

    ggml_moe_expert_store_info info = {};
    ggml_moe_expert_store_status status =
        ggml_moe_expert_store_query(shadow.store, key, &info);
    if (status != GGML_MOE_EXPERT_STORE_OK ||
        info.location != GGML_MOE_EXPERT_LOCATION_SHADOW) {
        MOE_CACHE_LOG("[moe-cache] release authority mismatch status=%s location=%d key=%llu/%lld\n",
                ggml_moe_expert_store_status_name(status), (int)info.location,
                (unsigned long long)key.owner, (long long)key.expert);
        shadow.static_failed = true;
        return false;
    }
    ggml_moe_expert_store_ticket ticket = {};
    status = ggml_moe_expert_store_begin_host_release(
            shadow.store, key, &ticket);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        shadow.static_failed = true;
        return false;
    }
    size_t actual_released = 0;
    bool ok = true;
    for (int role = 0; role < 3; role++) {
        moe_cache_static_part & part = bundle.parts[role];
        const bool dynamic_injected = session && shadow.dynamic_exclusive &&
            ((role == 0 && moe_cache_fail(*session, "dynamic-release-gate")) ||
             (role == 1 && moe_cache_fail(*session, "dynamic-release-up")) ||
             (role == 2 && moe_cache_fail(*session, "dynamic-release-down")));
        if (shadow.inject_madvise_failure_role == role || dynamic_injected ||
            (part.released_bytes > 0 &&
             madvise(part.released_begin, part.released_bytes,
                     MADV_DONTNEED) != 0)) {
            ok = false;
            break;
        }
        actual_released += part.released_bytes;
    }
    if (!ok && actual_released == 0) {
        (void)ggml_moe_expert_store_fail(shadow.store, &ticket);
        bundle.release_failed = true;
        bundle.release_pending = false;
        shadow.static_failed = true;
        return false;
    }
    // If a later madvise failed, some host pages are already gone. Device is
    // the only complete copy, so commit DEVICE authority and preserve slots.
    status = ggml_moe_expert_store_complete(shadow.store, &ticket);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        bundle.host_released = actual_released != 0;
        bundle.release_failed = true;
        bundle.release_pending = false;
        shadow.static_failed = true;
        return false;
    }
    bundle.host_released = true;
    bundle.release_failed = !ok;
    bundle.release_pending = false;
    shadow.static_bundles_released++;
    shadow.static_logical_bytes += logical;
    shadow.static_released_bytes += actual_released;
    shadow.static_residual_bytes += logical - actual_released;
    if (!ok) {
        shadow.static_failed = true;
        return false;
    }
    return true;
#endif
}

static bool moe_cache_static_restore_bundle(
        moe_cache_shadow_tracker & shadow,
        ggml_moe_expert_key key,
        moe_cache_shadow_bundle & bundle,
        cudaStream_t transfer_stream = nullptr,
        void * external_stage = nullptr,
        size_t external_capacity = 0,
        uint64_t * d2h_ns = nullptr,
        uint64_t * checksum_ns = nullptr) {
    if (!bundle.host_released) {
        return true;
    }
    shadow.static_restore_attempts++;
    ggml_moe_expert_store_ticket download = {};
    ggml_moe_expert_store_status status =
        ggml_moe_expert_store_begin_download(shadow.store, key, &download);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        shadow.static_restore_failures++;
        return false;
    }
    size_t capacity = external_capacity;
    if (!external_stage) {
        capacity = 0;
        for (const moe_cache_static_part & part : bundle.parts) {
            capacity = std::max(capacity, std::min<size_t>(part.bytes, 8u << 20));
        }
    }
    void * stage = external_stage;
    const bool own_stage = stage == nullptr;
    ggml_cuda_set_device(shadow.logical_device);
    cudaError_t error = shadow.inject_restore_failure
        ? cudaErrorUnknown : own_stage ? cudaMallocHost(&stage, capacity) : cudaSuccess;
    const auto d2h_begin = std::chrono::steady_clock::now();
    for (int role = 0; error == cudaSuccess && role < 3; role++) {
        moe_cache_static_part & part = bundle.parts[role];
        if (!part.pool || !part.pool->slab || part.slot < 0 ||
            part.slot >= part.pool->n_slots) {
            error = cudaErrorInvalidValue;
            break;
        }
        const char * source = part.pool->slab +
            (size_t)part.slot * part.pool->expert_size;
        for (size_t offset = 0; offset < part.bytes; offset += capacity) {
            const size_t chunk = std::min(capacity, part.bytes - offset);
            if (transfer_stream) {
                error = cudaMemcpyAsync(stage, source + offset, chunk,
                        cudaMemcpyDeviceToHost, transfer_stream);
                if (error == cudaSuccess) {
                    error = cudaStreamSynchronize(transfer_stream);
                }
            } else {
                error = cudaMemcpy(stage, source + offset, chunk,
                        cudaMemcpyDeviceToHost);
            }
            if (error != cudaSuccess) {
                break;
            }
            memcpy((char *)part.host + offset, stage, chunk);
        }
    }
    const auto d2h_end = std::chrono::steady_clock::now();
    if (d2h_ns) {
        *d2h_ns += (uint64_t)std::chrono::duration_cast<
            std::chrono::nanoseconds>(d2h_end - d2h_begin).count();
    }
    if (stage && own_stage) {
        cudaFreeHost(stage);
    }
    const auto checksum_begin = std::chrono::steady_clock::now();
    bool checksum_ok = error == cudaSuccess;
    for (int role = 0; checksum_ok && role < 3; role++) {
        checksum_ok = moe_cache_static_checksum(
                bundle.parts[role].host, bundle.parts[role].bytes) ==
            bundle.parts[role].checksum;
    }
    const auto checksum_end = std::chrono::steady_clock::now();
    if (checksum_ns) {
        *checksum_ns += (uint64_t)std::chrono::duration_cast<
            std::chrono::nanoseconds>(checksum_end - checksum_begin).count();
    }
    if (!checksum_ok) {
        (void)ggml_moe_expert_store_fail(shadow.store, &download);
        shadow.static_restore_failures++;
        shadow.static_failed = true;
        return false;
    }
    status = ggml_moe_expert_store_complete(shadow.store, &download);
    ggml_moe_expert_store_ticket release = {};
    if (status == GGML_MOE_EXPERT_STORE_OK) {
        status = ggml_moe_expert_store_begin_device_release(
                shadow.store, key, &release);
    }
    if (status == GGML_MOE_EXPERT_STORE_OK) {
        status = ggml_moe_expert_store_complete(shadow.store, &release);
    }
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        shadow.static_restore_failures++;
        shadow.static_failed = true;
        return false;
    }
    bundle.host_released = false;
    shadow.static_bundles_restored++;
    return true;
}

static bool moe_cache_static_restore_all(
        moe_cache_device & device,
        const void * base = nullptr, size_t bytes = 0) {
    if (!device.shadow || !device.shadow->static_exclusive) {
        return true;
    }
    moe_cache_shadow_tracker & shadow = *device.shadow;
    for (auto & entry : shadow.bundles) {
        moe_cache_shadow_bundle & bundle = entry.second;
        if (!bundle.host_released) {
            continue;
        }
        bool overlaps = base == nullptr;
        for (const moe_cache_static_part & part : bundle.parts) {
            overlaps |= base && moe_cache_ranges_overlap(
                part.host, part.bytes, base, bytes);
        }
        if (overlaps && !moe_cache_static_restore_bundle(
                shadow, entry.first, bundle)) {
            return false;
        }
    }
    return true;
}

static bool moe_cache_static_release_pending_locked(
        moe_cache_session & session,
        moe_cache_device & device,
        bool scan_all = false) {
    if (!device.shadow || !device.shadow->static_exclusive ||
        device.shadow->dynamic_exclusive ||
        !moe_cache_static_is_armed(*device.shadow)) {
        return true;
    }
    for (auto & entry : device.shadow->bundles) {
        if ((scan_all || entry.second.release_pending) &&
            !moe_cache_static_try_release(
                *device.shadow, entry.first, entry.second, &session)) {
            return false;
        }
    }
    return true;
}

static void moe_cache_shadow_mark_resident(
        moe_cache_session & session,
        moe_cache_pool & pool, const moe_cache_slot & slot) {
    if (!pool.shadow || !pool.shadow->store || !slot.shadow_managed) {
        return;
    }
    moe_cache_shadow_tracker & shadow = *pool.shadow;
    auto found = shadow.bundles.find(slot.shadow_bundle);
    if (found == shadow.bundles.end() || slot.shadow_part >= 3) {
        moe_cache_shadow_disable(
                pool, "resident part", GGML_MOE_EXPERT_STORE_STALE);
        return;
    }
    const uint8_t bit = (uint8_t)(1u << slot.shadow_part);
    if ((found->second.resident_parts & bit) != 0) {
        moe_cache_shadow_disable(
                pool, "duplicate resident part", GGML_MOE_EXPERT_STORE_STALE);
        return;
    }
    found->second.parts[slot.shadow_part].pool = &pool;
    found->second.parts[slot.shadow_part].slot =
        (int)(&slot - pool.slots.data());
    found->second.resident_parts |= bit;
    if (found->second.resident_parts != UINT8_C(0x7)) {
        return;
    }

    ggml_moe_expert_store_info info = {};
    ggml_moe_expert_store_status status = ggml_moe_expert_store_query(
            shadow.store, slot.shadow_bundle, &info);
    if (status != GGML_MOE_EXPERT_STORE_OK ||
        info.location != GGML_MOE_EXPERT_LOCATION_HOST) {
        moe_cache_shadow_disable(pool, "atomic bundle completion",
                status == GGML_MOE_EXPERT_STORE_OK
                    ? GGML_MOE_EXPERT_STORE_WRONG_STATE : status);
        return;
    }
    ggml_moe_expert_store_selection selection = {};
    status = ggml_moe_expert_store_select_slot(
            shadow.store, info.bytes, &selection);
    if (status != GGML_MOE_EXPERT_STORE_OK || selection.occupied) {
        moe_cache_shadow_disable(pool, "atomic slot selection",
                status == GGML_MOE_EXPERT_STORE_OK
                    ? GGML_MOE_EXPERT_STORE_SLOT_OCCUPIED : status);
        return;
    }
    ggml_moe_expert_store_ticket ticket = {};
    status = ggml_moe_expert_store_begin_upload(
            shadow.store, slot.shadow_bundle, selection.slot, &ticket);
    if (status == GGML_MOE_EXPERT_STORE_OK) {
        status = ggml_moe_expert_store_complete(shadow.store, &ticket);
    }
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        moe_cache_shadow_disable(pool, "atomic bundle completion", status);
        return;
    }
    (void)moe_cache_static_try_release(
            shadow, slot.shadow_bundle, found->second, &session);
}

static uint32_t moe_cache_shadow_bundle_readers(
        const moe_cache_pool & pool, const moe_cache_slot & slot) {
    if (!pool.shadow || !slot.shadow_managed) {
        return 0;
    }
    auto found = pool.shadow->bundles.find(slot.shadow_bundle);
    return found == pool.shadow->bundles.end() ? 0 : found->second.readers;
}

static void moe_cache_slot_pin(moe_cache_pool & pool, moe_cache_slot & slot) {
    slot.readers++;
    if (pool.shadow && slot.shadow_managed) {
        auto found = pool.shadow->bundles.find(slot.shadow_bundle);
        if (found != pool.shadow->bundles.end()) {
            found->second.readers++;
        }
    }
}

static void moe_cache_slot_unpin(
        moe_cache_session & session,
        moe_cache_pool & pool, moe_cache_slot & slot) {
    if (slot.readers > 0) {
        slot.readers--;
    }
    if (pool.shadow && slot.shadow_managed) {
        auto found = pool.shadow->bundles.find(slot.shadow_bundle);
        if (found != pool.shadow->bundles.end() && found->second.readers > 0) {
            found->second.readers--;
            if (found->second.readers == 0 &&
                !pool.shadow->dynamic_exclusive) {
                (void)moe_cache_static_try_release(
                        *pool.shadow, slot.shadow_bundle, found->second, &session);
            }
        }
    }
}

static bool moe_cache_shadow_reset_slot(
        moe_cache_pool & pool, moe_cache_slot & slot) {
    if (!pool.shadow || !pool.shadow->store || !slot.shadow_managed ||
        slot.state == moe_cache_slot_state::free) {
        return false;
    }
    moe_cache_shadow_tracker & shadow = *pool.shadow;
    auto found = shadow.bundles.find(slot.shadow_bundle);
    if (found == shadow.bundles.end() || slot.shadow_part >= 3) {
        moe_cache_shadow_disable(
                pool, "slot reset lookup", GGML_MOE_EXPERT_STORE_STALE);
        return false;
    }
    if (slot.state == moe_cache_slot_state::copying) {
        return true;
    }

    const uint8_t bit = (uint8_t)(1u << slot.shadow_part);
    if ((found->second.resident_parts & bit) == 0) {
        moe_cache_shadow_disable(
                pool, "nonresident slot reset", GGML_MOE_EXPERT_STORE_STALE);
        return false;
    }
    found->second.resident_parts &= (uint8_t)~bit;

    ggml_moe_expert_store_info info = {};
    ggml_moe_expert_store_status status = ggml_moe_expert_store_query(
            shadow.store, slot.shadow_bundle, &info);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        moe_cache_shadow_disable(pool, "bundle release query", status);
        return false;
    }
    if (info.location == GGML_MOE_EXPERT_LOCATION_HOST) {
        return false;
    }
    if (info.location != GGML_MOE_EXPERT_LOCATION_SHADOW) {
        moe_cache_shadow_disable(
                pool, "bundle release state", GGML_MOE_EXPERT_STORE_WRONG_STATE);
        return false;
    }
    ggml_moe_expert_store_ticket release = {};
    status = ggml_moe_expert_store_begin_device_release(
            shadow.store, slot.shadow_bundle, &release);
    if (status == GGML_MOE_EXPERT_STORE_OK) {
        status = ggml_moe_expert_store_complete(shadow.store, &release);
    }
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        moe_cache_shadow_disable(pool, "atomic bundle release", status);
        return false;
    }
    return true;
}

static void moe_cache_slot_reset(
        moe_cache_pool & pool, int index, bool add_to_free,
        moe_cache_slot_reset_reason reason = moe_cache_slot_reset_reason::other) {
    moe_cache_slot & slot = pool.slots[index];
    if (pool.shadow && pool.shadow->static_exclusive && slot.shadow_managed) {
        auto found = pool.shadow->bundles.find(slot.shadow_bundle);
        if (found != pool.shadow->bundles.end() && found->second.host_released) {
            pool.shadow->static_failed = true;
            MOE_CACHE_LOG("[moe-cache] static-exclusive refused device-authoritative slot reset\n");
            return;
        }
    }
    const moe_cache_slot_state old_state = slot.state;
    const bool mirrored = moe_cache_shadow_reset_slot(pool, slot);
    if (mirrored && reason == moe_cache_slot_reset_reason::replacement &&
        old_state == moe_cache_slot_state::valid && slot.shadow_part < 3 &&
        pool.shadow) {
        pool.shadow->replacement_releases[slot.shadow_part]++;
    }
    if (mirrored && reason == moe_cache_slot_reset_reason::injected_insert_failure &&
        old_state == moe_cache_slot_state::copying && pool.shadow) {
        pool.shadow->insert_failure_rollbacks++;
    }
    if (slot.state == moe_cache_slot_state::valid) {
        moe_cache_lru_remove(pool, index);
    }
    moe_cache_map_erase(pool, index);
    slot.key = {};
    slot.generation++;
    slot.readers = 0;
    slot.state = moe_cache_slot_state::free;
    slot.shadow_managed = false;
    slot.shadow_part = 0;
    slot.shadow_bundle = {};
    slot.prev = -1;
    slot.next = -1;
    if (add_to_free) {
        pool.free_slots.push_back(index);
    }
}

static bool moe_cache_cuda_ok(
        moe_cache_device & device, cudaError_t error, const char * operation, bool fatal) {
    if (error == cudaSuccess) {
        return true;
    }

    (void)cudaGetLastError();
    if (device.error_logs.fetch_add(1) < 8) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d %s failed: %s\n",
                device.physical, operation, cudaGetErrorString(error));
    }
    if (fatal && error != cudaErrorMemoryAllocation) {
        device.dead.store(true);
    }
    return false;
}

static bool moe_cache_grow_device(
        moe_cache_device & device, void ** pointer, size_t & capacity,
        size_t required, const char * operation) {
    if (capacity >= required) {
        return true;
    }
    if (required > (std::numeric_limits<size_t>::max() - 256) / 2) {
        return false;
    }

    const size_t requested = required * 2 + 256;
    void * fresh = nullptr;
    cudaError_t error = cudaMalloc(&fresh, requested);
    if (error == cudaErrorMemoryAllocation && *pointer) {
        (void)cudaGetLastError();
        if (!moe_cache_cuda_ok(
                    device, cudaFree(*pointer), "scratch replacement free", true)) {
            return false;
        }
        moe_cache_budget_allocation(device, capacity, false);
        *pointer = nullptr;
        capacity = 0;
        error = cudaMalloc(&fresh, requested);
    }
    if (!moe_cache_cuda_ok(device, error, operation, false)) {
        return false;
    }
    if (*pointer) {
        const size_t old_capacity = capacity;
        if (!moe_cache_cuda_ok(
                    device, cudaFree(*pointer), "scratch replacement free", true)) {
            cudaFree(fresh);
            return false;
        }
        moe_cache_budget_reallocation(device, old_capacity, requested);
    } else {
        moe_cache_budget_allocation(device, requested, true);
    }
    *pointer = fresh;
    capacity = requested;
    return true;
}

static size_t moe_cache_growth_capacity(size_t capacity, size_t required) {
    if (capacity >= required) {
        return capacity;
    }
    if (required > (std::numeric_limits<size_t>::max() - 256) / 2) {
        return 0;
    }
    return required * 2 + 256;
}

static bool moe_cache_scratch_requirements(
        int64_t n_in, int64_t n_out, moe_cache_scratch & result) {
    constexpr size_t max_rows = moe_cache_node_rows_max;
    if (n_in <= 0 || n_out <= 0 ||
        n_in > INT64_MAX - (MATRIX_ROW_PADDING - 1)) {
        return false;
    }
    const int64_t padded_n_in =
        ((n_in + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    if ((uint64_t)n_in > SIZE_MAX / (max_rows * sizeof(float)) ||
        (uint64_t)n_out > SIZE_MAX / (max_rows * sizeof(float)) ||
        (uint64_t)(padded_n_in / QK8_1) >
            SIZE_MAX / (max_rows * sizeof(block_q8_1))) {
        return false;
    }

    const size_t ids_bytes = 3 * max_rows * sizeof(int32_t);
    const size_t act_bytes = max_rows * (size_t)n_in * sizeof(float);
    if (ids_bytes > SIZE_MAX - act_bytes) {
        return false;
    }
    const size_t capacities[] = {
        moe_cache_growth_capacity(0, ids_bytes + act_bytes),
        moe_cache_growth_capacity(
                0, max_rows * (size_t)(padded_n_in / QK8_1) * sizeof(block_q8_1)),
        moe_cache_growth_capacity(0, max_rows * (size_t)n_out * sizeof(float)),
    };
    for (size_t capacity : capacities) {
        if (capacity == 0) {
            return false;
        }
    }
    result = {capacities[0], capacities[1], capacities[2]};
    return true;
}

static size_t moe_cache_scratch_total(
        const moe_cache_scratch & current,
        const moe_cache_scratch * additional = nullptr) {
    const size_t capacities[] = {
        additional ? std::max(current.input, additional->input) : current.input,
        additional ? std::max(current.q8, additional->q8) : current.q8,
        additional ? std::max(current.out, additional->out) : current.out,
    };
    size_t total = 0;
    for (size_t capacity : capacities) {
        if (capacity > SIZE_MAX - total) {
            return SIZE_MAX;
        }
        total += capacity;
    }
    return total;
}

static int moe_cache_query_config(
        int automatic, size_t budget_mib, ggml_moe_cache_config * result) {
    if (!result) {
        return 0;
    }

    moe_cache_config config = moe_cache_read_config();
    if (automatic >= 0) {
        config.enabled = true;
        config.automatic = automatic != 0;
        moe_cache_apply_mode_defaults(config);
        config.min_compute_capability =
            moe_cache_min_compute_capability(config.automatic);
    }
    if (budget_mib > 0) {
        config.budget_mb = budget_mib;
    }
    if (!config.enabled || config.budget_mb > (SIZE_MAX >> 20) ||
        config.reserve_mb > (SIZE_MAX >> 20)) {
        return 0;
    }

    result->budget_bytes = config.budget_mb << 20;
    result->reserve_bytes = config.reserve_mb << 20;
    result->minimum_slab_bytes = config.minimum_slab_bytes;
    result->min_expert_bytes = config.min_expert_bytes;
    result->min_expert_explicit = config.min_expert_explicit;
    result->max_batch = config.max_batch;
    result->min_compute_capability = config.min_compute_capability;
    result->min_devices = config.automatic ? 2 : 1;
    result->overlap_cpu_rows = config.overlap_cpu_rows;
    return 1;
}

static int moe_cache_query_device(
        void * opaque, const ggml_moe_cache_config * config,
        ggml_moe_cache_device_caps * result) {
    if (!opaque || !config || !result || !ggml_moe_cache.owner) {
        return 0;
    }

    ggml_backend_dev_t device = (ggml_backend_dev_t)opaque;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    if ((const void *)reg != ggml_moe_cache.owner) {
        return 0;
    }

    int logical = -1;
    const size_t count = ggml_backend_reg_dev_count(reg);
    for (size_t index = 0; index < count; index++) {
        if (ggml_backend_reg_dev_get(reg, index) == device) {
            logical = (int)index;
            break;
        }
    }
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (logical < 0 || logical >= info.device_count) {
        return 0;
    }

    const auto & cuda_device = info.devices[logical];
    if (cuda_device.cc < config->min_compute_capability) {
        return 0;
    }
    result->logical_device = logical;
    result->physical_device = cuda_device.physical_device;
    result->compute_capability = cuda_device.cc;
    result->min_expert_bytes = config->min_expert_explicit
        ? config->min_expert_bytes
        : moe_cache_default_min_expert_bytes(cuda_device.cc);
    return 1;
}

static int moe_cache_query_shape(
        int wtype, int64_t n_in, int64_t n_out, int64_t n_expert,
        size_t expert_size,
        ggml_moe_cache_shape_caps * result) {
    if (!result || n_in <= 0 || n_out <= 0 || n_expert <= 0 ||
        !moe_cache_type_supported((ggml_type)wtype)) {
        return 0;
    }

    const size_t row_size = ggml_row_size((ggml_type)wtype, n_in);
    if (row_size == 0 || (uint64_t)n_out > SIZE_MAX / row_size ||
        expert_size != (size_t)n_out * row_size ||
        expert_size > SIZE_MAX / moe_cache_pool_slots_min) {
        return 0;
    }

    moe_cache_scratch scratch;
    if (!moe_cache_scratch_requirements(n_in, n_out, scratch)) {
        return 0;
    }
    const size_t scratch_bytes = moe_cache_scratch_total(scratch);
    const size_t pool_bytes = expert_size * moe_cache_pool_slots_min;
    if (scratch_bytes == SIZE_MAX || pool_bytes > SIZE_MAX - scratch_bytes) {
        return 0;
    }
    result->scratch_bytes = scratch_bytes;
    result->pool_bytes = pool_bytes;
    result->minimum_bytes = scratch_bytes + pool_bytes;
    return 1;
}

static bool moe_cache_grow_host(
        moe_cache_device & device, void ** pointer, size_t & capacity,
        size_t required, const char * operation) {
    if (capacity >= required) {
        return true;
    }
    if (required > (std::numeric_limits<size_t>::max() - 256) / 2) {
        return false;
    }

    const size_t requested = required * 2 + 256;
    void * fresh = nullptr;
    if (!moe_cache_cuda_ok(device, cudaMallocHost(&fresh, requested), operation, false)) {
        return false;
    }
    if (*pointer) {
        cudaFreeHost(*pointer);
    }
    *pointer = fresh;
    capacity = requested;
    return true;
}

static bool moe_cache_dynamic_spec_active_locked(
        const moe_cache_session & session,
        const moe_cache_dynamic_bundle_spec & spec) {
    for (const auto & active : session.active_sources) {
        if (active.second.references <= 0) {
            continue;
        }
        for (int role = 0; role < 3; role++) {
            if (moe_cache_ranges_overlap(
                    active.first, active.second.bytes,
                    spec.host[role], spec.bytes[role])) {
                return true;
            }
        }
    }
    return false;
}

static bool moe_cache_dynamic_slot_type_matches(
        const moe_cache_device & device,
        const moe_cache_dynamic_slot & slot,
        const moe_cache_dynamic_bundle_spec & spec) {
    return slot.pool[2] >= 0 &&
        device.pools[slot.pool[2]]->wtype == spec.type[2];
}

static int moe_cache_dynamic_select_slot_locked(
        moe_cache_session & session,
        moe_cache_device & device,
        const moe_cache_dynamic_bundle_spec & candidate,
        bool allow_replacement = true) {
    int oldest = -1;
    uint64_t oldest_use = UINT64_MAX;
    for (int index = 0; index < (int)device.dynamic_slots.size(); index++) {
        moe_cache_dynamic_slot & slot = device.dynamic_slots[index];
        if (!moe_cache_dynamic_slot_type_matches(device, slot, candidate)) {
            continue;
        }
        if (slot.state == moe_cache_dynamic_slot_state::free) {
            return index;
        }
        if (!allow_replacement ||
            slot.state != moe_cache_dynamic_slot_state::resident ||
            slot.last_use >= oldest_use) {
            continue;
        }
        auto spec_it = device.dynamic_specs.find(slot.key);
        if (spec_it == device.dynamic_specs.end() || !device.shadow) {
            continue;
        }
        auto bundle_it = device.shadow->bundles.find(slot.key);
        if (bundle_it == device.shadow->bundles.end() ||
            !bundle_it->second.host_released ||
            bundle_it->second.readers != 0 ||
            bundle_it->second.release_pending ||
            bundle_it->second.release_failed ||
            moe_cache_dynamic_spec_active_locked(session, spec_it->second)) {
            continue;
        }
        bool pinned = false;
        for (int role = 0; role < 3; role++) {
            const moe_cache_pool & pool = *device.pools[slot.pool[role]];
            pinned |= pool.slots[slot.slot[role]].readers != 0;
        }
        if (!pinned) {
            oldest = index;
            oldest_use = slot.last_use;
        }
    }
    return oldest;
}

static void moe_cache_dynamic_fail_locked(
        moe_cache_session & session, moe_cache_device & device,
        const char * stage) {
    session.static_capacity_failed.store(true);
    if (device.shadow) {
        device.shadow->static_failed = true;
    }
    device.dynamic_queue.clear();
    device.dynamic_queued.clear();
    device.dynamic_prefill_queued.clear();
    device.dynamic_prefill_rejected.clear();
    device.dynamic_queued_bytes = 0;
    device.dynamic_failures++;
    MOE_CACHE_LOG("[moe-cache] CUDA%d dynamic-exclusive exchange failed at %s\n",
            device.physical, stage);
}

static void moe_cache_dynamic_yield_to_dispatch_waiter(
        const moe_cache_session & session, const moe_cache_device & device) {
    while (device.dispatch_waiters.load(std::memory_order_acquire) > 0 &&
           !session.stopping.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
}

static void moe_cache_dynamic_worker(
        moe_cache_session * session, moe_cache_device * device) {
    ggml_cuda_set_device(device->logical);
    int least_priority = 0;
    int greatest_priority = 0;
    cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
    if (cudaStreamCreateWithPriority(
            &device->transfer_stream, cudaStreamNonBlocking,
            least_priority) != cudaSuccess) {
        std::lock_guard<std::mutex> lock(session->mu);
        moe_cache_dynamic_fail_locked(*session, *device, "stream");
        return;
    }
    constexpr size_t stage_capacity = 8u << 20;
    void * stage = nullptr;
    if (cudaMallocHost(&stage, stage_capacity) != cudaSuccess) {
        std::lock_guard<std::mutex> lock(session->mu);
        moe_cache_dynamic_fail_locked(*session, *device, "staging");
        cudaStreamDestroy(device->transfer_stream);
        device->transfer_stream = nullptr;
        return;
    }
    for (;;) {
        ggml_moe_expert_key candidate_key = {};
        moe_cache_dynamic_bundle_spec candidate;
        int logical_index = -1;
        ggml_moe_expert_key victim_key = {};
        uint64_t generation = 0;
        bool allow_replacement = true;
        {
            std::unique_lock<std::mutex> lock(session->mu);
            session->cv.wait(lock, [&] {
                return session->stopping.load() ||
                    !device->dynamic_queue.empty();
            });
            if (session->stopping.load() && device->dynamic_queue.empty()) {
                break;
            }
            candidate_key = device->dynamic_queue.front();
            device->dynamic_queue.pop_front();
            device->dynamic_queued.erase(candidate_key);
            allow_replacement =
                device->dynamic_prefill_queued.erase(candidate_key) == 0;
            auto queued_spec = device->dynamic_specs.find(candidate_key);
            if (queued_spec != device->dynamic_specs.end()) {
                size_t bytes = 0;
                for (int role = 0; role < 3; role++) {
                    bytes += queued_spec->second.bytes[role];
                }
                device->dynamic_queued_bytes = bytes <= device->dynamic_queued_bytes
                    ? device->dynamic_queued_bytes - bytes : 0;
            }
            if (device->dynamic_map.find(candidate_key) !=
                    device->dynamic_map.end()) {
                continue;
            }
            auto spec_it = device->dynamic_specs.find(candidate_key);
            if (spec_it == device->dynamic_specs.end()) {
                moe_cache_dynamic_fail_locked(
                        *session, *device, "candidate-lookup");
                continue;
            }
            candidate = spec_it->second;
            logical_index = moe_cache_dynamic_select_slot_locked(
                    *session, *device, candidate, allow_replacement);
            if (logical_index < 0) {
                if (!allow_replacement) {
                    // A prefill miss remains host-authoritative when the pool
                    // is full. Dropping this admission request is intentional:
                    // only decode/speculative requests may select an LRU victim.
                    device->prefill_exchange_skips++;
                    try {
                        device->dynamic_prefill_rejected.insert(candidate_key);
                    } catch (...) {
                        moe_cache_dynamic_fail_locked(
                            *session, *device, "prefill-rejection");
                    }
                    continue;
                }
                if ((int)device->dynamic_queue.size() <
                        session->config.queue_max) {
                    device->dynamic_queue.push_back(candidate_key);
                    device->dynamic_queued.insert(candidate_key);
                    size_t bytes = 0;
                    for (int role = 0; role < 3; role++) {
                        bytes += candidate.bytes[role];
                    }
                    device->dynamic_queued_bytes += bytes;
                }
                session->idle_cv.wait_for(
                        lock, std::chrono::milliseconds(1));
                continue;
            }
            moe_cache_dynamic_slot & logical =
                device->dynamic_slots[logical_index];
            victim_key = logical.key;
            logical.state = moe_cache_dynamic_slot_state::exchanging;
            logical.candidate = candidate_key;
            generation = ++logical.generation;
            device->dynamic_exchange_inflight = true;
        }

        // The dispatch lock is the per-device authority boundary. It excludes
        // planners on this device without serializing independent workers on
        // other CUDA devices during D2H/checksum/H2D.
        // Do not let a queue-draining worker repeatedly reacquire an unfair
        // mutex ahead of a managed prefill node. The selected slot remains in
        // a safe pre-commit state while a waiting planner runs.
        moe_cache_dynamic_yield_to_dispatch_waiter(*session, *device);
        std::unique_lock<std::mutex> device_dispatch(device->dispatch_mu);
        const int active_workers =
            session->dynamic_workers_exchanging.fetch_add(1) + 1;
        int observed_peak = session->dynamic_workers_peak.load();
        while (observed_peak < active_workers &&
               !session->dynamic_workers_peak.compare_exchange_weak(
                   observed_peak, active_workers)) {
        }

        bool ok = true;
        uint64_t exchange_d2h_ns = 0;
        uint64_t exchange_checksum_ns = 0;
        bool victim_restored = victim_key.owner == 0;
        if (!victim_restored) {
            // Per-device dispatch exclusion makes tracker/authority mutation
            // private while allowing other devices to restore concurrently.
            auto found = device->shadow->bundles.find(victim_key);
            const bool inject = moe_cache_fail(*session, "dynamic-d2h");
            if (found != device->shadow->bundles.end()) {
                device->shadow->inject_restore_failure = inject;
                ok = moe_cache_static_restore_bundle(
                        *device->shadow, victim_key, found->second,
                        device->transfer_stream, stage, stage_capacity,
                        &exchange_d2h_ns, &exchange_checksum_ns);
                device->shadow->inject_restore_failure = false;
            } else {
                ok = false;
            }
            victim_restored = ok;
        }
        device->exchange_d2h_ns.fetch_add(
                exchange_d2h_ns, std::memory_order_relaxed);
        device->exchange_checksum_ns.fetch_add(
                exchange_checksum_ns, std::memory_order_relaxed);

        {
            std::unique_lock<std::mutex> lock(session->mu);
            moe_cache_dynamic_slot & logical =
                device->dynamic_slots[logical_index];
            if (logical.generation != generation ||
                logical.candidate.owner != candidate_key.owner ||
                logical.candidate.expert != candidate_key.expert) {
                ok = false;
            }
            if (!ok) {
                logical.state = victim_key.owner == 0
                    ? moe_cache_dynamic_slot_state::free
                    : moe_cache_dynamic_slot_state::resident;
                logical.candidate = {};
                device->dynamic_exchange_inflight = false;
                moe_cache_dynamic_fail_locked(
                        *session, *device, "d2h");
                session->dynamic_workers_exchanging.fetch_sub(1);
                session->idle_cv.notify_all();
                continue;
            }
            if (victim_key.owner != 0) {
                logical.state = moe_cache_dynamic_slot_state::commit_pending;
                session->idle_cv.wait(lock, [&] {
                    for (int role = 0; role < 3; role++) {
                        const moe_cache_pool & pool =
                            *device->pools[logical.pool[role]];
                        if (pool.slots[logical.slot[role]].readers != 0) {
                            return false;
                        }
                    }
                    return true;
                });
                device->dynamic_map.erase(victim_key);
                for (int role = 0; role < 3; role++) {
                    moe_cache_pool & pool = *device->pools[logical.pool[role]];
                    moe_cache_slot_reset(pool, logical.slot[role], false);
                }
                device->dynamic_exchanges++;
                if (!allow_replacement) {
                    // This is an authority invariant, not an optimization
                    // counter: a prefill-tagged request must never reach here.
                    device->prefill_exchanges++;
                    ok = false;
                }
            }
            for (int role = 0; role < 3; role++) {
                moe_cache_pool & pool = *device->pools[logical.pool[role]];
                moe_cache_slot & slot = pool.slots[logical.slot[role]];
                slot.key = {candidate.tensor[role],
                    (int32_t)candidate.key.expert};
                slot.generation++;
                slot.state = moe_cache_slot_state::copying;
                moe_cache_shadow_bind_slot(
                        pool, slot, candidate.tensor[role],
                        candidate.key.expert, candidate.bytes[role],
                        candidate.type[role]);
                if (!slot.shadow_managed) {
                    ok = false;
                    break;
                }
            }
        }

        const auto h2d_begin = std::chrono::steady_clock::now();
        cudaError_t transfer = ok ? cudaSuccess : cudaErrorInvalidValue;
        if (transfer == cudaSuccess &&
            (moe_cache_fail(*session, "dynamic-h2d") ||
             (victim_key.owner != 0 &&
              moe_cache_fail(*session, "dynamic-exchange-h2d")))) {
            transfer = cudaErrorUnknown;
        }
        for (int role = 0; transfer == cudaSuccess && role < 3; role++) {
            const moe_cache_dynamic_slot & logical =
                device->dynamic_slots[logical_index];
            moe_cache_pool & pool = *device->pools[logical.pool[role]];
            char * destination = pool.slab +
                (size_t)logical.slot[role] * pool.expert_size;
            transfer = cudaMemcpyAsync(
                    destination, candidate.host[role], candidate.bytes[role],
                    cudaMemcpyHostToDevice, device->transfer_stream);
        }
        if (transfer == cudaSuccess) {
            transfer = cudaStreamSynchronize(device->transfer_stream);
        }
        const auto h2d_end = std::chrono::steady_clock::now();
        device->exchange_h2d_ns.fetch_add(
                (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    h2d_end - h2d_begin).count(),
                std::memory_order_relaxed);
        ok &= transfer == cudaSuccess;
        session->dynamic_workers_exchanging.fetch_sub(1);

        {
            std::unique_lock<std::mutex> lock(session->mu);
            moe_cache_dynamic_slot & logical =
                device->dynamic_slots[logical_index];
            // Any begin that published a source reference after this worker
            // acquired dispatch is itself blocked on this device's dispatch
            // lock and has not planned a RAM row. Atomic commit may therefore
            // release the candidate before that begin continues; its planner
            // will observe the newly device-authoritative bundle.
            if (moe_cache_fail(*session, "dynamic-commit") ||
                (victim_key.owner != 0 &&
                 moe_cache_fail(*session, "dynamic-exchange-commit"))) {
                ok = false;
            }
            if (ok) {
                for (int role = 0; role < 3; role++) {
                    moe_cache_pool & pool = *device->pools[logical.pool[role]];
                    moe_cache_slot & slot = pool.slots[logical.slot[role]];
                    slot.state = moe_cache_slot_state::valid;
                    moe_cache_shadow_mark_resident(*session, pool, slot);
                }
                auto bundle = device->shadow->bundles.find(candidate_key);
                ok = bundle != device->shadow->bundles.end() &&
                    bundle->second.host_released &&
                    !device->shadow->static_failed;
                if (!ok) {
                    MOE_CACHE_LOG("[moe-cache] dynamic commit state found=%d released=%d resident-parts=%u tracker-failed=%d\n",
                            bundle != device->shadow->bundles.end(),
                            bundle != device->shadow->bundles.end()
                                ? bundle->second.host_released : 0,
                            bundle != device->shadow->bundles.end()
                                ? bundle->second.resident_parts : 0,
                            device->shadow->static_failed);
                }
            }
            bool preserve_candidate = false;
            if (!ok && device->shadow) {
                auto bundle = device->shadow->bundles.find(candidate_key);
                preserve_candidate = bundle != device->shadow->bundles.end() &&
                    bundle->second.host_released;
            }
            if (ok || preserve_candidate) {
                for (int role = 0; role < 3; role++) {
                    moe_cache_pool & pool = *device->pools[logical.pool[role]];
                    const moe_cache_key physical_key = {
                        candidate.tensor[role], (int32_t)candidate.key.expert,
                    };
                    pool.map[physical_key] = logical.slot[role];
                }
                logical.key = candidate_key;
                logical.candidate = {};
                logical.state = moe_cache_dynamic_slot_state::resident;
                logical.last_use = ++device->dynamic_clock;
                device->dynamic_map[candidate_key] = logical_index;
                if (ok) {
                    device->dynamic_promotions++;
                    if (!allow_replacement) {
                        device->prefill_admissions++;
                    }
                }
            } else {
                for (int role = 0; role < 3; role++) {
                    moe_cache_pool & pool = *device->pools[logical.pool[role]];
                    moe_cache_slot_reset(pool, logical.slot[role], false);
                }
                logical.key = {};
                logical.candidate = {};
                logical.state = moe_cache_dynamic_slot_state::free;
            }
            if (!ok) {
                moe_cache_dynamic_fail_locked(
                        *session, *device,
                        transfer == cudaSuccess ? "commit" : "h2d");
            }
            device->dynamic_exchange_inflight = false;
            session->idle_cv.notify_all();
        }
    }
    cudaFreeHost(stage);
    cudaStreamDestroy(device->transfer_stream);
    device->transfer_stream = nullptr;
}

static void moe_cache_worker(moe_cache_session * session, moe_cache_device * device) {
    if (session->config.dynamic_exclusive) {
        moe_cache_dynamic_worker(session, device);
        return;
    }
    char * stage = nullptr;
    size_t stage_capacity = 0;
    cudaStream_t stream = nullptr;

    for (;;) {
        moe_cache_job job;
        {
            std::unique_lock<std::mutex> lock(session->mu);
            session->cv.wait(lock, [&] {
                return session->stopping || device->dead.load() ||
                    !device->queue.empty();
            });
            if ((session->stopping || device->dead.load()) &&
                device->queue.empty()) {
                break;
            }

            job = device->queue.front();
            device->queue.pop_front();
            device->queued_bytes = job.bytes <= device->queued_bytes
                ? device->queued_bytes - job.bytes : 0;
            device->inflight = true;
            device->inflight_source = job.source;
            device->inflight_bytes = job.bytes;
            device->inflight_model_serial = job.model_serial;
        }

        cudaError_t error = cudaSuccess;
        ggml_cuda_set_device(device->logical);

        const bool injected_insert_failure =
            moe_cache_fail(*session, "insert");
        if (device->dead.load() || injected_insert_failure) {
            error = cudaErrorUnknown;
        }
        if (error == cudaSuccess && !stream) {
            int least_priority = 0;
            int greatest_priority = 0;
            error = cudaDeviceGetStreamPriorityRange(
                    &least_priority, &greatest_priority);
            if (error == cudaSuccess) {
                error = cudaStreamCreateWithPriority(
                        &stream, cudaStreamNonBlocking, least_priority);
            } else {
                (void)cudaGetLastError();
                error = cudaStreamCreateWithFlags(
                        &stream, cudaStreamNonBlocking);
            }
        }
        if (error == cudaSuccess && stage_capacity < job.bytes) {
            char * fresh = nullptr;
            cudaError_t alloc_error = cudaMallocHost((void **)&fresh, job.bytes);
            if (alloc_error == cudaSuccess) {
                if (stage) {
                    cudaFreeHost(stage);
                }
                stage = fresh;
                stage_capacity = job.bytes;
            } else {
                (void)cudaGetLastError();
            }
        }

        moe_cache_pool * pool = nullptr;
        char * destination = nullptr;
        {
            std::lock_guard<std::mutex> lock(session->mu);
            if (job.pool >= 0 && job.pool < (int)device->pools.size()) {
                pool = device->pools[job.pool].get();
                if (pool->slab && job.slot >= 0 && job.slot < pool->n_slots) {
                    destination = pool->slab + (size_t)job.slot * pool->expert_size;
                }
            }
        }

        if (error == cudaSuccess && !destination) {
            error = cudaErrorInvalidValue;
        }
        {
            std::unique_lock<std::mutex> fill_lock(
                    session->fill_mu, std::defer_lock);
            if (session->config.serial_fill) {
                fill_lock.lock();
            }
            if (error == cudaSuccess && stage && stage_capacity >= job.bytes) {
                memcpy(stage, job.source, job.bytes);
                error = cudaMemcpyAsync(
                        destination, stage, job.bytes, cudaMemcpyHostToDevice, stream);
                if (error == cudaSuccess) {
                    error = cudaStreamSynchronize(stream);
                }
            } else if (error == cudaSuccess) {
                error = cudaMemcpy(
                        destination, job.source, job.bytes, cudaMemcpyHostToDevice);
            }
        }

        {
            std::lock_guard<std::mutex> lock(session->mu);
            device->inflight = false;
            device->inflight_source = nullptr;
            device->inflight_bytes = 0;
            device->inflight_model_serial = 0;

            if (pool && job.slot >= 0 && job.slot < pool->n_slots) {
                moe_cache_slot & slot = pool->slots[job.slot];
                if (slot.state == moe_cache_slot_state::copying &&
                    slot.generation == job.generation && slot.key == job.key) {
                    if (error == cudaSuccess) {
                        slot.state = moe_cache_slot_state::valid;
                        moe_cache_shadow_mark_resident(*session, *pool, slot);
                        moe_cache_lru_push_back(*pool, job.slot);
                        device->demand_count.erase(job.key);
                        device->fills++;
                    } else {
                        moe_cache_slot_reset(
                                *pool, job.slot, true,
                                injected_insert_failure
                                    ? moe_cache_slot_reset_reason::injected_insert_failure
                                    : moe_cache_slot_reset_reason::other);
                        device->fill_failures++;
                    }
                }
            }
            session->idle_cv.notify_all();
        }

        if (error != cudaSuccess) {
            moe_cache_cuda_ok(*device, error, "expert fill", true);
            moe_cache_trim_session(*session, device->physical);
        }
    }

    if (stream) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    if (stage) {
        cudaFreeHost(stage);
    }
}

static bool moe_cache_start_worker(
        moe_cache_session & session, moe_cache_device & device) {
    if (device.worker_started) {
        return true;
    }
    try {
        device.worker = std::thread(moe_cache_worker, &session, &device);
        device.worker_started = true;
        return true;
    } catch (...) {
        device.dead.store(true);
        MOE_CACHE_LOG("[moe-cache] CUDA%d failed to start fill worker\n", device.physical);
        return false;
    }
}

static int moe_cache_find_pool(
        const moe_cache_device & device, size_t expert_size, int wtype) {
    for (int index = 0; index < (int)device.pools.size(); index++) {
        const moe_cache_pool & pool = *device.pools[index];
        if (pool.expert_size == expert_size && pool.wtype == wtype) {
            return index;
        }
    }
    return -1;
}

static bool moe_cache_dynamic_build_topology_locked(
        moe_cache_session & session, moe_cache_device & device) {
    if (!session.config.dynamic_exclusive || device.dynamic_topology_ready) {
        return true;
    }
    std::vector<moe_cache_dynamic_bundle_spec> all_specs;
    {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        auto found = g_dynamic_models.find(device.dynamic_model_serial);
        if (found == g_dynamic_models.end()) {
            return false;
        }
        try {
            all_specs = found->second;
        } catch (...) {
            return false;
        }
    }

    // A model bundle belongs to the one device selected for its routed layer.
    // Passive specs are not copied into another device's authority domain.
    std::vector<moe_cache_dynamic_bundle_spec> specs;
    try {
        for (const auto & spec : all_specs) {
            const int layer = (int)((uint64_t)spec.key.expert >> 32);
            auto route = session.layer_devices.find(layer);
            if (route != session.layer_devices.end() &&
                route->second == device.physical) {
                specs.push_back(spec);
            }
        }
    } catch (...) {
        return false;
    }
    if (specs.empty()) {
        return true; // This selected CUDA device has not received a managed layer.
    }

    struct layout_state {
        int pool[3] = {-1, -1, -1};
        size_t model_bundles = 0;
        size_t slots = 0;
    };
    std::vector<layout_state> layouts;
    for (const auto & spec : specs) {
        int pools[3] = {-1, -1, -1};
        for (int role = 0; role < 3; role++) {
            pools[role] = moe_cache_find_pool(
                    device, spec.bytes[role], spec.type[role]);
            if (pools[role] < 0) {
                return true; // Shape census/allocation is still in progress.
            }
        }
        auto found = std::find_if(layouts.begin(), layouts.end(), [&](const auto & item) {
            return item.pool[0] == pools[0] && item.pool[1] == pools[1] &&
                item.pool[2] == pools[2];
        });
        if (found == layouts.end()) {
            layout_state item;
            std::copy(pools, pools + 3, item.pool);
            layouts.push_back(item);
            found = std::prev(layouts.end());
        }
        found->model_bundles++;
    }
    std::vector<size_t> available(device.pools.size());
    for (size_t index = 0; index < device.pools.size(); index++) {
        available[index] = device.pools[index]->free_slots.size();
    }
    auto fits = [&](const layout_state & layout) {
        std::vector<size_t> need(device.pools.size());
        for (int role = 0; role < 3; role++) {
            need[(size_t)layout.pool[role]]++;
        }
        for (size_t index = 0; index < need.size(); index++) {
            if (need[index] > available[index]) {
                return false;
            }
        }
        return true;
    };
    auto consume = [&](const layout_state & layout) {
        for (int role = 0; role < 3; role++) {
            available[(size_t)layout.pool[role]]--;
        }
    };

    // Every layout must receive one complete atomic slot. Remaining capacity
    // is assigned by the lowest represented model fraction, preserving the V1
    // heterogeneous OLMoE balance while also supporting one-pool MXFP4.
    for (auto & layout : layouts) {
        if (!fits(layout)) {
            session.static_capacity_failed.store(true);
            MOE_CACHE_LOG("[moe-cache] CUDA%d dynamic-exclusive capacity failure: incomplete bundle layout\n",
                    device.physical);
            return false;
        }
        consume(layout);
        layout.slots = 1;
    }
    for (;;) {
        int best = -1;
        long double best_fraction = 2.0;
        for (int index = 0; index < (int)layouts.size(); index++) {
            const auto & layout = layouts[(size_t)index];
            if (layout.slots >= layout.model_bundles || !fits(layout)) {
                continue;
            }
            const long double fraction =
                (long double)layout.slots / layout.model_bundles;
            if (best < 0 || fraction < best_fraction) {
                best = index;
                best_fraction = fraction;
            }
        }
        if (best < 0) {
            break;
        }
        consume(layouts[(size_t)best]);
        layouts[(size_t)best].slots++;
    }

    auto take = [&](int pool_index) {
        auto & free = device.pools[(size_t)pool_index]->free_slots;
        const int result = free.back();
        free.pop_back();
        return result;
    };
    try {
        device.dynamic_specs.reserve(specs.size());
        for (const auto & spec : specs) {
            device.dynamic_specs.emplace(spec.key, spec);
        }
        size_t total_slots = 0;
        for (const auto & layout : layouts) total_slots += layout.slots;
        device.dynamic_slots.reserve(total_slots);
        for (const auto & layout : layouts) {
            for (size_t index = 0; index < layout.slots; index++) {
                moe_cache_dynamic_slot slot;
                for (int role = 0; role < 3; role++) {
                    slot.pool[role] = layout.pool[role];
                    slot.slot[role] = take(layout.pool[role]);
                    const size_t bytes = device.pools[(size_t)layout.pool[role]]->expert_size;
                    if (bytes > SIZE_MAX - device.dynamic_capacity_bytes) {
                        throw std::bad_alloc();
                    }
                    device.dynamic_capacity_bytes += bytes;
                }
                device.dynamic_slots.push_back(slot);
            }
        }
    } catch (...) {
        session.static_capacity_failed.store(true);
        return false;
    }
    session.dynamic_assignments_frozen = true;
    device.dynamic_topology_ready = true;
    MOE_CACHE_LOG("[moe-cache] CUDA%d dynamic-exclusive bundle-capacity=%zu capacity-bytes=%zu assigned-bundles=%zu layouts=%zu queue=%d\n",
            device.physical, device.dynamic_slots.size(),
            device.dynamic_capacity_bytes, specs.size(), layouts.size(),
            session.config.queue_max);
    return true;
}

static bool moe_cache_prepare_budget(
        moe_cache_session & session, moe_cache_device & device) {
    if (device.budget_ready) {
        return device.budget_limit > 0;
    }
    device.budget_ready = true;

    ggml_cuda_set_device(device.logical);
    size_t free_memory = 0;
    size_t total_memory = 0;
    cudaError_t error = cudaMemGetInfo(&free_memory, &total_memory);
    if (!moe_cache_cuda_ok(device, error, "memory query", false)) {
        device.dead.store(true);
        return false;
    }

    size_t reserve_bytes = 0;
    const size_t available = moe_cache_budget_claim(
            session, device, free_memory, reserve_bytes);
    device.budget_limit = available;

    if (session.config.budget_mb > 0) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d capacity: cap=%zu MiB granted=%zu MiB free=%zu MiB reserve=%zu MiB\n",
                device.physical, session.config.budget_mb, available >> 20,
                free_memory >> 20, reserve_bytes >> 20);
    } else {
        MOE_CACHE_LOG("[moe-cache] CUDA%d capacity: policy=free-minus-reserve granted=%zu MiB free=%zu MiB reserve=%zu MiB\n",
                device.physical, available >> 20, free_memory >> 20,
                reserve_bytes >> 20);
    }
    return available > 0;
}

static bool moe_cache_allocate_pool(
        moe_cache_session & session, moe_cache_device & device,
        moe_cache_shape & shape, size_t budget) {
    if (shape.expert_size == 0 || shape.n_tensors <= 0 || shape.n_entries == 0) {
        return false;
    }
    shape.finished = true;

    size_t slots_by_budget = budget / shape.expert_size;
    if (session.config.static_exclusive &&
        slots_by_budget < shape.n_entries) {
        MOE_CACHE_LOG("[moe-cache] static-exclusive rejected: complete pool requires %llu slots, budget permits %zu\n",
                (unsigned long long)shape.n_entries, slots_by_budget);
        session.static_capacity_failed.store(true);
        return false;
    }
    size_t slot_count = std::min<size_t>(
            slots_by_budget,
            (size_t)std::min<uint64_t>(shape.n_entries, INT_MAX));
    const size_t type_size = ggml_type_size((ggml_type)shape.wtype);
    if (type_size == 0 || shape.expert_size % type_size != 0) {
        return false;
    }
    const size_t stride_blocks = shape.expert_size / type_size;
    if (stride_blocks == 0) {
        return false;
    }
    slot_count = std::min(slot_count, (size_t)INT_MAX / stride_blocks);
    if (slot_count > INT_MAX) {
        slot_count = INT_MAX;
    }
    if (slot_count < moe_cache_pool_slots_min) {
        return false;
    }

    ggml_cuda_set_device(device.logical);
    char * slab = nullptr;
    cudaError_t error = cudaSuccess;
    while (slot_count >= moe_cache_pool_slots_min) {
        if (moe_cache_fail(session, "slab")) {
            error = cudaErrorMemoryAllocation;
        } else {
            error = cudaMalloc((void **)&slab, slot_count * shape.expert_size);
        }
        if (error == cudaSuccess) {
            break;
        }
        (void)cudaGetLastError();
        if (session.config.static_exclusive || session.config.dynamic_exclusive) {
            session.static_capacity_failed.store(true);
            MOE_CACHE_LOG("[moe-cache] %s-exclusive capacity failure: CUDA%d requested %zu-slot %zu KiB expert slab allocation failed\n",
                    session.config.static_exclusive ? "static" : "dynamic",
                    device.physical, slot_count, shape.expert_size >> 10);
            return false;
        }
        slot_count /= 2;
    }
    if (error != cudaSuccess || !slab || slot_count < moe_cache_pool_slots_min) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d skipped %zu KiB expert pool: allocation failed\n",
                device.physical, shape.expert_size >> 10);
        if (session.config.static_exclusive || session.config.dynamic_exclusive) {
            session.static_capacity_failed.store(true);
        }
        return false;
    }
    if (session.config.static_exclusive &&
        (uint64_t)slot_count < shape.n_entries) {
        cudaFree(slab);
        session.static_capacity_failed.store(true);
        MOE_CACHE_LOG("[moe-cache] static-exclusive capacity failure: CUDA%d slab is not complete\n",
                device.physical);
        return false;
    }
    const size_t allocated = slot_count * shape.expert_size;
    moe_cache_budget_allocation(device, allocated, true);

    std::unique_ptr<moe_cache_pool> pool(new (std::nothrow) moe_cache_pool());
    if (!pool) {
        cudaFree(slab);
        moe_cache_budget_allocation(device, allocated, false);
        if (session.config.static_exclusive || session.config.dynamic_exclusive) {
            session.static_capacity_failed.store(true);
        }
        return false;
    }
    try {
        pool->expert_size = shape.expert_size;
        pool->wtype = shape.wtype;
        pool->slab = slab;
        pool->n_slots = (int)slot_count;
        pool->covers_all_entries = (uint64_t)slot_count >= shape.n_entries;
        pool->slots.resize(slot_count);
        pool->free_slots.reserve(slot_count);
        pool->map.reserve(slot_count);
        for (int index = (int)slot_count - 1; index >= 0; index--) {
            pool->free_slots.push_back(index);
        }
        if (session.config.expert_store_shadow) {
            if (!device.shadow) {
                std::unique_ptr<moe_cache_shadow_tracker> shadow;
                if (!moe_cache_fail(session, "shadow")) {
                    shadow.reset(new (std::nothrow) moe_cache_shadow_tracker());
                }
                if (shadow) {
                    // Gate/up may share one physical pool while down uses a
                    // heterogeneous pool. Two first-pool parts bound the
                    // maximum number of simultaneously complete bundles.
                    const size_t bundle_slots = std::max<size_t>(1, slot_count / 2);
                    shadow->static_exclusive = session.config.static_exclusive ||
                        session.config.dynamic_exclusive;
                    shadow->dynamic_exclusive = session.config.dynamic_exclusive;
                    if (shadow->dynamic_exclusive) {
                        shadow->inject_madvise_failure_role = -1;
                    }
                    shadow->static_dry_run = session.config.static_dry_run;
                    shadow->static_arm_file = session.config.static_arm_file;
                    shadow->logical_device = device.logical;
                    shadow->inject_restore_failure =
                        moe_cache_fail(session, "static-restore");
                    const ggml_moe_expert_store_config store_config = {
                        bundle_slots, std::max(device.budget_limit, shape.expert_size),
                        (session.config.static_exclusive ||
                         session.config.dynamic_exclusive) ? 1 : 0,
                    };
                    shadow->store = ggml_moe_expert_store_create(&store_config);
                    if (shadow->store) {
                        device.shadow = std::move(shadow);
                    }
                }
                if (!device.shadow) {
                    if (session.config.static_exclusive ||
                        session.config.dynamic_exclusive) {
                        MOE_CACHE_LOG("[moe-cache] CUDA%d %s-exclusive authority tracker unavailable\n",
                                device.physical,
                                session.config.static_exclusive ? "static" : "dynamic");
                        session.static_capacity_failed.store(true);
                    } else {
                        MOE_CACHE_LOG("[moe-cache] CUDA%d atomic expert-store shadow unavailable\n",
                                device.physical);
                    }
                }
            }
            pool->shadow = device.shadow.get();
        }
        if ((session.config.static_exclusive ||
             session.config.dynamic_exclusive) && !pool->shadow) {
            // An exclusive slab without its authority tracker must never become
            // a usable duplicate cache. Discard it before publication.
            cudaFree(slab);
            pool->slab = nullptr;
            moe_cache_budget_allocation(device, allocated, false);
            session.static_capacity_failed.store(true);
            return false;
        }
        device.pools.push_back(std::move(pool));
    } catch (...) {
        cudaFree(slab);
        moe_cache_budget_allocation(device, allocated, false);
        if (session.config.static_exclusive || session.config.dynamic_exclusive) {
            session.static_capacity_failed.store(true);
        }
        return false;
    }

    shape.pool = (int)device.pools.size() - 1;
    device.allocated_bytes += allocated;

    if (!moe_cache_start_worker(session, device)) {
        cudaFree(device.pools.back()->slab);
        moe_cache_budget_allocation(device, allocated, false);
        device.pools.back()->slab = nullptr;
        device.pools.pop_back();
        device.allocated_bytes -= allocated;
        shape.pool = -1;
        if (session.config.static_exclusive || session.config.dynamic_exclusive) {
            session.static_capacity_failed.store(true);
        }
        return false;
    }

    MOE_CACHE_LOG("[moe-cache] CUDA%d pool[%d]: type=%s expert=%zu KiB slots=%zu entries=%llu coverage=%s total=%zu MiB\n",
            device.physical, shape.pool, ggml_type_name((ggml_type)shape.wtype),
            shape.expert_size >> 10, slot_count,
            (unsigned long long)shape.n_entries,
            device.pools.back()->covers_all_entries ? "complete" : "partial",
            allocated >> 20);
    bool expected = false;
    if (session.enabled_announced.compare_exchange_strong(expected, true)) {
        MOE_CACHE_LOG("[moe-cache] enabled: first pool allocated on CUDA%d\n", device.physical);
    }

    if (!moe_cache_dynamic_build_topology_locked(session, device)) {
        return false;
    }
    return true;
}

static void moe_cache_build_pending(
        moe_cache_session & session, moe_cache_device & device) {
    if (!moe_cache_prepare_budget(session, device)) {
        for (moe_cache_shape & shape : device.shapes) {
            if (shape.n_tensors > 0) {
                shape.finished = true;
            }
        }
        return;
    }

    const size_t scratch_reserve =
        moe_cache_scratch_total(device.scratch_reserve);
    const size_t slab_limit =
        scratch_reserve < device.budget_limit
            ? device.budget_limit - scratch_reserve : 0;
    size_t remaining = slab_limit > device.allocated_bytes
        ? slab_limit - device.allocated_bytes : 0;
    if (remaining == 0) {
        for (moe_cache_shape & shape : device.shapes) {
            if (!shape.finished && shape.n_tensors > 0) {
                shape.finished = true;
                if (session.config.static_exclusive || session.config.dynamic_exclusive) {
                    session.static_capacity_failed.store(true);
                    MOE_CACHE_LOG("[moe-cache] %s-exclusive capacity failure: no budget remains for a required pool\n",
                            session.config.static_exclusive ? "static" : "dynamic");
                }
            }
        }
        return;
    }

    std::vector<moe_cache_shape *> pending;
    long double total_weight = 0.0;
    size_t minimum_remaining = 0;
    for (moe_cache_shape & shape : device.shapes) {
        if (!shape.finished && shape.n_tensors > 0) {
            pending.push_back(&shape);
            total_weight +=
                (long double)shape.expert_size * (long double)shape.n_tensors;
            const size_t minimum = shape.expert_size * moe_cache_pool_slots_min;
            minimum_remaining = minimum <= SIZE_MAX - minimum_remaining
                ? minimum_remaining + minimum : SIZE_MAX;
        }
    }
    std::sort(pending.begin(), pending.end(), [](const auto * lhs, const auto * rhs) {
        const long double lhs_weight =
            (long double)lhs->expert_size * (long double)lhs->n_tensors;
        const long double rhs_weight =
            (long double)rhs->expert_size * (long double)rhs->n_tensors;
        return lhs_weight > rhs_weight;
    });

    auto weighted_share = [](size_t available, long double weight, long double total) {
        if (available == 0 || weight <= 0.0 || total <= 0.0) {
            return (size_t)0;
        }
        const long double value = (long double)available * weight / total;
        return value >= (long double)available ? available : (size_t)value;
    };
    const bool complete_pools = minimum_remaining <= remaining;
    for (moe_cache_shape * shape : pending) {
        const long double weight =
            (long double)shape->expert_size * (long double)shape->n_tensors;
        const size_t minimum = shape->expert_size * moe_cache_pool_slots_min;
        size_t share = weighted_share(remaining, weight, total_weight);
        if (complete_pools) {
            const size_t extra = remaining - minimum_remaining;
            const size_t bonus = weighted_share(extra, weight, total_weight);
            share = minimum + bonus;
        } else if (share < minimum && remaining >= minimum) {
            share = minimum;
        }
        const size_t before = device.allocated_bytes;
        moe_cache_allocate_pool(session, device, *shape, share);
        const size_t consumed = device.allocated_bytes - before;
        remaining = consumed <= remaining ? remaining - consumed : 0;
        total_weight -= weight;
        if (complete_pools) {
            minimum_remaining -= minimum;
        }
    }
}

static int moe_cache_discover_pool(
        moe_cache_session & session, moe_cache_device & device,
        const void * host_base, size_t tensor_size, size_t expert_size,
        int wtype, int64_t n_expert) {
    int pool = moe_cache_find_pool(device, expert_size, wtype);
    if (pool >= 0 && !device.pools[pool]->covers_all_entries) {
        if (session.config.static_exclusive) {
            session.static_capacity_failed.store(true);
            MOE_CACHE_LOG("[moe-cache] static-exclusive capacity failure: discovered entries exceed the allocated complete pool\n");
            return -1;
        }
        return pool;
    }
    if (pool >= 0 && device.seen_tensors.find(host_base) != device.seen_tensors.end()) {
        return pool;
    }

    moe_cache_shape * shape = nullptr;
    for (moe_cache_shape & candidate : device.shapes) {
        if (candidate.expert_size == expert_size && candidate.wtype == wtype) {
            shape = &candidate;
            break;
        }
    }
    if (!shape) {
        device.shapes.push_back({expert_size, wtype, 0, 0, -1, false});
        shape = &device.shapes.back();
        shape->pool = pool;
    }

    const bool first_visit = device.seen_tensors.emplace(
            host_base,
            moe_cache_seen_tensor{tensor_size, expert_size, wtype, n_expert}).second;
    if (first_visit) {
        if (shape->n_tensors == 0 && shape->pool < 0) {
            shape->finished = false;
        }
        const uint64_t entries = (uint64_t)n_expert;
        shape->n_entries = entries <= UINT64_MAX - shape->n_entries
            ? shape->n_entries + entries : UINT64_MAX;
        shape->n_tensors++;
        device.visits_since_new_tensor = 0;
    } else {
        if (device.visits_since_new_tensor < SIZE_MAX) {
            device.visits_since_new_tensor++;
        }
    }

    if (pool >= 0) {
        device.pools[pool]->covers_all_entries =
            (uint64_t)device.pools[pool]->n_slots >= shape->n_entries;
        if (session.config.static_exclusive &&
            !device.pools[pool]->covers_all_entries) {
            session.static_capacity_failed.store(true);
            MOE_CACHE_LOG("[moe-cache] static-exclusive capacity failure: late tensor census exceeded the allocated complete pool\n");
            return -1;
        }
        return pool;
    }

    if (device.visits_since_new_tensor < device.seen_tensors.size()) {
        return -1;
    }

    moe_cache_build_pending(session, device);
    return moe_cache_find_pool(device, expert_size, wtype);
}

static void moe_cache_log_stats(moe_cache_device & device) {
    size_t used = 0;
    size_t slots = 0;
    for (const auto & pool_ptr : device.pools) {
        const moe_cache_pool & pool = *pool_ptr;
        slots += pool.n_slots;
        used += pool.n_slots - pool.free_slots.size();
    }
    const long long total = device.hits + device.misses;
    MOE_CACHE_LOG("[moe-cache] CUDA%d hits=%lld/%lld (%.1f%%) used=%zu/%zu enqueued=%lld filled=%lld fill-fail=%lld evictions=%lld skips=%lld admission=%lld queue=%zu jobs/%zu MiB dispatch-fail=%lld collect-fail=%lld act-dedup=%lld cpu-overlap=%lld prefill-probes=%lld prefill-admit=%lld prefill-hits=%lld prefill-chunks=%lld managed-ram=%lld managed-gpu=%lld managed-all-host=%lld managed-all-gpu=%lld managed-mixed=%lld fusion=%lld/%lld pairs=%lld/%lld/%lld/%lld fusion-attempts=%lld fusion-nodes=%lld\n",
            device.physical, device.hits, total,
            total ? 100.0 * (double)device.hits / (double)total : 0.0,
            used, slots, device.inserts, device.fills, device.fill_failures,
            device.evictions, device.insert_skips,
            device.admission_skips, device.queue.size(), device.queued_bytes >> 20,
            device.dispatch_failures, device.collect_failures,
            device.activation_dedup, device.overlap_rows,
            device.prefill_probes, device.prefill_admissions,
            device.prefill_hits, device.prefill_chunks,
            device.managed_ram_rows, device.managed_gpu_rows,
            device.managed_all_host_nodes, device.managed_all_gpu_nodes,
            device.managed_mixed_nodes,
            device.fused_rows, device.fused_candidates,
            device.pair_both, device.pair_up_only,
            device.pair_gate_only, device.pair_neither,
            device.fused_attempts,
            device.fused_nodes);
    MOE_CACHE_LOG("[moe-cache] CUDA%d dynamic-path logical-chunks=%lld packed-waves=%lld gpu-rows=%lld gpu-rows-max=%lld transaction-reallocations=%lld transaction-bytes=%llu transaction-copy-bytes=%llu prefill-admissions=%lld prefill-hits=%lld prefill-exchange-skips=%lld prefill-exchanges=%lld exchange-d2h-ns=%llu exchange-h2d-ns=%llu exchange-checksum-ns=%llu dispatch-ns=%llu collect-ns=%llu planner-wait-ns=%llu pin-high-water=%lld\n",
            device.physical,
            device.logical_chunks,
            device.packed_waves,
            device.packed_gpu_rows,
            device.packed_gpu_rows_max,
            device.transaction_reallocations,
            (unsigned long long)device.transaction_bytes,
            (unsigned long long)device.transaction_copy_bytes,
            device.prefill_admissions,
            device.prefill_hits,
            device.prefill_exchange_skips,
            device.prefill_exchanges,
            (unsigned long long)device.exchange_d2h_ns.load(
                std::memory_order_relaxed),
            (unsigned long long)device.exchange_h2d_ns.load(
                std::memory_order_relaxed),
            (unsigned long long)device.exchange_checksum_ns.load(
                std::memory_order_relaxed),
            (unsigned long long)device.dispatch_ns.load(
                std::memory_order_relaxed),
            (unsigned long long)device.collect_ns.load(
                std::memory_order_relaxed),
            (unsigned long long)device.planner_wait_ns.load(
                std::memory_order_relaxed),
            device.pin_high_water);
}

static void moe_cache_log_shadow_stats(const moe_cache_device & device) {
    if (!device.shadow || !device.shadow->store) {
        return;
    }
    struct ggml_moe_expert_store_snapshot state = {};
    const ggml_moe_expert_store_status status =
        ggml_moe_expert_store_snapshot(device.shadow->store, &state);
    if (status != GGML_MOE_EXPERT_STORE_OK) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d expert-store-shadow snapshot=%s\n",
                device.physical, ggml_moe_expert_store_status_name(status));
        return;
    }
    const uint64_t replacement_total =
        device.shadow->replacement_releases[0] +
        device.shadow->replacement_releases[1] +
        device.shadow->replacement_releases[2];
    const size_t bundle_slots = device.budget_limit > 0
        ? state.slot_capacity_bytes / device.budget_limit : 0;
    MOE_CACHE_LOG("[moe-cache] CUDA%d expert-store-shadow atomic-registrations=%llu atomic-complete=%llu release-complete=%llu replacement-release=%llu replacement-gate=%llu replacement-up=%llu replacement-down=%llu insert-failure-part-rollback=%llu bundle-pin-skips=%llu model-cleanups=%llu bundles=%zu occupied=%zu bundle-slots=%zu\n",
            device.physical,
            (unsigned long long)state.registrations,
            (unsigned long long)state.uploads_completed,
            (unsigned long long)state.device_releases_completed,
            (unsigned long long)replacement_total,
            (unsigned long long)device.shadow->replacement_releases[0],
            (unsigned long long)device.shadow->replacement_releases[1],
            (unsigned long long)device.shadow->replacement_releases[2],
            (unsigned long long)device.shadow->insert_failure_rollbacks,
            (unsigned long long)device.shadow->bundle_pin_skips,
            (unsigned long long)device.shadow->model_cleanups,
            state.bundle_count, state.occupied_slots, bundle_slots);
    if (device.shadow->dynamic_exclusive) {
        size_t logical = 0;
        size_t released = 0;
        for (const auto & item : device.dynamic_map) {
            auto bundle = device.shadow->bundles.find(item.first);
            if (bundle == device.shadow->bundles.end() ||
                !bundle->second.host_released) {
                continue;
            }
            for (const auto & part : bundle->second.parts) {
                logical += part.bytes;
                released += part.released_bytes;
            }
        }
        MOE_CACHE_LOG("[moe-cache] CUDA%d dynamic-exclusive capacity=%zu capacity-bytes=%zu resident=%zu queued=%zu promotions=%llu exchanges=%llu failures=%llu logical-bytes=%zu released-bytes=%zu residual-bytes=%zu\n",
                device.physical, device.dynamic_slots.size(),
                device.dynamic_capacity_bytes,
                device.dynamic_map.size(), device.dynamic_queue.size(),
                (unsigned long long)device.dynamic_promotions,
                (unsigned long long)device.dynamic_exchanges,
                (unsigned long long)device.dynamic_failures,
                logical, released, logical - released);
    } else if (device.shadow->static_exclusive) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d static-exclusive released-bundles=%llu restored-bundles=%llu restore-failures=%llu logical-bytes=%zu released-bytes=%zu residual-bytes=%zu failed=%d\n",
                device.physical,
                (unsigned long long)device.shadow->static_bundles_released,
                (unsigned long long)device.shadow->static_bundles_restored,
                (unsigned long long)device.shadow->static_restore_failures,
                device.shadow->static_logical_bytes,
                device.shadow->static_released_bytes,
                device.shadow->static_residual_bytes,
                device.shadow->static_failed ? 1 : 0);
    }
}

static void moe_cache_log_configuration(moe_cache_session & session) {
    bool expected = false;
    if (!session.config_announced.compare_exchange_strong(expected, true)) {
        return;
    }

    const std::string budget = session.config.budget_mb > 0
        ? std::to_string(session.config.budget_mb) + " MiB cap"
        : "free-minus-reserve";
    const std::string overlap_cpu_rows = session.config.overlap_cpu_rows < 0
        ? "auto" : std::to_string(session.config.overlap_cpu_rows);
    const std::string admission = session.config.admit_after_explicit
        ? std::to_string(session.config.admit_after) + "-fixed/" +
            std::to_string(session.config.readmit_after) + "-replace"
        : "1-complete/" + std::to_string(session.config.admit_after) +
            "-partial/" + std::to_string(session.config.readmit_after) + "-replace";
    MOE_CACHE_LOG("[moe-cache] configured: mode=%s devices=%zu budget=%s reserve=%zu MiB min-slab=%zu MiB min-expert=%zu KiB max-batch=%d admit=%s cpu-overlap=%s fills=%s expert-store=%s\n",
            session.config.automatic ? "auto" : "on",
            session.devices.size(), budget.c_str(),
            session.config.reserve_mb,
            session.config.minimum_slab_bytes >> 20,
            session.config.min_expert_bytes >> 10,
            session.config.max_batch,
            admission.c_str(),
            overlap_cpu_rows.c_str(),
            session.config.serial_fill ? "serial" : "parallel",
            session.config.expert_store_shadow ? "atomic-shadow" : "off");
}

static void * moe_cache_session_create(
        void * const * backends, int n_backends,
        const ggml_moe_cache_config * supplied_config) {
    try {
        moe_cache_config config = moe_cache_read_config();
        if (supplied_config) {
            constexpr size_t MiB = 1024 * 1024;
            if (supplied_config->budget_bytes % MiB != 0 ||
                supplied_config->reserve_bytes % MiB != 0 ||
                supplied_config->minimum_slab_bytes % MiB != 0 ||
                supplied_config->min_expert_bytes == 0 ||
                supplied_config->min_expert_explicit < 0 ||
                supplied_config->min_expert_explicit > 1 ||
                supplied_config->max_batch < 1 ||
                supplied_config->max_batch > moe_cache_batch_max ||
                supplied_config->min_devices < 1 ||
                supplied_config->min_compute_capability < 0 ||
                supplied_config->min_compute_capability > 999 ||
                supplied_config->overlap_cpu_rows < -1 ||
                supplied_config->overlap_cpu_rows > 8) {
                return nullptr;
            }
            config.enabled = true;
            config.automatic = supplied_config->min_devices > 1;
            config.budget_mb = supplied_config->budget_bytes / MiB;
            config.reserve_mb = supplied_config->reserve_bytes / MiB;
            config.minimum_slab_bytes = supplied_config->minimum_slab_bytes;
            config.min_expert_bytes = supplied_config->min_expert_bytes;
            config.min_expert_explicit = supplied_config->min_expert_explicit;
            config.max_batch = supplied_config->max_batch;
            config.min_compute_capability = supplied_config->min_compute_capability;
            config.overlap_cpu_rows = supplied_config->overlap_cpu_rows;
        }
        if (config.static_exclusive || config.dynamic_exclusive) {
            config.overlap_cpu_rows = 0;
        }
        if (!config.enabled) {
            return nullptr;
        }

        std::unique_ptr<moe_cache_session> session(new (std::nothrow) moe_cache_session());
        if (!session) {
            return nullptr;
        }
        session->config = std::move(config);

        std::unordered_set<int> seen_devices;
        size_t default_min_expert_bytes = moe_cache_expert_bytes_ampere_min;
        int minimum_capability = INT_MAX;
        for (int index = 0; index < n_backends &&
                            (int)session->devices.size() < session->config.max_devices; index++) {
            ggml_backend_t backend = (ggml_backend_t)backends[index];
            if (!backend || !ggml_backend_is_cuda(backend)) {
                continue;
            }
            ggml_backend_cuda_context * context =
                (ggml_backend_cuda_context *)backend->context;
            const int logical = context->device;
            const ggml_cuda_device_info & info = ggml_cuda_info();
            if (logical < 0 || logical >= info.device_count) {
                continue;
            }
            const int physical = info.devices[logical].physical_device;
            if (!seen_devices.insert(physical).second) {
                continue;
            }

            cudaDeviceProp properties;
            ggml_cuda_set_device(logical);
            cudaError_t error = cudaGetDeviceProperties(&properties, logical);
            if (error != cudaSuccess) {
                (void)cudaGetLastError();
                MOE_CACHE_LOG("[moe-cache] CUDA%d skipped: device query failed\n", physical);
                continue;
            }
            const int capability = properties.major * 100 + properties.minor * 10;
            if (capability < session->config.min_compute_capability) {
                MOE_CACHE_LOG("[moe-cache] CUDA%d skipped: compute capability %d.%d is below %d.%d\n",
                        physical, properties.major, properties.minor,
                        session->config.min_compute_capability / 100,
                        (session->config.min_compute_capability % 100) / 10);
                continue;
            }

            default_min_expert_bytes = std::max(
                    default_min_expert_bytes,
                    moe_cache_default_min_expert_bytes(capability));
            minimum_capability = std::min(minimum_capability, capability);
            session->devices.emplace_back(new moe_cache_device(logical, physical));
        }

        if (session->devices.empty() ||
            (session->config.automatic && session->devices.size() < 2)) {
            return nullptr;
        }
        if ((session->config.static_exclusive || session->config.dynamic_exclusive) &&
            (session->config.static_exclusive && session->config.dynamic_exclusive)) {
            MOE_CACHE_LOG("[moe-cache] exclusive modes are mutually exclusive\n");
            return nullptr;
        }
        if (session->config.static_exclusive &&
            (session->config.automatic || session->config.budget_mb == 0 ||
             session->devices.size() != 1)) {
            MOE_CACHE_LOG("[moe-cache] static-exclusive rejected: require one device and a fixed cache budget\n");
            return nullptr;
        }
        if (session->config.dynamic_exclusive &&
            (session->config.automatic || session->config.budget_mb == 0)) {
            MOE_CACHE_LOG("[moe-cache] dynamic-exclusive rejected: require a fixed per-device cache budget\n");
            return nullptr;
        }
        if (!session->config.min_expert_explicit) {
            session->config.min_expert_bytes = default_min_expert_bytes;
        }
        if (!session->config.serial_fill_explicit) {
            session->config.serial_fill =
                session->devices.size() < 2 || minimum_capability < moe_cache_cc_ampere;
        }
        if (!moe_cache_budget_register(*session)) {
            return nullptr;
        }

        moe_cache_session * result = session.get();
        try {
            std::lock_guard<std::mutex> lock(g_registry_mu);
            if (session->config.static_exclusive || session->config.dynamic_exclusive) {
                for (const moe_cache_session * active : g_sessions) {
                    if (active->config.static_exclusive || active->config.dynamic_exclusive) {
                        MOE_CACHE_LOG("[moe-cache] static-exclusive rejected: only one process-wide session is permitted\n");
                        throw std::runtime_error("duplicate static-exclusive session");
                    }
                }
            }
            g_sessions.insert(result);
            g_session_count.fetch_add(1, std::memory_order_acq_rel);
        } catch (...) {
            for (const auto & device_ptr : session->devices) {
                moe_cache_budget_unregister(*device_ptr);
            }
            throw;
        }
        moe_cache_update_inventory_callback();
        session.release();
        return result;
    } catch (...) {
        MOE_CACHE_LOG("[moe-cache] failed to create cache session\n");
        return nullptr;
    }
}

static int moe_cache_session_post_reserve(void * opaque) {
    auto * session = (moe_cache_session *) opaque;
    if (!session) return 1;
    for (auto & device : session->devices) {
        if (!moe_cache_prepare_budget(*session, *device)) {
            MOE_CACHE_LOG("[moe-cache] CUDA%d post-reserve arena quota claim failed closed\n", device->physical);
            session->dormant.store(true);
            return 0;
        }
    }
    return 1;
}

static void moe_cache_cancel_queue_locked(
        moe_cache_device & device, const void * base, size_t size, bool all) {
    for (auto it = device.queue.begin(); it != device.queue.end();) {
        if (all || moe_cache_ranges_overlap(it->source, it->bytes, base, size)) {
            device.queued_bytes = it->bytes <= device.queued_bytes
                ? device.queued_bytes - it->bytes : 0;
            if (it->pool >= 0 && it->pool < (int)device.pools.size()) {
                moe_cache_pool & pool = *device.pools[it->pool];
                if (it->slot >= 0 && it->slot < pool.n_slots) {
                    moe_cache_slot & slot = pool.slots[it->slot];
                    if (slot.state == moe_cache_slot_state::copying &&
                        slot.generation == it->generation && slot.key == it->key) {
                        moe_cache_slot_reset(pool, it->slot, true);
                    }
                }
            }
            it = device.queue.erase(it);
        } else {
            ++it;
        }
    }
}

static void moe_cache_free_device(moe_cache_device & device) {
    moe_cache_log_shadow_stats(device);
    ggml_cuda_set_device(device.logical);
    if (device.compute_stream) {
        cudaStreamSynchronize(device.compute_stream);
    }
    for (auto & pool_ptr : device.pools) {
        if (pool_ptr->slab) {
            cudaFree(pool_ptr->slab);
            moe_cache_budget_allocation(
                    device, (size_t)pool_ptr->n_slots * pool_ptr->expert_size, false);
            pool_ptr->slab = nullptr;
        }
    }
    if (device.d_input) {
        cudaFree(device.d_input);
        moe_cache_budget_allocation(device, device.d_input_cap, false);
        device.d_input = nullptr;
    }
    if (device.d_act_q8) {
        cudaFree(device.d_act_q8);
        moe_cache_budget_allocation(device, device.act_q8_cap, false);
        device.d_act_q8 = nullptr;
    }
    if (device.d_out) {
        cudaFree(device.d_out);
        moe_cache_budget_allocation(device, device.d_out_cap, false);
        device.d_out = nullptr;
    }
    if (device.h_input) {
        cudaFreeHost(device.h_input);
        device.h_input = nullptr;
    }
    if (device.h_out) {
        cudaFreeHost(device.h_out);
        device.h_out = nullptr;
    }
    if (device.compute_stream) {
        cudaStreamDestroy(device.compute_stream);
        device.compute_stream = nullptr;
    }
    device.pools.clear();
    device.shadow.reset();
    device.allocated_bytes = 0;
    device.d_input_cap = 0;
    device.act_q8_cap = 0;
    device.d_out_cap = 0;
    device.h_input_cap = 0;
    device.h_out_cap = 0;
}

[[noreturn]] static void moe_cache_exclusive_fail_stop(
        const char * operation) {
    // This process owns the only complete copy. Returning would permit API
    // unregister and DSO unload while live authority/callbacks still point at
    // this provider, so experimental exclusive mode deliberately fails stop.
    fprintf(stderr, "[moe-cache] FATAL: %s; device authority cannot be surrendered\n",
            operation);
    fflush(stderr);
    GGML_ABORT("%s; device authority cannot be surrendered", operation);
}

static size_t moe_cache_dynamic_device_authoritative(
        const moe_cache_device & device) {
    if (!device.shadow) {
        return 0;
    }
    return std::count_if(
            device.shadow->bundles.begin(), device.shadow->bundles.end(),
            [](const auto & item) { return item.second.host_released; });
}

static void moe_cache_log_dynamic_teardown_restore(
        const moe_cache_device & device,
        uint64_t attempts_before, uint64_t restored_before,
        uint64_t failures_before) {
    if (!device.shadow || !device.shadow->dynamic_exclusive) {
        return;
    }
    MOE_CACHE_LOG("[moe-cache] CUDA%d dynamic-exclusive teardown-attempted=%llu teardown-restored=%llu teardown-failures=%llu teardown-device-authoritative=%zu\n",
            device.physical,
            (unsigned long long)(device.shadow->static_restore_attempts - attempts_before),
            (unsigned long long)(device.shadow->static_bundles_restored - restored_before),
            (unsigned long long)(device.shadow->static_restore_failures - failures_before),
            moe_cache_dynamic_device_authoritative(device));
}

static void moe_cache_session_destroy(void * opaque) {
    moe_cache_session * session = (moe_cache_session *)opaque;
    if (!session) {
        return;
    }

    {
        std::unique_lock<std::mutex> lock(session->mu);
        session->stopping = true;
        for (auto & device_ptr : session->devices) {
            moe_cache_cancel_queue_locked(*device_ptr, nullptr, 0, true);
            device_ptr->dynamic_queue.clear();
            device_ptr->dynamic_queued.clear();
            device_ptr->dynamic_prefill_queued.clear();
            device_ptr->dynamic_prefill_rejected.clear();
            device_ptr->dynamic_queued_bytes = 0;
        }
        session->cv.notify_all();
        session->idle_cv.wait(lock, [&] {
            return session->active_scopes == 0 && session->active_nodes == 0;
        });
    }

    for (auto & device_ptr : session->devices) {
        if (device_ptr->worker_started && device_ptr->worker.joinable()) {
            device_ptr->worker.join();
        }
    }

    for (auto & device_ptr : session->devices) {
        std::unique_lock<std::mutex> dispatch_lock(device_ptr->dispatch_mu);
        if (session->config.dynamic_exclusive) {
            moe_cache_log_shadow_stats(*device_ptr);
        }
        const uint64_t attempts_before = device_ptr->shadow
            ? device_ptr->shadow->static_restore_attempts : 0;
        const uint64_t restored_before = device_ptr->shadow
            ? device_ptr->shadow->static_bundles_restored : 0;
        const uint64_t failures_before = device_ptr->shadow
            ? device_ptr->shadow->static_restore_failures : 0;
        if (session->config.dynamic_exclusive && device_ptr->shadow &&
            moe_cache_fail(*session, "dynamic-teardown-restore")) {
            device_ptr->shadow->inject_restore_failure = true;
        }
        const bool restored = moe_cache_static_restore_all(*device_ptr);
        moe_cache_log_dynamic_teardown_restore(
                *device_ptr, attempts_before, restored_before, failures_before);
        if (!restored) {
            moe_cache_exclusive_fail_stop(
                    "exclusive teardown restore failed");
        }
    }

    // Remove callback visibility only after every device-authoritative bundle
    // has safely returned to HOST.
    {
        std::lock_guard<std::mutex> registry_lock(g_registry_mu);
        if (g_sessions.erase(session) > 0) {
            g_session_count.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    moe_cache_update_inventory_callback();

    if (session->config.dynamic_exclusive) {
        MOE_CACHE_LOG("[moe-cache] dynamic-exclusive worker-peak=%d devices=%zu\n",
                session->dynamic_workers_peak.load(), session->devices.size());
    }
    for (auto & device_ptr : session->devices) {
        if (device_ptr->nodes > 0 || device_ptr->dispatch_failures > 0 ||
            device_ptr->collect_failures > 0) {
            moe_cache_log_stats(*device_ptr);
        }
    }

    for (auto & device_ptr : session->devices) {
        std::unique_lock<std::mutex> dispatch_lock(device_ptr->dispatch_mu);
        moe_cache_free_device(*device_ptr);
        moe_cache_budget_unregister(*device_ptr);
    }

    delete session;
}

static void moe_cache_session_enter(void * opaque) {
    if (g_session_suppressed > 0) {
        g_session_suppressed++;
        return;
    }

    moe_cache_session * session = (moe_cache_session *)opaque;
    if (!session || session->dormant.load()) {
        if (g_session_stack.empty()) {
            return;
        }
        try {
            g_session_stack.push_back({session, nullptr});
        } catch (...) {
            g_session_suppressed++;
        }
        return;
    }
    std::lock_guard<std::mutex> lock(session->mu);
    if (session->dormant.load()) {
        if (g_session_stack.empty()) {
            return;
        }
        try {
            g_session_stack.push_back({session, nullptr});
        } catch (...) {
            g_session_suppressed++;
        }
        return;
    }
    if (session->stopping) {
        if (g_session_stack.empty()) {
            return;
        }
        try {
            g_session_stack.push_back({session, nullptr});
        } catch (...) {
            g_session_suppressed++;
        }
        return;
    }
    try {
        g_session_stack.push_back({session, session});
    } catch (...) {
        g_session_suppressed++;
        return;
    }
    session->active_scopes++;
}

static void moe_cache_session_leave(void * opaque) {
    if (g_session_suppressed > 0) {
        g_session_suppressed--;
        return;
    }
    moe_cache_session * expected = (moe_cache_session *)opaque;
    auto found = std::find_if(
            g_session_stack.rbegin(), g_session_stack.rend(),
            [expected](const moe_cache_scope_frame & frame) {
                return frame.requested == expected;
            });
    if (found == g_session_stack.rend()) {
        return;
    }
    moe_cache_session * active = found->active;
    g_session_stack.erase(std::next(found).base());
    if (active) {
        std::lock_guard<std::mutex> lock(active->mu);
        if (active->active_scopes > 0) {
            active->active_scopes--;
        }
        active->idle_cv.notify_all();
    }
}

static ggml_moe_provider_status moe_cache_classify(
        const ggml_moe_cache_tensor_desc * weight) {
    if (!weight || !weight->data || weight->expert_size == 0 ||
        weight->n_in <= 0 || weight->n_out <= 0 || weight->n_expert <= 0 ||
        weight->type < 0) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    struct ggml_moe_expert_inventory_lookup inventory = {};
    const ggml_moe_expert_store_status status =
        ggml_moe_expert_inventory_lookup(weight->data, 0, &inventory);
    if (status == GGML_MOE_EXPERT_STORE_NOT_FOUND) {
        return GGML_MOE_PROVIDER_UNMANAGED;
    }
    if (status != GGML_MOE_EXPERT_STORE_OK ||
        inventory.expert_size != weight->expert_size ||
        inventory.n_expert != weight->n_expert ||
        inventory.type != weight->type) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    // A disabled cache installs a suppressing scope. Inventory ownership does
    // not by itself activate the provider in shadow mode.
    if (g_session_suppressed > 0 || g_session_stack.empty() ||
        !g_session_stack.back().active) {
        return GGML_MOE_PROVIDER_UNMANAGED;
    }
    moe_cache_session * session = g_session_stack.back().active;
    if (moe_cache_fail(*session, "dormant")) {
        session->dormant.store(true);
    }
    if (session->stopping || session->dormant ||
        moe_cache_fail(*session, "prepare")) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    if (session->config.static_exclusive || session->config.dynamic_exclusive) {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        if (g_static_models.find(inventory.model_serial) ==
                g_static_models.end()) {
            return GGML_MOE_PROVIDER_ERROR;
        }
    }
    return GGML_MOE_PROVIDER_READY;
}

static std::unique_lock<std::mutex> moe_cache_acquire_dispatch(
        moe_cache_session & session, moe_cache_device & device) {
    if (session.config.dynamic_exclusive) {
        // Dynamic-exclusive is supported only with --parallel 1. Serialize
        // per device rather than exposing a raw host fallback while another
        // coordinator may own decommitted, device-authoritative pages. Publish
        // waiter intent so the fill worker cannot starve a large prefill node
        // by repeatedly winning an unfair mutex.
        device.dispatch_waiters.fetch_add(1, std::memory_order_acq_rel);
        try {
            std::unique_lock<std::mutex> result(device.dispatch_mu);
            device.dispatch_waiters.fetch_sub(1, std::memory_order_acq_rel);
            return result;
        } catch (...) {
            device.dispatch_waiters.fetch_sub(1, std::memory_order_acq_rel);
            throw;
        }
    }
    return std::unique_lock<std::mutex>(device.dispatch_mu, std::try_to_lock);
}

static void * moe_cache_begin(
        const char * name, const void * host_base, size_t expert_size,
        int64_t n_in, int64_t n_out, int wtype, int64_t n_expert,
        int64_t n_tokens, int64_t n_rows) {
    if (g_session_suppressed > 0 || g_session_stack.empty()) {
        return nullptr;
    }
    moe_cache_session * session = g_session_stack.back().active;
    if (!session || session->stopping || session->dormant) {
        return nullptr;
    }
    moe_cache_log_configuration(*session);
    if (!name || !host_base ||
        !moe_cache_tensor_name_supported(name) || n_tokens < 1 ||
        expert_size < session->config.min_expert_bytes ||
        n_in <= 0 || n_out <= 0 || n_expert <= 0 ||
        !moe_cache_type_supported((ggml_type)wtype)) {
        return nullptr;
    }
    if (n_rows < n_tokens || n_rows % n_tokens != 0) {
        return nullptr;
    }
    struct ggml_moe_expert_inventory_lookup managed_inventory = {};
    const bool managed = ggml_moe_expert_inventory_lookup(
            host_base, 0, &managed_inventory) == GGML_MOE_EXPERT_STORE_OK;
    if (!managed && n_tokens > session->config.max_batch) {
        bool expected = false;
        if (session->batch_bypass_announced.compare_exchange_strong(expected, true)) {
            MOE_CACHE_LOG("[moe-cache] bypassing %lld-token node above max-batch=%d; prompt batches normally use the CPU path, while larger decode or speculative batches will not use the cache\n",
                    (long long)n_tokens, session->config.max_batch);
        }
        return nullptr;
    }
    if (!managed && n_rows > moe_cache_node_rows_max) {
        bool expected = false;
        if (session->row_bypass_announced.compare_exchange_strong(expected, true)) {
            MOE_CACHE_LOG("[moe-cache] bypassing %lld-row node above row limit=%d; the stock CPU path remains active\n",
                    (long long)n_rows, moe_cache_node_rows_max);
        }
        return nullptr;
    }

    const size_t row_size = ggml_row_size((ggml_type)wtype, n_in);
    if (row_size == 0 || (uint64_t)n_out > SIZE_MAX / row_size ||
        expert_size != (size_t)n_out * row_size ||
        (uint64_t)n_expert > SIZE_MAX / expert_size ||
        expert_size > SIZE_MAX / moe_cache_pool_slots_min) {
        return nullptr;
    }
    const size_t tensor_size = (size_t)n_expert * expert_size;
    moe_cache_scratch scratch_requirements;
    if (!moe_cache_scratch_requirements(
            n_in, n_out, scratch_requirements)) {
        return nullptr;
    }
    int layer = -1;
    const bool has_layer = moe_cache_layer_number(name, layer);

    moe_cache_device * selected = nullptr;
    int pool_index = -1;
    moe_cache_pool * pool = nullptr;
    bool source_registered = false;
    {
        std::unique_lock<std::mutex> lock(session->mu);
        if (session->stopping) {
            return nullptr;
        }

        int budget_devices = 0;
        int slab_devices = 0;
        int eligible_devices = 0;
        const size_t minimum_pool = expert_size * moe_cache_pool_slots_min;
        for (const auto & device_ptr : session->devices) {
            moe_cache_device & candidate = *device_ptr;
            if (candidate.dead.load() ||
                !moe_cache_prepare_budget(*session, candidate)) {
                continue;
            }
            budget_devices++;
            const size_t reserved = moe_cache_scratch_total(
                    candidate.scratch_reserve, &scratch_requirements);
            const size_t slab_limit =
                candidate.budget_limit > reserved
                    ? candidate.budget_limit - reserved : 0;
            if (slab_limit >= session->config.minimum_slab_bytes) {
                slab_devices++;
            }
            if (slab_limit >= minimum_pool &&
                slab_limit >= session->config.minimum_slab_bytes) {
                eligible_devices++;
            }
        }
        if (budget_devices == 0 ||
            (session->config.automatic &&
             (budget_devices < 2 || slab_devices < 2))) {
            if (session->config.automatic && slab_devices < 2) {
                MOE_CACHE_LOG("[moe-cache] session dormant: only %d devices satisfy the %zu MiB automatic slab floor\n",
                        slab_devices, session->config.minimum_slab_bytes >> 20);
            }
            session->dormant.store(true);
            lock.unlock();
            for (const auto & device_ptr : session->devices) {
                moe_cache_trim_session(*session, device_ptr->physical);
            }
            return nullptr;
        }
        if (session->config.automatic && eligible_devices < 2) {
            return nullptr;
        }

        auto route_weight = [&](moe_cache_device & candidate) -> size_t {
            if (candidate.dead.load() || !candidate.budget_ready) {
                return 0;
            }
            const size_t reserved = moe_cache_scratch_total(
                    candidate.scratch_reserve, &scratch_requirements);
            const size_t slab_limit =
                candidate.budget_limit > reserved
                    ? candidate.budget_limit - reserved : 0;
            if (candidate.allocated_bytes > slab_limit ||
                slab_limit < session->config.minimum_slab_bytes) {
                return 0;
            }
            if (moe_cache_find_pool(candidate, expert_size, wtype) >= 0) {
                return slab_limit;
            }
            const size_t available = slab_limit - candidate.allocated_bytes;
            return available >= minimum_pool ? available : 0;
        };

        if (session->config.dynamic_exclusive &&
            (!managed || !has_layer || managed_inventory.layer != layer)) {
            session->static_capacity_failed.store(true);
            return nullptr;
        }
        bool tensor_override = !has_layer;
        auto find_routed_device = [&](int physical) -> moe_cache_device * {
            for (const auto & device_ptr : session->devices) {
                if (device_ptr->physical == physical) {
                    return device_ptr.get();
                }
            }
            return nullptr;
        };

        auto tensor_route = session->tensor_devices.find(host_base);
        if (tensor_route != session->tensor_devices.end()) {
            selected = find_routed_device(tensor_route->second);
            if (!selected || selected->dead.load() ||
                route_weight(*selected) == 0) {
                session->tensor_devices.erase(tensor_route);
                selected = nullptr;
            } else {
                tensor_override = true;
            }
        }

        if (!selected && has_layer) {
            auto layer_route = session->layer_devices.find(layer);
            if (layer_route != session->layer_devices.end()) {
                selected = find_routed_device(layer_route->second);
                if (!selected || selected->dead.load()) {
                    session->layer_devices.erase(layer);
                    selected = nullptr;
                } else if (route_weight(*selected) == 0) {
                    if (session->config.dynamic_exclusive) {
                        session->static_capacity_failed.store(true);
                        return nullptr;
                    }
                    selected = nullptr;
                    tensor_override = true;
                }
            }
        }

        uint64_t total_weight = 0;
        if (!selected) {
            for (const auto & device_ptr : session->devices) {
                const size_t weight = route_weight(*device_ptr);
                if (weight > UINT64_MAX - total_weight) {
                    total_weight = UINT64_MAX;
                } else {
                    total_weight += weight;
                }
            }
        }
        if (!selected && total_weight == 0) {
            return nullptr;
        }

        if (!selected && has_layer && !tensor_override) {
            long double best_score = -1.0;
            for (const auto & device_ptr : session->devices) {
                moe_cache_device & candidate = *device_ptr;
                const size_t weight = route_weight(candidate);
                if (weight == 0) {
                    continue;
                }
                size_t assigned = 0;
                for (const auto & route : session->layer_devices) {
                    assigned += route.second == candidate.physical;
                }
                const long double score =
                    (long double)weight / (long double)(assigned + 1);
                if (!selected || score > best_score) {
                    selected = &candidate;
                    best_score = score;
                }
            }
            if (selected) {
                if (session->config.dynamic_exclusive &&
                    session->dynamic_assignments_frozen) {
                    session->static_capacity_failed.store(true);
                    return nullptr;
                }
                try {
                    session->layer_devices.emplace(layer, selected->physical);
                } catch (...) {
                    if (session->config.dynamic_exclusive) {
                        session->static_capacity_failed.store(true);
                    }
                    return nullptr;
                }
            }
        }

        const uint64_t hash = has_layer
            ? ((uint64_t)(uint32_t)layer + 1) * 0x9e3779b97f4a7c15ULL
            : moe_cache_name_hash(name);
        if (!selected) {
            const uint64_t target = hash % total_weight;
            uint64_t cumulative = 0;
            for (const auto & device_ptr : session->devices) {
                moe_cache_device & candidate = *device_ptr;
                const size_t weight = route_weight(candidate);
                if (weight == 0) {
                    continue;
                }
                cumulative = weight > UINT64_MAX - cumulative
                    ? UINT64_MAX : cumulative + weight;
                if (target < cumulative) {
                    selected = &candidate;
                    break;
                }
            }
            if (!selected) {
                return nullptr;
            }
            if (session->config.dynamic_exclusive &&
                (tensor_override || session->dynamic_assignments_frozen)) {
                session->static_capacity_failed.store(true);
                return nullptr;
            }
            try {
                if (tensor_override) {
                    session->tensor_devices.emplace(host_base, selected->physical);
                } else {
                    session->layer_devices.emplace(layer, selected->physical);
                }
            } catch (...) {
                if (session->config.dynamic_exclusive) {
                    session->static_capacity_failed.store(true);
                }
                return nullptr;
            }
        }

        const size_t selected_scratch = moe_cache_scratch_total(
                selected->scratch_reserve, &scratch_requirements);
        if (selected_scratch >= selected->budget_limit ||
            minimum_pool > selected->budget_limit - selected_scratch) {
            return nullptr;
        }
        selected->scratch_reserve.input = std::max(
                selected->scratch_reserve.input, scratch_requirements.input);
        selected->scratch_reserve.q8 = std::max(
                selected->scratch_reserve.q8, scratch_requirements.q8);
        selected->scratch_reserve.out = std::max(
                selected->scratch_reserve.out, scratch_requirements.out);

        if (session->config.dynamic_exclusive) {
            const auto authority_route = session->layer_devices.find(
                    managed_inventory.layer);
            if (!managed || managed_inventory.model_serial == 0 ||
                authority_route == session->layer_devices.end() ||
                authority_route->second != selected->physical ||
                (selected->dynamic_model_serial != 0 &&
                 selected->dynamic_model_serial != managed_inventory.model_serial)) {
                session->static_capacity_failed.store(true);
                return nullptr;
            }
            selected->dynamic_model_serial = managed_inventory.model_serial;
        }
        try {
            pool_index = moe_cache_discover_pool(
                    *session, *selected, host_base, tensor_size, expert_size, wtype, n_expert);
        } catch (...) {
            MOE_CACHE_LOG("[moe-cache] disabled one node after host allocation failure\n");
            if (session->config.dynamic_exclusive) {
                session->static_capacity_failed.store(true);
            }
            return nullptr;
        }
        if (pool_index < 0 || pool_index >= (int)selected->pools.size() ||
            !selected->pools[pool_index]->slab) {
            return nullptr;
        }
        pool = selected->pools[pool_index].get();
        if (!session->config.dynamic_exclusive) {
            moe_cache_session::active_source * source = nullptr;
            try {
                source = &session->active_sources[host_base];
            } catch (...) {
                return nullptr;
            }
            source->bytes = std::max(source->bytes, tensor_size);
            source->references++;
            session->active_nodes++;
            source_registered = true;
        }
    }

    moe_cache_device & device = *selected;
    std::unique_lock<std::mutex> dispatch_lock;
    const auto planner_wait_begin = std::chrono::steady_clock::now();
    try {
        dispatch_lock = moe_cache_acquire_dispatch(*session, device);
    } catch (...) {
        std::lock_guard<std::mutex> lock(session->mu);
        if (source_registered) {
            auto source = session->active_sources.find(host_base);
            if (source != session->active_sources.end() && --source->second.references == 0) {
                session->active_sources.erase(source);
            }
            session->active_nodes--;
        }
        if (session->config.dynamic_exclusive) {
            session->static_capacity_failed.store(true);
        }
        session->idle_cv.notify_all();
        return nullptr;
    }
    device.planner_wait_ns.fetch_add(
            (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - planner_wait_begin).count(),
            std::memory_order_relaxed);
    if (!dispatch_lock.owns_lock() || device.dead.load()) {
        std::lock_guard<std::mutex> lock(session->mu);
        if (source_registered) {
            auto source = session->active_sources.find(host_base);
            if (source != session->active_sources.end() && --source->second.references == 0) {
                session->active_sources.erase(source);
            }
            session->active_nodes--;
        }
        if (session->config.dynamic_exclusive) {
            session->static_capacity_failed.store(true);
        }
        session->idle_cv.notify_all();
        return nullptr;
    }

    if (session->config.dynamic_exclusive) {
        std::lock_guard<std::mutex> lock(session->mu);
        if (session->stopping || session->dormant ||
            session->static_capacity_failed.load()) {
            return nullptr;
        }
        moe_cache_session::active_source * source = nullptr;
        try {
            source = &session->active_sources[host_base];
        } catch (...) {
            session->static_capacity_failed.store(true);
            return nullptr;
        }
        source->bytes = std::max(source->bytes, tensor_size);
        source->references++;
        session->active_nodes++;
        source_registered = true;
    }

    std::unique_ptr<moe_cache_node> node(new (std::nothrow) moe_cache_node());
    if (!node) {
        std::lock_guard<std::mutex> lock(session->mu);
        auto source = session->active_sources.find(host_base);
        if (source != session->active_sources.end() && --source->second.references == 0) {
            session->active_sources.erase(source);
        }
        session->active_nodes--;
        if (session->config.dynamic_exclusive) {
            session->static_capacity_failed.store(true);
        }
        session->idle_cv.notify_all();
        return nullptr;
    }
    node->session = session;
    node->device = &device;
    node->pool = pool;
    node->pool_index = pool_index;
    node->host_base = host_base;
    node->expert_size = expert_size;
    node->n_in = n_in;
    node->n_out = n_out;
    node->n_expert = n_expert;
    node->n_tokens = n_tokens;
    node->wtype = wtype;
    node->dispatch_lock = std::move(dispatch_lock);
    return node.release();
}

static int moe_cache_overlap_rows(const moe_cache_node & node, int n_ids) {
    const int configured = node.session->config.overlap_cpu_rows;
    if (configured >= 0) {
        return std::min(configured, std::max(0, n_ids - 1));
    }
    if (n_ids <= 1 || node.n_tokens <= 0 || n_ids % node.n_tokens != 0) {
        return 0;
    }

    const int n_tokens = (int) node.n_tokens;
    const int top_k = n_ids / n_tokens;
    // Bound CPU work by expert bytes, token count, and one quarter of the node.
    const size_t work_budget = moe_cache_overlap_bytes_per_token * (size_t) n_tokens;
    int rows = (int) std::min<size_t>(work_budget / node.expert_size, INT_MAX);
    rows = std::max(rows, 1);
    if (top_k >= 8) {
        rows = std::max(rows, 2);
    }

    rows = std::min(rows, std::max(1, n_ids / 4));
    rows = std::min(rows, std::max(2, n_tokens));
    return std::min(rows, n_ids - 1);
}

static int moe_cache_select_replacement(moe_cache_pool & pool) {
    if (pool.shadow && pool.shadow->static_exclusive) {
        return -1;
    }
    int candidate = pool.lru_head;
    while (candidate >= 0) {
        moe_cache_slot & victim = pool.slots[candidate];
        const uint32_t bundle_readers =
            moe_cache_shadow_bundle_readers(pool, victim);
        bool device_authoritative = false;
        if (pool.shadow && pool.shadow->static_exclusive &&
            victim.shadow_managed) {
            auto found = pool.shadow->bundles.find(victim.shadow_bundle);
            device_authoritative = found != pool.shadow->bundles.end() &&
                found->second.host_released;
        }
        if (victim.readers == 0 && bundle_readers == 0 &&
            !device_authoritative) {
            break;
        }
        if (victim.readers == 0 && bundle_readers > 0 && pool.shadow) {
            pool.shadow->bundle_pin_skips++;
        }
        candidate = victim.next;
    }
    return candidate;
}

static int moe_cache_lookup_or_queue_locked(
        moe_cache_session & session, moe_cache_device & device,
        moe_cache_pool & pool, int pool_index, const void * host_base,
        int32_t expert, size_t expert_size, int & inserts_left,
        bool & wake_worker) {
    const moe_cache_key key{host_base, expert};
    auto found = pool.map.find(key);
    if (found != pool.map.end()) {
        return pool.slots[found->second].state == moe_cache_slot_state::valid
            ? found->second : -1;
    }

    moe_cache_demand * demand = nullptr;
    try {
        demand = &device.demand_count[key];
    } catch (...) {
        device.insert_skips++;
        return -1;
    }
    demand->expert_size = expert_size;
    if (demand->count < std::numeric_limits<uint16_t>::max()) {
        demand->count++;
    }
    const int initial_admit_after =
        pool.covers_all_entries && !session.config.admit_after_explicit
            ? 1 : session.config.admit_after;
    const int admit_after = pool.free_slots.empty()
        ? std::max(initial_admit_after, session.config.readmit_after)
        : initial_admit_after;
    if (demand->count < admit_after) {
        device.admission_skips++;
        return -1;
    }
    const size_t queue_limit = session.config.queue_mb << 20;
    if (inserts_left <= 0 || (int)device.queue.size() >= session.config.queue_max ||
        expert_size > queue_limit - std::min(queue_limit, device.queued_bytes)) {
        device.insert_skips++;
        return -1;
    }

    int slot_index = -1;
    if (!pool.free_slots.empty()) {
        slot_index = pool.free_slots.back();
        pool.free_slots.pop_back();
    } else {
        const int candidate = moe_cache_select_replacement(pool);
        if (candidate < 0) {
            device.insert_skips++;
            return -1;
        }
        slot_index = candidate;
        moe_cache_slot_reset(
                pool, slot_index, false,
                moe_cache_slot_reset_reason::replacement);
        device.evictions++;
    }

    moe_cache_slot & slot = pool.slots[slot_index];
    slot.key = key;
    slot.generation++;
    slot.readers = 0;
    slot.state = moe_cache_slot_state::copying;
    moe_cache_shadow_bind_slot(
            pool, slot, host_base, expert, expert_size, pool.wtype);
    try {
        const auto inserted = pool.map.emplace(key, slot_index);
        if (!inserted.second) {
            moe_cache_slot_reset(pool, slot_index, true);
            device.insert_skips++;
            return -1;
        }

        const void * source =
            (const char *)host_base + (size_t)expert * expert_size;
        device.queue.push_back({
                pool_index, slot_index, slot.generation,
                key, source, expert_size,
                slot.shadow_managed ? slot.shadow_bundle.owner : 0});
        device.queued_bytes += expert_size;
    } catch (...) {
        moe_cache_slot_reset(pool, slot_index, true);
        device.insert_skips++;
        return -1;
    }
    device.inserts++;
    inserts_left--;
    wake_worker = true;
    return -1;
}

static void moe_cache_end(void * opaque);

static ggml_moe_provider_status moe_cache_managed_begin(
        const ggml_moe_cache_tensor_desc * weight,
        int64_t n_tokens, int64_t n_rows, void ** result) {
    if (!result) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    *result = nullptr;
    if (!weight || !weight->name || !weight->data ||
        weight->expert_size == 0 || weight->n_in <= 0 ||
        weight->n_out <= 0 || weight->n_expert <= 0 || weight->type < 0 ||
        n_tokens <= 0 || n_rows < n_tokens || n_rows % n_tokens != 0) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    moe_cache_session * active =
        g_session_suppressed == 0 && !g_session_stack.empty()
            ? g_session_stack.back().active : nullptr;
    if (active &&
        (moe_cache_fail(*active, "managed-begin") ||
         ((active->config.static_exclusive || active->config.dynamic_exclusive) &&
          active->static_capacity_failed.load()))) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    *result = moe_cache_begin(
            weight->name, weight->data, weight->expert_size,
            weight->n_in, weight->n_out, weight->type, weight->n_expert,
            n_tokens, n_rows);
    if (*result) {
        if (active &&
            (active->config.static_exclusive || active->config.dynamic_exclusive) &&
            active->static_capacity_failed.load()) {
            moe_cache_end(*result);
            *result = nullptr;
            return GGML_MOE_PROVIDER_ERROR;
        }
        return GGML_MOE_PROVIDER_READY;
    }
    if (active && active->static_capacity_failed.load()) {
        return GGML_MOE_PROVIDER_ERROR;
    }

    // Pool census may intentionally need more visits. Retain only a
    // provisional operation here; dynamic planning must prove every requested
    // row HOST-authoritative under session.mu before publishing an all-RAM
    // plan. Allocation/coordinator failures latch ERROR above instead.
    if (g_session_suppressed > 0 || g_session_stack.empty() ||
        !g_session_stack.back().active) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    moe_cache_session * session = g_session_stack.back().active;
    if (session->stopping || session->dormant ||
        weight->n_expert > (int64_t)(SIZE_MAX / weight->expert_size)) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    std::unique_ptr<moe_cache_node> node(new (std::nothrow) moe_cache_node());
    if (!node) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    {
        std::lock_guard<std::mutex> lock(session->mu);
        if (session->stopping || session->dormant ||
            ((session->config.static_exclusive || session->config.dynamic_exclusive) &&
             session->static_capacity_failed.load())) {
            return GGML_MOE_PROVIDER_ERROR;
        }
        try {
            moe_cache_session::active_source & source =
                session->active_sources[weight->data];
            source.bytes = std::max(
                source.bytes, (size_t)weight->n_expert * weight->expert_size);
            source.references++;
        } catch (...) {
            return GGML_MOE_PROVIDER_ERROR;
        }
        session->active_nodes++;
    }
    node->session = session;
    node->host_base = weight->data;
    node->expert_size = weight->expert_size;
    node->n_in = weight->n_in;
    node->n_out = weight->n_out;
    node->n_expert = weight->n_expert;
    node->n_tokens = n_tokens;
    node->wtype = weight->type;
    *result = node.release();
    return GGML_MOE_PROVIDER_READY;
}

static int moe_cache_plan(
        void * opaque, const int32_t * ids, int n_ids, int32_t * slot_indices) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (!node || !ids || !slot_indices || n_ids < 0 ||
        n_ids > moe_cache_node_rows_max || node->dispatched) {
        return 0;
    }
    node->planned = true;
    for (int index = 0; index < n_ids; index++) {
        slot_indices[index] = -1;
    }

    moe_cache_session & session = *node->session;
    moe_cache_device & device = *node->device;
    moe_cache_pool & pool = *node->pool;
    int hits = 0;
    if (node->inserts_remaining < 0) {
        node->inserts_remaining = session.config.inserts_per_plan;
    }
    int inserts_left = node->inserts_remaining;
    bool wake_worker = false;

    std::unique_lock<std::mutex> lock(session.mu);
    if (session.stopping) {
        return 0;
    }
    const bool prefill = node->n_tokens > 1;
    if (prefill) {
        device.prefill_chunks++;
    }
    for (int index = 0; index < n_ids; index++) {
        const int32_t expert = ids[index];
        if (expert < 0 || expert >= node->n_expert || device.dead.load()) {
            continue;
        }

        const long long inserts_before = device.inserts;
        const int slot_index = moe_cache_lookup_or_queue_locked(
                session, device, pool, node->pool_index,
                node->host_base, expert, node->expert_size,
                inserts_left, wake_worker);
        if (prefill) {
            device.prefill_probes++;
            device.prefill_admissions += device.inserts - inserts_before;
        }
        if (slot_index < 0) {
            device.misses++;
            continue;
        }

        if (node->n_pins >= moe_cache_node_rows_max) {
            // Fixed dispatch scratch is full. The row remains a canonical RAM
            // row, but the probe/admission above still participated.
            device.misses++;
            continue;
        }
        moe_cache_slot & slot = pool.slots[slot_index];
        if (prefill) {
            device.prefill_hits++;
        }
        moe_cache_slot_pin(pool, slot);
        moe_cache_lru_remove(pool, slot_index);
        moe_cache_lru_push_back(pool, slot_index);
        node->pins[node->n_pins++] = {&pool, slot_index};
        slot_indices[index] = slot_index;
        device.hits++;
        hits++;
    }
    if (hits == n_ids) {
        int rows = moe_cache_overlap_rows(*node, n_ids);
        for (int index = n_ids - 1; index >= 0 && rows > 0; index--) {
            if (slot_indices[index] < 0 || node->n_pins <= 0) {
                continue;
            }
            const moe_cache_pin & pin = node->pins[node->n_pins - 1];
            if (pin.slot != slot_indices[index]) {
                continue;
            }
            moe_cache_slot & slot = pin.pool->slots[pin.slot];
            moe_cache_slot_unpin(session, *pin.pool, slot);
            node->n_pins--;
            slot_indices[index] = -1;
            hits--;
            rows--;
            device.overlap_rows++;
        }
    }
    node->inserts_remaining = inserts_left;
    device.nodes++;
    lock.unlock();
    if (wake_worker) {
        session.cv.notify_all();
    }
    return hits;
}

static bool moe_cache_dynamic_host_authoritative_locked(
        const moe_cache_device & device,
        const ggml_moe_expert_key & key) {
    if (!device.shadow) {
        return true;
    }
    if (device.shadow->static_failed) {
        return false;
    }
    const auto found = device.shadow->bundles.find(key);
    return found == device.shadow->bundles.end() ||
        !found->second.host_released;
}

static bool moe_cache_dynamic_prefill(const moe_cache_session & session, int64_t n_tokens) {
    return n_tokens > session.config.dynamic_decode_tokens;
}

static ggml_moe_provider_status moe_cache_dynamic_plan(
        moe_cache_node & node, const int32_t * ids, int n_ids,
        int32_t * slots) {
    moe_cache_session & session = *node.session;
    std::unique_lock<std::mutex> lock(session.mu);
    if (session.static_capacity_failed.load()) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    if (!node.device || !node.pool) {
        // A provisional census node is an all-RAM operation only after every
        // requested expert is checked while the exchange worker is excluded.
        for (int index = 0; index < n_ids; index++) {
            struct ggml_moe_expert_inventory_lookup inventory = {};
            if (ids[index] < 0 || ids[index] >= node.n_expert ||
                ggml_moe_expert_inventory_lookup(
                    node.host_base, ids[index], &inventory) !=
                    GGML_MOE_EXPERT_STORE_OK) {
                return GGML_MOE_PROVIDER_ERROR;
            }
            for (const auto & device_ptr : session.devices) {
                if (!moe_cache_dynamic_host_authoritative_locked(
                        *device_ptr, inventory.key)) {
                    return GGML_MOE_PROVIDER_ERROR;
                }
            }
            slots[index] = -1;
        }
        node.planned = true;
        return GGML_MOE_PROVIDER_READY;
    }
    moe_cache_device & device = *node.device;
    if (!moe_cache_dynamic_build_topology_locked(session, device)) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    // Decode and speculative verification may replace LRU bundles. Larger
    // prompt nodes only use free slots so current host rows remain authoritative.
    const bool prefill = moe_cache_dynamic_prefill(session, node.n_tokens);
    device.logical_chunks++;
    if (prefill) {
        device.prefill_chunks++;
    }
    bool wake = false;
    for (int index = 0; index < n_ids; index++) {
        slots[index] = -1;
        struct ggml_moe_expert_inventory_lookup inventory = {};
        if (ids[index] < 0 || ids[index] >= node.n_expert ||
            ggml_moe_expert_inventory_lookup(
                node.host_base, ids[index], &inventory) !=
                GGML_MOE_EXPERT_STORE_OK) {
            return GGML_MOE_PROVIDER_ERROR;
        }
        const auto authority_route = session.layer_devices.find(inventory.layer);
        if (authority_route == session.layer_devices.end() ||
            authority_route->second != device.physical) {
            return GGML_MOE_PROVIDER_ERROR;
        }
        auto resident = device.dynamic_map.find(inventory.key);
        if (resident != device.dynamic_map.end()) {
            moe_cache_dynamic_slot & logical =
                device.dynamic_slots[resident->second];
            const int role = moe_cache_shadow_part_index(inventory.role);
            const bool gpu_authoritative =
                logical.state == moe_cache_dynamic_slot_state::resident ||
                (logical.state == moe_cache_dynamic_slot_state::exchanging &&
                 logical.key.owner == inventory.key.owner &&
                 logical.key.expert == inventory.key.expert);
            if (gpu_authoritative &&
                role >= 0 && logical.pool[role] == node.pool_index &&
                node.n_pins < 2 * moe_cache_node_rows_max) {
                moe_cache_slot & slot =
                    node.pool->slots[logical.slot[role]];
                if (slot.state != moe_cache_slot_state::valid) {
                    return GGML_MOE_PROVIDER_ERROR;
                }
                moe_cache_slot_pin(*node.pool, slot);
                node.pins[node.n_pins++] = {node.pool, logical.slot[role]};
                device.pin_high_water = std::max<long long>(device.pin_high_water, node.n_pins);
                slots[index] = logical.slot[role];
                logical.last_use = ++device.dynamic_clock;
                device.hits++;
                if (prefill) {
                    device.prefill_probes++;
                    device.prefill_hits++;
                }
                continue;
            }
        }
        device.misses++;
        if (prefill) {
            device.prefill_probes++;
        }
        auto spec = device.dynamic_specs.find(inventory.key);
        if (device.dynamic_topology_ready &&
            spec != device.dynamic_specs.end() &&
            device.dynamic_map.find(inventory.key) == device.dynamic_map.end() &&
            device.dynamic_queued.find(inventory.key) ==
                device.dynamic_queued.end() &&
            (!prefill || device.dynamic_prefill_rejected.find(inventory.key) ==
                device.dynamic_prefill_rejected.end())) {
            bool exchanging = false;
            for (const auto & logical : device.dynamic_slots) {
                exchanging |= logical.candidate.owner == inventory.key.owner &&
                    logical.candidate.expert == inventory.key.expert;
            }
            size_t bytes = 0;
            for (int role = 0; role < 3; role++) {
                bytes += spec->second.bytes[role];
            }
            const size_t limit = session.config.queue_mb << 20;
            if (!exchanging &&
                (int)device.dynamic_queue.size() < session.config.queue_max &&
                bytes <= limit - std::min(limit, device.dynamic_queued_bytes)) {
                try {
                    device.dynamic_queue.push_back(inventory.key);
                    device.dynamic_queued.insert(inventory.key);
                    if (prefill) {
                        device.dynamic_prefill_queued.insert(inventory.key);
                    }
                    device.dynamic_queued_bytes += bytes;
                    wake = true;
                } catch (...) {
                    if (!device.dynamic_queue.empty() &&
                        device.dynamic_queue.back().owner == inventory.key.owner &&
                        device.dynamic_queue.back().expert == inventory.key.expert) {
                        device.dynamic_queue.pop_back();
                    }
                    device.dynamic_queued.erase(inventory.key);
                    device.dynamic_prefill_queued.erase(inventory.key);
                    return GGML_MOE_PROVIDER_ERROR;
                }
            }
        } else if (!prefill) {
            // Decode/speculative demand upgrades an existing prefill-only
            // request so the worker may use normal LRU replacement.
            device.dynamic_prefill_queued.erase(inventory.key);
            device.dynamic_prefill_rejected.erase(inventory.key);
        }
        // Keep the authority decision in the same critical section as
        // dynamic_map/slot planning. The exchange worker inserts, restores,
        // and releases tracker bundles under session.mu.
        if (slots[index] < 0 &&
            !moe_cache_dynamic_host_authoritative_locked(
                device, inventory.key)) {
            return GGML_MOE_PROVIDER_ERROR;
        }
    }
    node.planned = true;
    device.nodes++;
    lock.unlock();
    if (wake) {
        session.cv.notify_all();
    }
    return GGML_MOE_PROVIDER_READY;
}

static ggml_moe_provider_status moe_cache_managed_plan(
        void * opaque, const int32_t * ids, int n_ids,
        ggml_moe_provider_row * rows) {
    if (!opaque || !ids || !rows || n_ids < 0 ||
        n_ids > moe_cache_node_rows_max) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    int32_t slots[moe_cache_node_rows_max];
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (node->device && node->device->shadow &&
        node->device->shadow->static_exclusive &&
        !node->device->shadow->dynamic_exclusive &&
        moe_cache_static_is_armed(*node->device->shadow)) {
        std::lock_guard<std::mutex> lock(node->session->mu);
        if (!moe_cache_static_release_pending_locked(
                *node->session, *node->device, true)) {
            return GGML_MOE_PROVIDER_ERROR;
        }
    }
    if (node->session->config.dynamic_exclusive) {
        const ggml_moe_provider_status status =
            moe_cache_dynamic_plan(*node, ids, n_ids, slots);
        if (status != GGML_MOE_PROVIDER_READY) {
            return status;
        }
    } else if (node->device) {
        (void) moe_cache_plan(opaque, ids, n_ids, slots);
    } else {
        std::fill(slots, slots + n_ids, -1);
        node->planned = true;
    }
    long long ram_rows = 0;
    long long gpu_rows = 0;
    for (int index = 0; index < n_ids; index++) {
        rows[index].location = slots[index] >= 0
            ? GGML_MOE_PROVIDER_ROW_GPU : GGML_MOE_PROVIDER_ROW_RAM;
        rows[index].slot = slots[index];
        if (node->device && node->device->shadow &&
            node->device->shadow->static_exclusive &&
            !node->device->shadow->dynamic_exclusive) {
            moe_cache_shadow_tracker & shadow = *node->device->shadow;
            if (shadow.static_failed) {
                MOE_CACHE_LOG("[moe-cache] static plan error: tracker failed\n");
                return GGML_MOE_PROVIDER_ERROR;
            }
            struct ggml_moe_expert_inventory_lookup inventory = {};
            if (ggml_moe_expert_inventory_lookup(
                    node->host_base, ids[index], &inventory) !=
                    GGML_MOE_EXPERT_STORE_OK) {
                return GGML_MOE_PROVIDER_ERROR;
            }
            auto found = shadow.bundles.find(inventory.key);
            if (found != shadow.bundles.end() &&
                found->second.host_released && slots[index] < 0) {
                const int role = moe_cache_shadow_part_index(inventory.role);
                const moe_cache_static_part * part = role >= 0
                    ? &found->second.parts[role] : nullptr;
                MOE_CACHE_LOG("[moe-cache] static plan error: device-authoritative expert unavailable expert=%d role=%d pins=%d part-slot=%d same-pool=%d same-tensor=%d state=%d\n",
                        ids[index], role, node->n_pins,
                        part ? part->slot : -1,
                        part && part->pool == node->pool,
                        part && part->pool && part->slot >= 0 &&
                            part->pool->slots[part->slot].key.tensor == node->host_base,
                        part && part->pool && part->slot >= 0
                            ? (int)part->pool->slots[part->slot].state : -1);
                return GGML_MOE_PROVIDER_ERROR;
            }
        }
        ram_rows += rows[index].location == GGML_MOE_PROVIDER_ROW_RAM;
        gpu_rows += rows[index].location == GGML_MOE_PROVIDER_ROW_GPU;
    }
    const bool hold_all_host = gpu_rows == 0 &&
        moe_cache_fail(*node->session, "hold-source");
    const bool hold_mixed = gpu_rows > 0 && ram_rows > 0 &&
        moe_cache_fail(*node->session, "hold-source-after-hit");
    bool expected_hold = false;
    if ((hold_all_host || hold_mixed) &&
        node->session->test_source_hold_done.compare_exchange_strong(
                expected_hold, true)) {
        MOE_CACHE_LOG("[moe-cache] test source hold active: %s\n",
                hold_mixed ? "mixed" : "all-host");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    {
        std::lock_guard<std::mutex> lock(node->session->mu);
        if (node->device) {
            node->device->managed_ram_rows += ram_rows;
            node->device->managed_gpu_rows += gpu_rows;
        }
        node->managed_planned = true;
        node->managed_ram_rows += ram_rows;
        node->managed_gpu_rows += gpu_rows;
    }
    return GGML_MOE_PROVIDER_READY;
}

static int moe_cache_dispatch_internal(
        void * opaque, int wtype, int64_t n_in, int64_t n_out, int n_hits,
        const int32_t * slot_indices, const float * const * act_rows,
        moe_cache_pool * gate_pool, const int32_t * gate_slot_indices,
        int glu_op, float up_min, float up_max,
        float gate_min, float gate_max) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    const bool fused = gate_pool != nullptr;
    const int required_pins = n_hits * (fused ? 2 : 1);
    if (!node || !node->planned || node->dispatched || n_hits <= 0 ||
        n_hits > moe_cache_node_rows_max ||
        (node && node->session->config.dynamic_exclusive && !fused
            ? required_pins > node->n_pins
            : required_pins != node->n_pins) ||
        !slot_indices || !act_rows ||
        (fused && (!gate_slot_indices ||
                   gate_pool->wtype != wtype ||
                   gate_pool->expert_size != node->expert_size ||
                   glu_op != GGML_GLU_OP_SWIGLU ||
                   std::isnan(up_min) || std::isnan(up_max) ||
                   std::isnan(gate_min) || std::isnan(gate_max) ||
                   up_min > up_max || gate_min > gate_max)) ||
        wtype != node->wtype || n_in != node->n_in || n_out != node->n_out ||
        n_in > INT_MAX || n_out > INT_MAX ||
        n_in > INT64_MAX - (MATRIX_ROW_PADDING - 1)) {
        return 0;
    }

    const auto dispatch_begin = std::chrono::steady_clock::now();
    moe_cache_session & session = *node->session;
    moe_cache_device & device = *node->device;
    moe_cache_pool & pool = *node->pool;
    for (int index = 0; index < n_hits; index++) {
        const moe_cache_pin & pin = node->pins[index * (fused ? 2 : 1)];
        if (pin.pool != &pool || pin.slot != slot_indices[index] ||
            (fused && (node->pins[index * 2 + 1].pool != gate_pool ||
                       node->pins[index * 2 + 1].slot != gate_slot_indices[index]))) {
            std::lock_guard<std::mutex> lock(session.mu);
            device.dispatch_failures++;
            node->wave_dispatched_hits = 0;
            return 0;
        }
    }
    if (device.dead.load() || moe_cache_fail(session, "dispatch") ||
        (fused && moe_cache_fail(session, "fused-dispatch"))) {
        std::lock_guard<std::mutex> lock(session.mu);
        device.dispatch_failures++;
        return 0;
    }

    ggml_cuda_set_device(device.logical);
    if (!device.compute_stream) {
        if (!moe_cache_cuda_ok(device,
                    cudaStreamCreateWithFlags(&device.compute_stream, cudaStreamNonBlocking),
                    "compute stream creation", true)) {
            std::lock_guard<std::mutex> lock(session.mu);
            device.dispatch_failures++;
            return 0;
        }
    }

    const float * unique_act_rows[moe_cache_node_rows_max];
    int32_t activation_indices[moe_cache_node_rows_max];
    int activation_rows = 0;
    bool modulo_activation = true;
    for (int index = 0; index < n_hits; index++) {
        if (slot_indices[index] < 0 || slot_indices[index] >= pool.n_slots ||
            (fused && (gate_slot_indices[index] < 0 ||
                       gate_slot_indices[index] >= gate_pool->n_slots)) ||
            !act_rows[index]) {
            return 0;
        }
        int activation = 0;
        while (activation < activation_rows &&
               unique_act_rows[activation] != act_rows[index]) {
            activation++;
        }
        if (activation == activation_rows) {
            unique_act_rows[activation_rows++] = act_rows[index];
        }
        activation_indices[index] = activation;
        modulo_activation &= activation == index % activation_rows;
    }

    const int64_t padded_n_in =
        ((n_in + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    const size_t type_size = ggml_type_size((ggml_type)wtype);
    if (type_size == 0 || node->expert_size % type_size != 0 ||
        ggml_row_size((ggml_type)wtype, n_in) % type_size != 0 ||
        node->expert_size / type_size > INT_MAX ||
        ggml_row_size((ggml_type)wtype, n_in) / type_size > INT_MAX ||
        padded_n_in / QK8_1 > INT_MAX ||
        (uint64_t)activation_rows * (padded_n_in / QK8_1) > INT_MAX ||
        (uint64_t)n_out * n_hits > INT_MAX ||
        (uint64_t)(node->expert_size / type_size) * pool.n_slots > INT_MAX) {
        return 0;
    }

    if (n_in > INT64_MAX / activation_rows ||
        (uint64_t)n_in * activation_rows > SIZE_MAX / sizeof(float) ||
        n_out > INT64_MAX / n_hits ||
        (uint64_t)n_out * n_hits > SIZE_MAX / sizeof(float) ||
        (uint64_t)activation_rows * (padded_n_in / QK8_1) >
            SIZE_MAX / sizeof(block_q8_1)) {
        return 0;
    }
    const bool use_activation_map =
        session.config.force_dedicated_mmv || !modulo_activation;
    const size_t id_arrays = 1 + (fused ? 1 : 0) +
        (use_activation_map ? 1 : 0);
    const size_t ids_bytes = (size_t)n_hits * sizeof(int32_t) * id_arrays;
    const size_t act_bytes = (size_t)activation_rows * n_in * sizeof(float);
    if (ids_bytes > SIZE_MAX - act_bytes) {
        return 0;
    }
    const size_t input_bytes = ids_bytes + act_bytes;
    const size_t q8_bytes =
        (size_t)activation_rows * (padded_n_in / QK8_1) * sizeof(block_q8_1);
    const size_t out_bytes = (size_t)n_hits * n_out * sizeof(float);

    const size_t desired_caps[] = {
        moe_cache_growth_capacity(device.d_input_cap, input_bytes),
        moe_cache_growth_capacity(device.act_q8_cap, q8_bytes),
        moe_cache_growth_capacity(device.d_out_cap, out_bytes),
    };
    size_t scratch_bytes = 0;
    for (size_t capacity : desired_caps) {
        if (capacity == 0 || capacity > SIZE_MAX - scratch_bytes) {
            std::lock_guard<std::mutex> lock(session.mu);
            device.dispatch_failures++;
            return 0;
        }
        scratch_bytes += capacity;
    }
    {
        std::lock_guard<std::mutex> lock(session.mu);
        if (scratch_bytes > device.budget_limit ||
            device.allocated_bytes > device.budget_limit - scratch_bytes) {
            device.dispatch_failures++;
            return 0;
        }
    }

    if (!moe_cache_grow_host(device, (void **)&device.h_input, device.h_input_cap,
                             input_bytes, "input host allocation") ||
        !moe_cache_grow_device(device, (void **)&device.d_input, device.d_input_cap,
                               input_bytes, "input device allocation") ||
        !moe_cache_grow_device(device, &device.d_act_q8, device.act_q8_cap,
                               q8_bytes, "q8 activation allocation") ||
        !moe_cache_grow_device(device, (void **)&device.d_out, device.d_out_cap,
                               out_bytes, "output device allocation") ||
        !moe_cache_grow_host(device, (void **)&device.h_out, device.h_out_cap,
                             out_bytes, "output host allocation")) {
        std::lock_guard<std::mutex> lock(session.mu);
        device.dispatch_failures++;
        device.dead.store(true);
        return 0;
    }

    int32_t * h_ids = (int32_t *)device.h_input;
    float * h_act = (float *)(device.h_input + ids_bytes);
    int32_t * d_ids = (int32_t *)device.d_input;
    float * d_act = (float *)(device.d_input + ids_bytes);
    for (int index = 0; index < n_hits; index++) {
        h_ids[index] = slot_indices[index];
        if (fused) {
            h_ids[n_hits + index] = gate_slot_indices[index];
        }
        if (use_activation_map) {
            h_ids[(fused ? 2 : 1) * n_hits + index] =
                activation_indices[index];
        }
    }
    for (int index = 0; index < activation_rows; index++) {
        memcpy(h_act + (size_t)index * n_in,
               unique_act_rows[index], n_in * sizeof(float));
    }

    (void)cudaGetLastError();
    bool ok =
        moe_cache_cuda_ok(device, cudaMemcpyAsync(
                device.d_input, device.h_input, input_bytes,
                cudaMemcpyHostToDevice, device.compute_stream), "input upload", true);
    if (ok) {
        quantize_row_q8_1_cuda(
                d_act, nullptr, device.d_act_q8, (ggml_type)wtype,
                n_in, n_in, (int64_t)activation_rows * n_in,
                (int64_t)activation_rows * n_in, padded_n_in,
                activation_rows, 1, 1, device.compute_stream);
        ok = moe_cache_cuda_ok(
                device, cudaPeekAtLastError(), "activation quantization", true);
    }
    if (ok) {
        if (fused) {
            ggml_cuda_moe_cache_mmv_fused(
                    pool.slab, gate_pool->slab, (ggml_type)wtype,
                    (const char *)device.d_act_q8,
                    d_ids, d_ids + n_hits,
                    use_activation_map ? d_ids + 2 * n_hits : nullptr,
                    device.d_out, n_in, n_out,
                    (int64_t)pool.expert_size, n_hits, activation_rows,
                    up_min, up_max, gate_min, gate_max,
                    device.compute_stream);
        } else {
            ggml_cuda_moe_cache_mmv(
                    pool.slab, (ggml_type)wtype,
                    (const char *)device.d_act_q8, d_ids,
                    use_activation_map ? d_ids + n_hits : nullptr,
                    device.d_out, n_in, n_out, pool.n_slots,
                    (int64_t)pool.expert_size, n_hits, activation_rows,
                    device.compute_stream);
        }
        ok = moe_cache_cuda_ok(
                device, cudaPeekAtLastError(), "expert matvec launch", true);
    }

    if (!ok) {
        cudaStreamSynchronize(device.compute_stream);
        std::lock_guard<std::mutex> lock(session.mu);
        device.dispatch_failures++;
        node->wave_dispatched_hits = 0;
        return 0;
    }

    device.activation_dedup += n_hits - activation_rows;
    node->dispatched = true;
    node->wave_dispatched_hits = session.config.dynamic_exclusive && !fused ? n_hits : 0;
    device.dispatch_ns.fetch_add(
            (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - dispatch_begin).count(),
            std::memory_order_relaxed);
    return 1;
}

static int moe_cache_dispatch(
        void * opaque, int wtype, int64_t n_in, int64_t n_out, int n_hits,
        const int32_t * slot_indices, const float * const * act_rows) {
    return moe_cache_dispatch_internal(
            opaque, wtype, n_in, n_out, n_hits,
            slot_indices, act_rows, nullptr, nullptr, -1,
            0.0f, 0.0f, 0.0f, 0.0f);
}

static int moe_cache_collect(
        void * opaque, int n_hits, float * const * dst_rows, int64_t n_out) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    const int pins_per_hit = node && node->host_base2 ? 2 : 1;
    if (!node || !node->dispatched || n_hits <= 0 ||
        n_hits > moe_cache_node_rows_max ||
        (node && node->session->config.dynamic_exclusive && !node->host_base2
            ? n_hits != node->wave_dispatched_hits ||
                n_hits * pins_per_hit > node->n_pins
            : n_hits * pins_per_hit != node->n_pins) ||
        !dst_rows || n_out != node->n_out) {
        return 0;
    }
    for (int index = 0; index < n_hits; index++) {
        if (!dst_rows[index]) {
            return 0;
        }
    }

    const auto collect_begin = std::chrono::steady_clock::now();
    moe_cache_session & session = *node->session;
    moe_cache_device & device = *node->device;
    ggml_cuda_set_device(device.logical);

    bool ok = !device.dead.load();
    if (moe_cache_fail(session, "collect") ||
        (node->host_base2 && moe_cache_fail(session, "fused-collect"))) {
        ok = false;
    }
    const size_t bytes = (size_t)n_hits * n_out * sizeof(float);
    if (ok) {
        ok = moe_cache_cuda_ok(device, cudaMemcpyAsync(
                device.h_out, device.d_out, bytes,
                cudaMemcpyDeviceToHost, device.compute_stream), "output download", true);
    }
    if (ok) {
        ok = moe_cache_cuda_ok(
                device, cudaStreamSynchronize(device.compute_stream),
                "output synchronization", true);
    } else {
        cudaStreamSynchronize(device.compute_stream);
    }
    node->dispatched = false;
    node->wave_dispatched_hits = 0;

    if (ok) {
        for (int index = 0; index < n_hits; index++) {
            memcpy(dst_rows[index], device.h_out + (size_t)index * n_out,
                   n_out * sizeof(float));
        }
    }

    {
        std::lock_guard<std::mutex> lock(session.mu);
        if (!ok) {
            device.collect_failures++;
        }
        device.collect_calls++;
        if (session.config.stats_every > 0 &&
            device.collect_calls % session.config.stats_every == 0) {
            moe_cache_log_stats(device);
        }
    }
    device.collect_ns.fetch_add(
            (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - collect_begin).count(),
            std::memory_order_relaxed);
    return ok ? 1 : 0;
}

static ggml_moe_provider_status moe_cache_managed_dispatch(
        void * opaque, int wtype, int64_t n_in, int64_t n_out, int n_hits,
        const int32_t * slot_indices, const float * const * act_rows) {
    return moe_cache_dispatch(
            opaque, wtype, n_in, n_out, n_hits, slot_indices, act_rows)
        ? GGML_MOE_PROVIDER_READY : GGML_MOE_PROVIDER_ERROR;
}

static ggml_moe_provider_status moe_cache_managed_collect(
        void * opaque, int n_hits, float * const * dst_rows, int64_t n_out) {
    return moe_cache_collect(opaque, n_hits, dst_rows, n_out)
        ? GGML_MOE_PROVIDER_READY : GGML_MOE_PROVIDER_ERROR;
}

static int moe_cache_managed_multiwave(void * opaque) {
    const moe_cache_node * node = (const moe_cache_node *)opaque;
    return node && node->session && node->session->config.dynamic_exclusive;
}

static bool moe_cache_dynamic_wave_fits(
        size_t accumulated_values, size_t n_hits, size_t n_out) {
    const size_t value_limit = moe_cache_transaction_bytes_max / sizeof(float);
    return n_out > 0 &&
        n_hits <= SIZE_MAX / n_out &&
        n_hits * n_out <= value_limit &&
        accumulated_values <= value_limit - n_hits * n_out;
}

static bool moe_cache_dynamic_growth_target(
        size_t capacity, size_t required, size_t limit, size_t & target) {
    if (required > limit || capacity > limit) {
        return false;
    }
    target = capacity;
    if (target >= required) {
        return true;
    }
    if (target == 0) {
        target = required;
        return true;
    }
    while (target < required) {
        const size_t doubled = target <= limit - target
            ? target + target : limit;
        target = std::max(required, std::min(limit, doubled));
    }
    return true;
}

static bool moe_cache_dynamic_reserve_transaction(
        moe_cache_node & node, size_t add_hits, size_t n_out) {
    const size_t value_limit = moe_cache_transaction_bytes_max / sizeof(float);
    if (!moe_cache_dynamic_wave_fits(
            node.wave_values.size(), add_hits, n_out)) {
        return false;
    }
    const size_t required_values =
        node.wave_values.size() + add_hits * n_out;
    const size_t required_rows = node.wave_destinations.size() + add_hits;
    if (n_out > (SIZE_MAX - sizeof(float *)) / sizeof(float)) {
        return false;
    }
    const size_t bytes_per_row =
        n_out * sizeof(float) + sizeof(float *);
    const size_t max_rows = moe_cache_transaction_bytes_max / bytes_per_row;
    if (required_rows > max_rows) {
        return false;
    }
    size_t value_target = 0;
    size_t row_target = 0;
    if (!moe_cache_dynamic_growth_target(
            node.wave_values.capacity(), required_values,
            value_limit, value_target) ||
        !moe_cache_dynamic_growth_target(
            node.wave_destinations.capacity(), required_rows,
            value_limit, row_target)) {
        return false;
    }
    if (row_target > SIZE_MAX / sizeof(float *) ||
        value_target > moe_cache_transaction_bytes_max / sizeof(float) ||
        row_target * sizeof(float *) > moe_cache_transaction_bytes_max -
            value_target * sizeof(float)) {
        // The geometric step would cross the combined output+destination cap.
        // Reserve the largest legal fixed-shape transaction once; subsequent
        // waves then cannot devolve into exact-size linear growth.
        row_target = max_rows;
        value_target = max_rows * n_out;
    }
    try {
        if (value_target != node.wave_values.capacity()) {
            // std::vector::reserve copies exactly the current private output.
            // Geometric targets make the sum of these copies linear in the
            // final transaction size; allocation never exceeds 512 MiB.
            const size_t copied =
                node.wave_values.size() * sizeof(node.wave_values[0]);
            node.wave_values.reserve(value_target);
            node.wave_copy_bytes += copied;
            node.wave_reallocations++;
        }
        if (row_target != node.wave_destinations.capacity()) {
            node.wave_destinations.reserve(row_target);
        }
    } catch (...) {
        return false;
    }
    return true;
}

static void moe_cache_dynamic_release_all_pins(moe_cache_node & node) {
    std::lock_guard<std::mutex> lock(node.session->mu);
    for (int index = 0; index < node.n_pins; index++) {
        const moe_cache_pin & pin = node.pins[index];
        if (pin.pool && pin.slot >= 0 && pin.slot < pin.pool->n_slots) {
            moe_cache_slot_unpin(*node.session, *pin.pool, pin.pool->slots[pin.slot]);
        }
    }
    node.n_pins = 0;
    node.dispatched = false;
    node.wave_dispatched_hits = 0;
}

static void moe_cache_dynamic_rollback_wave(
        moe_cache_node & node, size_t value_begin, size_t destination_begin) {
    node.wave_values.resize(value_begin);
    node.wave_destinations.resize(destination_begin);
    moe_cache_dynamic_release_all_pins(node);
}

static ggml_moe_provider_status moe_cache_managed_wave(
        void * opaque, int wtype, int64_t n_in, int64_t n_out,
        int n_hits, const int32_t * slot_indices,
        const float * const * act_rows, float * const * dst_rows) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (!node || !node->session->config.dynamic_exclusive || n_hits < 0 ||
        n_hits > moe_cache_node_rows_max || n_out <= 0 ||
        (n_hits > 0 && (!slot_indices || !act_rows || !dst_rows))) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    if (n_hits == 0) {
        return GGML_MOE_PROVIDER_READY;
    }
    if ((node->wave_n_out != 0 && node->wave_n_out != n_out) ||
        !moe_cache_dynamic_reserve_transaction(
            *node, (size_t)n_hits, (size_t)n_out)) {
        moe_cache_dynamic_release_all_pins(*node);
        return GGML_MOE_PROVIDER_ERROR;
    }
    node->wave_count++;
    if ((node->wave_count == 2 &&
         moe_cache_fail(*node->session, "dynamic-wave-2")) ||
        moe_cache_fail(*node->session, "dynamic-wave")) {
        moe_cache_dynamic_release_all_pins(*node);
        return GGML_MOE_PROVIDER_ERROR;
    }
    const size_t value_begin = node->wave_values.size();
    const size_t destination_begin = node->wave_destinations.size();
    const size_t value_count = (size_t)n_hits * n_out;
    float * temporary[moe_cache_node_rows_max];
    try {
        if (node->wave_count == 2 &&
            moe_cache_fail(*node->session, "dynamic-wave-values-alloc")) {
            throw std::bad_alloc();
        }
        node->wave_values.resize(value_begin + value_count);
    } catch (...) {
        moe_cache_dynamic_rollback_wave(*node, value_begin, destination_begin);
        return GGML_MOE_PROVIDER_ERROR;
    }
    for (int index = 0; index < n_hits; index++) {
        temporary[index] = node->wave_values.data() + value_begin +
            (size_t)index * n_out;
    }
    bool ok = moe_cache_managed_dispatch(
            opaque, wtype, n_in, n_out, n_hits,
            slot_indices, act_rows) == GGML_MOE_PROVIDER_READY;
    if (ok) {
        ok = moe_cache_managed_collect(
                opaque, n_hits, temporary, n_out) ==
            GGML_MOE_PROVIDER_READY;
    }
    {
        std::lock_guard<std::mutex> lock(node->session->mu);
        const int consumed = ok ? n_hits : node->n_pins;
        for (int index = 0; index < consumed; index++) {
            const moe_cache_pin & pin = node->pins[index];
            if (pin.pool && pin.slot >= 0 && pin.slot < pin.pool->n_slots) {
                moe_cache_slot_unpin(
                        *node->session, *pin.pool,
                        pin.pool->slots[pin.slot]);
            }
        }
        if (ok) {
            node->n_pins -= consumed;
            memmove(node->pins, node->pins + consumed,
                    (size_t)node->n_pins * sizeof(node->pins[0]));
            node->device->packed_waves++;
            node->device->packed_gpu_rows += n_hits;
            node->device->packed_gpu_rows_max = std::max<long long>(
                node->device->packed_gpu_rows_max, n_hits);
        } else {
            node->n_pins = 0;
        }
    }
    if (!ok) {
        moe_cache_dynamic_rollback_wave(*node, value_begin, destination_begin);
        return GGML_MOE_PROVIDER_ERROR;
    }
    try {
        if (node->wave_count == 2 &&
            moe_cache_fail(*node->session, "dynamic-wave-destinations-alloc")) {
            throw std::bad_alloc();
        }
        node->wave_destinations.insert(
                node->wave_destinations.end(), dst_rows, dst_rows + n_hits);
    } catch (...) {
        moe_cache_dynamic_rollback_wave(*node, value_begin, destination_begin);
        return GGML_MOE_PROVIDER_ERROR;
    }
    node->wave_n_out = n_out;
    return GGML_MOE_PROVIDER_READY;
}

static ggml_moe_provider_status moe_cache_managed_wave_commit(void * opaque) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (!node || !node->session->config.dynamic_exclusive ||
        node->wave_committed || node->wave_n_out < 0 ||
        node->wave_values.size() != node->wave_destinations.size() *
            (size_t)node->wave_n_out ||
        moe_cache_fail(*node->session, "dynamic-wave-commit")) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    for (size_t index = 0; index < node->wave_destinations.size(); index++) {
        if (!node->wave_destinations[index]) {
            return GGML_MOE_PROVIDER_ERROR;
        }
    }
    for (size_t index = 0; index < node->wave_destinations.size(); index++) {
        memcpy(node->wave_destinations[index],
                node->wave_values.data() + index * (size_t)node->wave_n_out,
                (size_t)node->wave_n_out * sizeof(float));
    }
    node->wave_committed = true;
    return GGML_MOE_PROVIDER_READY;
}

static void moe_cache_end(void * opaque) {
    std::unique_ptr<moe_cache_node> node((moe_cache_node *)opaque);
    if (!node) {
        return;
    }

    if (node->dispatched) {
        GGML_ASSERT(node->device);
        ggml_cuda_set_device(node->device->logical);
        moe_cache_cuda_ok(
                *node->device, cudaStreamSynchronize(node->device->compute_stream),
                "end synchronization", true);
        node->dispatched = false;
    }
    node->wave_dispatched_hits = 0;

    moe_cache_session & session = *node->session;
    const bool trim = node->device && node->device->dead.load();
    {
        std::lock_guard<std::mutex> lock(session.mu);
        if (node->managed_planned && node->device) {
            node->device->transaction_reallocations +=
                (long long)node->wave_reallocations;
            node->device->transaction_bytes +=
                node->wave_values.size() * sizeof(node->wave_values[0]);
            node->device->transaction_copy_bytes += node->wave_copy_bytes;
            if (node->managed_gpu_rows == 0) {
                node->device->managed_all_host_nodes++;
            } else if (node->managed_ram_rows == 0) {
                node->device->managed_all_gpu_nodes++;
            } else {
                node->device->managed_mixed_nodes++;
            }
        }
        for (int index = 0; index < node->n_pins; index++) {
            const moe_cache_pin & pin = node->pins[index];
            if (pin.pool && pin.slot >= 0 && pin.slot < pin.pool->n_slots) {
                moe_cache_slot & slot = pin.pool->slots[pin.slot];
                moe_cache_slot_unpin(session, *pin.pool, slot);
            }
        }
        for (const void * base : {node->host_base, node->host_base2}) {
            if (!base) {
                continue;
            }
            auto source = session.active_sources.find(base);
            if (source != session.active_sources.end() &&
                --source->second.references == 0) {
                session.active_sources.erase(source);
            }
        }
        session.active_nodes--;
        if (node->device) {
            (void)moe_cache_static_release_pending_locked(
                    session, *node->device, false);
        }
        session.idle_cv.notify_all();
    }
    if (trim && node->dispatch_lock.owns_lock()) {
        node->dispatch_lock.unlock();
        moe_cache_trim_session(session, node->device->physical);
    }
}

static thread_local ggml_moe_provider_status g_fused_begin_status =
    GGML_MOE_PROVIDER_NOT_APPLICABLE;

static void * moe_cache_fused_begin(
        const ggml_moe_cache_tensor_desc * up,
        const ggml_moe_cache_tensor_desc * gate,
        int glu_op, float up_min, float up_max,
        float gate_min, float gate_max,
        const int32_t * ids, int n_ids, int64_t n_tokens,
        const float * const * act_rows, uint64_t * hit_mask) {
    g_fused_begin_status = GGML_MOE_PROVIDER_NOT_APPLICABLE;
    if (hit_mask) {
        *hit_mask = 0;
    }
    if (g_session_suppressed > 0 || g_session_stack.empty() ||
        !up || !gate || !ids || !act_rows || !hit_mask ||
        !up->name || !gate->name || !up->data || !gate->data ||
        up->data == gate->data ||
        !moe_cache_tensor_name_supported(up->name) ||
        !moe_cache_tensor_name_supported(gate->name) ||
        glu_op != GGML_GLU_OP_SWIGLU ||
        std::isnan(up_min) || std::isnan(up_max) ||
        std::isnan(gate_min) || std::isnan(gate_max) ||
        up_min > up_max || gate_min > gate_max ||
        n_ids < 1 || n_ids > moe_cache_node_rows_max ||
        n_tokens < 1 || n_tokens > n_ids || n_ids % n_tokens != 0 ||
        up->expert_size != gate->expert_size ||
        up->n_in != gate->n_in || up->n_out != gate->n_out ||
        up->n_expert != gate->n_expert || up->type != gate->type ||
        up->n_in <= 0 || up->n_out <= 0 ||
        up->n_expert <= 0 ||
        up->type == GGML_TYPE_NVFP4 ||
        !moe_cache_type_supported((ggml_type)up->type)) {
        return nullptr;
    }
    for (int index = 0; index < n_ids; index++) {
        if (!act_rows[index]) {
            return nullptr;
        }
    }

    moe_cache_session * session = g_session_stack.back().active;
    if (!session || session->stopping || session->dormant) {
        g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
        return nullptr;
    }
    if (session->config.dynamic_exclusive) {
        return nullptr; // authoritative unfused coordinator supports waves
    }
    moe_cache_log_configuration(*session);
    if (up->expert_size < session->config.min_expert_bytes) {
        return nullptr;
    }
    if (n_tokens > session->config.max_batch) {
        bool expected = false;
        if (session->batch_bypass_announced.compare_exchange_strong(expected, true)) {
            MOE_CACHE_LOG("[moe-cache] bypassing %lld-token fused node above max-batch=%d; increase the limit only when decode or speculative batches benefit on this hardware\n",
                    (long long)n_tokens, session->config.max_batch);
        }
        return nullptr;
    }

    const size_t row_size = ggml_row_size((ggml_type)up->type, up->n_in);
    if (row_size == 0 || (uint64_t)up->n_out > SIZE_MAX / row_size ||
        up->expert_size != (size_t)up->n_out * row_size ||
        (uint64_t)up->n_expert > SIZE_MAX / up->expert_size) {
        return nullptr;
    }
    const size_t tensor_size = (size_t)up->n_expert * up->expert_size;

    int up_layer = -1;
    int gate_layer = -1;
    if (!moe_cache_layer_number(up->name, up_layer) ||
        !moe_cache_layer_number(gate->name, gate_layer) ||
        up_layer != gate_layer) {
        return nullptr;
    }

    std::unique_ptr<moe_cache_node> node(new (std::nothrow) moe_cache_node());
    if (!node) {
        g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
        return nullptr;
    }

    moe_cache_device * selected = nullptr;
    moe_cache_pool * pool = nullptr;
    int pool_index = -1;
    {
        std::lock_guard<std::mutex> lock(session->mu);
        if (session->stopping || session->dormant) {
            return nullptr;
        }

        auto route_for = [&](const void * tensor) {
            const auto tensor_route = session->tensor_devices.find(tensor);
            if (tensor_route != session->tensor_devices.end()) {
                return tensor_route->second;
            }
            const auto layer_route = session->layer_devices.find(up_layer);
            return layer_route != session->layer_devices.end()
                ? layer_route->second : -1;
        };
        const int up_device = route_for(up->data);
        const int gate_device = route_for(gate->data);
        if (up_device < 0 || up_device != gate_device) {
            return nullptr;
        }
        for (const auto & device_ptr : session->devices) {
            if (device_ptr->physical == up_device) {
                selected = device_ptr.get();
                break;
            }
        }
        if (!selected || selected->dead.load()) {
            return nullptr;
        }
        pool_index = moe_cache_find_pool(
                *selected, up->expert_size, up->type);
        if (pool_index < 0 || pool_index >= (int)selected->pools.size()) {
            return nullptr;
        }
        pool = selected->pools[pool_index].get();
        if (!pool || !pool->slab) {
            return nullptr;
        }

        auto acquire_source = [&](const void * base) {
            try {
                moe_cache_session::active_source & source =
                    session->active_sources[base];
                source.bytes = std::max(source.bytes, tensor_size);
                source.references++;
                return true;
            } catch (...) {
                return false;
            }
        };
        if (!acquire_source(up->data)) {
            g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
            return nullptr;
        }
        if (!acquire_source(gate->data)) {
            auto source = session->active_sources.find(up->data);
            if (source != session->active_sources.end() &&
                --source->second.references == 0) {
                session->active_sources.erase(source);
            }
            g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
            return nullptr;
        }
        session->active_nodes++;
    }

    auto release_active = [&] {
        std::lock_guard<std::mutex> lock(session->mu);
        for (const void * base : {up->data, gate->data}) {
            auto source = session->active_sources.find(base);
            if (source != session->active_sources.end() &&
                --source->second.references == 0) {
                session->active_sources.erase(source);
            }
        }
        session->active_nodes--;
        session->idle_cv.notify_all();
    };

    std::unique_lock<std::mutex> dispatch_lock;
    try {
        dispatch_lock = std::unique_lock<std::mutex>(
                selected->dispatch_mu, std::try_to_lock);
    } catch (...) {
        release_active();
        g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
        return nullptr;
    }
    if (!dispatch_lock.owns_lock() || selected->dead.load()) {
        release_active();
        if (selected->dead.load()) {
            g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
        }
        return nullptr;
    }

    node->session = session;
    node->device = selected;
    node->pool = pool;
    node->pool_index = pool_index;
    node->host_base = up->data;
    node->host_base2 = gate->data;
    node->expert_size = up->expert_size;
    node->n_in = up->n_in;
    node->n_out = up->n_out;
    node->n_expert = up->n_expert;
    node->n_tokens = n_tokens;
    node->wtype = up->type;
    node->dispatch_lock = std::move(dispatch_lock);
    node->planned = true;

    int32_t up_slots[moe_cache_node_rows_max];
    int32_t gate_slots[moe_cache_node_rows_max];
    int32_t resident_up[moe_cache_node_rows_max];
    int32_t resident_gate[moe_cache_node_rows_max];
    const float * hit_acts[moe_cache_node_rows_max];
    uint64_t mask = 0;
    int hits = 0;
    int inserts_left = session->config.inserts_per_plan;
    bool wake_worker = false;
    {
        std::unique_lock<std::mutex> lock(session->mu);
        if (!session->stopping && !selected->dead.load()) {
            for (int index = 0; index < n_ids; index++) {
                resident_up[index] = -1;
                resident_gate[index] = -1;
                const int32_t expert = ids[index];
                if (expert < 0 || expert >= up->n_expert) {
                    continue;
                }
                const auto up_found = pool->map.find({up->data, expert});
                const auto gate_found = pool->map.find({gate->data, expert});
                if (up_found != pool->map.end() &&
                    pool->slots[up_found->second].state == moe_cache_slot_state::valid) {
                    resident_up[index] = up_found->second;
                }
                if (gate_found != pool->map.end() &&
                    pool->slots[gate_found->second].state == moe_cache_slot_state::valid) {
                    resident_gate[index] = gate_found->second;
                }
                if (resident_up[index] >= 0 && resident_gate[index] >= 0) {
                    selected->pair_both++;
                } else if (resident_up[index] >= 0) {
                    selected->pair_up_only++;
                } else if (resident_gate[index] >= 0) {
                    selected->pair_gate_only++;
                } else {
                    selected->pair_neither++;
                }
            }

            for (int index = 0; index < n_ids; index++) {
                if (resident_up[index] < 0 || resident_gate[index] < 0) {
                    continue;
                }
                moe_cache_slot & up_slot = pool->slots[resident_up[index]];
                moe_cache_slot & gate_slot = pool->slots[resident_gate[index]];
                moe_cache_slot_pin(*pool, up_slot);
                moe_cache_slot_pin(*pool, gate_slot);
                moe_cache_lru_remove(*pool, resident_up[index]);
                moe_cache_lru_push_back(*pool, resident_up[index]);
                moe_cache_lru_remove(*pool, resident_gate[index]);
                moe_cache_lru_push_back(*pool, resident_gate[index]);
                node->pins[node->n_pins++] = {pool, resident_up[index]};
                node->pins[node->n_pins++] = {pool, resident_gate[index]};
                up_slots[hits] = resident_up[index];
                gate_slots[hits] = resident_gate[index];
                hit_acts[hits] = act_rows[index];
                mask |= UINT64_C(1) << index;
                selected->hits += 2;
                hits++;
            }

            for (int index = 0; index < n_ids && hits > 0; index++) {
                if (mask & (UINT64_C(1) << index)) {
                    continue;
                }
                const int32_t expert = ids[index];
                if (expert < 0 || expert >= up->n_expert) {
                    selected->misses += 2;
                    continue;
                }

                const int up_slot = moe_cache_lookup_or_queue_locked(
                        *session, *selected, *pool, pool_index,
                        up->data, expert, up->expert_size,
                        inserts_left, wake_worker);
                if (up_slot >= 0) {
                    moe_cache_slot & slot = pool->slots[up_slot];
                    moe_cache_slot_pin(*pool, slot);
                    moe_cache_lru_remove(*pool, up_slot);
                    moe_cache_lru_push_back(*pool, up_slot);
                    selected->hits++;
                } else {
                    selected->misses++;
                }

                const int gate_slot = moe_cache_lookup_or_queue_locked(
                        *session, *selected, *pool, pool_index,
                        gate->data, expert, gate->expert_size,
                        inserts_left, wake_worker);
                if (gate_slot >= 0) {
                    moe_cache_slot & slot = pool->slots[gate_slot];
                    moe_cache_slot_pin(*pool, slot);
                    moe_cache_lru_remove(*pool, gate_slot);
                    moe_cache_lru_push_back(*pool, gate_slot);
                    selected->hits++;
                } else {
                    selected->misses++;
                }

                if (up_slot >= 0) {
                    moe_cache_slot_unpin(*session, *pool, pool->slots[up_slot]);
                }
                if (gate_slot >= 0) {
                    moe_cache_slot_unpin(*session, *pool, pool->slots[gate_slot]);
                }
            }
            if (hits > 0) {
                selected->nodes++;
                selected->fused_attempts++;
            }
        }
    }
    if (wake_worker) {
        session->cv.notify_all();
    }

    if (hits == 0) {
        moe_cache_end(node.release());
        return nullptr;
    }
    if (!moe_cache_dispatch_internal(
            node.get(), up->type, up->n_in, up->n_out, hits,
            up_slots, hit_acts, pool, gate_slots, glu_op,
            up_min, up_max, gate_min, gate_max)) {
        moe_cache_end(node.release());
        g_fused_begin_status = GGML_MOE_PROVIDER_ERROR;
        return nullptr;
    }

    {
        std::lock_guard<std::mutex> lock(session->mu);
        selected->fused_rows += hits;
        selected->fused_candidates += n_ids;
        selected->fused_nodes++;
    }

    *hit_mask = mask;
    g_fused_begin_status = GGML_MOE_PROVIDER_READY;
    return node.release();
}

static ggml_moe_provider_status moe_cache_managed_fused_begin(
        const ggml_moe_cache_tensor_desc * up,
        const ggml_moe_cache_tensor_desc * gate,
        int glu_op, float up_min, float up_max,
        float gate_min, float gate_max,
        const int32_t * ids, int n_rows, int64_t n_tokens,
        const float * const * act_rows, uint64_t * hit_mask,
        void ** result) {
    if (!result || !hit_mask) {
        return GGML_MOE_PROVIDER_ERROR;
    }
    *result = nullptr;
    if (g_session_suppressed == 0 && !g_session_stack.empty()) {
        moe_cache_session * session = g_session_stack.back().active;
        if (session && moe_cache_fail(*session, "fused-dispatch")) {
            std::lock_guard<std::mutex> lock(session->mu);
            if (!session->devices.empty()) {
                session->devices.front()->dispatch_failures++;
            }
            return GGML_MOE_PROVIDER_ERROR;
        }
    }
    *result = moe_cache_fused_begin(
            up, gate, glu_op, up_min, up_max, gate_min, gate_max,
            ids, n_rows, n_tokens, act_rows, hit_mask);
    return *result ? GGML_MOE_PROVIDER_READY : g_fused_begin_status;
}

static void moe_cache_invalidate_session(
        moe_cache_session & session, const void * base, size_t size) {
    std::unique_lock<std::mutex> lock(session.mu);
    session.tensor_devices.erase(base);
    for (auto & device_ptr : session.devices) {
        moe_cache_cancel_queue_locked(*device_ptr, base, size, false);
        device_ptr->dynamic_queue.clear();
        device_ptr->dynamic_queued.clear();
        device_ptr->dynamic_prefill_queued.clear();
        device_ptr->dynamic_prefill_rejected.clear();
        device_ptr->dynamic_queued_bytes = 0;
    }
    session.cv.notify_all();

    session.idle_cv.wait(lock, [&] {
        for (const auto & active : session.active_sources) {
            if (active.second.references > 0 &&
                moe_cache_ranges_overlap(active.first, active.second.bytes, base, size)) {
                return false;
            }
        }
        for (const auto & device_ptr : session.devices) {
            if (device_ptr->dynamic_exchange_inflight) {
                return false;
            }
            if (device_ptr->inflight &&
                moe_cache_ranges_overlap(
                    device_ptr->inflight_source, device_ptr->inflight_bytes, base, size)) {
                return false;
            }
        }
        return true;
    });

    for (auto & device_ptr : session.devices) {
        if (!moe_cache_static_restore_all(*device_ptr, base, size)) {
            GGML_ABORT("static-exclusive invalidation restore failed; device authority preserved");
        }
        moe_cache_cancel_queue_locked(*device_ptr, base, size, false);
        moe_cache_device & device = *device_ptr;
        if (session.config.dynamic_exclusive) {
            for (moe_cache_dynamic_slot & logical : device.dynamic_slots) {
                if (logical.state != moe_cache_dynamic_slot_state::resident) {
                    continue;
                }
                auto spec = device.dynamic_specs.find(logical.key);
                bool overlaps = false;
                if (spec != device.dynamic_specs.end()) {
                    for (int role = 0; role < 3; role++) {
                        overlaps |= moe_cache_ranges_overlap(
                                spec->second.host[role], spec->second.bytes[role],
                                base, size);
                    }
                }
                if (!overlaps) {
                    continue;
                }
                device.dynamic_map.erase(logical.key);
                for (int role = 0; role < 3; role++) {
                    moe_cache_slot_reset(
                            *device.pools[logical.pool[role]],
                            logical.slot[role], false);
                }
                logical.key = {};
                logical.state = moe_cache_dynamic_slot_state::free;
                logical.generation++;
            }
        }
        for (auto & pool_ptr : device.pools) {
            moe_cache_pool & pool = *pool_ptr;
            for (int index = 0; index < pool.n_slots; index++) {
                moe_cache_slot & slot = pool.slots[index];
                const void * source = slot.key.expert >= 0
                    ? (const char *)slot.key.tensor +
                        (size_t)slot.key.expert * pool.expert_size
                    : nullptr;
                if (slot.state != moe_cache_slot_state::free &&
                    moe_cache_ranges_overlap(source, pool.expert_size, base, size)) {
                    moe_cache_slot_reset(pool, index, true);
                }
            }
        }
        for (auto it = device.seen_tensors.begin(); it != device.seen_tensors.end();) {
            if (moe_cache_ranges_overlap(it->first, it->second.bytes, base, size)) {
                session.tensor_devices.erase(it->first);
                for (moe_cache_shape & shape : device.shapes) {
                    if (shape.expert_size == it->second.expert_size &&
                        shape.wtype == it->second.wtype) {
                        const uint64_t entries = (uint64_t)it->second.n_expert;
                        shape.n_entries = entries <= shape.n_entries
                            ? shape.n_entries - entries : 0;
                        shape.n_tensors = std::max<int64_t>(shape.n_tensors - 1, 0);
                        if (shape.pool >= 0 && shape.pool < (int)device.pools.size()) {
                            device.pools[shape.pool]->covers_all_entries =
                                (uint64_t)device.pools[shape.pool]->n_slots >= shape.n_entries;
                        }
                        if (shape.n_tensors == 0 && shape.pool < 0) {
                            shape.finished = false;
                        }
                        break;
                    }
                }
                it = device.seen_tensors.erase(it);
                device.visits_since_new_tensor = 0;
            } else {
                ++it;
            }
        }
        for (auto it = device.demand_count.begin(); it != device.demand_count.end();) {
            const void * source = it->first.expert >= 0
                ? (const char *)it->first.tensor +
                    (size_t)it->first.expert * it->second.expert_size
                : nullptr;
            if (moe_cache_ranges_overlap(
                    source, it->second.expert_size, base, size)) {
                it = device.demand_count.erase(it);
            } else {
                ++it;
            }
        }
    }
}

static void moe_cache_cleanup_model_session(
        moe_cache_session & session,
        uint64_t model_serial,
        const ggml_moe_expert_inventory_range * ranges,
        size_t range_count) {
    for (size_t index = 0; index < range_count; index++) {
        if (ranges[index].data && ranges[index].bytes > 0) {
            moe_cache_invalidate_session(
                    session, ranges[index].data, ranges[index].bytes);
        }
    }

    std::unique_lock<std::mutex> lock(session.mu);
    session.idle_cv.wait(lock, [&] {
        for (const auto & device_ptr : session.devices) {
            if (device_ptr->inflight &&
                device_ptr->inflight_model_serial == model_serial) {
                return false;
            }
        }
        return true;
    });
    const bool removed_active_dynamic = session.config.dynamic_exclusive &&
        std::any_of(session.devices.begin(), session.devices.end(),
            [model_serial](const std::unique_ptr<moe_cache_device> & device) {
                return device->dynamic_model_serial == model_serial;
            });
    for (auto & device_ptr : session.devices) {
        moe_cache_device & device = *device_ptr;
        for (auto & pool_ptr : device.pools) {
            moe_cache_pool & pool = *pool_ptr;
            for (int slot_index = 0; slot_index < pool.n_slots; slot_index++) {
                moe_cache_slot & slot = pool.slots[slot_index];
                if (slot.state != moe_cache_slot_state::free &&
                    slot.shadow_managed &&
                    slot.shadow_bundle.owner == model_serial) {
                    moe_cache_slot_reset(pool, slot_index, true);
                }
            }
        }
        if (!device.shadow || !device.shadow->store) {
            continue;
        }
        bool removed = false;
        for (auto it = device.shadow->bundles.begin();
             it != device.shadow->bundles.end();) {
            if (it->first.owner != model_serial) {
                ++it;
                continue;
            }
            const ggml_moe_expert_store_status status =
                ggml_moe_expert_store_unregister(
                    device.shadow->store, it->first);
            if (status != GGML_MOE_EXPERT_STORE_OK) {
                // Shadow metadata can always be discarded; host remains
                // authoritative. Disable rather than retain stale authority.
                moe_cache_shadow_disable(
                    *device.pools.front(), "model cleanup", status);
                break;
            }
            it = device.shadow->bundles.erase(it);
            removed = true;
        }
        if (removed && device.shadow->store) {
            device.shadow->model_cleanups++;
        }
        if (session.config.dynamic_exclusive &&
            device.dynamic_model_serial == model_serial) {
            // Invalidation restored every only-copy bundle first. Return each
            // topology-reserved physical slot exactly once, then erase this
            // device's private specs/tracker routing so a later model cannot
            // inherit stale cross-device authority.
            for (const moe_cache_dynamic_slot & logical : device.dynamic_slots) {
                for (int role = 0; role < 3; role++) {
                    if (logical.pool[role] < 0 || logical.slot[role] < 0) {
                        continue;
                    }
                    moe_cache_pool & pool =
                        *device.pools[(size_t)logical.pool[role]];
                    if (pool.slots[(size_t)logical.slot[role]].state !=
                            moe_cache_slot_state::free) {
                        session.static_capacity_failed.store(true);
                        continue;
                    }
                    pool.free_slots.push_back(logical.slot[role]);
                }
            }
            device.dynamic_slots.clear();
            device.dynamic_map.clear();
            device.dynamic_specs.clear();
            device.dynamic_queue.clear();
            device.dynamic_queued.clear();
            device.dynamic_prefill_queued.clear();
            device.dynamic_prefill_rejected.clear();
            device.dynamic_queued_bytes = 0;
            device.dynamic_capacity_bytes = 0;
            device.dynamic_model_serial = 0;
            device.dynamic_topology_ready = false;
        }
    }
    if (session.config.dynamic_exclusive) {
        if (removed_active_dynamic) {
            session.layer_devices.clear();
            session.tensor_devices.clear();
            session.dynamic_assignments_frozen = false;
        }
    }
}

static void moe_cache_inventory_unregister(
        uint64_t model_serial,
        const ggml_moe_expert_inventory_range * ranges,
        size_t range_count,
        void *) {
    if (model_serial == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        g_static_models.erase(model_serial);
        g_dynamic_models.erase(model_serial);
    }
    if (g_session_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> registry_lock(g_registry_mu);
    for (moe_cache_session * session : g_sessions) {
        moe_cache_cleanup_model_session(
                *session, model_serial, ranges, range_count);
    }
}

static void moe_cache_invalidate(const void * base, size_t size) {
    if (!base || size == 0 ||
        g_session_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> registry_lock(g_registry_mu);
    for (moe_cache_session * session : g_sessions) {
        moe_cache_invalidate_session(*session, base, size);
    }
}

static size_t moe_cache_trim_session(
        moe_cache_session & session, int physical_device) {
    if (session.config.static_exclusive || session.config.dynamic_exclusive) {
        MOE_CACHE_LOG("[moe-cache] exclusive trim rejected\n");
        return 0;
    }
    moe_cache_device * selected = nullptr;
    for (auto & device_ptr : session.devices) {
        if (device_ptr->physical == physical_device) {
            selected = device_ptr.get();
            break;
        }
    }
    if (!selected) {
        return 0;
    }

    std::unique_lock<std::mutex> dispatch_lock(selected->dispatch_mu);
    std::unique_lock<std::mutex> lock(session.mu);
    selected->dead.store(true);
    moe_cache_cancel_queue_locked(*selected, nullptr, 0, true);
    session.cv.notify_all();
    session.idle_cv.wait(lock, [&] {
        return !selected->inflight;
    });

    size_t freed = 0;
    for (const auto & pool_ptr : selected->pools) {
        if (pool_ptr->slab) {
            freed += (size_t)pool_ptr->n_slots * pool_ptr->expert_size;
        }
    }
    freed += selected->d_out_cap + selected->d_input_cap +
             selected->act_q8_cap;
    lock.unlock();
    moe_cache_free_device(*selected);
    moe_cache_budget_unregister(*selected);

    if (freed > 0) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d trimmed %zu MiB after a cache failure or allocator pressure\n",
                physical_device, freed >> 20);
    }
    return freed;
}

extern "C" int ggml_moe_cache_test_static_authorize_model(
        const void * tensor_data) {
    struct ggml_moe_expert_inventory_lookup inventory = {};
    if (ggml_moe_expert_inventory_lookup(tensor_data, 0, &inventory) !=
            GGML_MOE_EXPERT_STORE_OK ||
        inventory.arch != GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE) {
        return 0;
    }
    std::vector<moe_cache_dynamic_bundle_spec> specs;
    try {
        for (int32_t expert = 0; expert < inventory.n_expert; expert++) {
            struct ggml_moe_expert_inventory_lookup item = {};
            if (ggml_moe_expert_inventory_lookup(
                    tensor_data, expert, &item) !=
                    GGML_MOE_EXPERT_STORE_OK) {
                return 0;
            }
            moe_cache_dynamic_bundle_spec spec;
            spec.key = item.key;
            for (int role = 0; role < 3; role++) {
                spec.tensor[role] = item.part_data[role];
                spec.host[role] = (const char *)item.part_data[role] +
                    (size_t)expert * item.part_bytes[role];
                spec.bytes[role] = item.part_bytes[role];
                spec.type[role] = item.part_types[role];
            }
            specs.push_back(spec);
        }
    } catch (...) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        g_static_models.insert(inventory.model_serial);
        g_dynamic_models[inventory.model_serial] = std::move(specs);
    }
    moe_cache_update_inventory_callback();
    return 1;
}

extern "C" size_t ggml_moe_cache_test_validated_model_count(void) {
    std::lock_guard<std::mutex> lock(g_static_models_mu);
    return g_dynamic_models.size();
}

extern "C" int ggml_moe_cache_test_dynamic_decode_tokens(void) {
    return moe_cache_read_config().dynamic_decode_tokens;
}

extern "C" int ggml_moe_cache_test_dynamic_packed_waves(void) {
    ggml_cuda_set_device(0);
    const int64_t n_in = 32;
    const int64_t n_out = 4;
    const int n_slots = 2;
    const size_t expert_size = ggml_row_size(GGML_TYPE_Q8_0, n_in) * n_out;
    std::vector<float> source_weights((size_t)n_slots * n_in * n_out, 0.0f);
    for (int slot = 0; slot < n_slots; slot++) {
        for (int index = 0; index < n_out; index++) {
            source_weights[(size_t)slot * n_in * n_out + index * n_in + index] = (float)(slot + 1);
        }
    }
    std::vector<uint8_t> weights((size_t)n_slots * expert_size);
    if (ggml_quantize_chunk(GGML_TYPE_Q8_0, source_weights.data(), weights.data(),
            0, n_slots * n_out, n_in, nullptr) != weights.size()) {
        return 0;
    }

    auto run = [&](std::initializer_list<int> chunks, int expected_high_water, int failure_mode) {
        moe_cache_session session;
        session.config.dynamic_exclusive = true;
        session.config.fail_stage = failure_mode == 1 ? "dynamic-wave-2" :
            failure_mode == 2 ? "dynamic-wave-values-alloc" :
            failure_mode == 3 ? "dynamic-wave-destinations-alloc" : "";
        moe_cache_device device(0, 0);
        device.budget_limit = 1 << 20;
        moe_cache_pool pool;
        pool.wtype = GGML_TYPE_Q8_0;
        pool.expert_size = expert_size;
        pool.n_slots = n_slots;
        pool.slots.resize(n_slots);
        if (cudaMalloc((void **)&pool.slab, weights.size()) != cudaSuccess ||
            cudaMemcpy(pool.slab, weights.data(), weights.size(),
                cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        for (int slot = 0; slot < n_slots; slot++) {
            pool.slots[slot].state = moe_cache_slot_state::valid;
        }
        std::unique_ptr<moe_cache_node> node_owner(new (std::nothrow) moe_cache_node());
        if (!node_owner) {
            cudaFree(pool.slab);
            return false;
        }
        moe_cache_node & node = *node_owner;
        node.session = &session;
        node.device = &device;
        node.pool = &pool;
        node.wtype = GGML_TYPE_Q8_0;
        node.n_in = n_in;
        node.n_out = n_out;
        node.n_expert = n_slots;
        node.expert_size = expert_size;
        node.planned = true;

        int total = 0;
        for (int hits : chunks) {
            total += hits;
        }
        std::vector<std::array<float, 32>> acts(total);
        std::vector<std::array<float, 4>> outputs(total);
        std::vector<int32_t> pending_slots;
        std::vector<const float *> pending_acts;
        std::vector<float *> pending_outputs;
        int row = 0;
        bool ok = true;
        for (int hits : chunks) {
            for (int index = 0; index < hits; index++, row++) {
                const bool duplicate_seam = total == 127 && row == 64;
                const int slot = duplicate_seam ? 1 : row & 1;
                for (int value = 0; value < 32; value++) {
                    acts[row][value] = (float)(row * 32 + value + 1);
                }
                outputs[row].fill(-12345.0f);
                moe_cache_slot_pin(pool, pool.slots[slot]);
                node.pins[node.n_pins++] = {&pool, slot};
                device.pin_high_water = std::max<long long>(device.pin_high_water, node.n_pins);
                pending_slots.push_back(slot);
                if (duplicate_seam) {
                    acts[row] = acts[row - 1];
                }
                pending_acts.push_back(duplicate_seam ? acts[row - 1].data() : acts[row].data());
                pending_outputs.push_back(outputs[row].data());
            }
            while (ok && pending_slots.size() >= (size_t)moe_cache_node_rows_max) {
                ok = moe_cache_managed_wave(&node, GGML_TYPE_Q8_0, n_in, n_out,
                    moe_cache_node_rows_max, pending_slots.data(), pending_acts.data(),
                    pending_outputs.data()) == GGML_MOE_PROVIDER_READY;
                if (ok) {
                    pending_slots.erase(pending_slots.begin(), pending_slots.begin() + moe_cache_node_rows_max);
                    pending_acts.erase(pending_acts.begin(), pending_acts.begin() + moe_cache_node_rows_max);
                    pending_outputs.erase(pending_outputs.begin(), pending_outputs.begin() + moe_cache_node_rows_max);
                }
            }
        }
        if (ok && !pending_slots.empty()) {
            ok = moe_cache_managed_wave(&node, GGML_TYPE_Q8_0, n_in, n_out,
                (int)pending_slots.size(), pending_slots.data(), pending_acts.data(),
                pending_outputs.data()) == GGML_MOE_PROVIDER_READY;
        }
        if (failure_mode != 0) {
            ok = !ok && node.n_pins == 0 && node.wave_dispatched_hits == 0 &&
                node.wave_values.size() == (size_t)moe_cache_node_rows_max * n_out &&
                node.wave_destinations.size() == (size_t)moe_cache_node_rows_max;
            for (const auto & output : outputs) {
                ok &= std::all_of(output.begin(), output.end(), [](float value) {
                    return value == -12345.0f;
                });
            }
        } else {
            ok &= moe_cache_managed_wave_commit(&node) == GGML_MOE_PROVIDER_READY;
            ok &= node.n_pins == 0 && node.wave_dispatched_hits == 0 &&
                device.packed_gpu_rows_max == moe_cache_node_rows_max &&
                node.wave_destinations.size() == (size_t)total;
            for (int index = 0; index < total; index++) {
                const float scale = (float)((total == 127 && index == 64) ? 2 : (index & 1) + 1);
                for (int value = 0; value < 4; value++) {
                    const float expected = acts[index][value] * scale;
                    ok &= fabsf(outputs[index][value] - expected) <=
                        1e-2f * std::max(1.0f, fabsf(expected));
                }
            }
        }
        ok &= device.pin_high_water == expected_high_water;
        for (const moe_cache_slot & slot : pool.slots) {
            ok &= slot.readers == 0;
        }
        if (!ok) {
            fprintf(stderr, "packed-wave probe failed total=%d failure-mode=%d pins=%d waves=%lld max=%lld values=%zu destinations=%zu marker=%d\n",
                total, failure_mode, node.n_pins, device.packed_waves,
                device.packed_gpu_rows_max, node.wave_values.size(),
                node.wave_destinations.size(), node.wave_dispatched_hits);
        }
        session.active_nodes = 1;
        moe_cache_end(node_owner.release());
        ok &= session.active_nodes == 0;
        moe_cache_free_device(device);
        cudaFree(pool.slab);
        pool.slab = nullptr;
        return ok;
    };

    return run({40, 40}, 80, 0) && run({63, 2}, 65, 0) &&
        run({30, 40, 30}, 70, 0) && run({63, 64}, 127, 0) &&
        run({40, 40}, 80, 1) && run({40, 40}, 80, 2) &&
        run({40, 40}, 80, 3);
}

extern "C" int ggml_moe_cache_test_dynamic_wave_cap(void) {
    const size_t values = moe_cache_transaction_bytes_max / sizeof(float);
    bool ok = moe_cache_dynamic_wave_fits(0, 1, values) &&
        moe_cache_dynamic_wave_fits(values - 1, 1, 1) &&
        !moe_cache_dynamic_wave_fits(values, 1, 1) &&
        !moe_cache_dynamic_wave_fits(0, SIZE_MAX, 2) &&
        !moe_cache_dynamic_wave_fits(0, 1, 0);
    // Deterministically model 4096 one-value sparse waves. Each growth copies
    // the old private size once; doubling therefore keeps cumulative copies
    // below the final output size instead of quadratic in the wave count.
    size_t capacity = 0;
    size_t size = 0;
    size_t copies = 0;
    size_t reallocations = 0;
    for (size_t index = 0; ok && index < 4096; index++) {
        size_t target = 0;
        ok &= moe_cache_dynamic_growth_target(
            capacity, size + 1, values, target);
        if (target != capacity) {
            copies += size;
            reallocations++;
            capacity = target;
        }
        size++;
    }
    return ok && reallocations <= 13 && copies < size &&
        capacity <= values;
}

extern "C" int ggml_moe_cache_test_dynamic_prefill_phase_policy(void) {
    moe_cache_session session;
    moe_cache_device device(0, 0);
    device.shadow.reset(new (std::nothrow) moe_cache_shadow_tracker());
    std::unique_ptr<moe_cache_pool> pool(new (std::nothrow) moe_cache_pool());
    if (!device.shadow || !pool) {
        return 0;
    }
    pool->wtype = GGML_TYPE_Q4_K;
    pool->n_slots = 2;
    pool->shadow = device.shadow.get();
    pool->slots.resize(2);
    device.pools.push_back(std::move(pool));

    const ggml_moe_expert_key resident_key = {UINT64_C(0x993), 0};
    moe_cache_dynamic_slot resident;
    resident.state = moe_cache_dynamic_slot_state::resident;
    resident.key = resident_key;
    resident.last_use = 1;
    moe_cache_dynamic_slot free_slot;
    free_slot.state = moe_cache_dynamic_slot_state::free;
    for (int role = 0; role < 3; role++) {
        resident.pool[role] = 0;
        resident.slot[role] = 0;
        free_slot.pool[role] = 0;
        free_slot.slot[role] = 1;
    }
    device.dynamic_slots.push_back(resident);
    device.dynamic_slots.push_back(free_slot);
    moe_cache_dynamic_bundle_spec resident_spec;
    resident_spec.key = resident_key;
    resident_spec.type[2] = GGML_TYPE_Q4_K;
    device.dynamic_specs.emplace(resident_key, resident_spec);
    moe_cache_shadow_bundle resident_bundle;
    resident_bundle.host_released = true;
    device.shadow->bundles.emplace(resident_key, std::move(resident_bundle));
    device.pools[0]->slots[0].state = moe_cache_slot_state::valid;

    moe_cache_dynamic_bundle_spec candidate;
    candidate.key = {UINT64_C(0x993), 1};
    candidate.type[2] = GGML_TYPE_Q4_K;
    session.config.dynamic_decode_tokens = 6;
    bool ok = !moe_cache_dynamic_prefill(session, 6) &&
        moe_cache_dynamic_prefill(session, 7);
    std::lock_guard<std::mutex> lock(session.mu);
    ok &= moe_cache_dynamic_select_slot_locked(
        session, device, candidate, false) == 1; // free admission
    device.dynamic_slots[1].state = moe_cache_dynamic_slot_state::resident;
    device.dynamic_slots[1].key = {UINT64_C(0x993), 2};
    device.dynamic_slots[1].last_use = 2;
    moe_cache_dynamic_bundle_spec second_spec;
    second_spec.key = device.dynamic_slots[1].key;
    second_spec.type[2] = GGML_TYPE_Q4_K;
    device.dynamic_specs.emplace(second_spec.key, second_spec);
    moe_cache_shadow_bundle second_bundle;
    second_bundle.host_released = true;
    device.shadow->bundles.emplace(second_spec.key, std::move(second_bundle));
    device.pools[0]->slots[1].state = moe_cache_slot_state::valid;
    ok &= moe_cache_dynamic_select_slot_locked(session, device, candidate,
        !moe_cache_dynamic_prefill(session, 7)) == -1; // full prefill: no victim
    const int decode_victim = moe_cache_dynamic_select_slot_locked(
        session, device, candidate,
        !moe_cache_dynamic_prefill(session, 6));
    ok &= decode_victim == 0 && device.prefill_exchanges == 0;
    return ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_dynamic_device_isolation(void) {
    moe_cache_session session;
    session.config.dynamic_exclusive = true;
    session.config.queue_max = 8;
    session.layer_devices.emplace(0, 0);
    session.layer_devices.emplace(1, 1);

    constexpr uint64_t serial = UINT64_C(0x5eed);
    int tensor_handles[6] = {};
    char host_bytes[6][4096] = {};
    std::vector<moe_cache_dynamic_bundle_spec> specs;
    for (int layer = 0; layer < 2; layer++) {
        moe_cache_dynamic_bundle_spec spec;
        spec.key = {serial, (int64_t)((uint64_t)layer << 32)};
        for (int role = 0; role < 3; role++) {
            const int index = layer * 3 + role;
            spec.tensor[role] = &tensor_handles[index];
            spec.host[role] = host_bytes[index];
            spec.bytes[role] = sizeof(host_bytes[index]);
            spec.type[role] = GGML_TYPE_MXFP4;
        }
        specs.push_back(spec);
    }
    {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        g_dynamic_models[serial] = specs;
    }

    bool ok = true;
    for (int physical = 0; physical < 2; physical++) {
        auto device = std::unique_ptr<moe_cache_device>(
                new (std::nothrow) moe_cache_device(physical, physical));
        if (!device) {
            ok = false;
            break;
        }
        device->dynamic_model_serial = serial;
        auto pool = std::unique_ptr<moe_cache_pool>(
                new (std::nothrow) moe_cache_pool());
        if (!pool) {
            ok = false;
            break;
        }
        pool->expert_size = sizeof(host_bytes[0]);
        pool->wtype = GGML_TYPE_MXFP4;
        pool->n_slots = 6;
        pool->slots.resize(6);
        for (int slot = 5; slot >= 0; slot--) {
            pool->free_slots.push_back(slot);
        }
        device->pools.push_back(std::move(pool));
        session.devices.push_back(std::move(device));
    }
    if (ok) {
        ok &= moe_cache_dynamic_build_topology_locked(
                session, *session.devices[0]);
        ok &= moe_cache_dynamic_build_topology_locked(
                session, *session.devices[1]);
        const ggml_moe_expert_key first = specs[0].key;
        const ggml_moe_expert_key second = specs[1].key;
        ok &= session.devices[0]->dynamic_specs.size() == 1;
        ok &= session.devices[1]->dynamic_specs.size() == 1;
        ok &= session.devices[0]->dynamic_specs.count(first) == 1;
        ok &= session.devices[0]->dynamic_specs.count(second) == 0;
        ok &= session.devices[1]->dynamic_specs.count(first) == 0;
        ok &= session.devices[1]->dynamic_specs.count(second) == 1;
        ok &= session.devices[0]->dynamic_slots.size() == 1;
        ok &= session.devices[1]->dynamic_slots.size() == 1;
        ok &= session.devices[0]->dynamic_capacity_bytes == 3 * sizeof(host_bytes[0]);
        ok &= session.devices[1]->dynamic_capacity_bytes == 3 * sizeof(host_bytes[0]);
        ok &= session.dynamic_assignments_frozen;
    }
    {
        std::lock_guard<std::mutex> lock(g_static_models_mu);
        g_dynamic_models.erase(serial);
    }
    return ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_dynamic_contention_guard(void) {
#if !defined(__linux__)
    return 0;
#else
    const long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) {
        return 0;
    }
    const size_t page = (size_t)page_value;
    void * mapping = mmap(nullptr, page, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        return 0;
    }
    memset(mapping, 0x5a, page);
    bool ok = madvise(mapping, page, MADV_DONTNEED) == 0;
    unsigned char resident = 1;
    ok &= mincore(mapping, page, &resident) == 0 && (resident & 1) == 0;

    moe_cache_session session;
    session.config.dynamic_exclusive = true;
    moe_cache_device device(0, 0);
    std::mutex test_mu;
    std::condition_variable test_cv;
    bool entered = false;
    bool finished = false;
    bool serialized = false;
    bool host_fallback = false;
    std::unique_lock<std::mutex> owner(device.dispatch_mu);
    std::thread contender([&] {
        {
            std::lock_guard<std::mutex> lock(test_mu);
            entered = true;
            test_cv.notify_all();
        }
        std::unique_lock<std::mutex> dispatch =
            moe_cache_acquire_dispatch(session, device);
        if (!dispatch.owns_lock()) {
            host_fallback = true;
            volatile unsigned char value = *(unsigned char *)mapping;
            (void)value;
        } else {
            serialized = true;
        }
        {
            std::lock_guard<std::mutex> lock(test_mu);
            finished = true;
            test_cv.notify_all();
        }
    });
    {
        std::unique_lock<std::mutex> lock(test_mu);
        ok &= test_cv.wait_for(lock, std::chrono::seconds(1), [&] {
            return entered;
        });
        // With the reviewer schedule established (owner holds dispatch_mu), a
        // try-lock implementation finishes through host fallback. The fixed
        // dynamic path remains blocked and cannot fault the decommitted page.
        ok &= !test_cv.wait_for(lock, std::chrono::milliseconds(100), [&] {
            return finished;
        });
    }
    resident = 1;
    ok &= mincore(mapping, page, &resident) == 0 && (resident & 1) == 0;
    owner.unlock();
    contender.join();
    ok &= finished && serialized && !host_fallback;
    munmap(mapping, page);
    return ok ? 1 : 0;
#endif
}

extern "C" int ggml_moe_cache_test_dynamic_worker_fairness(void) {
    moe_cache_session session;
    session.config.dynamic_exclusive = true;
    moe_cache_device device(0, 0);
    device.dynamic_queue.push_back({UINT64_C(0xfeed), 1});

    std::mutex test_mu;
    std::condition_variable test_cv;
    bool release_planner = false;
    std::atomic<bool> planner_acquired{false};
    std::atomic<bool> worker_at_gate{false};
    std::atomic<bool> worker_passed_gate{false};
    std::atomic<bool> worker_acquired{false};

    std::unique_lock<std::mutex> owner(device.dispatch_mu);
    std::thread planner([&] {
        std::unique_lock<std::mutex> dispatch =
            moe_cache_acquire_dispatch(session, device);
        planner_acquired.store(true, std::memory_order_release);
        test_cv.notify_all();
        std::unique_lock<std::mutex> lock(test_mu);
        test_cv.wait(lock, [&] { return release_planner; });
    });
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(1);
    while (device.dispatch_waiters.load(std::memory_order_acquire) != 1 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    bool ok = device.dispatch_waiters.load(std::memory_order_acquire) == 1;

    std::thread worker([&] {
        {
            std::lock_guard<std::mutex> lock(session.mu);
            if (!device.dynamic_queue.empty()) {
                device.dynamic_queue.pop_front();
            }
        }
        worker_at_gate.store(true, std::memory_order_release);
        test_cv.notify_all();
        moe_cache_dynamic_yield_to_dispatch_waiter(session, device);
        worker_passed_gate.store(true, std::memory_order_release);
        test_cv.notify_all();
        std::unique_lock<std::mutex> dispatch(device.dispatch_mu);
        worker_acquired.store(true, std::memory_order_release);
        test_cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lock(test_mu);
        ok &= test_cv.wait_for(lock, std::chrono::seconds(1), [&] {
            return worker_at_gate.load(std::memory_order_acquire);
        });
        // This is the causal assertion: while the owner holds dispatch_mu and
        // a planner has published waiter intent, a queue-draining worker must
        // not pass the production yield gate. Removing that gate makes this
        // predicate become true before the owner is released.
        ok &= !test_cv.wait_for(lock, std::chrono::milliseconds(100), [&] {
            return worker_passed_gate.load(std::memory_order_acquire);
        });
    }
    owner.unlock();
    {
        std::unique_lock<std::mutex> lock(test_mu);
        ok &= test_cv.wait_for(lock, std::chrono::seconds(1), [&] {
            return planner_acquired.load(std::memory_order_acquire);
        });
        ok &= !worker_acquired.load(std::memory_order_acquire);
        release_planner = true;
        test_cv.notify_all();
    }
    planner.join();
    worker.join();
    ok &= worker_passed_gate.load(std::memory_order_acquire) &&
        worker_acquired.load(std::memory_order_acquire) &&
        device.dynamic_queue.empty();
    return ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_dynamic_unregister_isolation(void) {
#if !defined(__linux__)
    return 0;
#else
    const long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) {
        return 0;
    }
    const size_t page = (size_t)page_value;
    void * target_pages = mmap(nullptr, page, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (target_pages == MAP_FAILED) {
        return 0;
    }
    memset(target_pages, 0x6d, page);
    bool ok = madvise(target_pages, page, MADV_DONTNEED) == 0;
    unsigned char resident = 1;
    ok &= mincore(target_pages, page, &resident) == 0 &&
        (resident & 1) == 0;

    constexpr uint64_t target_serial = UINT64_C(0x70000001);
    constexpr uint64_t unrelated_serial = UINT64_C(0x70000002);
    constexpr int target_layer = 17;
    constexpr int original_device = 3;
    char unrelated_bytes[64] = {};

    moe_cache_session session;
    session.config.dynamic_exclusive = true;
    session.dynamic_assignments_frozen = true;
    session.layer_devices.emplace(target_layer, original_device);
    session.tensor_devices.emplace(target_pages, original_device);
    std::unique_ptr<moe_cache_device> device(
            new (std::nothrow) moe_cache_device(0, original_device));
    if (!device) {
        munmap(target_pages, page);
        return 0;
    }
    device->dynamic_model_serial = target_serial;
    device->shadow.reset(new (std::nothrow) moe_cache_shadow_tracker());
    if (!device->shadow) {
        munmap(target_pages, page);
        return 0;
    }
    const ggml_moe_expert_store_config store_config = {1, page, 1};
    device->shadow->store = ggml_moe_expert_store_create(&store_config);
    if (!device->shadow->store) {
        munmap(target_pages, page);
        return 0;
    }
    const ggml_moe_expert_key target_key = {target_serial, 0};
    moe_cache_shadow_bundle target_bundle = {};
    target_bundle.host_released = true;
    device->shadow->bundles.emplace(target_key, std::move(target_bundle));
    session.devices.push_back(std::move(device));

    const ggml_moe_expert_inventory_range unrelated_range = {
        unrelated_bytes, sizeof(unrelated_bytes),
    };
    moe_cache_cleanup_model_session(
            session, unrelated_serial, &unrelated_range, 1);

    const auto layer_route = session.layer_devices.find(target_layer);
    const auto tensor_route = session.tensor_devices.find(target_pages);
    ok &= layer_route != session.layer_devices.end() &&
        layer_route->second == original_device;
    ok &= tensor_route != session.tensor_devices.end() &&
        tensor_route->second == original_device;
    ok &= session.dynamic_assignments_frozen;
    ok &= session.devices[0]->dynamic_model_serial == target_serial;
    // A same-layer access must still select T's original device and must not
    // classify T's deliberately decommitted, device-authoritative page as RAM.
    ok &= !moe_cache_dynamic_host_authoritative_locked(
            *session.devices[0], target_key);
    resident = 1;
    ok &= mincore(target_pages, page, &resident) == 0 &&
        (resident & 1) == 0;
    munmap(target_pages, page);
    return ok ? 1 : 0;
#endif
}

extern "C" int ggml_moe_cache_test_dynamic_tracker_stress(void) {
    moe_cache_session session;
    moe_cache_device device(0, 0);
    device.shadow.reset(new (std::nothrow) moe_cache_shadow_tracker());
    if (!device.shadow) {
        return 0;
    }
    const ggml_moe_expert_key key = {UINT64_C(991), 7};
    std::atomic<bool> start{false};
    std::atomic<bool> ok{true};
    std::thread worker([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int iteration = 0; iteration < 20000; iteration++) {
            std::lock_guard<std::mutex> lock(session.mu);
            if ((iteration % 3) == 0) {
                device.shadow->bundles.erase(key);
            } else {
                moe_cache_shadow_bundle & bundle =
                    device.shadow->bundles[key];
                bundle.host_released = (iteration & 1) != 0;
                bundle.release_failed = false;
            }
        }
    });
    std::thread planner([&] {
        start.store(true, std::memory_order_release);
        for (int iteration = 0; iteration < 20000; iteration++) {
            std::lock_guard<std::mutex> lock(session.mu);
            const bool host = moe_cache_dynamic_host_authoritative_locked(
                    device, key);
            const auto found = device.shadow->bundles.find(key);
            const bool expected = found == device.shadow->bundles.end() ||
                !found->second.host_released;
            if (host != expected) {
                ok.store(false);
            }
        }
    });
    worker.join();
    planner.join();
    return ok.load() ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_dynamic_lru_order(void) {
    moe_cache_session session;
    moe_cache_device device(0, 0);
    device.shadow.reset(new (std::nothrow) moe_cache_shadow_tracker());
    std::unique_ptr<moe_cache_pool> pool(new (std::nothrow) moe_cache_pool());
    if (!device.shadow || !pool) {
        return 0;
    }
    pool->wtype = GGML_TYPE_Q4_K;
    pool->n_slots = 3;
    pool->shadow = device.shadow.get();
    pool->slots.resize(3);
    device.pools.push_back(std::move(pool));
    for (int index = 0; index < 3; index++) {
        const ggml_moe_expert_key key = {UINT64_C(992), (int64_t)index};
        moe_cache_dynamic_slot logical;
        logical.state = moe_cache_dynamic_slot_state::resident;
        logical.key = key;
        logical.last_use = (uint64_t)(index + 1) * 10;
        for (int role = 0; role < 3; role++) {
            logical.pool[role] = 0;
            logical.slot[role] = index;
        }
        device.dynamic_slots.push_back(logical);
        moe_cache_dynamic_bundle_spec spec;
        spec.key = key;
        spec.type[2] = GGML_TYPE_Q4_K;
        device.dynamic_specs.emplace(key, spec);
        moe_cache_shadow_bundle bundle;
        bundle.host_released = true;
        device.shadow->bundles.emplace(key, std::move(bundle));
        device.pools[0]->slots[index].state = moe_cache_slot_state::valid;
    }
    moe_cache_dynamic_bundle_spec candidate;
    candidate.type[2] = GGML_TYPE_Q4_K;
    std::lock_guard<std::mutex> lock(session.mu);
    bool ok = moe_cache_dynamic_select_slot_locked(
            session, device, candidate) == 0;
    device.dynamic_slots[0].last_use = 40;
    ok &= moe_cache_dynamic_select_slot_locked(
            session, device, candidate) == 1;
    device.pools[0]->slots[1].readers = 1;
    ok &= moe_cache_dynamic_select_slot_locked(
            session, device, candidate) == 2;
    ok &= device.evictions == 0;
    return ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_static_slab_failure(void) {
    moe_cache_session session;
    session.config.enabled = true;
    session.config.automatic = false;
    session.config.budget_mb = 4;
    session.config.minimum_slab_bytes = 0;
    session.config.min_expert_bytes = 1;
    session.config.max_batch = 1;
    session.config.static_exclusive = true;
    session.config.expert_store_shadow = true;
    session.config.fail_stage = "slab";
    std::unique_ptr<moe_cache_device> device(
            new (std::nothrow) moe_cache_device(0, 0));
    if (!device) {
        return 0;
    }
    device->budget_ready = true;
    device->budget_limit = 4u << 20;
    const int64_t test_n_in = 256;
    const int64_t test_n_out = 256;
    const int64_t test_n_expert = 64;
    const size_t expert_size =
        ggml_row_size(GGML_TYPE_Q4_K, test_n_in) * (size_t)test_n_out;
    moe_cache_shape shape = {
        expert_size, GGML_TYPE_Q4_K, (uint64_t)test_n_expert, 1, -1, false,
    };
    const bool allocated = moe_cache_allocate_pool(
            session, *device, shape, device->budget_limit);
    bool ok = !allocated && session.static_capacity_failed.load() &&
        device->pools.empty();
    session.devices.push_back(std::move(device));
    std::vector<uint8_t> host(expert_size * (size_t)test_n_expert);
    const ggml_moe_cache_tensor_desc desc = {
        "blk.0.ffn_up_exps.weight", host.data(), expert_size,
        test_n_in, test_n_out, test_n_expert, GGML_TYPE_Q4_K,
    };
    g_session_stack.push_back({&session, &session});
    void * node = nullptr;
    const ggml_moe_provider_status status =
        moe_cache_managed_begin(&desc, 1, 1, &node);
    g_session_stack.pop_back();
    ok &= status == GGML_MOE_PROVIDER_ERROR && node == nullptr;
    return ok ? 1 : 0;
}

static bool g_static_test_reader_barrier_ok = false;
static bool g_static_test_partial_madvise_ok = false;
static bool g_mxfp4_test_full_byte_restore_ok = false;

extern "C" int ggml_moe_cache_test_static_reader_barrier(void) {
    return g_static_test_reader_barrier_ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_static_partial_madvise(void) {
    return g_static_test_partial_madvise_ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_mxfp4_full_byte_restore(void) {
    return g_mxfp4_test_full_byte_restore_ok ? 1 : 0;
}

extern "C" int ggml_moe_cache_test_static_exclusive_pages(void) {
    g_static_test_reader_barrier_ok = false;
    g_static_test_partial_madvise_ok = false;
    g_mxfp4_test_full_byte_restore_ok = false;
#if !defined(__linux__)
    return 0;
#else
    const long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) {
        return 0;
    }
    const size_t page = (size_t)page_value;
    const int64_t n_in = 256;
    const int64_t n_out = 256;
    const size_t role_bytes[3] = {
        ggml_row_size(GGML_TYPE_MXFP4, n_in) * (size_t)n_out,
        ggml_row_size(GGML_TYPE_MXFP4, n_in) * (size_t)n_out,
        ggml_row_size(GGML_TYPE_MXFP4, n_out) * (size_t)n_in,
    };
    void * mappings[3] = {};
    void * hosts[3] = {};
    std::vector<uint8_t> originals[3];
    moe_cache_pool pools[3];
    moe_cache_shadow_tracker shadow;
    shadow.static_exclusive = true;
    shadow.dynamic_exclusive = true;
    shadow.logical_device = 0;
    const ggml_moe_expert_store_config store_config = {
        1, role_bytes[0] + role_bytes[1] + role_bytes[2], 1,
    };
    shadow.store = ggml_moe_expert_store_create(&store_config);
    if (!shadow.store) {
        return 0;
    }
    bool ok = true;
    for (int role = 0; role < 3; role++) {
        const size_t map_bytes = role_bytes[role] + 2 * page;
        mappings[role] = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mappings[role] == MAP_FAILED) {
            mappings[role] = nullptr;
            ok = false;
            break;
        }
        hosts[role] = (char *)mappings[role] + 64;
        originals[role].resize(role_bytes[role]);
        for (size_t index = 0; index < role_bytes[role]; index++) {
            originals[role][index] = (uint8_t)(index * 17 + role * 53 + 1);
        }
        memcpy(hosts[role], originals[role].data(), role_bytes[role]);
        pools[role].expert_size = role_bytes[role];
        pools[role].wtype = GGML_TYPE_MXFP4;
        pools[role].n_slots = 1;
        pools[role].covers_all_entries = true;
        pools[role].shadow = &shadow;
        pools[role].slots.resize(1);
        pools[role].slots[0].state = moe_cache_slot_state::valid;
        if (cudaMalloc((void **)&pools[role].slab, role_bytes[role]) !=
                cudaSuccess ||
            cudaMemcpy(pools[role].slab, hosts[role], role_bytes[role],
                    cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            break;
        }
    }
    int owner = 0;
    int tensor_handles[3] = {};
    const ggml_moe_expert_inventory_part inventory_parts[3] = {
        {GGML_MOE_EXPERT_PART_GATE, &tensor_handles[0], hosts[0], role_bytes[0],
         role_bytes[0], n_in, n_out, 1, GGML_TYPE_MXFP4},
        {GGML_MOE_EXPERT_PART_UP, &tensor_handles[1], hosts[1], role_bytes[1],
         role_bytes[1], n_in, n_out, 1, GGML_TYPE_MXFP4},
        {GGML_MOE_EXPERT_PART_DOWN, &tensor_handles[2], hosts[2], role_bytes[2],
         role_bytes[2], n_out, n_in, 1, GGML_TYPE_MXFP4},
    };
    const ggml_moe_expert_inventory_group group = {
        &owner, GGML_MOE_EXPERT_INVENTORY_ARCH_DEEPSEEK4,
        0, inventory_parts, 3,
    };
    ggml_moe_expert_store_status test_status =
        ggml_moe_expert_inventory_register(&group);
    ok &= test_status == GGML_MOE_EXPERT_STORE_OK;
    if (test_status != GGML_MOE_EXPERT_STORE_OK) {
        fprintf(stderr, "[moe-cache] static page inventory register=%s\n",
                ggml_moe_expert_store_status_name(test_status));
    }
    struct ggml_moe_expert_inventory_lookup inventory = {};
    test_status = ggml_moe_expert_inventory_lookup(hosts[0], 0, &inventory);
    ok &= test_status == GGML_MOE_EXPERT_STORE_OK;
    const ggml_moe_expert_key key = inventory.key;
    if (ok) {
        const ggml_moe_expert_part parts[3] = {
            {GGML_MOE_EXPERT_PART_GATE, role_bytes[0]},
            {GGML_MOE_EXPERT_PART_UP, role_bytes[1]},
            {GGML_MOE_EXPERT_PART_DOWN, role_bytes[2]},
        };
        test_status = ggml_moe_expert_store_register(
                shadow.store, key, parts, 3);
        ok &= test_status == GGML_MOE_EXPERT_STORE_OK;
        ggml_moe_expert_store_selection selection = {};
        test_status = ggml_moe_expert_store_select_slot(
                shadow.store, inventory.bundle_bytes, &selection);
        ok &= test_status == GGML_MOE_EXPERT_STORE_OK;
        ggml_moe_expert_store_ticket upload = {};
        test_status = ggml_moe_expert_store_begin_upload(
                shadow.store, key, selection.slot, &upload);
        ok &= test_status == GGML_MOE_EXPERT_STORE_OK;
        test_status = ggml_moe_expert_store_complete(shadow.store, &upload);
        ok &= test_status == GGML_MOE_EXPERT_STORE_OK;
    }
    moe_cache_shadow_bundle bundle = {};
    bundle.resident_parts = UINT8_C(0x7);
    for (int role = 0; role < 3; role++) {
        pools[role].slots[0].key = {hosts[role], 0};
        pools[role].slots[0].shadow_managed = true;
        pools[role].slots[0].shadow_part = (uint8_t)role;
        pools[role].slots[0].shadow_bundle = key;
        bundle.parts[role].pool = &pools[role];
        bundle.parts[role].slot = 0;
    }
    shadow.bundles.emplace(key, std::move(bundle));
    auto found = shadow.bundles.find(key);
    ok &= found != shadow.bundles.end();
    if (!ok) {
        fprintf(stderr, "[moe-cache] static page test failed during setup status=%s lookup-owner=%llu\n",
                ggml_moe_expert_store_status_name(test_status),
                (unsigned long long)inventory.model_serial);
    }
    if (ok) {
        // Deterministically model a final fill completing while the managed
        // CPU worker still owns a source reference. The release must remain
        // pending until provider end removes that reference.
        moe_cache_session reader_session;
        reader_session.active_sources.emplace(
                hosts[1], moe_cache_session::active_source{role_bytes[1], 1});
        bool reader_ok = moe_cache_static_try_release(
                shadow, key, found->second, &reader_session);
        reader_ok &= found->second.release_pending;
        reader_ok &= !found->second.host_released;
        for (int role = 0; role < 3; role++) {
            const uintptr_t begin = ((uintptr_t)hosts[role] + page - 1) & ~(page - 1);
            const uintptr_t end = ((uintptr_t)hosts[role] + role_bytes[role]) & ~(page - 1);
            if (end > begin) {
                std::vector<unsigned char> resident((end - begin) / page);
                reader_ok &= mincore((void *)begin, end - begin,
                        resident.data()) == 0;
                reader_ok &= std::all_of(resident.begin(), resident.end(),
                        [](unsigned char value) { return (value & 1) != 0; });
            }
        }
        reader_session.active_sources.clear(); // managed-node RAM barrier/end
        reader_ok &= moe_cache_static_try_release(
                shadow, key, found->second, &reader_session);
        reader_ok &= found->second.host_released;
        g_static_test_reader_barrier_ok = reader_ok;
        ok &= reader_ok;
        if (!ok) {
            MOE_CACHE_LOG("[moe-cache] static page test failed at release\n");
        }
        for (int role = 0; role < 3; role++) {
            const moe_cache_static_part & part = found->second.parts[role];
            if (part.released_bytes > 0) {
                std::vector<unsigned char> resident(
                    (part.released_bytes + page - 1) / page);
                ok &= mincore(part.released_begin, part.released_bytes,
                        resident.data()) == 0;
                ok &= std::none_of(resident.begin(), resident.end(),
                        [](unsigned char value) { return (value & 1) != 0; });
            }
        }
        ok &= moe_cache_select_replacement(pools[0]) == -1;
        moe_cache_session trim_session;
        trim_session.config.static_exclusive = true;
        ok &= moe_cache_trim_session(trim_session, 0) == 0;
        if (!ok) {
            MOE_CACHE_LOG("[moe-cache] static page test failed at residency oracle\n");
        }
        shadow.inject_restore_failure = true;
        ok &= !moe_cache_static_restore_bundle(shadow, key, found->second);
        ok &= found->second.host_released;
        if (!ok) {
            MOE_CACHE_LOG("[moe-cache] static page test failed at injected restore\n");
        }
        shadow.inject_restore_failure = false;
        ok &= moe_cache_static_restore_bundle(shadow, key, found->second);
        if (!ok) {
            MOE_CACHE_LOG("[moe-cache] static page test failed at successful restore\n");
        }
        bool full_byte_restore_ok = true;
        for (int role = 0; role < 3; role++) {
            // This oracle is independent of the provider's checksum: compare
            // every restored MXFP4 byte in every part with the retained host
            // copy captured before decommit.
            full_byte_restore_ok &= memcmp(hosts[role], originals[role].data(),
                    role_bytes[role]) == 0;
        }
        g_mxfp4_test_full_byte_restore_ok = full_byte_restore_ok;
        ok &= full_byte_restore_ok;

        // Re-establish SHADOW, then fail role 1 after role 0 was decommitted.
        // DEVICE remains authoritative, while accounting includes only role 0.
        ggml_moe_expert_store_info host_info = {};
        ggml_moe_expert_store_ticket second_upload = {};
        bool partial_ok = ggml_moe_expert_store_query(
                shadow.store, key, &host_info) == GGML_MOE_EXPERT_STORE_OK;
        partial_ok &= host_info.location == GGML_MOE_EXPERT_LOCATION_HOST;
        ggml_moe_expert_store_selection second_selection = {};
        partial_ok &= ggml_moe_expert_store_select_slot(
                shadow.store, inventory.bundle_bytes, &second_selection) ==
            GGML_MOE_EXPERT_STORE_OK;
        partial_ok &= ggml_moe_expert_store_begin_upload(
                shadow.store, key, second_selection.slot, &second_upload) ==
            GGML_MOE_EXPERT_STORE_OK;
        partial_ok &= ggml_moe_expert_store_complete(
                shadow.store, &second_upload) == GGML_MOE_EXPERT_STORE_OK;
        const size_t released_before = shadow.static_released_bytes;
        const size_t residual_before = shadow.static_residual_bytes;
        const size_t logical_before = shadow.static_logical_bytes;
        shadow.static_failed = false;
        shadow.inject_madvise_failure_role = 1;
        partial_ok &= !moe_cache_static_try_release(
                shadow, key, found->second);
        partial_ok &= found->second.host_released;
        partial_ok &= found->second.release_failed;
        partial_ok &= shadow.static_released_bytes - released_before ==
            found->second.parts[0].released_bytes;
        const size_t partial_logical = role_bytes[0] + role_bytes[1] + role_bytes[2];
        partial_ok &= shadow.static_logical_bytes - logical_before == partial_logical;
        partial_ok &= shadow.static_residual_bytes - residual_before ==
            partial_logical - found->second.parts[0].released_bytes;
        shadow.inject_madvise_failure_role = -1;
        partial_ok &= moe_cache_static_restore_bundle(shadow, key, found->second);
        for (int role = 0; role < 3; role++) {
            partial_ok &= memcmp(hosts[role], originals[role].data(),
                    role_bytes[role]) == 0;
        }
        g_static_test_partial_madvise_ok = partial_ok;
        ok &= partial_ok;
    }
    (void)ggml_moe_expert_inventory_unregister_model(&owner);
    for (int role = 0; role < 3; role++) {
        if (pools[role].slab) {
            cudaFree(pools[role].slab);
            pools[role].slab = nullptr;
        }
        if (mappings[role]) {
            munmap(mappings[role], role_bytes[role] + 2 * page);
        }
    }
    return ok ? 1 : 0;
#endif
}

extern "C" int ggml_moe_cache_test_mixed_route_bundle_pin_guard(void) {
    moe_cache_shadow_tracker shadow;
    moe_cache_pool pool;
    pool.shadow = &shadow;
    pool.slots.resize(2);
    pool.lru_head = 0;
    pool.lru_tail = 1;

    const ggml_moe_expert_key pinned_bundle = {71, 1};
    const ggml_moe_expert_key free_bundle = {71, 2};
    moe_cache_shadow_bundle pinned_state = {};
    pinned_state.resident_parts = UINT8_C(0x7);
    pinned_state.readers = 1;
    shadow.bundles.emplace(pinned_bundle, std::move(pinned_state));
    moe_cache_shadow_bundle free_state = {};
    free_state.resident_parts = UINT8_C(0x7);
    shadow.bundles.emplace(free_bundle, std::move(free_state));
    pool.slots[0].state = moe_cache_slot_state::valid;
    pool.slots[0].next = 1;
    pool.slots[0].shadow_managed = true;
    pool.slots[0].shadow_part = 2; // down candidate; gate/up sibling is pinned
    pool.slots[0].shadow_bundle = pinned_bundle;
    pool.slots[1].state = moe_cache_slot_state::valid;
    pool.slots[1].prev = 0;
    pool.slots[1].shadow_managed = true;
    pool.slots[1].shadow_part = 0;
    pool.slots[1].shadow_bundle = free_bundle;

    return moe_cache_select_replacement(pool) == 1 &&
        shadow.bundle_pin_skips == 1;
}

extern "C" int ggml_moe_cache_test_per_role_atomic_eviction(void) {
    moe_cache_shadow_tracker shadow;
    const ggml_moe_expert_store_config config = {3, 60, 0};
    shadow.store = ggml_moe_expert_store_create(&config);
    if (!shadow.store) {
        return 0;
    }
    moe_cache_pool pool;
    pool.shadow = &shadow;
    pool.n_slots = 3;
    pool.slots.resize(3);
    const ggml_moe_expert_part parts[] = {
        {GGML_MOE_EXPERT_PART_GATE, 20},
        {GGML_MOE_EXPERT_PART_UP, 20},
        {GGML_MOE_EXPERT_PART_DOWN, 20},
    };
    for (int role = 0; role < 3; role++) {
        const ggml_moe_expert_key bundle = {72, role};
        if (ggml_moe_expert_store_register(
                    shadow.store, bundle, parts, 3) !=
                GGML_MOE_EXPERT_STORE_OK) {
            return 0;
        }
        ggml_moe_expert_store_ticket ticket = {};
        if (ggml_moe_expert_store_begin_upload(
                    shadow.store, bundle, role, &ticket) !=
                GGML_MOE_EXPERT_STORE_OK ||
            ggml_moe_expert_store_complete(shadow.store, &ticket) !=
                GGML_MOE_EXPERT_STORE_OK) {
            return 0;
        }
        moe_cache_shadow_bundle bundle_state = {};
        bundle_state.resident_parts = UINT8_C(0x7);
        shadow.bundles.emplace(bundle, std::move(bundle_state));
        moe_cache_slot & slot = pool.slots[role];
        slot.key = {(const void *)(uintptr_t)(100 + role), role};
        slot.state = moe_cache_slot_state::valid;
        slot.shadow_managed = true;
        slot.shadow_part = (uint8_t)role;
        slot.shadow_bundle = bundle;
        pool.map.emplace(slot.key, role);
        moe_cache_lru_push_back(pool, role);
    }
    for (int role = 0; role < 3; role++) {
        moe_cache_slot_reset(
            pool, role, false, moe_cache_slot_reset_reason::replacement);
    }
    struct ggml_moe_expert_store_snapshot state = {};
    return ggml_moe_expert_store_snapshot(shadow.store, &state) ==
            GGML_MOE_EXPERT_STORE_OK &&
        state.device_releases_completed == 3 &&
        shadow.replacement_releases[0] == 1 &&
        shadow.replacement_releases[1] == 1 &&
        shadow.replacement_releases[2] == 1;
}

extern "C" size_t ggml_moe_cache_trim(int device) {
    if (g_session_count.load(std::memory_order_acquire) == 0) {
        return 0;
    }
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) {
        return 0;
    }
    const int physical_device = info.devices[device].physical_device;
    size_t freed = 0;
    std::lock_guard<std::mutex> registry_lock(g_registry_mu);
    for (moe_cache_session * session : g_sessions) {
        freed += moe_cache_trim_session(*session, physical_device);
    }
    return freed;
}

static void moe_cache_shutdown() {
    if (g_session_count.load(std::memory_order_acquire) != 0) {
        moe_cache_exclusive_fail_stop(
                "provider unload attempted with live cache sessions");
    }
    std::lock_guard<std::mutex> lock(g_inventory_callback_mu);
    ggml_moe_expert_inventory_set_unregister_callback(nullptr, nullptr);
    std::lock_guard<std::mutex> models_lock(g_static_models_mu);
    g_static_models.clear();
    g_dynamic_models.clear();
}

void ggml_moe_cache_register(const void * owner) {
    if (ggml_moe_cache.owner && ggml_moe_cache.owner != owner) {
        return;
    }
    ggml_moe_cache.owner = owner;
    ggml_moe_cache.shutdown = moe_cache_shutdown;
    ggml_moe_cache.query_config = moe_cache_query_config;
    ggml_moe_cache.query_device = moe_cache_query_device;
    ggml_moe_cache.query_shape = moe_cache_query_shape;
    ggml_moe_cache.classify = moe_cache_classify;
    ggml_moe_cache.static_model_validate = moe_cache_static_model_validate;
    ggml_moe_cache.managed_begin = moe_cache_managed_begin;
    ggml_moe_cache.managed_plan = moe_cache_managed_plan;
    ggml_moe_cache.managed_dispatch = moe_cache_managed_dispatch;
    ggml_moe_cache.managed_collect = moe_cache_managed_collect;
    ggml_moe_cache.managed_multiwave = moe_cache_managed_multiwave;
    ggml_moe_cache.managed_wave = moe_cache_managed_wave;
    ggml_moe_cache.managed_wave_commit = moe_cache_managed_wave_commit;
    ggml_moe_cache.managed_fused_begin = moe_cache_managed_fused_begin;
    ggml_moe_cache.session_create = moe_cache_session_create;
    ggml_moe_cache.session_post_reserve = moe_cache_session_post_reserve;
    ggml_moe_cache.session_destroy = moe_cache_session_destroy;
    ggml_moe_cache.session_enter = moe_cache_session_enter;
    ggml_moe_cache.session_leave = moe_cache_session_leave;
    ggml_moe_cache.begin = moe_cache_begin;
    ggml_moe_cache.plan = moe_cache_plan;
    ggml_moe_cache.dispatch = moe_cache_dispatch;
    ggml_moe_cache.collect = moe_cache_collect;
    ggml_moe_cache.end = moe_cache_end;
    ggml_moe_cache.fused_begin = moe_cache_fused_begin;
    ggml_moe_cache.invalidate = moe_cache_invalidate;
}

#endif
