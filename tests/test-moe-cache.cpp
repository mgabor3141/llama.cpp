#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-backend-moe-cache.h"
#include "../ggml/src/ggml-moe-expert-store.h"
#include "../ggml/src/ggml-cuda/moe-cache.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

constexpr int64_t n_in      = 256;
constexpr int64_t n_out     = 128;
constexpr int64_t n_expert  = 64;
constexpr int64_t n_used    = 2;
constexpr int64_t n_tokens  = 1;
constexpr int64_t multi_n_used   = 6;
constexpr int64_t multi_n_tokens = 6;
constexpr int     max_steps = 160;

struct log_capture {
    std::mutex mutex;
    std::condition_variable cv;
    std::string text;
    bool expert_store_shadow_seen = false;
    bool expert_store_shadow_failed = false;
    std::string expert_store_shadow_stats;

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        text.clear();
    }

    std::string get() {
        std::lock_guard<std::mutex> lock(mutex);
        return text;
    }

    bool expert_store_shadow_ok() {
        std::lock_guard<std::mutex> lock(mutex);
        return expert_store_shadow_seen && !expert_store_shadow_failed;
    }

    std::string get_expert_store_shadow_stats() {
        std::lock_guard<std::mutex> lock(mutex);
        return expert_store_shadow_stats;
    }

    bool wait_for(
            const char * pattern,
            const std::atomic<bool> & stop,
            std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&] {
            return text.find(pattern) != std::string::npos || stop.load();
        }) && text.find(pattern) != std::string::npos;
    }
};

static void log_callback(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    log_capture & capture = *static_cast<log_capture *>(user_data);
    {
        std::lock_guard<std::mutex> lock(capture.mutex);
        capture.text += text;
        capture.expert_store_shadow_seen |=
            strstr(text, "expert-store=atomic-shadow") != nullptr;
        capture.expert_store_shadow_failed |=
            strstr(text, "atomic expert-store shadow disabled") != nullptr ||
            strstr(text, "atomic expert-store shadow unavailable") != nullptr;
        if (strstr(text, "expert-store-shadow ") != nullptr) {
            capture.expert_store_shadow_stats += text;
        }
    }
    capture.cv.notify_all();
}

static enum ggml_moe_provider_status malformed_classification =
    GGML_MOE_PROVIDER_ERROR;
static enum ggml_moe_provider_status (*saved_classify)(
        const struct ggml_moe_cache_tensor_desc *) = nullptr;
static enum ggml_moe_provider_status (*saved_managed_plan)(
        void *, const int32_t *, int,
        struct ggml_moe_provider_row *) = nullptr;

static enum ggml_moe_provider_status classify_malformed(
        const struct ggml_moe_cache_tensor_desc *) {
    return malformed_classification;
}

static enum ggml_moe_provider_status plan_malformed_location(
        void * node, const int32_t * ids, int n_ids,
        struct ggml_moe_provider_row * rows) {
    const enum ggml_moe_provider_status status =
        saved_managed_plan(node, ids, n_ids, rows);
    if (status == GGML_MOE_PROVIDER_READY && n_ids > 0) {
        rows[0].location =
            (enum ggml_moe_provider_row_location)99;
    }
    return status;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static bool run_teardown_failstop_subprocess(const char * executable) {
#if !defined(__linux__)
    (void)executable;
    printf("cache-exclusive-teardown-restore-failstop: SKIP (non-Linux)\n");
    return true;
#else
    int output[2] = {-1, -1};
    if (!executable || pipe(output) != 0) {
        return false;
    }
    const pid_t child = fork();
    if (child < 0) {
        close(output[0]);
        close(output[1]);
        return false;
    }
    if (child == 0) {
        close(output[0]);
        dup2(output[1], STDOUT_FILENO);
        dup2(output[1], STDERR_FILENO);
        close(output[1]);
        set_env("GGML_MOE_CACHE_TEST_TEARDOWN_FAIL_CHILD", "1");
        execl(executable, executable, (char *)nullptr);
        _exit(127);
    }
    close(output[1]);
    std::string text;
    char buffer[4096];
    for (;;) {
        const ssize_t count = read(output[0], buffer, sizeof(buffer));
        if (count <= 0) {
            break;
        }
        text.append(buffer, (size_t)count);
    }
    close(output[0]);
    int status = 0;
    const bool waited = waitpid(child, &status, 0) == child;
    const bool ok = waited && WIFSIGNALED(status) &&
        WTERMSIG(status) == SIGABRT &&
        text.find("FATAL: exclusive teardown restore failed; device authority cannot be surrendered") !=
            std::string::npos &&
        text.find("backend unregister/unload continued") == std::string::npos;
    printf("cache-exclusive-teardown-restore-failstop: %s\n",
            ok ? "OK" : "FAIL");
    if (!ok) {
        fprintf(stderr, "teardown fail-stop subprocess status=%d\n%s",
                status, text.c_str());
    }
    return ok;
#endif
}

struct invalidation_record {
    const void * base;
    size_t size;
};

static std::vector<invalidation_record> * invalidation_records = nullptr;

static void record_invalidation(const void * base, size_t size) {
    if (invalidation_records) {
        invalidation_records->push_back({base, size});
    }
}

struct reset_buffer_context {
    uint8_t data[64];
    bool reset = false;
};

static void * reset_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((reset_buffer_context *)buffer->context)->data;
}

static void reset_buffer_reset(ggml_backend_buffer_t buffer) {
    ((reset_buffer_context *)buffer->context)->reset = true;
}

static bool run_invalidation_hook_coverage(ggml_backend_t cpu) {
    if (!ggml_moe_cache.invalidate) {
        fprintf(stderr, "cache-invalidation-hooks: cache API is not registered\n");
        return false;
    }

    const ggml_init_params params = {
        4 * ggml_tensor_overhead(),
        nullptr,
        true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "cache-invalidation-hooks: failed to create context\n");
        return false;
    }

    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer) {
        fprintf(stderr, "cache-invalidation-hooks: failed to allocate tensors\n");
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> data(64, 0.25f);
    std::vector<invalidation_record> records;
    auto original_invalidate = ggml_moe_cache.invalidate;
    invalidation_records = &records;
    ggml_moe_cache.invalidate = record_invalidation;

    bool ok = true;
    auto check = [&](const char * operation,
                     std::initializer_list<invalidation_record> expected) {
        bool matches = records.size() == expected.size();
        size_t index = 0;
        for (const invalidation_record & item : expected) {
            if (index >= records.size() || records[index].base != item.base ||
                records[index].size != item.size) {
                matches = false;
            }
            index++;
        }
        if (!matches) {
            fprintf(stderr,
                    "cache-invalidation-hooks: %s produced %zu records, expected %zu\n",
                    operation, records.size(), expected.size());
        }
        records.clear();
        ok &= matches;
    };

    char * dst_base = (char *)dst->data;
    void * buffer_base = ggml_backend_buffer_get_base(buffer);
    const size_t buffer_size = ggml_backend_buffer_get_size(buffer);

    ggml_backend_tensor_set(dst, data.data(), 4, 16);
    check("tensor set", {{dst_base + 4, 16}});

    ggml_backend_tensor_set_async(cpu, dst, data.data(), 8, 20);
    check("async tensor set", {{dst_base + 8, 20}});

    ggml_backend_tensor_set_2d(
            dst, data.data(), 0, 8, 3, 16, 8);
    check("2D tensor set", {
            {dst_base, 8}, {dst_base + 16, 8}, {dst_base + 32, 8}});

    ggml_backend_tensor_set_2d_async(
            cpu, dst, data.data(), 4, 8, 3, 16, 8);
    check("async 2D tensor set", {
            {dst_base + 4, 8}, {dst_base + 20, 8}, {dst_base + 36, 8}});

    ggml_backend_tensor_memset(dst, 0, 12, 24);
    check("tensor memset", {{dst_base + 12, 24}});

    if (!ggml_backend_buffer_copy_tensor(src, dst)) {
        fprintf(stderr, "cache-invalidation-hooks: direct tensor copy failed\n");
        ok = false;
    }
    check("direct tensor copy", {{dst_base, ggml_nbytes(dst)}});

    ggml_backend_tensor_copy(src, dst);
    check("tensor copy", {{dst_base, ggml_nbytes(dst)}});

    ggml_backend_tensor_copy_async(cpu, cpu, src, dst);
    check("async tensor copy", {{dst_base, ggml_nbytes(dst)}});

    ggml_backend_buffer_clear(buffer, 0);
    check("buffer clear", {{buffer_base, buffer_size}});

    ggml_backend_buffer_set_usage(
            buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    check("weight usage removal", {{buffer_base, buffer_size}});

    ggml_backend_tensor_set(dst, data.data(), 0, 16);
    check("non-weight tensor set", {});

    ggml_backend_buffer_set_usage(
            buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    check("weight usage restoration", {});

    ggml_backend_buffer_reset(buffer);
    check("buffer reset without callback", {});

    reset_buffer_context reset_context;
    ggml_backend_buffer_i reset_iface = {};
    reset_iface.get_base = reset_buffer_get_base;
    reset_iface.reset = reset_buffer_reset;
    ggml_backend_buffer_t reset_buffer = ggml_backend_buffer_init(
            ggml_backend_cpu_buffer_type(), reset_iface,
            &reset_context, sizeof(reset_context.data));
    ggml_backend_buffer_set_usage(
            reset_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_reset(reset_buffer);
    check("buffer reset", {
            {reset_context.data, sizeof(reset_context.data)}});
    if (!reset_context.reset) {
        fprintf(stderr, "cache-invalidation-hooks: reset callback was not called\n");
        ok = false;
    }
    ggml_backend_buffer_free(reset_buffer);
    check("reset buffer free", {
            {reset_context.data, sizeof(reset_context.data)}});

    ggml_backend_buffer_free(buffer);
    buffer = nullptr;
    check("buffer free", {{buffer_base, buffer_size}});

    ggml_moe_cache.invalidate = original_invalidate;
    invalidation_records = nullptr;
    ggml_free(ctx);
    printf("cache-invalidation-hooks: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool has_positive_field(const std::string & text, const char * field) {
    size_t position = 0;
    while ((position = text.find(field, position)) != std::string::npos) {
        position += strlen(field);
        char * end = nullptr;
        const long long value = strtoll(text.c_str() + position, &end, 10);
        if (end != text.c_str() + position && value > 0) {
            return true;
        }
    }
    return false;
}

static long long max_field_value(const std::string & text, const char * field) {
    long long result = -1;
    size_t position = 0;
    while ((position = text.find(field, position)) != std::string::npos) {
        position += strlen(field);
        char * end = nullptr;
        const long long value = strtoll(text.c_str() + position, &end, 10);
        if (end != text.c_str() + position) {
            result = std::max(result, value);
        }
    }
    return result;
}

static size_t count_field_at_least(
        const std::string & text, const char * field, long long minimum) {
    size_t result = 0;
    size_t position = 0;
    while ((position = text.find(field, position)) != std::string::npos) {
        position += strlen(field);
        char * end = nullptr;
        const long long value = strtoll(text.c_str() + position, &end, 10);
        if (end != text.c_str() + position && value >= minimum) {
            result++;
        }
    }
    return result;
}

static size_t count_occurrences(const std::string & text, const char * pattern) {
    size_t result = 0;
    size_t position = 0;
    while ((position = text.find(pattern, position)) != std::string::npos) {
        result++;
        position += strlen(pattern);
    }
    return result;
}

static ggml_backend_dev_t find_cuda_device() {
    ggml_backend_load_all();
    for (size_t index = 0; index < ggml_backend_dev_count(); index++) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            strcmp(ggml_backend_reg_name(reg), "CUDA") == 0) {
            return device;
        }
    }
    return nullptr;
}

static ggml_backend_dev_t find_other_cuda_device(
        ggml_backend_dev_t excluded) {
    for (size_t index = 0; index < ggml_backend_dev_count(); index++) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        if (device != excluded &&
            ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            strcmp(ggml_backend_reg_name(reg), "CUDA") == 0) {
            return device;
        }
    }
    return nullptr;
}

static long cuda_physical_device(ggml_backend_dev_t device) {
    const char * description = ggml_backend_dev_description(device);
    const char * marker = description ? strstr(description, "(physical device ") : nullptr;
    if (!marker) {
        return -1;
    }
    marker += strlen("(physical device ");
    char * end = nullptr;
    const long physical = strtol(marker, &end, 10);
    return end != marker ? physical : -1;
}

static ggml_backend_t init_cpu_backend() {
    for (size_t index = 0; index < ggml_backend_dev_count(); index++) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        if (ggml_backend_dev_type(device) !=
                GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_t backend =
            ggml_backend_dev_init(device, nullptr);
        if (!backend) {
            continue;
        }
        ggml_backend_reg_t reg =
            ggml_backend_dev_backend_reg(device);
        auto set_n_threads =
            (ggml_backend_set_n_threads_t)
                ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_set_n_threads");
        if (set_n_threads) {
            set_n_threads(backend, 4);
        }
        return backend;
    }
    return nullptr;
}

static bool compare_output(
        const std::vector<float> & reference,
        const std::vector<float> & actual,
        double max_nmse) {
    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (size_t index = 0; index < reference.size(); index++) {
        if (!std::isfinite(actual[index])) {
            return false;
        }
        const double difference = (double) actual[index] - reference[index];
        squared_error += difference * difference;
        squared_reference += (double) reference[index] * reference[index];
    }
    return squared_error / std::max(squared_reference, 1e-12) <= max_nmse;
}

static void configure_cache(
        const char * fail_stage,
        const char * max_batch = "1",
        const char * dedicated_mmv = "1") {
    set_env("GGML_CUDA_MOE_CACHE", "1");
    set_env("GGML_CUDA_MOE_CACHE_MODE", "on");
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "4");
    set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", "0");
    set_env("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB", "1");
    set_env("GGML_CUDA_MOE_CACHE_MAX_BATCH", max_batch);
    set_env("GGML_CUDA_MOE_CACHE_INSERTS", "4");
    set_env("GGML_CUDA_MOE_CACHE_ADMIT_AFTER", "1");
    set_env("GGML_CUDA_MOE_CACHE_THROTTLE", "1");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE", "16");
    set_env("GGML_CUDA_MOE_CACHE_STATS", "1");
    set_env("GGML_CUDA_MOE_CACHE_NDEV", "1");
    set_env("GGML_CUDA_MOE_CACHE_MIN_CC", "0");
    set_env("GGML_CUDA_MOE_CACHE_SERIAL_FILL", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_DEDICATED_MMV", dedicated_mmv);
    set_env("GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS", "0");
    set_env("GGML_CUDA_MOE_CACHE_FAIL", fail_stage);
}

static bool run_static_inventory_rejection() {
    if (!ggml_moe_cache.static_model_validate) {
        return false;
    }
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", "1");
    set_env("GGML_CUDA_NO_PINNED", "1");
    int owner = 0;
    ggml_moe_static_part_desc unused_part = {};
    const ggml_moe_static_model_desc rejected = {
        &owner, GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE, 0,
        &unused_part, 48, 16, 15, 1024, 1,
    };
    const ggml_moe_static_model_desc missing = {
        &owner, GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE, 0,
        &unused_part, 48, 15, 15, 960, 0,
    };
    const bool ok = !ggml_moe_cache.static_model_validate(&rejected) &&
        !ggml_moe_cache.static_model_validate(&missing);
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", nullptr);
    set_env("GGML_CUDA_NO_PINNED", nullptr);
    printf("cache-static-inventory-completeness-rejection: %s\n",
            ok ? "OK" : "FAIL");
    return ok;
}

static bool run_capability_queries(
        ggml_backend_dev_t cuda_device, ggml_backend_t cpu) {
    if (!ggml_moe_cache.query_config || !ggml_moe_cache.query_device ||
        !ggml_moe_cache.query_shape) {
        fprintf(stderr, "cache-capabilities: query API is incomplete\n");
        return false;
    }

    configure_cache(nullptr);
    ggml_moe_cache_config config = {};
    bool ok = ggml_moe_cache.query_config(1, 0, &config) == 1;
    ok &= config.min_devices == 2;
    ok &= config.budget_bytes == 4u * 1024 * 1024;
    ok &= config.reserve_bytes == 0;
    ok &= config.minimum_slab_bytes == 1024u * 1024 * 1024;
    ok &= config.min_expert_bytes == 1024;
    ok &= config.min_expert_explicit == 1;
    ok &= config.overlap_cpu_rows == 0;

    ggml_moe_cache_device_caps device = {};
    ok &= ggml_moe_cache.query_device(cuda_device, &config, &device) == 1;
    ok &= device.logical_device >= 0;
    ok &= device.physical_device >= 0;
    ok &= device.compute_capability >= config.min_compute_capability;
    ok &= device.min_expert_bytes == 1024;
    ok &= ggml_moe_cache.query_device(cpu->device, &config, &device) == 0;

    const size_t expert_size = ggml_row_size(GGML_TYPE_Q4_0, n_in) * n_out;
    ggml_moe_cache_shape_caps shape = {};
    ok &= ggml_moe_cache.query_shape(
            GGML_TYPE_Q4_0, n_in, n_out, 64, expert_size, &shape) == 1;
    ok &= shape.pool_bytes == expert_size * 64;
    ok &= shape.minimum_bytes == shape.scratch_bytes + shape.pool_bytes;
    ok &= ggml_moe_cache.query_shape(
            GGML_TYPE_F32, n_in, n_out, 64, expert_size, &shape) == 0;
    ok &= ggml_moe_cache.query_shape(
            GGML_TYPE_Q4_0, n_in, n_out, 64, expert_size - 1, &shape) == 0;
    ok &= ggml_moe_cache.query_shape(
            GGML_TYPE_Q4_0, n_in, n_out, 1, expert_size, &shape) == 1;
    ok &= shape.pool_bytes == expert_size * 64;
    ok &= ggml_moe_cache.query_shape(
            GGML_TYPE_Q4_0, n_in, n_out, 0, expert_size, &shape) == 0;

    set_env("GGML_CUDA_MOE_CACHE", "0");
    set_env("GGML_CUDA_MOE_CACHE_MODE", "off");
    ok &= ggml_moe_cache.query_config(-1, 0, &config) == 0;

    set_env("GGML_CUDA_MOE_CACHE", "1");
    set_env("GGML_CUDA_MOE_CACHE_MODE", "auto");
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_MAX_BATCH", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_MIN_CC", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS", nullptr);
    ok &= ggml_moe_cache.query_config(1, 0, &config) == 1;
    ok &= config.min_devices == 2;
    ok &= config.minimum_slab_bytes == 1024u * 1024 * 1024;
    ok &= config.min_compute_capability == 800;
    ok &= config.min_expert_bytes == 512u * 1024;
    ok &= config.min_expert_explicit == 0;
    ok &= config.max_batch == 8;
    ok &= config.overlap_cpu_rows == -1;
    ok &= ggml_moe_cache.query_device(cuda_device, &config, &device) == 1;
    ok &= device.min_expert_bytes == 512u * 1024;

    ok &= ggml_moe_cache.query_config(0, 0, &config) == 1;
    ok &= config.min_devices == 1;
    ok &= config.minimum_slab_bytes == 0;
    ok &= config.min_compute_capability == 700;
    ok &= config.min_expert_bytes == 1024u * 1024;
    ok &= config.min_expert_explicit == 0;
    ok &= config.max_batch == 8;
    ok &= config.overlap_cpu_rows == -1;
    ok &= ggml_moe_cache.query_device(cuda_device, &config, &device) == 1;
    ok &= device.min_expert_bytes == (device.compute_capability >= 800
            ? 512u * 1024 : 1024u * 1024);
    configure_cache(nullptr);

    printf("cache-capabilities: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

struct test_graph {
    ggml_context * ctx = nullptr;
    ggml_tensor * out = nullptr;
    ggml_tensor * provider_out = nullptr;
    ggml_tensor * managed_stage_out = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
};

static test_graph make_graph(
        ggml_backend_t cpu,
        ggml_tensor * weights,
        ggml_tensor * activations,
        ggml_tensor * ids) {
    ggml_init_params params = {
        8 * ggml_tensor_overhead() + ggml_graph_overhead(),
        nullptr,
        true,
    };
    test_graph result;
    result.ctx = ggml_init(params);
    if (!result.ctx) {
        return result;
    }
    result.provider_out = ggml_mul_mat_id(
            result.ctx, weights, activations, ids);
    ggml_tensor * zero = ggml_dup_tensor(result.ctx, result.provider_out);
    result.out = ggml_add(result.ctx, result.provider_out, zero);
    ggml_set_name(result.provider_out, "moe_cache_test_provider_out");
    ggml_set_name(result.out, "moe_cache_test_downstream_sentinel");
    result.graph = ggml_new_graph(result.ctx);
    ggml_build_forward_expand(result.graph, result.out);
    result.buffer = ggml_backend_alloc_ctx_tensors(result.ctx, cpu);
    if (result.buffer) {
        ggml_backend_tensor_memset(zero, 0, 0, ggml_nbytes(zero));
    }
    return result;
}

static test_graph make_fused_graph(
        ggml_backend_t cpu,
        ggml_tensor * up_weights,
        ggml_tensor * gate_weights,
        ggml_tensor * activations,
        ggml_tensor * ids) {
    ggml_init_params params = {
        12 * ggml_tensor_overhead() + ggml_graph_overhead(),
        nullptr,
        true,
    };
    test_graph result;
    result.ctx = ggml_init(params);
    if (!result.ctx) {
        return result;
    }
    ggml_tensor * up = ggml_mul_mat_id(
            result.ctx, up_weights, activations, ids);
    ggml_tensor * gate = ggml_mul_mat_id(
            result.ctx, gate_weights, activations, ids);
    result.out = ggml_swiglu_split(result.ctx, gate, up);
    ggml_set_name(up, "moe_cache_fused_up");
    ggml_set_name(gate, "moe_cache_fused_gate");
    ggml_set_name(result.out, "moe_cache_fused_out");
    result.graph = ggml_new_graph(result.ctx);
    ggml_build_forward_expand(result.graph, result.out);
    result.buffer = ggml_backend_alloc_ctx_tensors(result.ctx, cpu);
    return result;
}

static test_graph make_atomic_bundle_graph(
        ggml_backend_t cpu,
        ggml_tensor * up_weights,
        ggml_tensor * gate_weights,
        ggml_tensor * down_weights,
        ggml_tensor * activations,
        ggml_tensor * ids) {
    ggml_init_params params = {
        16 * ggml_tensor_overhead() + ggml_graph_overhead(),
        nullptr,
        true,
    };
    test_graph result;
    result.ctx = ggml_init(params);
    if (!result.ctx) {
        return result;
    }
    ggml_tensor * up = ggml_mul_mat_id(
            result.ctx, up_weights, activations, ids);
    ggml_tensor * gate = ggml_mul_mat_id(
            result.ctx, gate_weights, activations, ids);
    ggml_tensor * hidden = ggml_swiglu_split(result.ctx, gate, up);
    result.managed_stage_out = hidden;
    result.provider_out = ggml_mul_mat_id(
            result.ctx, down_weights, hidden, ids);
    ggml_tensor * zero = ggml_dup_tensor(result.ctx, result.provider_out);
    result.out = ggml_add(result.ctx, result.provider_out, zero);
    ggml_set_name(up, "moe_cache_atomic_up");
    ggml_set_name(gate, "moe_cache_atomic_gate");
    ggml_set_name(hidden, "moe_cache_atomic_hidden");
    ggml_set_name(result.provider_out, "moe_cache_atomic_down");
    ggml_set_name(result.out, "moe_cache_atomic_downstream_sentinel");
    result.graph = ggml_new_graph(result.ctx);
    ggml_build_forward_expand(result.graph, result.out);
    result.buffer = ggml_backend_alloc_ctx_tensors(result.ctx, cpu);
    if (result.buffer) {
        ggml_backend_tensor_memset(zero, 0, 0, ggml_nbytes(zero));
    }
    return result;
}

static test_graph make_static_qualification_graph(
        ggml_backend_t cpu,
        ggml_tensor * up_weights,
        ggml_tensor * gate_weights,
        ggml_tensor * down_weights,
        ggml_tensor * activations,
        ggml_tensor * ids) {
    const ggml_init_params params = {
        28 * ggml_tensor_overhead() + ggml_graph_overhead(),
        nullptr, true,
    };
    test_graph result;
    result.ctx = ggml_init(params);
    if (!result.ctx) {
        return result;
    }
    auto branch = [&](const char * suffix) {
        ggml_tensor * up = ggml_mul_mat_id(
                result.ctx, up_weights, activations, ids);
        ggml_tensor * gate = ggml_mul_mat_id(
                result.ctx, gate_weights, activations, ids);
        ggml_tensor * hidden = ggml_swiglu_split(result.ctx, gate, up);
        ggml_tensor * down = ggml_mul_mat_id(
                result.ctx, down_weights, hidden, ids);
        ggml_set_name(up, (std::string("moe_static_qual_up_") + suffix).c_str());
        ggml_set_name(gate, (std::string("moe_static_qual_gate_") + suffix).c_str());
        ggml_set_name(hidden, (std::string("moe_static_qual_hidden_") + suffix).c_str());
        ggml_set_name(down, (std::string("moe_static_qual_down_") + suffix).c_str());
        return std::pair<ggml_tensor *, ggml_tensor *>(hidden, down);
    };
    const auto first = branch("first");
    const auto second = branch("second");
    result.managed_stage_out = second.first;
    result.provider_out = second.second;
    ggml_tensor * combined = ggml_add(
            result.ctx, first.second, second.second);
    ggml_tensor * zero = ggml_dup_tensor(result.ctx, combined);
    result.out = ggml_add(result.ctx, combined, zero);
    ggml_set_name(result.out, "moe_static_qualification_downstream");
    result.graph = ggml_new_graph(result.ctx);
    ggml_build_forward_expand(result.graph, result.out);
    result.buffer = ggml_backend_alloc_ctx_tensors(result.ctx, cpu);
    if (result.buffer) {
        ggml_backend_tensor_memset(zero, 0, 0, ggml_nbytes(zero));
    }
    return result;
}

static test_graph make_clamped_fused_graph(
        ggml_backend_t cpu,
        ggml_tensor * up_weights,
        ggml_tensor * gate_weights,
        ggml_tensor * activations,
        ggml_tensor * ids) {
    ggml_init_params params = {
        16 * ggml_tensor_overhead() + ggml_graph_overhead(),
        nullptr,
        true,
    };
    test_graph result;
    result.ctx = ggml_init(params);
    if (!result.ctx) {
        return result;
    }
    ggml_tensor * up = ggml_mul_mat_id(
            result.ctx, up_weights, activations, ids);
    ggml_tensor * gate = ggml_mul_mat_id(
            result.ctx, gate_weights, activations, ids);
    ggml_tensor * up_clamped =
        ggml_clamp(result.ctx, up, -0.25f, 0.25f);
    ggml_tensor * gate_clamped = ggml_clamp(
            result.ctx, gate,
            -std::numeric_limits<float>::infinity(), 0.20f);
    result.out = ggml_swiglu_split(
            result.ctx, gate_clamped, up_clamped);
    ggml_set_name(up, "moe_cache_clamped_up");
    ggml_set_name(gate, "moe_cache_clamped_gate");
    ggml_set_name(up_clamped, "moe_cache_clamped_up_limit");
    ggml_set_name(gate_clamped, "moe_cache_clamped_gate_limit");
    ggml_set_name(result.out, "moe_cache_clamped_out");
    result.graph = ggml_new_graph(result.ctx);
    ggml_build_forward_expand(result.graph, result.out);
    result.buffer = ggml_backend_alloc_ctx_tensors(result.ctx, cpu);
    return result;
}

static void free_graph(test_graph & graph) {
    if (graph.buffer) {
        ggml_backend_buffer_free(graph.buffer);
    }
    if (graph.ctx) {
        ggml_free(graph.ctx);
    }
    graph = {};
}

static bool run_scenario(
        const char * name,
        const char * fail_stage,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        const std::vector<float> & reference,
        log_capture & capture,
        const char * max_batch = "1",
        const char * required_field = nullptr,
        const char * dedicated_mmv = "1") {
    configure_cache(fail_stage, max_batch, dedicated_mmv);
    capture.clear();

    ggml_backend_t backends[] = { cuda, cpu };
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!scheduler) {
        fprintf(stderr, "%s: failed to create scheduler\n", name);
        return false;
    }
    ggml_backend_sched_set_tensor_backend(scheduler, graph.out, cpu);
    if (!ggml_backend_sched_alloc_graph(scheduler, graph.graph) ||
        ggml_backend_sched_get_tensor_backend(scheduler, graph.out) != cpu) {
        fprintf(stderr, "%s: MUL_MAT_ID was not assigned to CPU\n", name);
        ggml_backend_sched_free(scheduler);
        return false;
    }

    bool output_ok = true;
    bool live_hit = false;
    std::vector<float> actual(reference.size());
    for (int step = 0; step < max_steps; step++) {
        const enum ggml_status status =
            ggml_backend_sched_graph_compute(scheduler, graph.graph);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: graph compute failed at step %d: %s\n",
                    name, step, ggml_status_to_string(status));
            output_ok = false;
            break;
        }
        ggml_backend_tensor_get(
                graph.out, actual.data(), 0, actual.size() * sizeof(float));
        if (!compare_output(reference, actual, 5e-4)) {
            fprintf(stderr, "%s: output mismatch at step %d\n", name, step);
            output_ok = false;
            break;
        }
        if (!fail_stage && has_positive_field(capture.get(), "hits=")) {
            live_hit = true;
        }
        if (step >= 64) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    ggml_backend_sched_free(scheduler);
    const std::string log = capture.get();
    bool stage_ok = false;
    if (!fail_stage) {
        stage_ok = live_hit &&
            log.find("[moe-cache] enabled:") != std::string::npos &&
            max_field_value(log, "dispatch-fail=") == 0 &&
            max_field_value(log, "collect-fail=") == 0 &&
            (!required_field || has_positive_field(log, required_field));
    } else if (strcmp(fail_stage, "dispatch") == 0) {
        stage_ok = has_positive_field(log, "dispatch-fail=");
    } else if (strcmp(fail_stage, "collect") == 0) {
        stage_ok = has_positive_field(log, "collect-fail=");
    } else if (strcmp(fail_stage, "insert") == 0) {
        stage_ok = has_positive_field(log, "fill-fail=");
    } else if (strcmp(fail_stage, "slab") == 0) {
        stage_ok = log.find("allocation failed") != std::string::npos;
    }
    if (required_field) {
        stage_ok &= has_positive_field(log, required_field);
    }
    if (!stage_ok) {
        fprintf(stderr, "%s: cache stage was not observed\n%s", name, log.c_str());
    }
    printf("%s: %s\n", name, output_ok && stage_ok ? "OK" : "FAIL");
    return output_ok && stage_ok;
}

static bool run_managed_error_scenario(
        const char * name,
        const char * fail_stage,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * managed_weight,
        log_capture & capture,
        bool fused) {
    configure_cache(fail_stage);
    capture.clear();
    if (fused && !graph.managed_stage_out) {
        return false;
    }
    ggml_backend_t backends[] = {cuda, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool ok = scheduler && ggml_backend_sched_alloc_graph(scheduler, graph.graph);
    if (ok) {
        ok &= ggml_backend_sched_get_tensor_backend(scheduler, graph.out) == cpu;
        ok &= ggml_backend_sched_get_tensor_backend(scheduler, managed_weight) == cpu;
    }
    std::vector<float> sentinel(ggml_nelements(graph.out), 1234.5f);
    std::vector<float> provider_sentinel(
            graph.provider_out ? ggml_nelements(graph.provider_out) : 0, 2345.5f);
    std::vector<float> stage_sentinel(
            graph.managed_stage_out ? ggml_nelements(graph.managed_stage_out) : 0,
            3456.5f);
    bool failed = false;
    for (int step = 0; ok && step < max_steps; step++) {
        ggml_backend_tensor_set(graph.out, sentinel.data(), 0,
                sentinel.size() * sizeof(float));
        if (graph.provider_out) {
            ggml_backend_tensor_set(graph.provider_out,
                    provider_sentinel.data(), 0,
                    provider_sentinel.size() * sizeof(float));
        }
        if (graph.managed_stage_out) {
            ggml_backend_tensor_set(graph.managed_stage_out,
                    stage_sentinel.data(), 0,
                    stage_sentinel.size() * sizeof(float));
        }
        const ggml_status status =
            ggml_backend_sched_graph_compute(scheduler, graph.graph);
        if (status != GGML_STATUS_SUCCESS) {
            failed = true;
            std::vector<float> actual(sentinel.size());
            ggml_backend_tensor_get(graph.out, actual.data(), 0,
                    actual.size() * sizeof(float));
            ok &= actual == sentinel;
            if (graph.provider_out) {
                std::vector<float> provider_actual(provider_sentinel.size());
                ggml_backend_tensor_get(graph.provider_out,
                        provider_actual.data(), 0,
                        provider_actual.size() * sizeof(float));
                ok &= provider_actual == provider_sentinel;
            }
            if (graph.managed_stage_out) {
                std::vector<float> stage_actual(stage_sentinel.size());
                ggml_backend_tensor_get(graph.managed_stage_out,
                        stage_actual.data(), 0,
                        stage_actual.size() * sizeof(float));
                ok &= stage_actual == stage_sentinel;
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (scheduler) {
        ggml_backend_sched_free(scheduler);
    }
    const std::string log = capture.get();
    bool stage_seen = strcmp(fail_stage, "prepare") == 0 ||
        strcmp(fail_stage, "managed-begin") == 0 ||
        strcmp(fail_stage, "dormant") == 0;
    if (strstr(fail_stage, "dispatch") != nullptr) {
        stage_seen = has_positive_field(log, "dispatch-fail=");
    } else if (strstr(fail_stage, "collect") != nullptr) {
        stage_seen = has_positive_field(log, "collect-fail=");
    } else if (strcmp(fail_stage, "insert") == 0) {
        stage_seen = has_positive_field(log, "fill-fail=");
    }
    ok &= failed && stage_seen;
    printf("%s: %s\n", name, ok ? "OK" : "FAIL");
    if (!ok) {
        fprintf(stderr, "%s did not fail closed\n%s", name, log.c_str());
    }
    return ok;
}

static bool run_malformed_provider_scenario(
        const char * name,
        int classification_value,
        bool malformed_row,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * managed_weight) {
    configure_cache(nullptr);
    ggml_backend_t backends[] = {cuda, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool ok = scheduler && ggml_backend_sched_alloc_graph(scheduler, graph.graph);
    if (ok) {
        ok &= ggml_backend_sched_get_tensor_backend(scheduler, managed_weight) == cpu;
    }

    std::vector<float> output_sentinel(
            ggml_nelements(graph.out), 6123.5f);
    std::vector<float> provider_sentinel(
            ggml_nelements(graph.provider_out), 7123.5f);
    ggml_backend_tensor_set(graph.out, output_sentinel.data(), 0,
            output_sentinel.size() * sizeof(float));
    ggml_backend_tensor_set(graph.provider_out, provider_sentinel.data(), 0,
            provider_sentinel.size() * sizeof(float));

    saved_classify = ggml_moe_cache.classify;
    saved_managed_plan = ggml_moe_cache.managed_plan;
    if (malformed_row) {
        ggml_moe_cache.managed_plan = plan_malformed_location;
    } else {
        malformed_classification =
            (enum ggml_moe_provider_status)classification_value;
        ggml_moe_cache.classify = classify_malformed;
    }
    const ggml_status status = ok
        ? ggml_backend_sched_graph_compute(scheduler, graph.graph)
        : GGML_STATUS_FAILED;
    ggml_moe_cache.classify = saved_classify;
    ggml_moe_cache.managed_plan = saved_managed_plan;
    saved_classify = nullptr;
    saved_managed_plan = nullptr;

    std::vector<float> output_actual(output_sentinel.size());
    std::vector<float> provider_actual(provider_sentinel.size());
    ggml_backend_tensor_get(graph.out, output_actual.data(), 0,
            output_actual.size() * sizeof(float));
    ggml_backend_tensor_get(graph.provider_out, provider_actual.data(), 0,
            provider_actual.size() * sizeof(float));
    ok &= status == GGML_STATUS_FAILED;
    ok &= output_actual == output_sentinel;
    ok &= provider_actual == provider_sentinel;
    if (scheduler) {
        ggml_backend_sched_free(scheduler);
    }
    printf("%s: %s\n", name, ok ? "OK" : "FAIL");
    if (!ok) {
        fprintf(stderr, "%s did not reject malformed provider metadata\n", name);
    }
    return ok;
}

static bool run_managed_unregister_lifetime(
        const char * name,
        const char * hold_stage,
        bool warm_mixed,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * weights,
        ggml_tensor * ids,
        void * inventory_owner,
        const ggml_moe_expert_inventory_group & inventory_group,
        log_capture & capture) {
    configure_cache(hold_stage);
    capture.clear();
    ggml_backend_t backends[] = {cuda, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool ok = scheduler && ggml_backend_sched_alloc_graph(scheduler, graph.graph);
    ok &= scheduler &&
        ggml_backend_sched_get_tensor_backend(scheduler, weights) == cpu;

    const int32_t warm_ids[n_used] = {0, 0};
    const int32_t mixed_ids[n_used] = {0, (int32_t)n_expert - 1};
    if (ok && warm_mixed) {
        ggml_backend_tensor_set(ids, warm_ids, 0, sizeof(warm_ids));
        for (int step = 0; step < 48; step++) {
            if (ggml_backend_sched_graph_compute(scheduler, graph.graph) !=
                    GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (has_positive_field(capture.get(), "managed-gpu=")) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ok &= has_positive_field(capture.get(), "managed-gpu=");
    }

    const int32_t * route = warm_mixed ? mixed_ids : warm_ids;
    ggml_backend_tensor_set(ids, route, 0, sizeof(warm_ids));
    set_env("GGML_CUDA_MOE_CACHE", "0");
    std::vector<float> reference(ggml_nelements(graph.out));
    if (ok) {
        ok &= ggml_backend_graph_compute(cpu, graph.graph) ==
            GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(graph.out, reference.data(), 0,
                    reference.size() * sizeof(float));
        }
    }
    set_env("GGML_CUDA_MOE_CACHE", "1");
    capture.clear();

    set_env("GGML_MOE_PROVIDER_TEST_HOLD_RAM_WORKER", "1");
    std::atomic<int> compute_status{GGML_STATUS_FAILED};
    std::atomic<bool> compute_done{false};
    std::thread compute_thread([&] {
        compute_status.store(ggml_backend_sched_graph_compute(
                scheduler, graph.graph));
        compute_done.store(true);
    });
    const char * marker = warm_mixed
        ? "test source hold active: mixed"
        : "test source hold active: all-host";
    ok &= capture.wait_for(
            marker, compute_done, std::chrono::milliseconds(5000));

    std::atomic<bool> unregister_done{false};
    ggml_moe_expert_store_status unregister_status =
        GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT;
    std::thread unregister_thread([&] {
        unregister_status =
            ggml_moe_expert_inventory_unregister_model(inventory_owner);
        unregister_done.store(true);
    });
    ok &= capture.wait_for(
            "CPU test RAM worker hold active", unregister_done,
            std::chrono::milliseconds(5000));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    ok &= !unregister_done.load();
    compute_thread.join();
    unregister_thread.join();
    set_env("GGML_MOE_PROVIDER_TEST_HOLD_RAM_WORKER", nullptr);
    ok &= compute_status.load() == GGML_STATUS_SUCCESS;
    ok &= unregister_status == GGML_MOE_EXPERT_STORE_OK;
    std::vector<float> actual(reference.size());
    ggml_backend_tensor_get(graph.out, actual.data(), 0,
            actual.size() * sizeof(float));
    ok &= compare_output(reference, actual, 5e-4);
    if (scheduler) {
        ggml_backend_sched_free(scheduler);
    }
    ok &= ggml_moe_expert_inventory_register(&inventory_group) ==
        GGML_MOE_EXPERT_STORE_OK;
    const int32_t initial_ids[n_used] = {0, 1};
    ggml_backend_tensor_set(ids, initial_ids, 0, sizeof(initial_ids));
    printf("%s: %s\n", name, ok ? "OK" : "FAIL");
    if (!ok) {
        fprintf(stderr, "%s did not retain managed sources\n%s",
                name, capture.get().c_str());
    }
    return ok;
}

static bool run_atomic_bundle_shadow(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * ids,
        log_capture & capture) {
    const char * shadow = getenv("GGML_CUDA_MOE_EXPERT_STORE_SHADOW");
    if (!shadow || strcmp(shadow, "1") != 0) {
        printf("cache-atomic-mixed-route: SKIP (shadow disabled)\n");
        return true;
    }
    constexpr int routes = (int)(n_expert / n_used);
    std::vector<std::vector<float>> references(
            routes, std::vector<float>(ggml_nelements(graph.out)));
    for (int route = 0; route < routes; route++) {
        const int32_t ids_data[n_used] = {
            (int32_t)(route * n_used),
            (int32_t)(route * n_used + 1),
        };
        ggml_backend_tensor_set(ids, ids_data, 0, sizeof(ids_data));
        set_env("GGML_CUDA_MOE_CACHE", "0");
        if (ggml_backend_graph_compute(cpu, graph.graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "cache-atomic-bundle: CPU reference failed for route %d\n", route);
            return false;
        }
        ggml_backend_tensor_get(
                graph.out, references[route].data(), 0,
                references[route].size() * sizeof(float));
    }

    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "2");
    capture.clear();
    ggml_backend_t backends[] = {cuda, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!scheduler) {
        fprintf(stderr, "cache-atomic-bundle: failed to create scheduler\n");
        return false;
    }
    ggml_backend_sched_set_tensor_backend(scheduler, graph.out, cpu);
    bool ok = ggml_backend_sched_alloc_graph(scheduler, graph.graph) &&
        ggml_backend_sched_get_tensor_backend(scheduler, graph.out) == cpu;
    std::vector<float> actual(ggml_nelements(graph.out));
    for (int step = 0; ok && step < max_steps; step++) {
        const int route = step % routes;
        const int32_t ids_data[n_used] = {
            (int32_t)(route * n_used),
            (int32_t)(route * n_used + 1),
        };
        ggml_backend_tensor_set(ids, ids_data, 0, sizeof(ids_data));
        const ggml_status status =
            ggml_backend_sched_graph_compute(scheduler, graph.graph);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "cache-atomic-bundle: graph compute failed at step %d\n", step);
            ok = false;
            break;
        }
        ggml_backend_tensor_get(
                graph.out, actual.data(), 0, actual.size() * sizeof(float));
        if (!compare_output(references[route], actual, 2e-3)) {
            fprintf(stderr, "cache-atomic-bundle: output mismatch at step %d\n", step);
            ok = false;
            break;
        }
        if (step >= 64) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ggml_backend_sched_free(scheduler);
    const int32_t initial_ids[n_used] = {0, 1};
    ggml_backend_tensor_set(ids, initial_ids, 0, sizeof(initial_ids));

    const std::string log = capture.get();
    const bool observed =
        has_positive_field(log, "atomic-registrations=") &&
        has_positive_field(log, "atomic-complete=") &&
        has_positive_field(log, "replacement-release=") &&
        has_positive_field(log, "evictions=");
    if (!observed) {
        fprintf(stderr, "cache-atomic-mixed-route: atomic shadow activity was incomplete\n%s",
                log.c_str());
    }
    printf("cache-atomic-mixed-route: %s\n", ok && observed ? "OK" : "FAIL");
    return ok && observed;
}

static bool run_shadow_model_churn(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * ids,
        int * owner,
        const ggml_moe_expert_inventory_group & group,
        log_capture & capture) {
    const char * shadow = getenv("GGML_CUDA_MOE_EXPERT_STORE_SHADOW");
    if (!shadow || strcmp(shadow, "1") != 0) {
        printf("cache-shadow-model-churn: SKIP (shadow disabled)\n");
        return true;
    }
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "2");
    capture.clear();
    ggml_backend_t backends[] = {cuda, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    bool ok = scheduler &&
        ggml_backend_sched_alloc_graph(scheduler, graph.graph);
    auto drive = [&] {
        for (int step = 0; ok && step < max_steps; step++) {
            const int route = step % (int)(n_expert / n_used);
            const int32_t route_ids[n_used] = {
                (int32_t)(route * n_used),
                (int32_t)(route * n_used + 1),
            };
            ggml_backend_tensor_set(ids, route_ids, 0, sizeof(route_ids));
            ok &= ggml_backend_sched_graph_compute(scheduler, graph.graph) ==
                GGML_STATUS_SUCCESS;
            if (step >= 64) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    };
    drive();

    struct ggml_moe_expert_inventory_snapshot before = {};
    ok &= ggml_moe_expert_inventory_snapshot(owner, &before) ==
        GGML_MOE_EXPERT_STORE_OK;
    ok &= ggml_moe_expert_inventory_unregister_model(owner) ==
        GGML_MOE_EXPERT_STORE_OK;
    ok &= ggml_moe_expert_inventory_register(&group) ==
        GGML_MOE_EXPERT_STORE_OK;
    struct ggml_moe_expert_inventory_snapshot after = {};
    ok &= ggml_moe_expert_inventory_snapshot(owner, &after) ==
        GGML_MOE_EXPERT_STORE_OK;
    ok &= before.model_serial != after.model_serial;
    drive();
    ok &= ggml_moe_expert_inventory_unregister_model(owner) ==
        GGML_MOE_EXPERT_STORE_OK;

    if (scheduler) {
        ggml_backend_sched_free(scheduler);
    }
    const std::string log = capture.get();
    const bool observed =
        has_positive_field(log, "atomic-complete=") &&
        max_field_value(log, "model-cleanups=") >= 2 &&
        log.find("bundles=0") != std::string::npos &&
        log.find("atomic expert-store shadow disabled") == std::string::npos;
    ok &= observed;
    // Leave the shared fixture registered for the remaining test teardown.
    ok &= ggml_moe_expert_inventory_register(&group) ==
        GGML_MOE_EXPERT_STORE_OK;
    const int32_t initial_ids[n_used] = {0, 1};
    ggml_backend_tensor_set(ids, initial_ids, 0, sizeof(initial_ids));
    if (!observed) {
        fprintf(stderr, "cache-shadow-model-churn cleanup was incomplete\n%s",
                log.c_str());
    }
    printf("cache-shadow-model-churn: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_managed_prefill_boundary(
        int64_t n_tokens,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        ggml_tensor * weights,
        log_capture & capture) {
    const ggml_init_params params = {
        6 * ggml_tensor_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    constexpr int64_t top_k = 8;
    ggml_tensor * ids = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * acts = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, n_in, top_k, n_tokens);
    ggml_set_name(ids, "managed_prefill_ids");
    ggml_set_name(acts, "managed_prefill_acts");
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }
    std::vector<int32_t> id_data((size_t)top_k * n_tokens);
    for (int64_t token = 0; token < n_tokens; token++) {
        for (int64_t id = 0; id < top_k; id++) {
            id_data[(size_t)token * top_k + id] =
                (int32_t)((token * 13 + id * 7) % n_expert);
        }
    }
    std::vector<float> act_data(ggml_nelements(acts));
    for (size_t index = 0; index < act_data.size(); index++) {
        act_data[index] = 0.17f * std::sin((float)index * 0.013f) -
            0.11f * std::cos((float)index * 0.021f);
    }
    ggml_backend_tensor_set(ids, id_data.data(), 0,
            id_data.size() * sizeof(id_data[0]));
    ggml_backend_tensor_set(acts, act_data.data(), 0,
            act_data.size() * sizeof(act_data[0]));
    test_graph graph = make_graph(cpu, weights, acts, ids);
    bool ok = graph.ctx && graph.buffer;
    std::vector<float> reference(ggml_nelements(graph.out));
    if (ok) {
        set_env("GGML_CUDA_MOE_CACHE", "0");
        ok = ggml_backend_graph_compute(cpu, graph.graph) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(graph.out, reference.data(), 0,
                    reference.size() * sizeof(float));
        }
    }

    configure_cache(nullptr);
    capture.clear();
    ggml_backend_t backends[] = {cuda, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ok &= scheduler && ggml_backend_sched_alloc_graph(scheduler, graph.graph);
    if (ok) {
        ok &= ggml_backend_sched_get_tensor_backend(scheduler, graph.out) == cpu;
        ok &= ggml_backend_sched_get_tensor_backend(scheduler, weights) == cpu;
    }
    std::vector<float> actual(reference.size());
    const int steps = n_tokens == 8 ? 32 : 10;
    for (int step = 0; ok && step < steps; step++) {
        ok &= ggml_backend_sched_graph_compute(scheduler, graph.graph) ==
            GGML_STATUS_SUCCESS;
        if (!ok) {
            break;
        }
        ggml_backend_tensor_get(graph.out, actual.data(), 0,
                actual.size() * sizeof(float));
        ok &= compare_output(reference, actual, 2e-3);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (scheduler) {
        ggml_backend_sched_free(scheduler);
    }
    const std::string log = capture.get();
    const bool observed = has_positive_field(log, "prefill-probes=") &&
        has_positive_field(log, "prefill-admit=") &&
        has_positive_field(log, "prefill-hits=") &&
        has_positive_field(log, "prefill-chunks=") &&
        has_positive_field(log, "managed-ram=") &&
        has_positive_field(log, "managed-gpu=") &&
        has_positive_field(log, "managed-all-host=") &&
        (n_tokens != 8 || has_positive_field(log, "managed-all-gpu=")) &&
        (n_tokens <= 8 || has_positive_field(log, "managed-mixed=")) &&
        log.find("bypassing") == std::string::npos;
    ok &= observed;
    printf("cache-managed-prefill-%lld: %s\n",
            (long long)n_tokens, ok ? "OK" : "FAIL");
    if (n_tokens == 8) {
        printf("cache-managed-all-host-all-gpu: %s\n", ok ? "OK" : "FAIL");
    } else if (n_tokens == 129) {
        printf("cache-managed-mixed: %s\n", ok ? "OK" : "FAIL");
    }
    if (!observed) {
        fprintf(stderr, "managed prefill participation missing for %lld tokens\n%s",
                (long long)n_tokens, log.c_str());
    }
    free_graph(graph);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool run_multi_token_scenario(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        ggml_tensor * weights,
        ggml_tensor * gate_weights,
        log_capture & capture) {
    const ggml_init_params params = {
        4 * ggml_tensor_overhead(),
        nullptr,
        true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "cache-multi-token: failed to create tensor context\n");
        return false;
    }

    ggml_tensor * ids = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, multi_n_used, multi_n_tokens);
    ggml_tensor * activations = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, n_in, 1, multi_n_tokens);
    ggml_set_name(ids, "moe_cache_multi_token_ids");
    ggml_set_name(activations, "moe_cache_multi_token_activations");

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer) {
        fprintf(stderr, "cache-multi-token: failed to allocate CPU tensors\n");
        ggml_free(ctx);
        return false;
    }

    std::vector<int32_t> ids_data(multi_n_used * multi_n_tokens);
    for (int64_t token = 0; token < multi_n_tokens; token++) {
        for (int64_t id = 0; id < multi_n_used; id++) {
            ids_data[token * multi_n_used + id] =
                (int32_t) ((token * 7 + id * 3) % n_expert);
        }
    }
    ggml_backend_tensor_set(
            ids, ids_data.data(), 0,
            ids_data.size() * sizeof(ids_data[0]));

    std::vector<float> activation_data(ggml_nelements(activations));
    for (size_t index = 0; index < activation_data.size(); index++) {
        activation_data[index] =
            0.31f * std::sin((float) index * 0.053f) -
            0.12f * std::cos((float) index * 0.089f);
    }
    ggml_backend_tensor_set(
            activations, activation_data.data(), 0,
            activation_data.size() * sizeof(float));

    test_graph graph = make_graph(cpu, weights, activations, ids);
    test_graph fused_graph = make_fused_graph(
            cpu, weights, gate_weights, activations, ids);
    test_graph clamped_fused_graph = make_clamped_fused_graph(
            cpu, weights, gate_weights, activations, ids);
    bool ok = graph.ctx && graph.buffer &&
        fused_graph.ctx && fused_graph.buffer &&
        clamped_fused_graph.ctx && clamped_fused_graph.buffer;
    if (!ok) {
        fprintf(stderr, "cache-multi-token: failed to create graphs\n");
    } else {
        set_env("GGML_CUDA_MOE_CACHE", "0");
        auto make_reference = [&](const char * name, test_graph & test,
                                  std::vector<float> & reference) {
            if (ggml_backend_graph_compute(cpu, test.graph) !=
                    GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: CPU reference compute failed\n", name);
                return false;
            }
            reference.resize(ggml_nelements(test.out));
            ggml_backend_tensor_get(
                    test.out, reference.data(), 0,
                    reference.size() * sizeof(float));
            return true;
        };
        std::vector<float> reference;
        std::vector<float> fused_reference;
        std::vector<float> clamped_fused_reference;
        ok = make_reference("cache-multi-token", graph, reference) &&
            make_reference(
                    "cache-fused-multi-token", fused_graph,
                    fused_reference) &&
            make_reference(
                    "cache-fused-clamped-multi-token",
                    clamped_fused_graph, clamped_fused_reference);
        ok = ok && run_scenario(
                "cache-multi-token", nullptr, cuda, cpu,
                graph, reference, capture, nullptr, "act-dedup=");
        ok = ok && run_scenario(
                "cache-fused-multi-token", nullptr, cuda, cpu,
                fused_graph, fused_reference, capture,
                nullptr, "fusion-nodes=");
        ok = ok && run_scenario(
                "cache-fused-clamped-multi-token", nullptr, cuda, cpu,
                clamped_fused_graph, clamped_fused_reference, capture,
                nullptr, "fusion-nodes=");
    }

    free_graph(clamped_fused_graph);
    free_graph(fused_graph);
    free_graph(graph);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

struct mxfp4_fixture {
    ggml_context * ctx = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    test_graph graph;
    std::vector<float> reference;
};

static void free_mxfp4_fixture(mxfp4_fixture & fixture) {
    free_graph(fixture.graph);
    if (fixture.buffer) {
        ggml_backend_buffer_free(fixture.buffer);
    }
    if (fixture.ctx) {
        ggml_free(fixture.ctx);
    }
    fixture = {};
}

static bool init_mxfp4_fixture(
        const char * name,
        const char * weight_name,
        int64_t mxfp4_n_in,
        int64_t mxfp4_n_out,
        ggml_backend_t cpu,
        mxfp4_fixture & fixture) {
    const ggml_init_params params = {
        8 * ggml_tensor_overhead(),
        nullptr,
        true,
    };
    fixture.ctx = ggml_init(params);
    if (!fixture.ctx) {
        fprintf(stderr, "%s: failed to create tensor context\n", name);
        return false;
    }

    fixture.weights = ggml_new_tensor_3d(
            fixture.ctx, GGML_TYPE_MXFP4,
            mxfp4_n_in, mxfp4_n_out, n_expert);
    ggml_tensor * ids = ggml_new_tensor_2d(
            fixture.ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * activations = ggml_new_tensor_3d(
            fixture.ctx, GGML_TYPE_F32, mxfp4_n_in, 1, n_tokens);
    ggml_set_name(fixture.weights, weight_name);
    ggml_set_name(ids, "moe_cache_mxfp4_ids");
    ggml_set_name(activations, "moe_cache_mxfp4_activations");

    fixture.buffer = ggml_backend_alloc_ctx_tensors(fixture.ctx, cpu);
    if (!fixture.buffer) {
        fprintf(stderr, "%s: failed to allocate CPU tensors\n", name);
        free_mxfp4_fixture(fixture);
        return false;
    }
    ggml_backend_buffer_set_usage(
            fixture.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> weights_f32(ggml_nelements(fixture.weights));
    for (size_t index = 0; index < weights_f32.size(); index++) {
        weights_f32[index] =
            0.18f * std::sin((float) (index % 991) * 0.023f) +
            0.07f * std::cos((float) (index % 421) * 0.037f);
    }
    std::vector<uint8_t> weights_mxfp4(ggml_nbytes(fixture.weights));
    const size_t quantized = ggml_quantize_chunk(
            GGML_TYPE_MXFP4, weights_f32.data(), weights_mxfp4.data(),
            0, mxfp4_n_out * n_expert, mxfp4_n_in, nullptr);
    if (quantized != weights_mxfp4.size()) {
        fprintf(stderr, "%s: unexpected quantized size: %zu != %zu\n",
                name, quantized, weights_mxfp4.size());
        free_mxfp4_fixture(fixture);
        return false;
    }
    ggml_backend_tensor_set(
            fixture.weights, weights_mxfp4.data(), 0, weights_mxfp4.size());

    const int32_t ids_data[n_used] = { 0, 1 };
    ggml_backend_tensor_set(ids, ids_data, 0, sizeof(ids_data));
    std::vector<float> activation_data(ggml_nelements(activations));
    for (size_t index = 0; index < activation_data.size(); index++) {
        activation_data[index] =
            0.45f * std::sin((float) index * 0.061f) -
            0.16f * std::cos((float) index * 0.097f);
    }
    ggml_backend_tensor_set(
            activations, activation_data.data(), 0,
            activation_data.size() * sizeof(float));

    fixture.graph = make_graph(
            cpu, fixture.weights, activations, ids);
    if (!fixture.graph.ctx || !fixture.graph.buffer) {
        fprintf(stderr, "%s: failed to create graph\n", name);
        free_mxfp4_fixture(fixture);
        return false;
    }

    set_env("GGML_CUDA_MOE_CACHE", "0");
    if (ggml_backend_graph_compute(cpu, fixture.graph.graph) !=
            GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: CPU reference compute failed\n", name);
        free_mxfp4_fixture(fixture);
        return false;
    }
    fixture.reference.resize(ggml_nelements(fixture.graph.out));
    ggml_backend_tensor_get(
            fixture.graph.out, fixture.reference.data(), 0,
            fixture.reference.size() * sizeof(float));
    return true;
}

static bool run_mxfp4_shared_pool(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        log_capture & capture) {
    mxfp4_fixture up;
    mxfp4_fixture down;
    bool initialized = init_mxfp4_fixture(
            "cache-mxfp4-up", "blk.6.ffn_up_exps.weight",
            n_in, n_out, cpu, up);
    initialized = initialized && init_mxfp4_fixture(
            "cache-mxfp4-down", "blk.6.ffn_down_exps.weight",
            n_out, n_in, cpu, down);
    if (!initialized) {
        free_mxfp4_fixture(up);
        free_mxfp4_fixture(down);
        return false;
    }
    if (ggml_nbytes(up.weights) != ggml_nbytes(down.weights)) {
        fprintf(stderr, "cache-mxfp4-shared-pool: expert sizes differ\n");
        free_mxfp4_fixture(up);
        free_mxfp4_fixture(down);
        return false;
    }

    configure_cache(nullptr);
    capture.clear();
    ggml_backend_t backends[] = { cuda, cpu };
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!scheduler) {
        fprintf(stderr, "cache-mxfp4-shared-pool: failed to create scheduler\n");
        free_mxfp4_fixture(up);
        free_mxfp4_fixture(down);
        return false;
    }

    auto run_orientation = [&](const char * name, mxfp4_fixture & fixture,
                               long long hits_before) {
        ggml_backend_sched_reset(scheduler);
        ggml_backend_sched_set_tensor_backend(
                scheduler, fixture.graph.out, cpu);
        if (!ggml_backend_sched_alloc_graph(
                    scheduler, fixture.graph.graph) ||
            ggml_backend_sched_get_tensor_backend(
                    scheduler, fixture.graph.out) != cpu) {
            fprintf(stderr, "%s: MUL_MAT_ID was not assigned to CPU\n", name);
            return false;
        }

        std::vector<float> actual(fixture.reference.size());
        for (int step = 0; step < max_steps; step++) {
            const enum ggml_status status =
                ggml_backend_sched_graph_compute(
                        scheduler, fixture.graph.graph);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: graph compute failed at step %d: %s\n",
                        name, step, ggml_status_to_string(status));
                return false;
            }
            ggml_backend_tensor_get(
                    fixture.graph.out, actual.data(), 0,
                    actual.size() * sizeof(float));
            if (!compare_output(fixture.reference, actual, 5e-4)) {
                fprintf(stderr, "%s: output mismatch at step %d\n", name, step);
                return false;
            }
            const std::string live_log = capture.get();
            if (max_field_value(live_log, "hits=") > hits_before) {
                return max_field_value(live_log, "dispatch-fail=") == 0 &&
                       max_field_value(live_log, "collect-fail=") == 0;
            }
            if (step >= 64) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        fprintf(stderr, "%s: cache hit was not observed\n", name);
        return false;
    };

    const bool up_ok = run_orientation("cache-mxfp4-up", up, 0);
    const long long up_hits = max_field_value(capture.get(), "hits=");
    const bool down_ok = up_ok &&
        run_orientation("cache-mxfp4-down", down, up_hits);
    ggml_backend_sched_free(scheduler);

    const std::string log = capture.get();
    const bool one_pool = count_occurrences(log, " pool[") == 1;
    const bool no_failures =
        max_field_value(log, "dispatch-fail=") == 0 &&
        max_field_value(log, "collect-fail=") == 0;
    if (!one_pool) {
        fprintf(stderr,
                "cache-mxfp4-shared-pool: expected one shared pool\n%s",
                log.c_str());
    }
    const bool ok = up_ok && down_ok && one_pool && no_failures;
    printf("cache-mxfp4-shared-pool: %s\n", ok ? "OK" : "FAIL");
    free_mxfp4_fixture(up);
    free_mxfp4_fixture(down);
    return ok;
}

static bool run_invalidation_scenario(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * weights,
        const std::vector<uint8_t> & replacement_row,
        const std::vector<float> & old_reference,
        log_capture & capture) {
    configure_cache(nullptr);
    capture.clear();

    ggml_backend_t backends[] = { cuda, cpu };
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!scheduler) {
        fprintf(stderr, "cache-invalidate: failed to create scheduler\n");
        return false;
    }
    ggml_backend_sched_set_tensor_backend(scheduler, graph.out, cpu);
    if (!ggml_backend_sched_alloc_graph(scheduler, graph.graph) ||
        ggml_backend_sched_get_tensor_backend(scheduler, graph.out) != cpu) {
        fprintf(stderr, "cache-invalidate: MUL_MAT_ID was not assigned to CPU\n");
        ggml_backend_sched_free(scheduler);
        return false;
    }

    std::vector<float> actual(old_reference.size());
    long long hits_before = -1;
    bool output_ok = true;
    for (int step = 0; step < max_steps; step++) {
        const enum ggml_status status =
            ggml_backend_sched_graph_compute(scheduler, graph.graph);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "cache-invalidate: warmup failed at step %d: %s\n",
                    step, ggml_status_to_string(status));
            output_ok = false;
            break;
        }
        ggml_backend_tensor_get(
                graph.out, actual.data(), 0, actual.size() * sizeof(float));
        if (!compare_output(old_reference, actual, 5e-4)) {
            fprintf(stderr, "cache-invalidate: warmup mismatch at step %d\n", step);
            output_ok = false;
            break;
        }
        hits_before = max_field_value(capture.get(), "hits=");
        if (hits_before > 0) {
            break;
        }
        if (step >= 64) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    if (output_ok && hits_before <= 0) {
        fprintf(stderr, "cache-invalidate: no cache hit before mutation\n");
        output_ok = false;
    }

    std::vector<float> new_reference(old_reference.size());
    if (output_ok) {
        ggml_backend_tensor_set(
                weights, replacement_row.data(), 0, replacement_row.size());
        if (ggml_backend_graph_compute(cpu, graph.graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "cache-invalidate: CPU reference compute failed\n");
            output_ok = false;
        } else {
            ggml_backend_tensor_get(
                    graph.out, new_reference.data(), 0,
                    new_reference.size() * sizeof(float));
            float max_change = 0.0f;
            for (size_t index = 0; index < new_reference.size(); index++) {
                max_change = std::max(
                        max_change, std::abs(new_reference[index] - old_reference[index]));
            }
            if (max_change < 0.01f) {
                fprintf(stderr, "cache-invalidate: mutation did not change the reference\n");
                output_ok = false;
            }
        }
    }

    capture.clear();
    bool repopulated = false;
    if (output_ok) {
        for (int step = 0; step < max_steps; step++) {
            const enum ggml_status status =
                ggml_backend_sched_graph_compute(scheduler, graph.graph);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "cache-invalidate: compute failed at step %d: %s\n",
                        step, ggml_status_to_string(status));
                output_ok = false;
                break;
            }
            ggml_backend_tensor_get(
                    graph.out, actual.data(), 0, actual.size() * sizeof(float));
            if (!compare_output(new_reference, actual, 5e-4)) {
                fprintf(stderr, "cache-invalidate: stale output at step %d\n", step);
                output_ok = false;
                break;
            }
            if (max_field_value(capture.get(), "hits=") > hits_before) {
                repopulated = true;
                break;
            }
            if (step >= 64) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }

    ggml_backend_sched_free(scheduler);
    if (output_ok && !repopulated) {
        fprintf(stderr, "cache-invalidate: mutated expert was not repopulated\n%s",
                capture.get().c_str());
        output_ok = false;
    }
    printf("cache-invalidate: %s\n", output_ok ? "OK" : "FAIL");
    return output_ok;
}

constexpr int64_t stress_n_out  = 65;
constexpr int64_t stress_n_used = 64;

struct stress_fixture {
    ggml_context * ctx = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * activations = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    test_graph graph;
    std::vector<float> reference;
};

static void free_stress_fixture(stress_fixture & fixture) {
    free_graph(fixture.graph);
    if (fixture.buffer) {
        ggml_backend_buffer_free(fixture.buffer);
    }
    if (fixture.ctx) {
        ggml_free(fixture.ctx);
    }
    fixture = {};
}

static bool init_stress_fixture(stress_fixture & fixture, ggml_backend_t cpu) {
    const ggml_init_params params = {
        8 * ggml_tensor_overhead(),
        nullptr,
        true,
    };
    fixture.ctx = ggml_init(params);
    if (!fixture.ctx) {
        return false;
    }

    fixture.weights = ggml_new_tensor_3d(
            fixture.ctx, GGML_TYPE_Q4_0, n_in, stress_n_out, n_expert);
    fixture.ids = ggml_new_tensor_2d(
            fixture.ctx, GGML_TYPE_I32, stress_n_used, n_tokens);
    fixture.activations = ggml_new_tensor_3d(
            fixture.ctx, GGML_TYPE_F32, n_in, stress_n_used, n_tokens);
    ggml_set_name(fixture.weights, "blk.1.ffn_up_exps.weight");
    ggml_set_name(fixture.ids, "moe_cache_stress_ids");
    ggml_set_name(fixture.activations, "moe_cache_stress_activations");

    fixture.buffer = ggml_backend_alloc_ctx_tensors(fixture.ctx, cpu);
    if (!fixture.buffer) {
        free_stress_fixture(fixture);
        return false;
    }
    ggml_backend_buffer_set_usage(
            fixture.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> weights_f32(ggml_nelements(fixture.weights));
    for (size_t index = 0; index < weights_f32.size(); index++) {
        weights_f32[index] =
            0.13f * std::sin((float) (index % 983) * 0.019f) -
            0.04f * std::cos((float) (index % 419) * 0.029f);
    }
    std::vector<uint8_t> weights_q4(ggml_nbytes(fixture.weights));
    const size_t quantized = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, weights_f32.data(), weights_q4.data(),
            0, stress_n_out * n_expert, n_in, nullptr);
    if (quantized != weights_q4.size()) {
        fprintf(stderr, "stress: unexpected quantized size\n");
        free_stress_fixture(fixture);
        return false;
    }
    ggml_backend_tensor_set(
            fixture.weights, weights_q4.data(), 0, weights_q4.size());

    std::vector<int32_t> ids_data(stress_n_used);
    for (int32_t index = 0; index < stress_n_used; index++) {
        ids_data[index] = index;
    }
    ggml_backend_tensor_set(
            fixture.ids, ids_data.data(), 0,
            ids_data.size() * sizeof(ids_data[0]));

    std::vector<float> activation_data(
            ggml_nelements(fixture.activations));
    for (size_t index = 0; index < activation_data.size(); index++) {
        activation_data[index] =
            0.35f * std::sin((float) index * 0.067f) +
            0.17f * std::cos((float) index * 0.103f);
    }
    ggml_backend_tensor_set(
            fixture.activations, activation_data.data(), 0,
            activation_data.size() * sizeof(float));

    fixture.graph = make_graph(
            cpu, fixture.weights, fixture.activations, fixture.ids);
    if (!fixture.graph.ctx || !fixture.graph.buffer) {
        fprintf(stderr, "stress: failed to create graph\n");
        free_stress_fixture(fixture);
        return false;
    }

    set_env("GGML_CUDA_MOE_CACHE", "0");
    if (ggml_backend_graph_compute(cpu, fixture.graph.graph) !=
            GGML_STATUS_SUCCESS) {
        fprintf(stderr, "stress: CPU reference compute failed\n");
        free_stress_fixture(fixture);
        return false;
    }
    fixture.reference.resize(ggml_nelements(fixture.graph.out));
    ggml_backend_tensor_get(
            fixture.graph.out, fixture.reference.data(), 0,
            fixture.reference.size() * sizeof(float));
    return true;
}

static ggml_backend_sched_t make_scheduler(
        const char * name,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph) {
    ggml_backend_t backends[] = { cuda, cpu };
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!scheduler) {
        fprintf(stderr, "%s: failed to create scheduler\n", name);
        return nullptr;
    }
    ggml_backend_sched_set_tensor_backend(scheduler, graph.out, cpu);
    if (!ggml_backend_sched_alloc_graph(scheduler, graph.graph) ||
        ggml_backend_sched_get_tensor_backend(scheduler, graph.out) != cpu) {
        fprintf(stderr, "%s: MUL_MAT_ID was not assigned to CPU\n", name);
        ggml_backend_sched_free(scheduler);
        return nullptr;
    }
    return scheduler;
}

static bool compute_matches(
        const char * name,
        ggml_backend_sched_t scheduler,
        test_graph & graph,
        const std::vector<float> & reference,
        int step) {
    const enum ggml_status status =
        ggml_backend_sched_graph_compute(scheduler, graph.graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph compute failed at step %d: %s\n",
                name, step, ggml_status_to_string(status));
        return false;
    }
    std::vector<float> actual(reference.size());
    ggml_backend_tensor_get(
            graph.out, actual.data(), 0, actual.size() * sizeof(float));
    if (!compare_output(reference, actual, 5e-4)) {
        fprintf(stderr, "%s: output mismatch at step %d\n", name, step);
        return false;
    }
    return true;
}

static bool run_precensus_invalidation(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        ggml_tensor * weights,
        const uint8_t * unchanged_expert,
        size_t expert_size,
        const std::vector<float> & reference,
        log_capture & capture) {
    configure_cache(nullptr);
    capture.clear();

    ggml_backend_sched_t scheduler = make_scheduler(
            "cache-precensus-invalidate", cuda, cpu, graph);
    if (!scheduler) {
        return false;
    }

    bool output_ok = compute_matches(
            "cache-precensus-invalidate", scheduler, graph, reference, 0);
    if (output_ok) {
        ggml_backend_tensor_set(
                weights, unchanged_expert,
                (n_expert - 1) * expert_size, expert_size);
    }
    for (int step = 1; step < 80 && output_ok; step++) {
        output_ok = compute_matches(
                "cache-precensus-invalidate", scheduler, graph,
                reference, step);
        if (step >= 64) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    ggml_backend_sched_free(scheduler);
    const std::string log = capture.get();
    const bool census_ok =
        log.find("slots=64 ") != std::string::npos;
    if (!census_ok) {
        fprintf(stderr,
                "cache-precensus-invalidate: tensor census was not stable\n%s",
                log.c_str());
    }
    printf("cache-precensus-invalidate: %s\n",
            output_ok && census_ok ? "OK" : "FAIL");
    return output_ok && census_ok;
}

static bool run_concurrent_sessions(
        ggml_backend_dev_t cuda_device,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        stress_fixture & fixture,
        log_capture & capture) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_STATS", "0");
    capture.clear();

    ggml_backend_t cuda_second =
        ggml_backend_dev_init(cuda_device, nullptr);
    ggml_backend_t cpu_second = init_cpu_backend();
    if (!cuda_second || !cpu_second) {
        fprintf(stderr, "cache-concurrent: failed to create second backends\n");
        if (cuda_second) {
            ggml_backend_free(cuda_second);
        }
        if (cpu_second) {
            ggml_backend_free(cpu_second);
        }
        return false;
    }
    test_graph second_graph = make_graph(
            cpu_second, fixture.weights, fixture.activations, fixture.ids);
    if (!second_graph.ctx || !second_graph.buffer) {
        fprintf(stderr, "cache-concurrent: failed to create second graph\n");
        free_graph(second_graph);
        ggml_backend_free(cuda_second);
        ggml_backend_free(cpu_second);
        return false;
    }

    ggml_backend_sched_t first = make_scheduler(
            "cache-concurrent-1", cuda, cpu, fixture.graph);
    ggml_backend_sched_t second = make_scheduler(
            "cache-concurrent-2", cuda_second, cpu_second, second_graph);
    if (!first || !second) {
        if (first) {
            ggml_backend_sched_free(first);
        }
        if (second) {
            ggml_backend_sched_free(second);
        }
        free_graph(second_graph);
        ggml_backend_free(cuda_second);
        ggml_backend_free(cpu_second);
        return false;
    }

    constexpr int concurrent_steps = 112;
    std::atomic<int> ready{0};
    std::atomic<bool> start{false};
    std::atomic<bool> output_ok{true};
    auto run = [&](const char * name, ggml_backend_sched_t scheduler,
                   test_graph & graph) {
        ready.fetch_add(1);
        while (!start.load()) {
            std::this_thread::yield();
        }
        for (int step = 0; step < concurrent_steps && output_ok.load(); step++) {
            if (!compute_matches(
                    name, scheduler, graph, fixture.reference, step)) {
                output_ok.store(false);
                break;
            }
            if (step >= 64) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    };

    std::thread first_thread(
            run, "cache-concurrent-1", first, std::ref(fixture.graph));
    std::thread second_thread(
            run, "cache-concurrent-2", second, std::ref(second_graph));
    while (ready.load() != 2) {
        std::this_thread::yield();
    }
    start.store(true);
    first_thread.join();
    second_thread.join();

    ggml_backend_sched_free(first);
    ggml_backend_sched_free(second);
    const std::string log = capture.get();
    const bool cache_ok =
        count_occurrences(log, " pool[") >= 2 &&
        count_field_at_least(log, "hits=", stress_n_used) >= 2 &&
        count_field_at_least(log, "used=", stress_n_used) >= 2;
    if (!cache_ok) {
        fprintf(stderr, "cache-concurrent: full cache use was not observed\n%s",
                log.c_str());
    }

    free_graph(second_graph);
    ggml_backend_free(cuda_second);
    ggml_backend_free(cpu_second);
    printf("cache-concurrent: %s\n",
            output_ok.load() && cache_ok ? "OK" : "FAIL");
    return output_ok.load() && cache_ok;
}

static bool run_fused_concurrent_sessions(
        ggml_backend_dev_t cuda_device,
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        ggml_tensor * up_weights,
        ggml_tensor * gate_weights,
        ggml_tensor * activations,
        ggml_tensor * ids,
        test_graph & first_graph,
        const std::vector<float> & reference,
        log_capture & capture) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "16");
    set_env("GGML_CUDA_MOE_CACHE_STATS", "0");
    capture.clear();

    ggml_backend_t cuda_second =
        ggml_backend_dev_init(cuda_device, nullptr);
    ggml_backend_t cpu_second = init_cpu_backend();
    if (!cuda_second || !cpu_second) {
        fprintf(stderr, "cache-fused-concurrent: failed to create second backends\n");
        if (cuda_second) {
            ggml_backend_free(cuda_second);
        }
        if (cpu_second) {
            ggml_backend_free(cpu_second);
        }
        return false;
    }

    test_graph second_graph = make_fused_graph(
            cpu_second, up_weights, gate_weights, activations, ids);
    if (!second_graph.ctx || !second_graph.buffer) {
        fprintf(stderr, "cache-fused-concurrent: failed to create second graph\n");
        free_graph(second_graph);
        ggml_backend_free(cuda_second);
        ggml_backend_free(cpu_second);
        return false;
    }

    ggml_backend_sched_t first = make_scheduler(
            "cache-fused-concurrent-1", cuda, cpu, first_graph);
    ggml_backend_sched_t second = make_scheduler(
            "cache-fused-concurrent-2", cuda_second, cpu_second,
            second_graph);
    if (!first || !second) {
        if (first) {
            ggml_backend_sched_free(first);
        }
        if (second) {
            ggml_backend_sched_free(second);
        }
        free_graph(second_graph);
        ggml_backend_free(cuda_second);
        ggml_backend_free(cpu_second);
        return false;
    }

    std::atomic<int> ready{0};
    std::atomic<bool> start{false};
    std::atomic<bool> output_ok{true};
    auto run = [&](const char * name, ggml_backend_sched_t scheduler,
                   test_graph & graph) {
        ready.fetch_add(1);
        while (!start.load()) {
            std::this_thread::yield();
        }
        for (int step = 0; step < max_steps && output_ok.load(); step++) {
            if (!compute_matches(name, scheduler, graph, reference, step)) {
                output_ok.store(false);
                break;
            }
            if (step >= 64) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    };

    std::thread first_thread(
            run, "cache-fused-concurrent-1", first,
            std::ref(first_graph));
    std::thread second_thread(
            run, "cache-fused-concurrent-2", second,
            std::ref(second_graph));
    while (ready.load() != 2) {
        std::this_thread::yield();
    }
    start.store(true);
    first_thread.join();
    second_thread.join();

    ggml_backend_sched_free(first);
    ggml_backend_sched_free(second);
    const std::string log = capture.get();
    const bool cache_ok =
        count_field_at_least(log, "fusion-nodes=", 1) >= 2 &&
        max_field_value(log, "dispatch-fail=") == 0 &&
        max_field_value(log, "collect-fail=") == 0;
    if (!cache_ok) {
        fprintf(stderr,
                "cache-fused-concurrent: fusion was not observed in both sessions\n%s",
                log.c_str());
    }

    free_graph(second_graph);
    ggml_backend_free(cuda_second);
    ggml_backend_free(cpu_second);
    configure_cache(nullptr);
    printf("cache-fused-concurrent: %s\n",
            output_ok.load() && cache_ok ? "OK" : "FAIL");
    return output_ok.load() && cache_ok;
}

static bool run_fused_repeated_lifecycle(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        test_graph & graph,
        const std::vector<float> & reference,
        log_capture & capture) {
    configure_cache(nullptr);
    constexpr int cycles = 8;
    bool ok = true;
    for (int cycle = 0; cycle < cycles && ok; cycle++) {
        capture.clear();
        ggml_backend_sched_t scheduler = make_scheduler(
                "cache-fused-lifecycle", cuda, cpu, graph);
        if (!scheduler) {
            ok = false;
            break;
        }

        bool fused = false;
        for (int step = 0; step < max_steps && ok && !fused; step++) {
            ok = compute_matches(
                    "cache-fused-lifecycle", scheduler, graph,
                    reference, step);
            fused = has_positive_field(
                    capture.get(), "fusion-nodes=");
            if (step >= 64 && !fused) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ok &= fused;
        ggml_backend_sched_free(scheduler);
    }

    printf("cache-fused-lifecycle: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_repeated_lifecycle(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        stress_fixture & fixture,
        log_capture & capture) {
    configure_cache(nullptr);
    capture.clear();

    constexpr int cycles = 8;
    constexpr int census_steps = 65;
    bool output_ok = true;
    for (int cycle = 0; cycle < cycles && output_ok; cycle++) {
        ggml_backend_sched_t scheduler = make_scheduler(
                "cache-lifecycle", cuda, cpu, fixture.graph);
        if (!scheduler) {
            output_ok = false;
            break;
        }
        for (int step = 0; step < census_steps; step++) {
            const enum ggml_status status =
                ggml_backend_sched_graph_compute(scheduler, fixture.graph.graph);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr,
                        "cache-lifecycle: compute failed in cycle %d step %d: %s\n",
                        cycle, step, ggml_status_to_string(status));
                output_ok = false;
                break;
            }
        }
        if (output_ok) {
            std::vector<float> actual(fixture.reference.size());
            ggml_backend_tensor_get(
                    fixture.graph.out, actual.data(), 0,
                    actual.size() * sizeof(float));
            output_ok = compare_output(
                    fixture.reference, actual, 5e-4);
            if (!output_ok) {
                fprintf(stderr,
                        "cache-lifecycle: output mismatch in cycle %d\n", cycle);
            }
        }
        ggml_backend_sched_free(scheduler);
    }

    const std::string log = capture.get();
    const bool cache_ok =
        count_occurrences(log, " pool[") >= cycles &&
        has_positive_field(log, "enqueued=");
    if (!cache_ok) {
        fprintf(stderr, "cache-lifecycle: fill startup was not observed\n%s",
                log.c_str());
    }
    printf("cache-lifecycle: %s\n",
            output_ok && cache_ok ? "OK" : "FAIL");
    return output_ok && cache_ok;
}

static bool run_fill_invalidation(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        stress_fixture & fixture,
        log_capture & capture) {
    configure_cache(nullptr);
    capture.clear();

    ggml_backend_sched_t scheduler = make_scheduler(
            "cache-fill-invalidate", cuda, cpu, fixture.graph);
    if (!scheduler) {
        return false;
    }

    std::vector<float> replacement_f32(n_in * stress_n_out);
    for (size_t index = 0; index < replacement_f32.size(); index++) {
        replacement_f32[index] =
            1.1f + 0.2f * std::sin((float) index * 0.043f);
    }
    std::vector<uint8_t> replacement_q4(
            ggml_row_size(GGML_TYPE_Q4_0, n_in) * stress_n_out);
    const size_t replacement_size = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, replacement_f32.data(), replacement_q4.data(),
            0, stress_n_out, n_in, nullptr);
    if (replacement_size != replacement_q4.size()) {
        fprintf(stderr,
                "cache-fill-invalidate: unexpected replacement size\n");
        ggml_backend_sched_free(scheduler);
        return false;
    }

    std::atomic<bool> stop{false};
    std::atomic<bool> mutation_started{false};
    std::atomic<bool> mutation_done{false};
    std::thread mutator([&] {
        if (capture.wait_for(
                " pool[", stop, std::chrono::seconds(5))) {
            mutation_started.store(true);
            ggml_backend_tensor_set(
                    fixture.weights, replacement_q4.data(), 0,
                    replacement_q4.size());
            mutation_done.store(true);
        }
    });

    bool output_ok = true;
    for (int step = 0; step < max_steps && !mutation_done.load(); step++) {
        const enum ggml_status status =
            ggml_backend_sched_graph_compute(scheduler, fixture.graph.graph);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr,
                    "cache-fill-invalidate: warmup failed at step %d: %s\n",
                    step, ggml_status_to_string(status));
            output_ok = false;
            break;
        }
        if (mutation_started.load()) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!mutation_done.load() &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            break;
        }
    }
    stop.store(true);
    capture.cv.notify_all();
    mutator.join();
    if (!mutation_started.load() || !mutation_done.load()) {
        fprintf(stderr,
                "cache-fill-invalidate: concurrent mutation did not complete\n");
        output_ok = false;
    }

    std::vector<float> new_reference(fixture.reference.size());
    if (output_ok &&
        ggml_backend_graph_compute(cpu, fixture.graph.graph) !=
            GGML_STATUS_SUCCESS) {
        fprintf(stderr,
                "cache-fill-invalidate: CPU reference compute failed\n");
        output_ok = false;
    }
    if (output_ok) {
        ggml_backend_tensor_get(
                fixture.graph.out, new_reference.data(), 0,
                new_reference.size() * sizeof(float));
        float max_change = 0.0f;
        for (size_t index = 0; index < new_reference.size(); index++) {
            max_change = std::max(
                    max_change,
                    std::abs(new_reference[index] - fixture.reference[index]));
        }
        if (max_change < 0.01f) {
            fprintf(stderr,
                    "cache-fill-invalidate: mutation did not change output\n");
            output_ok = false;
        }
    }

    capture.clear();
    bool repopulated = false;
    if (output_ok) {
        for (int step = 0; step < max_steps; step++) {
            if (!compute_matches(
                    "cache-fill-invalidate", scheduler, fixture.graph,
                    new_reference, step)) {
                output_ok = false;
                break;
            }
            if (has_positive_field(capture.get(), "hits=")) {
                repopulated = true;
                break;
            }
            if (step >= 64) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
    ggml_backend_sched_free(scheduler);
    if (output_ok && !repopulated) {
        fprintf(stderr,
                "cache-fill-invalidate: cache was not repopulated\n%s",
                capture.get().c_str());
        output_ok = false;
    }
    printf("cache-fill-invalidate: %s\n", output_ok ? "OK" : "FAIL");
    return output_ok;
}

static void * create_direct_session(
        ggml_backend_t cuda, ggml_backend_t cpu) {
    if (!ggml_moe_cache.session_create) {
        return nullptr;
    }
    void * backends[] = { cuda, cpu };
    return ggml_moe_cache.session_create(backends, 2, nullptr);
}

static bool run_explicit_session_config(
        ggml_backend_t cuda, ggml_backend_t cpu) {
    configure_cache(nullptr);
    ggml_moe_cache_config config = {};
    if (!ggml_moe_cache.query_config ||
        !ggml_moe_cache.query_config(0, 4, &config)) {
        fprintf(stderr, "cache-explicit-config: failed to query configuration\n");
        return false;
    }

    set_env("GGML_CUDA_MOE_CACHE", "0");
    set_env("GGML_CUDA_MOE_CACHE_MODE", "off");
    void * backends[] = { cuda, cpu };
    void * session = ggml_moe_cache.session_create(backends, 2, &config);
    const bool ok = session != nullptr;
    if (session) {
        ggml_moe_cache.session_destroy(session);
    }
    bool invalid_rejected = true;
    for (int overlap_cpu_rows : { -2, 9 }) {
        config.overlap_cpu_rows = overlap_cpu_rows;
        void * invalid = ggml_moe_cache.session_create(backends, 2, &config);
        invalid_rejected &= invalid == nullptr;
        if (invalid) {
            ggml_moe_cache.session_destroy(invalid);
        }
    }
    config.overlap_cpu_rows = 0;
    for (int min_expert_explicit : { -1, 2 }) {
        config.min_expert_explicit = min_expert_explicit;
        void * invalid = ggml_moe_cache.session_create(backends, 2, &config);
        invalid_rejected &= invalid == nullptr;
        if (invalid) {
            ggml_moe_cache.session_destroy(invalid);
        }
    }
    configure_cache(nullptr);
    printf("cache-explicit-config: %s\n", ok && invalid_rejected ? "OK" : "FAIL");
    return ok && invalid_rejected;
}

static bool direct_begin_ready(
        const char * name, const void * base, size_t expert_size,
        int64_t direct_n_in, int64_t direct_n_out,
        int direct_type, int64_t direct_n_expert) {
    void * node = ggml_moe_cache.begin(
            name, base, expert_size, direct_n_in, direct_n_out,
            direct_type, direct_n_expert, 1, 1);
    if (!node) {
        return false;
    }
    ggml_moe_cache.end(node);
    return true;
}

static bool wait_for_direct_pool(
        const char * name, const void * base, size_t expert_size,
        int64_t direct_n_in, int64_t direct_n_out,
        int direct_type, int64_t direct_n_expert) {
    for (int step = 0; step < 80; step++) {
        if (direct_begin_ready(
                name, base, expert_size, direct_n_in, direct_n_out,
                direct_type, direct_n_expert)) {
            return true;
        }
    }
    return false;
}

static bool run_policy_diagnostics(
        ggml_backend_t cuda, ggml_backend_t cpu,
        ggml_tensor * weights, log_capture & capture) {
    configure_cache(nullptr);
    capture.clear();

    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-policy-diagnostics: failed to create session\n");
        return false;
    }

    const size_t expert_size = ggml_nbytes(weights) / weights->ne[2];
    ggml_moe_cache.session_enter(session);
    void * first = ggml_moe_cache.begin(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type,
            weights->ne[2], 1, 1);
    const bool census_waited = first == nullptr;
    if (first) {
        ggml_moe_cache.end(first);
    }
    void * second = ggml_moe_cache.begin(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type,
            weights->ne[2], 1, 1);
    const bool census_completed = second != nullptr;
    if (second) {
        ggml_moe_cache.end(second);
    }
    for (int64_t n_tokens : { 2, 3 }) {
        void * oversize = ggml_moe_cache.begin(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], n_tokens, n_tokens);
        if (oversize) {
            ggml_moe_cache.end(oversize);
        }
    }
    void * excess_rows = ggml_moe_cache.begin(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type,
            weights->ne[2], 1, 65);
    if (excess_rows) {
        ggml_moe_cache.end(excess_rows);
    }
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    const std::string log = capture.get();
    const bool configured =
        log.find("configured: mode=on devices=1 budget=4 MiB cap") != std::string::npos &&
        log.find("max-batch=1") != std::string::npos;
    const bool capacity =
        log.find("capacity: cap=4 MiB granted=4 MiB") != std::string::npos &&
        log.find("free=") != std::string::npos &&
        log.find("reserve=0 MiB") != std::string::npos;
    const bool bypass = count_occurrences(log, "above max-batch=1") == 1;
    const bool row_bypass = count_occurrences(log, "above row limit=64") == 1;
    const bool pool = count_occurrences(log, " pool[") == 1;
    const bool ok = census_waited && census_completed && configured &&
        capacity && bypass && row_bypass && pool;
    if (!ok) {
        fprintf(stderr, "cache-policy-diagnostics: expected diagnostics were not observed\n%s", log.c_str());
    }
    printf("cache-policy-diagnostics: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static int direct_plan_one(
        const char * name, const void * base, size_t expert_size,
        int64_t direct_n_in, int64_t direct_n_out,
        int direct_type, int64_t direct_n_expert, int32_t expert) {
    void * node = ggml_moe_cache.begin(
            name, base, expert_size, direct_n_in, direct_n_out,
            direct_type, direct_n_expert, 1, 1);
    if (!node) {
        return -1;
    }
    int32_t slot = -1;
    const int hits = ggml_moe_cache.plan(node, &expert, 1, &slot);
    ggml_moe_cache.end(node);
    return hits;
}

static int direct_plan_many(
        const char * name, const void * base, size_t expert_size,
        int64_t direct_n_in, int64_t direct_n_out,
        int direct_type, int64_t direct_n_expert,
        const int32_t * experts, int n_experts,
        int64_t direct_n_tokens = 1) {
    void * node = ggml_moe_cache.begin(
            name, base, expert_size, direct_n_in, direct_n_out,
            direct_type, direct_n_expert, direct_n_tokens, n_experts);
    if (!node) {
        return -1;
    }
    std::vector<int32_t> slots(n_experts, -1);
    const int hits = ggml_moe_cache.plan(
            node, experts, n_experts, slots.data());
    ggml_moe_cache.end(node);
    return hits;
}

static bool wait_for_direct_resident(
        ggml_tensor * weights, int32_t expert) {
    const size_t expert_size = ggml_nbytes(weights) / weights->ne[2];
    (void) direct_plan_one(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type,
            weights->ne[2], expert);
    for (int attempt = 0; attempt < 200; attempt++) {
        if (direct_plan_one(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], expert) == 1) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

static bool run_fused_partial_invalidation(
        ggml_backend_t cuda,
        ggml_backend_t cpu,
        ggml_tensor * up_weights,
        ggml_tensor * gate_weights,
        ggml_tensor * activations,
        const uint8_t * up_row,
        const uint8_t * gate_row,
        const std::vector<float> & reference,
        log_capture & capture) {
    if (!ggml_moe_cache.fused_begin || !ggml_moe_cache.collect ||
        !ggml_moe_cache.end) {
        fprintf(stderr, "cache-fused-partial: incomplete cache API\n");
        return false;
    }

    configure_cache(nullptr);
    capture.clear();
    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-fused-partial: failed to create session\n");
        return false;
    }

    const size_t expert_size =
        ggml_nbytes(up_weights) / up_weights->ne[2];
    const ggml_moe_cache_tensor_desc up = {
        up_weights->name, up_weights->data, expert_size,
        up_weights->ne[0], up_weights->ne[1], up_weights->ne[2],
        (int32_t)up_weights->type,
    };
    const ggml_moe_cache_tensor_desc gate = {
        gate_weights->name, gate_weights->data, expert_size,
        gate_weights->ne[0], gate_weights->ne[1], gate_weights->ne[2],
        (int32_t)gate_weights->type,
    };
    const float * act_rows[2] = {
        (const float *)activations->data,
        (const float *)activations->data,
    };

    ggml_moe_cache.session_enter(session);
    bool pool_ready = false;
    for (int step = 0; step < 80 && !pool_ready; step++) {
        const bool up_ready = direct_begin_ready(
                up_weights->name, up_weights->data, expert_size,
                up_weights->ne[0], up_weights->ne[1], up_weights->type,
                up_weights->ne[2]);
        const bool gate_ready = direct_begin_ready(
                gate_weights->name, gate_weights->data, expert_size,
                gate_weights->ne[0], gate_weights->ne[1], gate_weights->type,
                gate_weights->ne[2]);
        pool_ready = up_ready && gate_ready;
    }

    bool partial_ok = pool_ready &&
        wait_for_direct_resident(up_weights, 0) &&
        wait_for_direct_resident(gate_weights, 0);

    auto execute = [&](const int32_t * experts, int n_ids,
                       uint64_t expected_mask,
                       const int * reference_rows) {
        uint64_t hit_mask = 0;
        void * node = ggml_moe_cache.fused_begin(
                &up, &gate, GGML_GLU_OP_SWIGLU,
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(),
                experts, n_ids, 1, act_rows, &hit_mask);
        if (!node || hit_mask != expected_mask) {
            if (node) {
                ggml_moe_cache.end(node);
            }
            return false;
        }

        int n_hits = 0;
        float output[2 * n_out];
        float * rows[2] = { nullptr, nullptr };
        for (int row = 0; row < n_ids; row++) {
            if (hit_mask & (UINT64_C(1) << row)) {
                rows[n_hits] = output + n_hits * n_out;
                n_hits++;
            }
        }
        const bool collected =
            ggml_moe_cache.collect(node, n_hits, rows, n_out) == 1;
        ggml_moe_cache.end(node);
        if (!collected) {
            return false;
        }

        for (int hit = 0; hit < n_hits; hit++) {
            const int reference_row = reference_rows[hit];
            std::vector<float> expected(
                    reference.begin() + reference_row * n_out,
                    reference.begin() + (reference_row + 1) * n_out);
            std::vector<float> actual(
                    output + hit * n_out,
                    output + (hit + 1) * n_out);
            if (!compare_output(expected, actual, 5e-4)) {
                return false;
            }
        }
        return true;
    };

    const int32_t partial_ids[2] = { 0, 1 };
    const int partial_reference[1] = { 0 };
    partial_ok &= execute(
            partial_ids, 2, UINT64_C(1), partial_reference);

    const int32_t duplicate_ids[2] = { 0, 0 };
    const int duplicate_reference[2] = { 0, 0 };
    partial_ok &= execute(
            duplicate_ids, 2, UINT64_C(3), duplicate_reference);

    auto invalidated = [&](ggml_tensor * weights,
                           const uint8_t * unchanged_row) {
        ggml_backend_tensor_set(
                weights, unchanged_row, 0, expert_size);
        const int32_t expert = 0;
        uint64_t hit_mask = 0;
        void * node = ggml_moe_cache.fused_begin(
                &up, &gate, GGML_GLU_OP_SWIGLU,
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(),
                &expert, 1, 1, act_rows, &hit_mask);
        if (node) {
            ggml_moe_cache.end(node);
            return false;
        }
        if (hit_mask != 0 || !wait_for_direct_resident(weights, expert)) {
            return false;
        }
        const int reference_row[1] = { 0 };
        return execute(&expert, 1, UINT64_C(1), reference_row);
    };

    const bool up_invalidation_ok = partial_ok &&
        invalidated(up_weights, up_row);
    const bool gate_invalidation_ok = up_invalidation_ok &&
        invalidated(gate_weights, gate_row);
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    const bool stats_ok = has_positive_field(
            capture.get(), "fusion-nodes=");
    printf("cache-fused-partial-duplicate: %s\n",
            partial_ok ? "OK" : "FAIL");
    printf("cache-fused-up-invalidate: %s\n",
            up_invalidation_ok ? "OK" : "FAIL");
    printf("cache-fused-gate-invalidate: %s\n",
            gate_invalidation_ok && stats_ok ? "OK" : "FAIL");
    return gate_invalidation_ok && stats_ok;
}

static bool run_cpu_overlap_policy(
        ggml_backend_t cuda, ggml_backend_t cpu,
        ggml_tensor * weights, log_capture & capture) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS", "1");
    capture.clear();

    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-cpu-overlap: failed to create session\n");
        configure_cache(nullptr);
        return false;
    }

    const size_t expert_size = ggml_nbytes(weights) / weights->ne[2];
    ggml_moe_cache.session_enter(session);
    bool ok = wait_for_direct_pool(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    const int32_t experts[] = { 0, 1 };
    for (int index = 0; index < 2 && ok; index++) {
        (void) direct_plan_one(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], experts[index]);
        bool resident = false;
        for (int attempt = 0; attempt < 100; attempt++) {
            if (direct_plan_one(
                    weights->name, weights->data, expert_size,
                    weights->ne[0], weights->ne[1], weights->type,
                    weights->ne[2], experts[index]) == 1) {
                resident = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ok &= resident;
    }
    if (ok) {
        ok = direct_plan_many(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], experts, 2) == 1;
    }
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    ok &= has_positive_field(capture.get(), "cpu-overlap=");
    configure_cache(nullptr);
    printf("cache-cpu-overlap: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_adaptive_cpu_overlap_policy(
        ggml_backend_t cuda, ggml_backend_t cpu,
        ggml_tensor * weights, log_capture & capture) {
    configure_cache(nullptr, "8");
    set_env("GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS", nullptr);
    capture.clear();

    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-cpu-overlap-auto: failed to create session\n");
        configure_cache(nullptr);
        return false;
    }

    const size_t expert_size = ggml_nbytes(weights) / weights->ne[2];
    ggml_moe_cache.session_enter(session);
    bool ok = wait_for_direct_pool(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    for (int32_t expert = 0; expert < 8 && ok; expert++) {
        (void) direct_plan_one(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], expert);
        bool resident = false;
        for (int attempt = 0; attempt < 100; attempt++) {
            if (direct_plan_one(
                    weights->name, weights->data, expert_size,
                    weights->ne[0], weights->ne[1], weights->type,
                    weights->ne[2], expert) == 1) {
                resident = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ok &= resident;
    }

    const int32_t single_token_experts[] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    if (ok) {
        ok = direct_plan_many(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], single_token_experts, 8) == 6;
    }

    int32_t multi_token_experts[multi_n_used * multi_n_tokens];
    for (int token = 0; token < multi_n_tokens; token++) {
        for (int id = 0; id < multi_n_used; id++) {
            multi_token_experts[token * multi_n_used + id] = id;
        }
    }
    if (ok) {
        ok = direct_plan_many(
                weights->name, weights->data, expert_size,
                weights->ne[0], weights->ne[1], weights->type,
                weights->ne[2], multi_token_experts,
                multi_n_used * multi_n_tokens, multi_n_tokens) == 30;
    }
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    ok &= capture.get().find("cpu-overlap=auto") != std::string::npos;
    ok &= has_positive_field(capture.get(), "cpu-overlap=");
    configure_cache(nullptr);
    printf("cache-cpu-overlap-auto: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_scope_isolation(
        ggml_backend_t cuda, ggml_backend_t cpu, ggml_tensor * weights) {
    if (!ggml_moe_cache.session_enter || !ggml_moe_cache.session_leave ||
        !ggml_moe_cache.begin || !ggml_moe_cache.end ||
        !ggml_moe_cache.invalidate || !ggml_moe_cache.session_destroy) {
        fprintf(stderr, "cache-scope: incomplete cache API\n");
        return false;
    }

    configure_cache(nullptr);
    void * outer = create_direct_session(cuda, cpu);
    if (!outer) {
        fprintf(stderr, "cache-scope: failed to create outer session\n");
        return false;
    }

    const size_t expert_size = ggml_nbytes(weights) / weights->ne[2];
    ggml_moe_cache.session_enter(outer);
    const bool warmed = wait_for_direct_pool(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    ggml_moe_cache.session_leave(outer);

    set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", "1048576");
    void * dormant = create_direct_session(cuda, cpu);
    if (!dormant) {
        fprintf(stderr, "cache-scope: failed to create dormant session\n");
        ggml_moe_cache.session_destroy(outer);
        return false;
    }
    ggml_moe_cache.session_enter(dormant);
    const bool dormant_begin = direct_begin_ready(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    ggml_moe_cache.session_leave(dormant);

    ggml_moe_cache.session_enter(outer);
    const bool outer_before = direct_begin_ready(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);

    ggml_moe_cache.session_enter(nullptr);
    const bool null_leaked = direct_begin_ready(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    ggml_moe_cache.session_leave(nullptr);
    const bool outer_after_null = direct_begin_ready(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);

    ggml_moe_cache.session_enter(dormant);
    const bool dormant_leaked = direct_begin_ready(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    ggml_moe_cache.session_leave(dormant);
    const bool outer_after_dormant = direct_begin_ready(
            weights->name, weights->data, expert_size,
            weights->ne[0], weights->ne[1], weights->type, weights->ne[2]);
    ggml_moe_cache.session_leave(outer);

    ggml_moe_cache.session_destroy(dormant);
    ggml_moe_cache.session_destroy(outer);
    const bool ok = warmed && !dormant_begin && outer_before &&
        !null_leaked && outer_after_null &&
        !dormant_leaked && outer_after_dormant;
    printf("cache-scope: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_shape_liveness(
        ggml_backend_t cuda, ggml_backend_t cpu) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "16");
    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-shape-liveness: failed to create session\n");
        return false;
    }

    constexpr int64_t shape_a_in = 256;
    constexpr int64_t shape_b_in = 512;
    constexpr int64_t shape_out = 128;
    constexpr int64_t shape_experts = 64;
    const size_t shape_a_expert =
        ggml_row_size(GGML_TYPE_Q4_0, shape_a_in) * shape_out;
    const size_t shape_b_expert =
        ggml_row_size(GGML_TYPE_Q4_0, shape_b_in) * shape_out;
    std::vector<uint8_t> shape_a(shape_a_expert * shape_experts);
    std::vector<uint8_t> shape_b(shape_b_expert * shape_experts);

    ggml_moe_cache.session_enter(session);
    (void)direct_begin_ready(
            "blk.2.ffn_up_exps.weight", shape_a.data(), shape_a_expert,
            shape_a_in, shape_out, GGML_TYPE_Q4_0, shape_experts);
    ggml_moe_cache.invalidate(shape_a.data(), shape_a.size());
    const bool shape_b_ready = wait_for_direct_pool(
            "blk.3.ffn_up_exps.weight", shape_b.data(), shape_b_expert,
            shape_b_in, shape_out, GGML_TYPE_Q4_0, shape_experts);
    const bool shape_a_ready = wait_for_direct_pool(
            "blk.2.ffn_up_exps.weight", shape_a.data(), shape_a_expert,
            shape_a_in, shape_out, GGML_TYPE_Q4_0, shape_experts);
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    const bool ok = shape_b_ready && shape_a_ready;
    printf("cache-shape-liveness: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_exact_shape_inventory(
        ggml_backend_t cuda, ggml_backend_t cpu,
        log_capture & capture) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "16");
    set_env("GGML_CUDA_MOE_CACHE_ADMIT_AFTER", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_THROTTLE", "8");
    set_env("GGML_CUDA_MOE_CACHE_STATS", "0");
    capture.clear();

    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-shape-inventory: failed to create session\n");
        return false;
    }

    constexpr int64_t direct_n_in = 256;
    constexpr int64_t direct_n_out = 128;
    constexpr int64_t first_n_expert = 16;
    constexpr int64_t second_n_expert = 49;
    const size_t expert_size =
        ggml_row_size(GGML_TYPE_Q4_0, direct_n_in) * direct_n_out;
    std::vector<uint8_t> first(expert_size * first_n_expert);
    std::vector<uint8_t> second(expert_size * second_n_expert);
    std::vector<uint8_t> late(expert_size);

    ggml_moe_cache.session_enter(session);
    (void)direct_begin_ready(
            "blk.7.ffn_up_exps.weight", first.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, first_n_expert);
    (void)direct_begin_ready(
            "blk.8.ffn_up_exps.weight", second.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, second_n_expert);
    bool ready = false;
    for (int step = 0; step < 40 && !ready; step++) {
        ready |= direct_begin_ready(
                "blk.7.ffn_up_exps.weight", first.data(), expert_size,
                direct_n_in, direct_n_out, GGML_TYPE_Q4_0, first_n_expert);
        ready |= direct_begin_ready(
                "blk.8.ffn_up_exps.weight", second.data(), expert_size,
                direct_n_in, direct_n_out, GGML_TYPE_Q4_0, second_n_expert);
    }
    const bool complete_first_miss = direct_plan_one(
            "blk.7.ffn_up_exps.weight", first.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, first_n_expert, 0) == 0;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const bool complete_second_hit = direct_plan_one(
            "blk.7.ffn_up_exps.weight", first.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, first_n_expert, 0) == 1;
    const bool late_first_miss = direct_plan_one(
            "blk.9.ffn_up_exps.weight", late.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, 1, 0) == 0;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const bool late_second_miss = direct_plan_one(
            "blk.9.ffn_up_exps.weight", late.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, 1, 0) == 0;
    bool late_hit = false;
    for (int attempt = 0; attempt < 100 && !late_hit; attempt++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        late_hit = direct_plan_one(
                "blk.9.ffn_up_exps.weight", late.data(), expert_size,
                direct_n_in, direct_n_out, GGML_TYPE_Q4_0, 1, 0) == 1;
    }
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    const std::string log = capture.get();
    const bool ok = ready &&
        max_field_value(log, "slots=") == first_n_expert + second_n_expert &&
        log.find("entries=65 coverage=complete") != std::string::npos &&
        log.find("admit=1-complete/2-partial/8-replace") != std::string::npos &&
        complete_first_miss && complete_second_hit &&
        late_first_miss && late_second_miss && late_hit &&
        log.find("fills=serial") != std::string::npos;
    if (!ok) {
        fprintf(stderr, "cache-shape-inventory: unexpected pool inventory\n%s",
                log.c_str());
    }
    printf("cache-shape-inventory: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_complete_pool_allocation(
        ggml_backend_t cuda, ggml_backend_t cpu) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "4");
    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        fprintf(stderr, "cache-complete-pools: failed to create session\n");
        return false;
    }

    constexpr int64_t direct_n_in = 512;
    constexpr int64_t common_n_out = 64;
    constexpr int64_t rare_n_out = 128;
    constexpr int64_t direct_n_expert = 64;
    const size_t common_expert =
        ggml_row_size(GGML_TYPE_Q4_0, direct_n_in) * common_n_out;
    const size_t rare_expert =
        ggml_row_size(GGML_TYPE_Q4_0, direct_n_in) * rare_n_out;
    std::vector<std::vector<uint8_t>> common_tensors(
            8, std::vector<uint8_t>(common_expert * direct_n_expert));
    std::vector<uint8_t> rare_tensor(rare_expert * direct_n_expert);

    ggml_moe_cache.session_enter(session);
    for (const auto & tensor : common_tensors) {
        (void)direct_begin_ready(
                "blk.9.ffn_up_exps.weight", tensor.data(), common_expert,
                direct_n_in, common_n_out, GGML_TYPE_Q4_0, direct_n_expert);
    }
    (void)direct_begin_ready(
            "blk.9.ffn_down_exps.weight", rare_tensor.data(), rare_expert,
            direct_n_in, rare_n_out, GGML_TYPE_Q4_0, direct_n_expert);

    const bool common_ready = wait_for_direct_pool(
            "blk.9.ffn_up_exps.weight", common_tensors[0].data(), common_expert,
            direct_n_in, common_n_out, GGML_TYPE_Q4_0, direct_n_expert);
    const bool rare_ready = direct_begin_ready(
            "blk.9.ffn_down_exps.weight", rare_tensor.data(), rare_expert,
            direct_n_in, rare_n_out, GGML_TYPE_Q4_0, direct_n_expert);
    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);

    const bool ok = common_ready && rare_ready;
    printf("cache-complete-pools: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_shared_budget(
        ggml_backend_t cuda, ggml_backend_t cpu,
        log_capture & capture) {
    configure_cache(nullptr);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ggml_backend_dev_memory(cuda->device, &free_bytes, &total_bytes);
    const size_t free_mib = free_bytes >> 20;
    if (free_mib < 64) {
        printf("cache-shared-budget: SKIP (insufficient free VRAM)\n");
        return true;
    }

    const std::string reserve = std::to_string(free_mib - 24);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", nullptr);
    set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", reserve.c_str());
    capture.clear();

    void * first = create_direct_session(cuda, cpu);
    void * second = create_direct_session(cuda, cpu);
    if (!first || !second) {
        fprintf(stderr, "cache-shared-budget: failed to create sessions\n");
        if (first) {
            ggml_moe_cache.session_destroy(first);
        }
        if (second) {
            ggml_moe_cache.session_destroy(second);
        }
        configure_cache(nullptr);
        return false;
    }

    constexpr int64_t direct_n_in = 256;
    constexpr int64_t direct_n_out = 128;
    constexpr int64_t direct_n_expert = 64;
    const size_t expert_size =
        ggml_row_size(GGML_TYPE_Q4_0, direct_n_in) * direct_n_out;
    std::vector<uint8_t> weights(expert_size * direct_n_expert);

    ggml_moe_cache.session_enter(first);
    const bool first_ready = wait_for_direct_pool(
            "blk.6.ffn_up_exps.weight", weights.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, direct_n_expert);
    ggml_moe_cache.session_leave(first);

    ggml_moe_cache.session_enter(second);
    const bool second_ready = wait_for_direct_pool(
            "blk.6.ffn_up_exps.weight", weights.data(), expert_size,
            direct_n_in, direct_n_out, GGML_TYPE_Q4_0, direct_n_expert);
    ggml_moe_cache.session_leave(second);

    ggml_moe_cache.session_destroy(second);
    ggml_moe_cache.session_destroy(first);

    const std::string shared_log = capture.get();
    const bool divided = count_field_at_least(shared_log, "granted=", 8) == 2 &&
        max_field_value(shared_log, "granted=") <= 16;

    capture.clear();
    void * replacement = create_direct_session(cuda, cpu);
    bool replacement_ready = false;
    if (replacement) {
        ggml_moe_cache.session_enter(replacement);
        replacement_ready = wait_for_direct_pool(
                "blk.6.ffn_up_exps.weight", weights.data(), expert_size,
                direct_n_in, direct_n_out, GGML_TYPE_Q4_0, direct_n_expert);
        ggml_moe_cache.session_leave(replacement);
        ggml_moe_cache.session_destroy(replacement);
    }
    const std::string replacement_log = capture.get();
    const bool released = max_field_value(replacement_log, "granted=") >= 20;

    capture.clear();
    const std::string high_reserve = std::to_string(free_mib - 8);
    set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", high_reserve.c_str());
    void * high = create_direct_session(cuda, cpu);
    set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", reserve.c_str());
    void * low = create_direct_session(cuda, cpu);
    if (high) {
        ggml_moe_cache.session_destroy(high);
    }
    void * after_high = create_direct_session(cuda, cpu);

    bool low_ready = false;
    if (low) {
        ggml_moe_cache.session_enter(low);
        low_ready = wait_for_direct_pool(
                "blk.6.ffn_up_exps.weight", weights.data(), expert_size,
                direct_n_in, direct_n_out, GGML_TYPE_Q4_0, direct_n_expert);
        ggml_moe_cache.session_leave(low);
    }
    bool after_high_ready = false;
    if (after_high) {
        ggml_moe_cache.session_enter(after_high);
        after_high_ready = wait_for_direct_pool(
                "blk.6.ffn_up_exps.weight", weights.data(), expert_size,
                direct_n_in, direct_n_out, GGML_TYPE_Q4_0, direct_n_expert);
        ggml_moe_cache.session_leave(after_high);
    }
    if (after_high) {
        ggml_moe_cache.session_destroy(after_high);
    }
    if (low) {
        ggml_moe_cache.session_destroy(low);
    }
    const std::string reserve_log = capture.get();
    const bool reserve_lowered = high && low && after_high &&
        low_ready && after_high_ready &&
        count_field_at_least(reserve_log, "granted=", 8) == 2;
    configure_cache(nullptr);

    const bool ok = first_ready && second_ready && divided &&
        replacement_ready && released && reserve_lowered;
    if (!ok) {
        fprintf(stderr, "cache-shared-budget: unexpected claim behavior\n%s%s%s",
                shared_log.c_str(), replacement_log.c_str(), reserve_log.c_str());
    }
    printf("cache-shared-budget: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_route_override(
        ggml_backend_dev_t first_device,
        ggml_backend_t cuda, ggml_backend_t cpu,
        log_capture & capture) {
    ggml_backend_dev_t second_device =
        find_other_cuda_device(first_device);
    if (!second_device) {
        printf("cache-route-override: SKIP (one CUDA device)\n");
        return true;
    }
    const long first_physical = cuda_physical_device(first_device);
    if (first_physical >= 0 &&
        first_physical == cuda_physical_device(second_device)) {
        printf("cache-route-override: SKIP (one physical CUDA device)\n");
        return true;
    }
    ggml_backend_t second_cuda =
        ggml_backend_dev_init(second_device, nullptr);
    if (!second_cuda) {
        fprintf(stderr,
                "cache-route-override: failed to initialize second device\n");
        return false;
    }

    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "8");
    set_env("GGML_CUDA_MOE_CACHE_NDEV", "2");
    capture.clear();
    void * backends[] = { cuda, second_cuda, cpu };
    void * session = ggml_moe_cache.session_create(backends, 3, nullptr);
    if (!session) {
        fprintf(stderr,
                "cache-route-override: failed to create session\n");
        ggml_backend_free(second_cuda);
        return false;
    }

    constexpr int64_t shape_a_in = 1024;
    constexpr int64_t shape_a_out = 160;
    constexpr int64_t shape_b_in = 512;
    constexpr int64_t shape_b_out = 384;
    constexpr int64_t shape_experts = 64;
    const size_t shape_a_expert =
        ggml_row_size(GGML_TYPE_Q4_0, shape_a_in) * shape_a_out;
    const size_t shape_b_expert =
        ggml_row_size(GGML_TYPE_Q4_0, shape_b_in) * shape_b_out;
    std::vector<uint8_t> shape_a(shape_a_expert * shape_experts);
    std::vector<uint8_t> shape_b(shape_b_expert * shape_experts);

    ggml_moe_cache.session_enter(session);
    const bool shape_a_ready = wait_for_direct_pool(
            "blk.4.ffn_up_exps.weight", shape_a.data(), shape_a_expert,
            shape_a_in, shape_a_out, GGML_TYPE_Q4_0, shape_experts);
    const bool shape_b_ready = wait_for_direct_pool(
            "blk.4.ffn_down_exps.weight", shape_b.data(), shape_b_expert,
            shape_b_in, shape_b_out, GGML_TYPE_Q4_0, shape_experts);
    ggml_moe_cache.session_leave(session);

    ggml_moe_cache_config config = {};
    ggml_moe_cache_device_caps first_caps = {};
    ggml_moe_cache_device_caps second_caps = {};
    const bool queried = ggml_moe_cache.query_config(0, 8, &config) &&
        ggml_moe_cache.query_device(first_device, &config, &first_caps) &&
        ggml_moe_cache.query_device(second_device, &config, &second_caps);
    const bool expect_parallel = queried && first_caps.compute_capability >= 800 &&
        second_caps.compute_capability >= 800;
    ggml_moe_cache.session_destroy(session);
    const bool fill_policy = capture.get().find(
            expect_parallel ? "fills=parallel" : "fills=serial") != std::string::npos;

    ggml_moe_cache_config automatic = {};
    capture.clear();
    const bool automatic_queried =
        ggml_moe_cache.query_config(1, 4, &automatic);
    void * dormant = automatic_queried
        ? ggml_moe_cache.session_create(backends, 3, &automatic) : nullptr;
    const bool dormant_created = dormant != nullptr;
    bool dormant_begin = false;
    if (dormant) {
        ggml_moe_cache.session_enter(dormant);
        dormant_begin = direct_begin_ready(
                "blk.4.ffn_up_exps.weight", shape_a.data(), shape_a_expert,
                shape_a_in, shape_a_out, GGML_TYPE_Q4_0, shape_experts);
        ggml_moe_cache.session_leave(dormant);
        ggml_moe_cache.session_destroy(dormant);
    }
    const bool slab_floor = dormant_created && !dormant_begin &&
        capture.get().find("automatic slab floor") != std::string::npos;
    ggml_backend_free(second_cuda);

    const bool ok = shape_a_ready && shape_b_ready && queried && fill_policy &&
        automatic_queried && slab_floor;
    printf("cache-route-override: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_admission_policy_once(
        ggml_backend_t cuda, ggml_backend_t cpu,
        int new_expert_misses, log_capture & capture) {
    configure_cache(nullptr);
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "8");
    set_env("GGML_CUDA_MOE_CACHE_ADMIT_AFTER", "2");
    set_env("GGML_CUDA_MOE_CACHE_THROTTLE", "8");
    set_env("GGML_CUDA_MOE_CACHE_STATS", "0");
    capture.clear();

    void * session = create_direct_session(cuda, cpu);
    if (!session) {
        return false;
    }

    constexpr int64_t policy_n_in = 1024;
    constexpr int64_t policy_n_out = 206;
    constexpr int64_t policy_n_expert = 65;
    const size_t expert_size =
        ggml_row_size(GGML_TYPE_Q4_0, policy_n_in) * policy_n_out;
    std::vector<uint8_t> weights(expert_size * policy_n_expert);
    const char * name = "blk.5.ffn_up_exps.weight";

    ggml_moe_cache.session_enter(session);
    bool ok = wait_for_direct_pool(
            name, weights.data(), expert_size,
            policy_n_in, policy_n_out,
            GGML_TYPE_Q4_0, policy_n_expert);
    for (int32_t expert = 0; expert < 64 && ok; expert++) {
        if (direct_plan_one(
                name, weights.data(), expert_size,
                policy_n_in, policy_n_out,
                GGML_TYPE_Q4_0, policy_n_expert, expert) != 0) {
            ok = false;
            break;
        }
        if (expert == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (direct_plan_one(
                name, weights.data(), expert_size,
                policy_n_in, policy_n_out,
                GGML_TYPE_Q4_0, policy_n_expert, expert) != 0) {
            ok = false;
            break;
        }

        bool hit = false;
        for (int attempt = 0; attempt < 100; attempt++) {
            if (direct_plan_one(
                    name, weights.data(), expert_size,
                    policy_n_in, policy_n_out,
                    GGML_TYPE_Q4_0, policy_n_expert, expert) == 1) {
                hit = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ok &= hit;
    }

    for (int miss = 0; miss < new_expert_misses && ok; miss++) {
        ok &= direct_plan_one(
                name, weights.data(), expert_size,
                policy_n_in, policy_n_out,
                GGML_TYPE_Q4_0, policy_n_expert, 64) == 0;
    }
    if (new_expert_misses == 8 && ok) {
        bool hit = false;
        for (int attempt = 0; attempt < 100; attempt++) {
            if (direct_plan_one(
                    name, weights.data(), expert_size,
                    policy_n_in, policy_n_out,
                    GGML_TYPE_Q4_0, policy_n_expert, 64) == 1) {
                hit = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ok &= hit;
    }

    ggml_moe_cache.session_leave(session);
    ggml_moe_cache.session_destroy(session);
    const std::string log = capture.get();
    const long long expected_enqueued =
        new_expert_misses == 8 ? 65 : 64;
    const long long expected_evictions =
        new_expert_misses == 8 ? 1 : 0;
    return ok &&
        max_field_value(log, "slots=") == 64 &&
        max_field_value(log, "enqueued=") == expected_enqueued &&
        max_field_value(log, "evictions=") == expected_evictions;
}

static bool run_admission_policy(
        ggml_backend_t cuda, ggml_backend_t cpu,
        log_capture & capture) {
    const bool seven = run_admission_policy_once(
            cuda, cpu, 7, capture);
    const bool eight = run_admission_policy_once(
            cuda, cpu, 8, capture);
    const bool ok = seven && eight;
    printf("cache-admission-policy: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool run_static_released_row_boundaries(
        ggml_backend_t cuda, ggml_backend_t cpu,
        log_capture & capture) {
#if !defined(__linux__)
    (void)cuda; (void)cpu; (void)capture;
    return true;
#else
    constexpr int64_t static_n_in = 256;
    constexpr int64_t static_n_out = 256;
    constexpr int64_t static_n_expert = 64;
    const ggml_init_params weight_params = {
        8 * ggml_tensor_overhead(), nullptr, true,
    };
    ggml_context * weight_ctx = ggml_init(weight_params);
    if (!weight_ctx) {
        return false;
    }
    ggml_tensor * gate = ggml_new_tensor_3d(
            weight_ctx, GGML_TYPE_Q4_K,
            static_n_in, static_n_out, static_n_expert);
    ggml_tensor * up = ggml_new_tensor_3d(
            weight_ctx, GGML_TYPE_Q4_K,
            static_n_in, static_n_out, static_n_expert);
    ggml_tensor * down = ggml_new_tensor_3d(
            weight_ctx, GGML_TYPE_Q4_K,
            static_n_out, static_n_in, static_n_expert);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ggml_backend_buffer_t weight_buffer =
        ggml_backend_alloc_ctx_tensors(weight_ctx, cpu);
    bool ok = weight_buffer != nullptr;
    if (weight_buffer) {
        ggml_backend_buffer_set_usage(
                weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    auto fill_weight = [&](ggml_tensor * tensor, float phase) {
        std::vector<float> input(ggml_nelements(tensor));
        for (size_t index = 0; index < input.size(); index++) {
            input[index] = 0.13f * std::sin((float)index * 0.017f + phase) -
                0.07f * std::cos((float)index * 0.029f - phase);
        }
        std::vector<uint8_t> quantized(ggml_nbytes(tensor));
        const size_t result = ggml_quantize_chunk(
                GGML_TYPE_Q4_K, input.data(), quantized.data(), 0,
                tensor->ne[1] * tensor->ne[2], tensor->ne[0], nullptr);
        if (result != quantized.size()) {
            return false;
        }
        ggml_backend_tensor_set(
                tensor, quantized.data(), 0, quantized.size());
        return true;
    };
    if (ok) {
        ok &= fill_weight(gate, 0.1f);
        ok &= fill_weight(up, 0.4f);
        ok &= fill_weight(down, 0.7f);
    }
    std::vector<uint8_t> original_gate(ggml_nbytes(gate));
    std::vector<uint8_t> original_up(ggml_nbytes(up));
    std::vector<uint8_t> original_down(ggml_nbytes(down));
    if (ok) {
        ggml_backend_tensor_get(gate, original_gate.data(), 0, original_gate.size());
        ggml_backend_tensor_get(up, original_up.data(), 0, original_up.size());
        ggml_backend_tensor_get(down, original_down.data(), 0, original_down.size());
    }
    auto weights_match = [&] {
        std::vector<uint8_t> actual_gate(original_gate.size());
        std::vector<uint8_t> actual_up(original_up.size());
        std::vector<uint8_t> actual_down(original_down.size());
        ggml_backend_tensor_get(gate, actual_gate.data(), 0, actual_gate.size());
        ggml_backend_tensor_get(up, actual_up.data(), 0, actual_up.size());
        ggml_backend_tensor_get(down, actual_down.data(), 0, actual_down.size());
        return actual_gate == original_gate && actual_up == original_up &&
            actual_down == original_down;
    };

    int owner = 0;
    const ggml_moe_expert_inventory_part parts[3] = {
        {GGML_MOE_EXPERT_PART_GATE, gate, gate->data, ggml_nbytes(gate), gate->nb[2],
         gate->ne[0], gate->ne[1], gate->ne[2], gate->type},
        {GGML_MOE_EXPERT_PART_UP, up, up->data, ggml_nbytes(up), up->nb[2],
         up->ne[0], up->ne[1], up->ne[2], up->type},
        {GGML_MOE_EXPERT_PART_DOWN, down, down->data, ggml_nbytes(down), down->nb[2],
         down->ne[0], down->ne[1], down->ne[2], down->type},
    };
    const ggml_moe_expert_inventory_group group = {
        &owner, GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE, 0, parts, 3,
    };
    if (ok) {
        ok &= ggml_moe_expert_inventory_register(&group) ==
            GGML_MOE_EXPERT_STORE_OK;
        ok &= ggml_moe_cache_test_static_authorize_model(up->data) != 0;
    }

    struct boundary_fixture {
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor * ids = nullptr;
        ggml_tensor * acts = nullptr;
        test_graph graph;
    };
    auto make_boundary = [&](int64_t tokens, int64_t top_k) {
        boundary_fixture fixture;
        const ggml_init_params params = {
            4 * ggml_tensor_overhead(), nullptr, true,
        };
        fixture.ctx = ggml_init(params);
        if (!fixture.ctx) {
            return fixture;
        }
        fixture.ids = ggml_new_tensor_2d(
                fixture.ctx, GGML_TYPE_I32, top_k, tokens);
        fixture.acts = ggml_new_tensor_3d(
                fixture.ctx, GGML_TYPE_F32,
                static_n_in, top_k, tokens);
        fixture.buffer = ggml_backend_alloc_ctx_tensors(fixture.ctx, cpu);
        if (!fixture.buffer) {
            return fixture;
        }
        std::vector<int32_t> ids_data((size_t)top_k * tokens);
        for (size_t index = 0; index < ids_data.size(); index++) {
            ids_data[index] = (int32_t)(index % static_n_expert);
        }
        std::vector<float> acts_data(ggml_nelements(fixture.acts));
        for (size_t index = 0; index < acts_data.size(); index++) {
            acts_data[index] = 0.19f * std::sin((float)index * 0.023f) -
                0.05f * std::cos((float)index * 0.037f);
        }
        ggml_backend_tensor_set(fixture.ids, ids_data.data(), 0,
                ids_data.size() * sizeof(ids_data[0]));
        ggml_backend_tensor_set(fixture.acts, acts_data.data(), 0,
                acts_data.size() * sizeof(acts_data[0]));
        fixture.graph = make_atomic_bundle_graph(
                cpu, up, gate, down, fixture.acts, fixture.ids);
        return fixture;
    };
    auto free_boundary = [](boundary_fixture & fixture) {
        free_graph(fixture.graph);
        if (fixture.buffer) {
            ggml_backend_buffer_free(fixture.buffer);
        }
        if (fixture.ctx) {
            ggml_free(fixture.ctx);
        }
        fixture = {};
    };
    boundary_fixture boundary8 = make_boundary(1, 8);
    boundary_fixture boundary64 = make_boundary(8, 8);
    boundary_fixture boundary72 = make_boundary(9, 8);
    boundary_fixture boundary128 = make_boundary(16, 8);
    boundary_fixture boundary129 = make_boundary(43, 3);
    test_graph qualification_graph = make_static_qualification_graph(
            cpu, up, gate, down, boundary64.acts, boundary64.ids);
    ok &= boundary8.graph.graph && boundary8.graph.buffer;
    ok &= boundary64.graph.graph && boundary64.graph.buffer;
    ok &= boundary72.graph.graph && boundary72.graph.buffer;
    ok &= boundary128.graph.graph && boundary128.graph.buffer;
    ok &= boundary129.graph.graph && boundary129.graph.buffer;
    ok &= qualification_graph.graph && qualification_graph.buffer;

    const std::string arm = "/tmp/ggml-moe-static-boundary-arm-" +
        std::to_string((uintptr_t)&owner);
    std::remove(arm.c_str());
    configure_cache(nullptr, "8");
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "16");
    set_env("GGML_CUDA_MOE_CACHE_INSERTS", "64");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE", "256");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE_MB", "16");
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", "1");
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_ARM_FILE", arm.c_str());
    ggml_backend_t backends[] = {cuda, cpu};

    // The CUDA slab succeeds, but deterministic tracker construction failure
    // must make the first graph qualification fatal. No provider or downstream
    // output may be published, and no host pages may be released.
    set_env("GGML_CUDA_MOE_CACHE_FAIL", "shadow");
    capture.clear();
    ggml_backend_sched_t failed_scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool shadow_failure_ok = failed_scheduler &&
        ggml_backend_sched_alloc_graph(
                failed_scheduler, qualification_graph.graph);
    std::vector<float> failed_out(
            ggml_nelements(qualification_graph.out), 7123.5f);
    std::vector<float> failed_provider(
            ggml_nelements(qualification_graph.provider_out), 7223.5f);
    std::vector<float> failed_stage(
            ggml_nelements(qualification_graph.managed_stage_out), 7323.5f);
    bool qualification_failed = false;
    // Two branches complete shape census inside one graph. The same graph's
    // tracker qualification must fail before publishing inference output.
    if (shadow_failure_ok) {
        ggml_backend_tensor_set(qualification_graph.out, failed_out.data(), 0,
                failed_out.size() * sizeof(float));
        ggml_backend_tensor_set(qualification_graph.provider_out,
                failed_provider.data(), 0,
                failed_provider.size() * sizeof(float));
        ggml_backend_tensor_set(qualification_graph.managed_stage_out,
                failed_stage.data(), 0,
                failed_stage.size() * sizeof(float));
        const ggml_status status = ggml_backend_sched_graph_compute(
                failed_scheduler, qualification_graph.graph);
        std::vector<float> out_actual(failed_out.size());
        ggml_backend_tensor_get(qualification_graph.out, out_actual.data(), 0,
                out_actual.size() * sizeof(float));
        qualification_failed = status != GGML_STATUS_SUCCESS &&
            out_actual == failed_out;
    }
    shadow_failure_ok &= qualification_failed;
    if (failed_scheduler) {
        ggml_backend_sched_free(failed_scheduler);
    }
    const std::string failed_log = capture.get();
    shadow_failure_ok &=
        failed_log.find("static-exclusive authority tracker unavailable") !=
            std::string::npos;
    shadow_failure_ok &=
        failed_log.find("released-bundles=") == std::string::npos;
    shadow_failure_ok &=
        failed_log.find("enabled: first pool allocated") == std::string::npos;
    if (!shadow_failure_ok) {
        fprintf(stderr, "static shadow-allocation failure probe failed\n%s",
                failed_log.c_str());
    }

    configure_cache(nullptr, "8");
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "16");
    set_env("GGML_CUDA_MOE_CACHE_INSERTS", "64");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE", "256");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE_MB", "16");
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", "1");
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_ARM_FILE", arm.c_str());
    capture.clear();
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ok &= scheduler &&
        ggml_backend_sched_alloc_graph(scheduler, boundary64.graph.graph);
    for (int step = 0; ok && step < 24; step++) {
        ok &= ggml_backend_sched_graph_compute(
                scheduler, boundary64.graph.graph) == GGML_STATUS_SUCCESS;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (ok) {
        FILE * file = fopen(arm.c_str(), "wb");
        ok &= file != nullptr;
        if (file) {
            fclose(file);
        }
        // This operation still owns all three CPU source ranges, so provider
        // end—not fill completion or plan—performs the decommit.
        ok &= ggml_backend_sched_graph_compute(
                scheduler, boundary64.graph.graph) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        const long page_value = sysconf(_SC_PAGESIZE);
        const uintptr_t page = (uintptr_t)page_value;
        const uintptr_t begin = ((uintptr_t)up->data + page - 1) & ~(page - 1);
        const uintptr_t end = ((uintptr_t)up->data + up->nb[2]) & ~(page - 1);
        std::vector<unsigned char> resident((end - begin) / page);
        ok &= page_value > 0 && end > begin;
        ok &= mincore((void *)begin, end - begin, resident.data()) == 0;
        ok &= std::none_of(resident.begin(), resident.end(),
                [](unsigned char value) { return (value & 1) != 0; });
    }

    bool boundary64_ok = false;
    if (ok) {
        std::vector<float> sentinel64(
                ggml_nelements(boundary64.graph.out), 8123.5f);
        ggml_backend_tensor_set(boundary64.graph.out, sentinel64.data(), 0,
                sentinel64.size() * sizeof(float));
        boundary64_ok = ggml_backend_sched_graph_compute(
                scheduler, boundary64.graph.graph) == GGML_STATUS_SUCCESS;
    }
    bool boundary72_ok = false;
    if (ok && boundary64_ok) {
        ggml_backend_sched_reset(scheduler);
        ok &= ggml_backend_sched_alloc_graph(
                scheduler, boundary72.graph.graph);
        std::vector<float> out_sentinel(
                ggml_nelements(boundary72.graph.out), 9123.5f);
        std::vector<float> provider_sentinel(
                ggml_nelements(boundary72.graph.provider_out), 9223.5f);
        std::vector<float> stage_sentinel(
                ggml_nelements(boundary72.graph.managed_stage_out), 9323.5f);
        ggml_backend_tensor_set(boundary72.graph.out, out_sentinel.data(), 0,
                out_sentinel.size() * sizeof(float));
        ggml_backend_tensor_set(boundary72.graph.provider_out,
                provider_sentinel.data(), 0,
                provider_sentinel.size() * sizeof(float));
        ggml_backend_tensor_set(boundary72.graph.managed_stage_out,
                stage_sentinel.data(), 0,
                stage_sentinel.size() * sizeof(float));
        const ggml_status status = ggml_backend_sched_graph_compute(
                scheduler, boundary72.graph.graph);
        std::vector<float> out_actual(out_sentinel.size());
        std::vector<float> provider_actual(provider_sentinel.size());
        std::vector<float> stage_actual(stage_sentinel.size());
        ggml_backend_tensor_get(boundary72.graph.out, out_actual.data(), 0,
                out_actual.size() * sizeof(float));
        ggml_backend_tensor_get(boundary72.graph.provider_out,
                provider_actual.data(), 0,
                provider_actual.size() * sizeof(float));
        ggml_backend_tensor_get(boundary72.graph.managed_stage_out,
                stage_actual.data(), 0,
                stage_actual.size() * sizeof(float));
        boundary72_ok = status != GGML_STATUS_SUCCESS &&
            out_actual == out_sentinel &&
            provider_actual == provider_sentinel &&
            stage_actual == stage_sentinel;
    }
    ok &= shadow_failure_ok && boundary64_ok && boundary72_ok;
    if (scheduler) {
        ggml_backend_sched_free(scheduler); // restores before weights disappear
    }

    // Dynamic-exclusive uses a much smaller atomic bundle pool. Alternating
    // two disjoint routing phases forces bundle-level LRU exchange, then the
    // released 64/128/129-row graphs exercise transactional multi-wave output.
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", nullptr);
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", "1");
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", "1");
    std::vector<int32_t> phase_ids(64);
    std::vector<std::vector<float>> phase_references(
            2, std::vector<float>(ggml_nelements(boundary64.graph.out)));
    for (int phase = 0; ok && phase < 2; phase++) {
        const int base = phase ? 32 : 0;
        for (int index = 0; index < 64; index++) {
            phase_ids[index] = base + index % 32;
        }
        ggml_backend_tensor_set(boundary64.ids, phase_ids.data(), 0,
                phase_ids.size() * sizeof(phase_ids[0]));
        ok &= ggml_backend_graph_compute(cpu, boundary64.graph.graph) ==
            GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(boundary64.graph.out,
                    phase_references[phase].data(), 0,
                    phase_references[phase].size() * sizeof(float));
        }
    }
    // Exactly four of every 128 logical rows target a phase-zero resident;
    // the rest target a full-pool host miss. This deterministic 3.125% case
    // crosses two logical 64-row chunks but must map every output exactly.
    std::vector<int32_t> sparse128(128, 63);
    for (size_t index = 0; index < sparse128.size(); index += 32) {
        sparse128[index] = 0;
    }
    ggml_backend_tensor_set(boundary128.ids, sparse128.data(), 0,
            sparse128.size() * sizeof(sparse128[0]));
    std::vector<int32_t> sparse129(129, 63);
    for (size_t index = 0; index < sparse129.size(); index += 32) {
        sparse129[index] = 0;
    }
    ggml_backend_tensor_set(boundary129.ids, sparse129.data(), 0,
            sparse129.size() * sizeof(sparse129[0]));
    std::vector<float> reference128(ggml_nelements(boundary128.graph.out));
    std::vector<float> reference129(ggml_nelements(boundary129.graph.out));
    std::vector<std::vector<float>> decode_references(
            8, std::vector<float>(ggml_nelements(boundary8.graph.out)));
    int32_t decode_ids[8] = {};
    if (ok) {
        ok &= ggml_backend_graph_compute(cpu, boundary128.graph.graph) ==
            GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(boundary128.graph.out, reference128.data(), 0,
                reference128.size() * sizeof(float));
        ok &= ggml_backend_graph_compute(cpu, boundary129.graph.graph) ==
            GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(boundary129.graph.out, reference129.data(), 0,
                reference129.size() * sizeof(float));
        for (int phase = 0; phase < 8 && ok; phase++) {
            const int base = phase * 8;
            for (int index = 0; index < 8; index++) {
                decode_ids[index] = base + index;
            }
            ggml_backend_tensor_set(boundary8.ids, decode_ids, 0,
                    sizeof(decode_ids));
            ok &= ggml_backend_graph_compute(cpu, boundary8.graph.graph) ==
                GGML_STATUS_SUCCESS;
            ggml_backend_tensor_get(boundary8.graph.out,
                    decode_references[phase].data(), 0,
                    decode_references[phase].size() * sizeof(float));
        }
    }
    const bool teardown_fail_child =
        getenv("GGML_MOE_CACHE_TEST_TEARDOWN_FAIL_CHILD") != nullptr;
    configure_cache(
            teardown_fail_child ? "dynamic-teardown-restore" : nullptr,
            "8");
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "4");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE", "128");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE_MB", "8");
    capture.clear();
    ggml_backend_sched_t dynamic_scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool dynamic_ok = ok && dynamic_scheduler && ggml_backend_sched_alloc_graph(
            dynamic_scheduler, boundary64.graph.graph);
    for (int phase = 0; dynamic_ok && phase < 160; phase++) {
        const int base = (phase & 1) ? 32 : 0;
        for (int index = 0; index < 64; index++) {
            phase_ids[index] = base + index % 32;
        }
        ggml_backend_tensor_set(boundary64.ids, phase_ids.data(), 0,
                phase_ids.size() * sizeof(phase_ids[0]));
        const ggml_status phase_status = ggml_backend_sched_graph_compute(
                dynamic_scheduler, boundary64.graph.graph);
        if (phase_status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "dynamic phase failed at %d: %s\n",
                    phase, ggml_status_to_string(phase_status));
            dynamic_ok = false;
        } else {
            std::vector<float> actual(phase_references[phase & 1].size());
            ggml_backend_tensor_get(boundary64.graph.out, actual.data(), 0,
                    actual.size() * sizeof(float));
            dynamic_ok &= compare_output(
                    phase_references[phase & 1], actual, 5e-4);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    bool sparse_mapping_ok = false;
    if (dynamic_ok) {
        ggml_backend_sched_reset(dynamic_scheduler);
        dynamic_ok &= ggml_backend_sched_alloc_graph(
                dynamic_scheduler, boundary128.graph.graph);
        dynamic_ok &= ggml_backend_sched_graph_compute(
                dynamic_scheduler, boundary128.graph.graph) ==
            GGML_STATUS_SUCCESS;
        std::vector<float> actual(reference128.size());
        ggml_backend_tensor_get(boundary128.graph.out, actual.data(), 0,
                actual.size() * sizeof(float));
        sparse_mapping_ok = compare_output(reference128, actual, 5e-4);
        dynamic_ok &= sparse_mapping_ok;
    }
    if (dynamic_ok) {
        ggml_backend_sched_reset(dynamic_scheduler);
        dynamic_ok &= ggml_backend_sched_alloc_graph(
                dynamic_scheduler, boundary129.graph.graph);
        dynamic_ok &= ggml_backend_sched_graph_compute(
                dynamic_scheduler, boundary129.graph.graph) ==
            GGML_STATUS_SUCCESS;
        std::vector<float> actual(reference129.size());
        ggml_backend_tensor_get(boundary129.graph.out, actual.data(), 0,
                actual.size() * sizeof(float));
        dynamic_ok &= compare_output(reference129, actual, 5e-4);
    }
    // The same full pool must remain replacement-free throughout prefill.
    // A one-token decode phase then alternates disjoint expert sets and proves
    // that normal LRU exchange resumes without changing numerical mapping.
    if (dynamic_ok) {
        ggml_backend_sched_reset(dynamic_scheduler);
        dynamic_ok &= ggml_backend_sched_alloc_graph(
                dynamic_scheduler, boundary8.graph.graph);
        for (int phase = 0; dynamic_ok && phase < 160; phase++) {
            const int side = phase % 8;
            const int base = side * 8;
            for (int index = 0; index < 8; index++) {
                decode_ids[index] = base + index;
            }
            ggml_backend_tensor_set(boundary8.ids, decode_ids, 0,
                    sizeof(decode_ids));
            dynamic_ok &= ggml_backend_sched_graph_compute(
                    dynamic_scheduler, boundary8.graph.graph) ==
                GGML_STATUS_SUCCESS;
            std::vector<float> actual(decode_references[side].size());
            ggml_backend_tensor_get(boundary8.graph.out, actual.data(), 0,
                    actual.size() * sizeof(float));
            dynamic_ok &= compare_output(
                    decode_references[side], actual, 5e-4);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    if (dynamic_ok) {
        ggml_moe_cache.invalidate(up->data, ggml_nbytes(up));
        dynamic_ok &= weights_match();
        ggml_backend_sched_reset(dynamic_scheduler);
        dynamic_ok &= ggml_backend_sched_alloc_graph(
                dynamic_scheduler, boundary64.graph.graph);
        dynamic_ok &= ggml_backend_sched_graph_compute(
                dynamic_scheduler, boundary64.graph.graph) ==
            GGML_STATUS_SUCCESS;
        std::vector<float> actual(phase_references[1].size());
        ggml_backend_tensor_get(boundary64.graph.out, actual.data(), 0,
                actual.size() * sizeof(float));
        dynamic_ok &= compare_output(phase_references[1], actual, 5e-4);
    }
    if (dynamic_scheduler) {
        ggml_backend_sched_free(dynamic_scheduler);
    }
    dynamic_ok &= weights_match();
    const std::string dynamic_log = capture.get();
    dynamic_ok &= max_field_value(dynamic_log, "exchanges=") >= 40;
    dynamic_ok &= max_field_value(dynamic_log, "failures=") == 0;
    dynamic_ok &= max_field_value(dynamic_log, "prefill-exchanges=") == 0;
    dynamic_ok &= max_field_value(dynamic_log, "prefill-admit=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "prefill-hits=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "logical-chunks=") >
        max_field_value(dynamic_log, "packed-waves=");
    dynamic_ok &= max_field_value(dynamic_log, "gpu-rows-max=") <= 64;
    dynamic_ok &= max_field_value(dynamic_log, "transaction-reallocations=") <=
        max_field_value(dynamic_log, "packed-waves=");
    dynamic_ok &= max_field_value(dynamic_log, "transaction-copy-bytes=") <=
        max_field_value(dynamic_log, "transaction-bytes=");
    dynamic_ok &= max_field_value(dynamic_log, "dispatch-ns=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "collect-ns=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "planner-wait-ns=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "exchange-d2h-ns=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "exchange-h2d-ns=") > 0;
    dynamic_ok &= max_field_value(dynamic_log, "exchange-checksum-ns=") > 0;
    const long long teardown_attempted =
        max_field_value(dynamic_log, "teardown-attempted=");
    const long long teardown_restored =
        max_field_value(dynamic_log, "teardown-restored=");
    dynamic_ok &= teardown_attempted > 0 &&
        teardown_restored == teardown_attempted &&
        max_field_value(dynamic_log, "teardown-failures=") == 0 &&
        max_field_value(dynamic_log, "teardown-device-authoritative=") == 0;
    // Dynamic bundle exchange owns complete logical slots and must never use
    // the legacy per-role physical-pool eviction path.
    dynamic_ok &= max_field_value(dynamic_log, "evictions=") == 0;
    if (!dynamic_ok) {
        fprintf(stderr, "dynamic LRU/multiwave probe failed\n%s",
                dynamic_log.c_str());
    }

    // A failure in wave two must leave the final graph output untouched.
    configure_cache("dynamic-wave-2", "8");
    set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "4");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE", "128");
    set_env("GGML_CUDA_MOE_CACHE_QUEUE_MB", "8");
    capture.clear();
    ggml_backend_sched_t wave_failure_scheduler = ggml_backend_sched_new(
            backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    bool wave_failure_ok = wave_failure_scheduler &&
        ggml_backend_sched_alloc_graph(
                wave_failure_scheduler, boundary64.graph.graph);
    for (int step = 0; wave_failure_ok && step < 24; step++) {
        for (int index = 0; index < 64; index++) {
            phase_ids[index] = index;
        }
        ggml_backend_tensor_set(boundary64.ids, phase_ids.data(), 0,
                phase_ids.size() * sizeof(phase_ids[0]));
        wave_failure_ok &= ggml_backend_sched_graph_compute(
                wave_failure_scheduler, boundary64.graph.graph) ==
            GGML_STATUS_SUCCESS;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::vector<float> dynamic_sentinel(
            ggml_nelements(boundary128.graph.out), 10423.5f);
    if (wave_failure_ok) {
        std::vector<int32_t> dense128(128);
        for (int index = 0; index < 128; index++) {
            dense128[index] = index % 32;
        }
        ggml_backend_tensor_set(boundary128.ids, dense128.data(), 0,
                dense128.size() * sizeof(dense128[0]));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        ggml_backend_sched_reset(wave_failure_scheduler);
        wave_failure_ok &= ggml_backend_sched_alloc_graph(
                wave_failure_scheduler, boundary128.graph.graph);
        ggml_backend_tensor_set(boundary128.graph.out,
                dynamic_sentinel.data(), 0,
                dynamic_sentinel.size() * sizeof(float));
        const ggml_status status = ggml_backend_sched_graph_compute(
                wave_failure_scheduler, boundary128.graph.graph);
        std::vector<float> actual(dynamic_sentinel.size());
        ggml_backend_tensor_get(boundary128.graph.out, actual.data(), 0,
                actual.size() * sizeof(float));
        wave_failure_ok &= status != GGML_STATUS_SUCCESS &&
            actual == dynamic_sentinel;
    }
    if (wave_failure_scheduler) {
        ggml_backend_sched_free(wave_failure_scheduler);
    }

    auto run_dynamic_failure = [&](const char * stage) {
        configure_cache(stage, "8");
        set_env("GGML_CUDA_MOE_CACHE_BUDGET_MB", "4");
        set_env("GGML_CUDA_MOE_CACHE_QUEUE", "128");
        set_env("GGML_CUDA_MOE_CACHE_QUEUE_MB", "8");
        capture.clear();
        const bool replacement_failure =
            strcmp(stage, "dynamic-d2h") == 0 ||
            strstr(stage, "dynamic-exchange-") != nullptr;
        boundary_fixture & failure_fixture = replacement_failure
            ? boundary8 : boundary64;
        ggml_backend_sched_t failure_scheduler = ggml_backend_sched_new(
                backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        bool setup = failure_scheduler && ggml_backend_sched_alloc_graph(
                failure_scheduler, failure_fixture.graph.graph);
        const std::vector<float> out_sentinel(
                ggml_nelements(failure_fixture.graph.out), 11123.5f);
        const std::vector<float> provider_sentinel(
                ggml_nelements(failure_fixture.graph.provider_out), 11223.5f);
        const std::vector<float> downstream_sentinel(
                ggml_nelements(failure_fixture.graph.managed_stage_out), 11323.5f);
        bool saw_failure = false;
        bool sentinels_preserved = false;
        for (int phase = 0; setup && !saw_failure && phase < 160; phase++) {
            if (replacement_failure) {
                const int base = (phase % 8) * 8;
                for (int index = 0; index < 8; index++) {
                    decode_ids[index] = base + index;
                }
                ggml_backend_tensor_set(boundary8.ids, decode_ids, 0,
                        sizeof(decode_ids));
            } else {
                const int base = (phase & 1) ? 32 : 0;
                for (int index = 0; index < 64; index++) {
                    phase_ids[index] = base + index % 32;
                }
                ggml_backend_tensor_set(boundary64.ids, phase_ids.data(), 0,
                        phase_ids.size() * sizeof(phase_ids[0]));
            }
            ggml_backend_tensor_set(failure_fixture.graph.out,
                    out_sentinel.data(), 0,
                    out_sentinel.size() * sizeof(float));
            ggml_backend_tensor_set(failure_fixture.graph.provider_out,
                    provider_sentinel.data(), 0,
                    provider_sentinel.size() * sizeof(float));
            ggml_backend_tensor_set(failure_fixture.graph.managed_stage_out,
                    downstream_sentinel.data(), 0,
                    downstream_sentinel.size() * sizeof(float));
            saw_failure = ggml_backend_sched_graph_compute(
                    failure_scheduler, failure_fixture.graph.graph) !=
                GGML_STATUS_SUCCESS;
            if (saw_failure) {
                std::vector<float> out_actual(out_sentinel.size());
                std::vector<float> provider_actual(provider_sentinel.size());
                std::vector<float> downstream_actual(downstream_sentinel.size());
                ggml_backend_tensor_get(failure_fixture.graph.out,
                        out_actual.data(), 0,
                        out_actual.size() * sizeof(float));
                ggml_backend_tensor_get(failure_fixture.graph.provider_out,
                        provider_actual.data(), 0,
                        provider_actual.size() * sizeof(float));
                ggml_backend_tensor_get(failure_fixture.graph.managed_stage_out,
                        downstream_actual.data(), 0,
                        downstream_actual.size() * sizeof(float));
                // Earlier managed intermediates may have completed before an
                // asynchronous exchange fails. The failing provider output
                // and its downstream publication must remain untouched.
                sentinels_preserved = out_actual == out_sentinel &&
                    provider_actual == provider_sentinel;
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        if (failure_scheduler) {
            ggml_backend_sched_free(failure_scheduler);
        }
        const std::string failure_log = capture.get();
        const bool allocation_failure = strcmp(stage, "shadow") == 0 ||
            strcmp(stage, "slab") == 0;
        const bool failure_recorded = allocation_failure
            ? failure_log.find("enabled: first pool allocated") ==
                std::string::npos
            : max_field_value(failure_log, "failures=") >= 1;
        const bool result = setup && saw_failure &&
            (allocation_failure || sentinels_preserved) &&
            failure_recorded && weights_match();
        if (!result) {
            fprintf(stderr,
                    "dynamic failure probe stage=%s setup=%d failure=%d sentinels=%d recorded=%d weights=%d\n%s",
                    stage, setup, saw_failure, sentinels_preserved,
                    failure_recorded, weights_match(), failure_log.c_str());
        }
        return result;
    };
    const bool shadow_failure_dynamic_ok = run_dynamic_failure("shadow");
    const bool slab_failure_dynamic_ok = run_dynamic_failure("slab");
    const bool initial_h2d_failure_ok = run_dynamic_failure("dynamic-h2d");
    const bool initial_commit_failure_ok =
        run_dynamic_failure("dynamic-commit");
    const bool d2h_failure_ok = run_dynamic_failure("dynamic-d2h");
    const bool h2d_failure_ok = run_dynamic_failure("dynamic-exchange-h2d");
    const bool commit_failure_ok =
        run_dynamic_failure("dynamic-exchange-commit");
    const bool release_gate_failure_ok =
        run_dynamic_failure("dynamic-release-gate");
    const bool release_up_failure_ok =
        run_dynamic_failure("dynamic-release-up");
    const bool release_down_failure_ok =
        run_dynamic_failure("dynamic-release-down");
    const bool authority_failure_ok = shadow_failure_dynamic_ok &&
        slab_failure_dynamic_ok && initial_h2d_failure_ok &&
        initial_commit_failure_ok && d2h_failure_ok && h2d_failure_ok &&
        commit_failure_ok && release_gate_failure_ok &&
        release_up_failure_ok && release_down_failure_ok;
    dynamic_ok &= wave_failure_ok && authority_failure_ok;
    ok &= dynamic_ok;
    std::remove(arm.c_str());
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", nullptr);
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", nullptr);
    set_env("GGML_CUDA_MOE_EXPERT_STORE_STATIC_ARM_FILE", nullptr);
    bool model_lifetime_ok =
        ggml_moe_cache_test_validated_model_count() == 1;
    model_lifetime_ok &= ggml_moe_expert_inventory_unregister_model(&owner) ==
        GGML_MOE_EXPERT_STORE_OK;
    model_lifetime_ok &=
        ggml_moe_cache_test_validated_model_count() == 0;
    // Repeat the model-without-session order. Every new inventory serial must
    // be removed by its unregister callback rather than accumulating specs.
    for (int iteration = 0; model_lifetime_ok && iteration < 8; iteration++) {
        model_lifetime_ok &= ggml_moe_expert_inventory_register(&group) ==
            GGML_MOE_EXPERT_STORE_OK;
        model_lifetime_ok &=
            ggml_moe_cache_test_static_authorize_model(up->data) != 0;
        model_lifetime_ok &=
            ggml_moe_cache_test_validated_model_count() == 1;
        model_lifetime_ok &=
            ggml_moe_expert_inventory_unregister_model(&owner) ==
                GGML_MOE_EXPERT_STORE_OK;
        model_lifetime_ok &=
            ggml_moe_cache_test_validated_model_count() == 0;
    }
    ok &= model_lifetime_ok;
    free_graph(qualification_graph);
    free_boundary(boundary129);
    free_boundary(boundary128);
    free_boundary(boundary72);
    free_boundary(boundary64);
    free_boundary(boundary8);
    if (weight_buffer) {
        ggml_backend_buffer_free(weight_buffer);
    }
    ggml_free(weight_ctx);
    printf("cache-static-shadow-allocation-fail-closed: %s\n",
            shadow_failure_ok ? "OK" : "FAIL");
    printf("cache-static-released-rows-64: %s\n",
            boundary64_ok ? "OK" : "FAIL");
    printf("cache-static-released-rows-over-64-fail-closed: %s\n",
            boundary72_ok ? "OK" : "FAIL");
    printf("cache-dynamic-bundle-lru-thousands: %s\n",
            dynamic_ok ? "OK" : "FAIL");
    printf("cache-dynamic-multiwave-64-128-129: %s\n",
            dynamic_ok ? "OK" : "FAIL");
    printf("cache-dynamic-sparse-hit-packing-3.125pct-mapping: %s\n",
            sparse_mapping_ok ? "OK" : "FAIL");
    printf("cache-dynamic-later-wave-fail-closed: %s\n",
            wave_failure_ok ? "OK" : "FAIL");
    printf("cache-dynamic-failure-authority: %s\n",
            authority_failure_ok ? "OK" : "FAIL");
    printf("cache-exclusive-model-spec-lifetime: %s\n",
            model_lifetime_ok ? "OK" : "FAIL");
    if (!ok) {
        fprintf(stderr, "static released-row boundary test failed\n%s",
                capture.get().c_str());
    }
    return ok;
#endif
}

} // namespace

int main(int argc, char ** argv) {
    log_capture capture;
    ggml_log_set(log_callback, &capture);

    ggml_backend_dev_t cuda_device = find_cuda_device();
    if (!cuda_device) {
        printf("SKIP: CUDA backend unavailable\n");
        return 0;
    }
    ggml_backend_reg_t cuda_reg =
        ggml_backend_dev_backend_reg(cuda_device);

    ggml_backend_t cuda = ggml_backend_dev_init(cuda_device, nullptr);
    ggml_backend_t cpu = init_cpu_backend();
    if (!cuda || !cpu) {
        fprintf(stderr, "failed to initialize CUDA and CPU backends\n");
        if (cuda) {
            ggml_backend_free(cuda);
        }
        if (cpu) {
            ggml_backend_free(cpu);
        }
        return 1;
    }
    if (getenv("GGML_MOE_CACHE_TEST_PACKED_ONLY")) {
        const bool packed_ok = ggml_moe_cache_test_dynamic_packed_waves() != 0;
        printf("cache-dynamic-packed-wave-fifo-remainder: %s\n",
                packed_ok ? "OK" : "FAIL");
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return packed_ok ? 0 : 1;
    }
    ggml_init_params static_params = {
        16 * ggml_tensor_overhead(),
        nullptr,
        true,
    };
    ggml_context * static_ctx = ggml_init(static_params);
    if (!static_ctx) {
        fprintf(stderr, "failed to create tensor context\n");
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }

    ggml_tensor * weights = ggml_new_tensor_3d(
            static_ctx, GGML_TYPE_Q4_0, n_in, n_out, n_expert);
    ggml_tensor * gate_weights = ggml_new_tensor_3d(
            static_ctx, GGML_TYPE_Q4_0, n_in, n_out, n_expert);
    ggml_tensor * down_weights = ggml_new_tensor_3d(
            static_ctx, GGML_TYPE_Q4_0, n_out, n_in, n_expert);
    ggml_tensor * ids = ggml_new_tensor_2d(
            static_ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * activations = ggml_new_tensor_3d(
            static_ctx, GGML_TYPE_F32, n_in, 1, n_tokens);
    ggml_set_name(weights, "blk.0.ffn_up_exps.weight");
    ggml_set_name(gate_weights, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(down_weights, "blk.0.ffn_down_exps.weight");
    ggml_set_name(ids, "moe_cache_test_ids");
    ggml_set_name(activations, "moe_cache_test_activations");

    ggml_backend_buffer_t static_buffer =
        ggml_backend_alloc_ctx_tensors(static_ctx, cpu);
    if (!static_buffer) {
        fprintf(stderr, "failed to allocate CPU tensors\n");
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_buffer_set_usage(
            static_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> weights_f32(ggml_nelements(weights));
    for (size_t index = 0; index < weights_f32.size(); index++) {
        weights_f32[index] =
            0.15f * std::sin((float) (index % 997) * 0.017f) +
            0.05f * std::cos((float) (index % 431) * 0.031f);
    }
    std::vector<uint8_t> weights_q4(ggml_nbytes(weights));
    const size_t quantized = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, weights_f32.data(), weights_q4.data(),
            0, n_out * n_expert, n_in, nullptr);
    if (quantized != weights_q4.size()) {
        fprintf(stderr, "unexpected quantized size: %zu != %zu\n",
                quantized, weights_q4.size());
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_tensor_set(
            weights, weights_q4.data(), 0, weights_q4.size());

    std::vector<float> gate_weights_f32(ggml_nelements(gate_weights));
    for (size_t index = 0; index < gate_weights_f32.size(); index++) {
        gate_weights_f32[index] =
            0.11f * std::sin((float) (index % 881) * 0.021f) -
            0.08f * std::cos((float) (index % 389) * 0.027f);
    }
    std::vector<uint8_t> gate_weights_q4(ggml_nbytes(gate_weights));
    const size_t gate_quantized = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, gate_weights_f32.data(), gate_weights_q4.data(),
            0, n_out * n_expert, n_in, nullptr);
    if (gate_quantized != gate_weights_q4.size()) {
        fprintf(stderr, "unexpected gate quantized size: %zu != %zu\n",
                gate_quantized, gate_weights_q4.size());
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_tensor_set(
            gate_weights, gate_weights_q4.data(), 0,
            gate_weights_q4.size());

    std::vector<float> down_weights_f32(ggml_nelements(down_weights));
    for (size_t index = 0; index < down_weights_f32.size(); index++) {
        down_weights_f32[index] =
            0.09f * std::sin((float)(index % 769) * 0.019f) +
            0.04f * std::cos((float)(index % 353) * 0.029f);
    }
    std::vector<uint8_t> down_weights_q4(ggml_nbytes(down_weights));
    const size_t down_quantized = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, down_weights_f32.data(), down_weights_q4.data(),
            0, n_in * n_expert, n_out, nullptr);
    if (down_quantized != down_weights_q4.size()) {
        fprintf(stderr, "unexpected down quantized size: %zu != %zu\n",
                down_quantized, down_weights_q4.size());
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_tensor_set(
            down_weights, down_weights_q4.data(), 0, down_weights_q4.size());

    const int32_t ids_data[n_used] = { 0, 1 };
    ggml_backend_tensor_set(ids, ids_data, 0, sizeof(ids_data));
    std::vector<float> activation_data(ggml_nelements(activations));
    for (size_t index = 0; index < activation_data.size(); index++) {
        activation_data[index] =
            0.4f * std::sin((float) index * 0.07f) -
            0.2f * std::cos((float) index * 0.11f);
    }
    ggml_backend_tensor_set(
            activations, activation_data.data(), 0,
            activation_data.size() * sizeof(float));

    test_graph graph = make_graph(cpu, weights, activations, ids);
    if (!graph.ctx || !graph.buffer) {
        fprintf(stderr, "failed to create test graph\n");
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }

    set_env("GGML_CUDA_MOE_CACHE", "0");
    if (ggml_backend_graph_compute(cpu, graph.graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "CPU reference compute failed\n");
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    std::vector<float> reference(ggml_nelements(graph.out));
    ggml_backend_tensor_get(
            graph.out, reference.data(), 0, reference.size() * sizeof(float));

    test_graph fused_graph = make_fused_graph(
            cpu, weights, gate_weights, activations, ids);
    if (!fused_graph.ctx || !fused_graph.buffer) {
        fprintf(stderr, "failed to create fused test graph\n");
        free_graph(fused_graph);
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    set_env("GGML_CUDA_MOE_CACHE", "0");
    if (ggml_backend_graph_compute(cpu, fused_graph.graph) !=
            GGML_STATUS_SUCCESS) {
        fprintf(stderr, "fused CPU reference compute failed\n");
        free_graph(fused_graph);
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    std::vector<float> fused_reference(ggml_nelements(fused_graph.out));
    ggml_backend_tensor_get(
            fused_graph.out, fused_reference.data(), 0,
            fused_reference.size() * sizeof(float));

    test_graph clamped_fused_graph = make_clamped_fused_graph(
            cpu, weights, gate_weights, activations, ids);
    if (!clamped_fused_graph.ctx || !clamped_fused_graph.buffer) {
        fprintf(stderr, "failed to create clamped fused test graph\n");
        free_graph(clamped_fused_graph);
        free_graph(fused_graph);
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    set_env("GGML_CUDA_MOE_CACHE", "0");
    if (ggml_backend_graph_compute(cpu, clamped_fused_graph.graph) !=
            GGML_STATUS_SUCCESS) {
        fprintf(stderr, "clamped fused CPU reference compute failed\n");
        free_graph(clamped_fused_graph);
        free_graph(fused_graph);
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    std::vector<float> clamped_fused_reference(
            ggml_nelements(clamped_fused_graph.out));
    ggml_backend_tensor_get(
            clamped_fused_graph.out, clamped_fused_reference.data(), 0,
            clamped_fused_reference.size() * sizeof(float));

    test_graph atomic_bundle_graph = make_atomic_bundle_graph(
            cpu, weights, gate_weights, down_weights, activations, ids);
    if (!atomic_bundle_graph.ctx || !atomic_bundle_graph.buffer) {
        fprintf(stderr, "failed to create atomic bundle test graph\n");
        free_graph(atomic_bundle_graph);
        free_graph(clamped_fused_graph);
        free_graph(fused_graph);
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }

    int inventory_owner = 0;
    const ggml_moe_expert_inventory_part inventory_parts[] = {
        {GGML_MOE_EXPERT_PART_GATE, gate_weights, gate_weights->data,
         ggml_nbytes(gate_weights), gate_weights->nb[2],
         gate_weights->ne[0], gate_weights->ne[1], gate_weights->ne[2], gate_weights->type},
        {GGML_MOE_EXPERT_PART_UP, weights, weights->data,
         ggml_nbytes(weights), weights->nb[2],
         weights->ne[0], weights->ne[1], weights->ne[2], weights->type},
        {GGML_MOE_EXPERT_PART_DOWN, down_weights, down_weights->data,
         ggml_nbytes(down_weights), down_weights->nb[2],
         down_weights->ne[0], down_weights->ne[1], down_weights->ne[2], down_weights->type},
    };
    const ggml_moe_expert_inventory_group inventory_group = {
        &inventory_owner, GGML_MOE_EXPERT_INVENTORY_ARCH_TEST,
        0, inventory_parts, 3,
    };
    if (ggml_moe_expert_inventory_register(&inventory_group) !=
            GGML_MOE_EXPERT_STORE_OK) {
        fprintf(stderr, "failed to register atomic bundle test inventory\n");
        free_graph(atomic_bundle_graph);
        free_graph(clamped_fused_graph);
        free_graph(fused_graph);
        free_graph(graph);
        ggml_backend_buffer_free(static_buffer);
        ggml_free(static_ctx);
        ggml_backend_free(cuda);
        ggml_backend_free(cpu);
        return 1;
    }
    if (ggml_moe_expert_inventory_unregister_model(&inventory_owner) !=
            GGML_MOE_EXPERT_STORE_OK) {
        fprintf(stderr, "failed to stage unmanaged cache tests\n");
        return 1;
    }

    bool ok = run_capability_queries(cuda_device, cpu);
    const ggml_moe_cache_tensor_desc unmanaged_desc = {
        weights->name, weights->data, weights->nb[2],
        weights->ne[0], weights->ne[1], weights->ne[2], weights->type,
    };
    const bool unmanaged_provider_ok = ggml_moe_cache.classify &&
        ggml_moe_cache.classify(&unmanaged_desc) == GGML_MOE_PROVIDER_UNMANAGED;
    printf("cache-provider-unmanaged: %s\n",
            unmanaged_provider_ok ? "OK" : "FAIL");
    ok &= unmanaged_provider_ok;
    const bool mixed_route_pin_ok =
        ggml_moe_cache_test_mixed_route_bundle_pin_guard() != 0;
    printf("cache-mixed-route-bundle-pin: %s\n",
            mixed_route_pin_ok ? "OK" : "FAIL");
    ok &= mixed_route_pin_ok;
    const bool per_role_eviction_ok =
        ggml_moe_cache_test_per_role_atomic_eviction() != 0;
    printf("cache-per-role-atomic-eviction: %s\n",
            per_role_eviction_ok ? "OK" : "FAIL");
    ok &= per_role_eviction_ok;
    const bool static_slab_failure_ok =
        ggml_moe_cache_test_static_slab_failure() != 0;
    printf("cache-static-slab-failure-closed: %s\n",
            static_slab_failure_ok ? "OK" : "FAIL");
    ok &= static_slab_failure_ok;
    const bool static_pages_ok =
        ggml_moe_cache_test_static_exclusive_pages() != 0;
    printf("cache-static-exclusive-pages: %s\n",
            static_pages_ok ? "OK" : "FAIL");
    ok &= static_pages_ok;
    const bool mxfp4_full_byte_restore_ok =
        ggml_moe_cache_test_mxfp4_full_byte_restore() != 0;
    printf("cache-mxfp4-exclusive-full-byte-restore: %s\n",
            mxfp4_full_byte_restore_ok ? "OK" : "FAIL");
    ok &= mxfp4_full_byte_restore_ok;
    const bool static_reader_barrier_ok =
        ggml_moe_cache_test_static_reader_barrier() != 0;
    printf("cache-static-release-reader-barrier: %s\n",
            static_reader_barrier_ok ? "OK" : "FAIL");
    ok &= static_reader_barrier_ok;
    const bool static_partial_madvise_ok =
        ggml_moe_cache_test_static_partial_madvise() != 0;
    printf("cache-static-partial-madvise-accounting: %s\n",
            static_partial_madvise_ok ? "OK" : "FAIL");
    ok &= static_partial_madvise_ok;
    const bool dynamic_contention_ok =
        ggml_moe_cache_test_dynamic_contention_guard() != 0;
    printf("cache-dynamic-decommitted-contention: %s\n",
            dynamic_contention_ok ? "OK" : "FAIL");
    ok &= dynamic_contention_ok;
    const bool dynamic_worker_fairness_ok =
        ggml_moe_cache_test_dynamic_worker_fairness() != 0;
    printf("cache-dynamic-worker-planner-fairness: %s\n",
            dynamic_worker_fairness_ok ? "OK" : "FAIL");
    ok &= dynamic_worker_fairness_ok;
    const bool dynamic_unregister_isolation_ok =
        ggml_moe_cache_test_dynamic_unregister_isolation() != 0;
    printf("cache-dynamic-unrelated-unregister-isolation: %s\n",
            dynamic_unregister_isolation_ok ? "OK" : "FAIL");
    ok &= dynamic_unregister_isolation_ok;
    const bool dynamic_tracker_stress_ok =
        ggml_moe_cache_test_dynamic_tracker_stress() != 0;
    printf("cache-dynamic-tracker-worker-planner-stress: %s\n",
            dynamic_tracker_stress_ok ? "OK" : "FAIL");
    ok &= dynamic_tracker_stress_ok;
    const bool dynamic_lru_order_ok =
        ggml_moe_cache_test_dynamic_lru_order() != 0;
    printf("cache-dynamic-lru-victim-order: %s\n",
            dynamic_lru_order_ok ? "OK" : "FAIL");
    ok &= dynamic_lru_order_ok;
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", nullptr);
    bool dynamic_decode_threshold_ok =
        ggml_moe_cache_test_dynamic_decode_tokens() == 8;
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", "6");
    dynamic_decode_threshold_ok &=
        ggml_moe_cache_test_dynamic_decode_tokens() == 6;
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", "0");
    dynamic_decode_threshold_ok &=
        ggml_moe_cache_test_dynamic_decode_tokens() == 8;
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", "65");
    dynamic_decode_threshold_ok &=
        ggml_moe_cache_test_dynamic_decode_tokens() == 8;
    set_env("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_DECODE_TOKENS", nullptr);
    printf("cache-dynamic-decode-threshold-config: %s\n",
            dynamic_decode_threshold_ok ? "OK" : "FAIL");
    ok &= dynamic_decode_threshold_ok;
    const bool dynamic_packed_waves_ok =
        ggml_moe_cache_test_dynamic_packed_waves() != 0;
    printf("cache-dynamic-packed-wave-fifo-remainder: %s\n",
            dynamic_packed_waves_ok ? "OK" : "FAIL");
    ok &= dynamic_packed_waves_ok;
    const bool dynamic_wave_cap_ok =
        ggml_moe_cache_test_dynamic_wave_cap() != 0;
    printf("cache-dynamic-transaction-cap-linear-growth-512mib: %s\n",
            dynamic_wave_cap_ok ? "OK" : "FAIL");
    ok &= dynamic_wave_cap_ok;
    const bool dynamic_prefill_phase_policy_ok =
        ggml_moe_cache_test_dynamic_prefill_phase_policy() != 0;
    printf("cache-dynamic-prefill-admit-no-replace-decode-lru: %s\n",
            dynamic_prefill_phase_policy_ok ? "OK" : "FAIL");
    ok &= dynamic_prefill_phase_policy_ok;
    const bool dynamic_device_isolation_ok =
        ggml_moe_cache_test_dynamic_device_isolation() != 0;
    printf("cache-dynamic-device-authority-isolation: %s\n",
            dynamic_device_isolation_ok ? "OK" : "FAIL");
    ok &= dynamic_device_isolation_ok;
    ok &= run_static_inventory_rejection();
    ok &= run_static_released_row_boundaries(cuda, cpu, capture);
    if (getenv("GGML_MOE_CACHE_TEST_TEARDOWN_FAIL_CHILD")) {
        // Unreachable under the fail-stop contract. If teardown ever returns,
        // exercise the formerly dangerous next step and leave an observable
        // marker for the parent subprocess assertion.
        ggml_moe_cache_unregister(cuda_reg);
        fprintf(stderr, "backend unregister/unload continued after teardown restore failure\n");
        return 86;
    }
    ok &= run_teardown_failstop_subprocess(
            argc > 0 ? argv[0] : nullptr);
    ok &= run_invalidation_hook_coverage(cpu);
    ok &= run_scenario("cache-hit", nullptr, cuda, cpu, graph, reference, capture);
    ok &= run_scenario(
            "cache-generic-mmv", nullptr, cuda, cpu, graph, reference,
            capture, "1", nullptr, "0");
    ok &= run_scenario("dispatch-fallback", "dispatch", cuda, cpu, graph, reference, capture);
    ok &= run_scenario("collect-fallback", "collect", cuda, cpu, graph, reference, capture);
    ok &= ggml_moe_expert_inventory_register(&inventory_group) ==
        GGML_MOE_EXPERT_STORE_OK;
    const bool disabled_provider_ok = ggml_moe_cache.classify &&
        ggml_moe_cache.classify(&unmanaged_desc) == GGML_MOE_PROVIDER_UNMANAGED;
    printf("cache-provider-managed-disabled: %s\n",
            disabled_provider_ok ? "OK" : "FAIL");
    ok &= disabled_provider_ok;
    configure_cache(nullptr);
    ggml_moe_cache_config provider_config = {};
    ggml_backend_t provider_backends[] = {cuda, cpu};
    void * provider_session = nullptr;
    if (ggml_moe_cache.query_config(0, 4, &provider_config) &&
        ggml_moe_cache.session_create && ggml_moe_cache.session_enter &&
        ggml_moe_cache.session_leave && ggml_moe_cache.session_destroy) {
        provider_session = ggml_moe_cache.session_create(
                (void * const *)provider_backends, 2, &provider_config);
    }
    if (provider_session) {
        ggml_moe_cache.session_enter(provider_session);
    }
    const bool managed_provider_ok = provider_session &&
        ggml_moe_cache.classify(&unmanaged_desc) == GGML_MOE_PROVIDER_READY;
    if (provider_session) {
        ggml_moe_cache.session_leave(provider_session);
        ggml_moe_cache.session_destroy(provider_session);
    }
    printf("cache-provider-managed-enabled: %s\n",
            managed_provider_ok ? "OK" : "FAIL");
    ok &= managed_provider_ok;


    ok &= ggml_moe_expert_inventory_unregister_model(&inventory_owner) ==
        GGML_MOE_EXPERT_STORE_OK;
    ok &= run_scenario("insert-fallback", "insert", cuda, cpu, graph, reference, capture);
    ok &= run_scenario("slab-fallback", "slab", cuda, cpu, graph, reference, capture);
    ok &= ggml_moe_expert_inventory_register(&inventory_group) ==
        GGML_MOE_EXPERT_STORE_OK;
    for (const int64_t boundary : {INT64_C(8), INT64_C(9), INT64_C(32),
                                  INT64_C(64), INT64_C(128), INT64_C(129)}) {
        ok &= run_managed_prefill_boundary(
                boundary, cuda, cpu, weights, capture);
    }
    ok &= run_malformed_provider_scenario(
            "cache-provider-classify-not-applicable-error",
            GGML_MOE_PROVIDER_NOT_APPLICABLE, false,
            cuda, cpu, graph, weights);
    ok &= run_malformed_provider_scenario(
            "cache-provider-classify-unknown-error", 99, false,
            cuda, cpu, graph, weights);
    ok &= run_malformed_provider_scenario(
            "cache-provider-row-location-unknown-error", 0, true,
            cuda, cpu, graph, weights);
    ok &= run_managed_unregister_lifetime(
            "cache-managed-unregister-all-host", "hold-source", false,
            cuda, cpu, graph, weights, ids,
            &inventory_owner, inventory_group, capture);
    ok &= run_managed_unregister_lifetime(
            "cache-managed-unregister-mixed", "hold-source-after-hit", true,
            cuda, cpu, graph, weights, ids,
            &inventory_owner, inventory_group, capture);
    ok &= run_managed_error_scenario(
            "cache-provider-managed-dormant-error", "dormant",
            cuda, cpu, graph, weights, capture, false);
    ok &= run_managed_error_scenario(
            "cache-provider-managed-begin-error", "managed-begin",
            cuda, cpu, graph, weights, capture, false);
    ok &= run_managed_error_scenario(
            "cache-managed-insert-error", "insert",
            cuda, cpu, graph, weights, capture, false);
    ok &= run_managed_error_scenario(
            "cache-managed-unfused-prepare-error", "prepare",
            cuda, cpu, graph, weights, capture, false);
    ok &= run_managed_error_scenario(
            "cache-managed-unfused-dispatch-error", "dispatch",
            cuda, cpu, graph, weights, capture, false);
    ok &= run_managed_error_scenario(
            "cache-managed-unfused-collect-error", "collect",
            cuda, cpu, graph, weights, capture, false);
    ok &= run_managed_error_scenario(
            "cache-managed-fused-prepare-error", "prepare",
            cuda, cpu, atomic_bundle_graph, weights, capture, true);
    ok &= run_managed_error_scenario(
            "cache-managed-fused-dispatch-error", "fused-dispatch",
            cuda, cpu, atomic_bundle_graph, weights, capture, true);
    ok &= run_managed_error_scenario(
            "cache-managed-fused-collect-error", "fused-collect",
            cuda, cpu, atomic_bundle_graph, weights, capture, true);
    ok &= run_atomic_bundle_shadow(
            cuda, cpu, atomic_bundle_graph, ids, capture);
    ok &= run_shadow_model_churn(
            cuda, cpu, atomic_bundle_graph, ids,
            &inventory_owner, inventory_group, capture);
    ok &= ggml_moe_expert_inventory_unregister_model(&inventory_owner) ==
        GGML_MOE_EXPERT_STORE_OK;
    ok &= run_scenario(
            "cache-fused-swiglu", nullptr, cuda, cpu,
            fused_graph, fused_reference, capture,
            "1", "fusion-nodes=");
    ok &= run_scenario(
            "cache-fused-dispatch-fallback", "dispatch", cuda, cpu,
            fused_graph, fused_reference, capture,
            "1", "fusion-attempts=");
    ok &= run_scenario(
            "cache-fused-collect-fallback", "collect", cuda, cpu,
            fused_graph, fused_reference, capture,
            "1", "fusion-nodes=");
    ok &= run_scenario(
            "cache-fused-clamped-swiglu", nullptr, cuda, cpu,
            clamped_fused_graph, clamped_fused_reference, capture,
            "1", "fusion-nodes=");
    ok &= run_scenario(
            "cache-fused-clamped-collect-fallback", "collect", cuda, cpu,
            clamped_fused_graph, clamped_fused_reference, capture,
            "1", "fusion-nodes=");
    ok &= run_fused_partial_invalidation(
            cuda, cpu, weights, gate_weights, activations,
            weights_q4.data(), gate_weights_q4.data(),
            fused_reference, capture);
    ok &= run_fused_concurrent_sessions(
            cuda_device, cuda, cpu, weights, gate_weights,
            activations, ids, fused_graph, fused_reference, capture);
    ok &= run_fused_repeated_lifecycle(
            cuda, cpu, fused_graph, fused_reference, capture);
    ok &= run_multi_token_scenario(
            cuda, cpu, weights, gate_weights, capture);
    ok &= run_mxfp4_shared_pool(cuda, cpu, capture);
    const size_t expert_size = ggml_nbytes(weights) / n_expert;
    ok &= run_precensus_invalidation(
            cuda, cpu, graph, weights,
            weights_q4.data() + (n_expert - 1) * expert_size,
            expert_size, reference, capture);

    const int32_t repeated_ids[n_used] = { 0, 0 };
    ggml_backend_tensor_set(ids, repeated_ids, 0, sizeof(repeated_ids));
    set_env("GGML_CUDA_MOE_CACHE", "0");
    if (ggml_backend_graph_compute(cpu, graph.graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "cache-invalidate: initial CPU reference compute failed\n");
        ok = false;
    } else {
        std::vector<float> old_reference(ggml_nelements(graph.out));
        ggml_backend_tensor_get(
                graph.out, old_reference.data(), 0,
                old_reference.size() * sizeof(float));

        std::vector<float> replacement_f32(n_in);
        for (size_t index = 0; index < replacement_f32.size(); index++) {
            replacement_f32[index] =
                1.25f + 0.3f * std::sin((float) index * 0.041f);
        }
        std::vector<uint8_t> replacement_q4(
                ggml_row_size(GGML_TYPE_Q4_0, n_in));
        const size_t replacement_size = ggml_quantize_chunk(
                GGML_TYPE_Q4_0, replacement_f32.data(), replacement_q4.data(),
                0, 1, n_in, nullptr);
        if (replacement_size != replacement_q4.size()) {
            fprintf(stderr, "cache-invalidate: unexpected replacement size\n");
            ok = false;
        } else {
            ok &= run_invalidation_scenario(
                    cuda, cpu, graph, weights, replacement_q4,
                    old_reference, capture);
        }
    }

    stress_fixture stress;
    if (!init_stress_fixture(stress, cpu)) {
        fprintf(stderr, "failed to initialize cache stress fixture\n");
        ok = false;
    } else {
        ok &= run_concurrent_sessions(
                cuda_device, cuda, cpu, stress, capture);
        ok &= run_repeated_lifecycle(cuda, cpu, stress, capture);
        ok &= run_fill_invalidation(cuda, cpu, stress, capture);
    }
    free_stress_fixture(stress);
    ok &= run_scope_isolation(cuda, cpu, weights);
    ok &= run_explicit_session_config(cuda, cpu);
    ok &= run_policy_diagnostics(cuda, cpu, weights, capture);
    ok &= run_cpu_overlap_policy(cuda, cpu, weights, capture);
    ok &= run_adaptive_cpu_overlap_policy(cuda, cpu, weights, capture);
    ok &= run_shape_liveness(cuda, cpu);
    ok &= run_exact_shape_inventory(cuda, cpu, capture);
    ok &= run_complete_pool_allocation(cuda, cpu);
    ok &= run_shared_budget(cuda, cpu, capture);
    ok &= run_route_override(cuda_device, cuda, cpu, capture);
    ok &= run_admission_policy(cuda, cpu, capture);

    free_graph(atomic_bundle_graph);
    free_graph(clamped_fused_graph);
    free_graph(fused_graph);
    free_graph(graph);
    ggml_backend_free(cuda);
#ifdef GGML_BACKEND_DL
    ggml_backend_unload(cuda_reg);
    ggml_backend_buffer_free(static_buffer);
    static_buffer = nullptr;
    printf("cache-backend-unload: OK\n");

    ggml_backend_dev_t reloaded_device = find_cuda_device();
    ggml_backend_t reloaded_cuda = reloaded_device
        ? ggml_backend_dev_init(reloaded_device, nullptr) : nullptr;
    configure_cache(nullptr);
    void * reloaded_session = reloaded_cuda
        ? create_direct_session(reloaded_cuda, cpu) : nullptr;
    const bool reload_ok = reloaded_session != nullptr;
    if (reloaded_session) {
        ggml_moe_cache.session_destroy(reloaded_session);
    }
    if (reloaded_cuda) {
        ggml_backend_reg_t reloaded_reg =
            ggml_backend_dev_backend_reg(reloaded_device);
        ggml_backend_free(reloaded_cuda);
        ggml_backend_unload(reloaded_reg);
    }
    printf("cache-backend-reload: %s\n", reload_ok ? "OK" : "FAIL");
    ok &= reload_ok;
#else
    (void) cuda_reg;
    printf("cache-backend-unload: SKIP (static backend)\n");
#endif
    if (static_buffer) {
        ggml_backend_buffer_free(static_buffer);
    }
    ggml_free(static_ctx);
    ggml_quantize_free();
    ggml_backend_free(cpu);
    if (const char * shadow = getenv("GGML_CUDA_MOE_EXPERT_STORE_SHADOW")) {
        if (strcmp(shadow, "1") == 0) {
            const std::string stats = capture.get_expert_store_shadow_stats();
            const bool shadow_ok = capture.expert_store_shadow_ok() &&
                has_positive_field(stats, "atomic-registrations=") &&
                has_positive_field(stats, "atomic-complete=") &&
                has_positive_field(stats, "release-complete=") &&
                has_positive_field(stats, "replacement-release=") &&
                has_positive_field(stats, "model-cleanups=") &&
                has_positive_field(stats, "insert-failure-part-rollback=");
            printf("cache-expert-store-shadow: %s\n", shadow_ok ? "OK" : "FAIL");
            if (!shadow_ok) {
                fprintf(stderr, "cache-expert-store-shadow stats:\n%s",
                        stats.c_str());
            }
            ok &= shadow_ok;
        }
    }
    ggml_log_set(nullptr, nullptr);
    return ok ? 0 : 1;
}
