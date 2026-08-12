// Expert Store V2 M2: store-owned mixed CPU/GPU MUL_MAT_ID dispatch path.
//
// Owns (design r3 §5.1c): one per-device slot arena at bundle granularity,
// a pinned activation staging buffer that thread 0 writes GPU-set rows into,
// device activation/output buffers, a pinned result bounce buffer, and one
// store-owned non-blocking compute stream with a single done event per node.
// Deliberately independent of the V1 moe-cache session/multiwave machinery;
// only the stateless kernel launchers (quantize_row_q8_1_cuda,
// ggml_cuda_moe_cache_mmv) are shared.
//
// Failure contract (§5.1b): any CUDA failure after enqueue is graph-fatal
// fail-closed; the dispatcher latches fatal and refuses further nodes.

#include "common.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "../ggml-expert-store-v2.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#define ES2_LOG(...) do { fprintf(stderr, __VA_ARGS__); } while (0)

namespace {

constexpr int     es2_max_rows      = GGML_EXPERT_STORE_V2_MAX_GPU_ROWS;
constexpr int64_t es2_act_row_cap   = 4096;  // f32 elements per activation row
constexpr int64_t es2_out_row_cap   = 4096;  // f32 elements per output row

struct es2_state {
    std::mutex mu;
    const void * model      = nullptr;
    int          device     = 0;      // logical CUDA device
    bool         claimed    = false;  // post_reserve completed for model
    bool         fatal      = false;  // latched post-enqueue failure
    bool         node_live  = false;

    // device slot arena (bundle granularity)
    char *   arena       = nullptr;
    size_t   arena_bytes = 0;
    size_t   slot_stride = 0;
    int64_t  n_slots     = 0;
    size_t   role_off[3]   = {0, 0, 0};
    size_t   role_bytes[3] = {0, 0, 0};

    // pinned staging for uploads (fixed, reused per bundle batch)
    char *   h_staging       = nullptr;
    size_t   h_staging_bytes = 0;

    // fixed per-node buffers (depth 1: the single event sync inside each
    // node proves the buffers are idle before the next node enqueues)
    float *   h_act  = nullptr;   // pinned activation staging (§5.1c (a))
    int32_t * h_ids  = nullptr;   // pinned slot ids + activation map
    float *   h_out  = nullptr;   // pinned result bounce
    char *    d_act  = nullptr;   // device activation ring (f32)
    void *    d_act_q8 = nullptr; // device quantized activations
    float *   d_out  = nullptr;   // device output ring
    int32_t * d_ids  = nullptr;

    cudaStream_t stream = nullptr;
    cudaEvent_t  done   = nullptr;

    // M3 migration backend: low-priority migration stream (design §5.2), a
    // free-slot list at bundle granularity, and the store-owned engine.
    cudaStream_t mstream = nullptr;
    std::vector<int64_t> free_slots;
    ggml_expert_store_engine  * engine  = nullptr;
    ggml_expert_store_policy  * policy  = nullptr;
    ggml_expert_store_limiter * limiter = nullptr;

    // release-vs-live-node happens-before edge (review m2-tests HIGH 1)
    ggml_expert_store_lifecycle * lc = nullptr;

    // node bookkeeping
    int     node_wtype = 0;
    int     node_rows  = 0;
    int64_t node_n_in  = 0;
    int64_t node_n_out = 0;

    // stats
    long long nodes = 0, rows = 0, act_dedup = 0, refused_shape = 0;
    double sync_wait_us = 0.0, enqueue_us = 0.0;
};

es2_state g_es2;

bool es2_enabled() {
    const char * e = getenv("LLAMA_EXPERT_STORE_M2");
    return ggml_expert_store_v2_enabled() && e && *e && strcmp(e, "0") != 0;
}

bool es2_cuda_ok(cudaError_t err, const char * what) {
    if (err == cudaSuccess) {
        return true;
    }
    ES2_LOG("[expert-store-v2] CUDA failure (%s): %s\n", what, cudaGetErrorString(err));
    return false;
}

void es2_free_all_locked(es2_state & s) {
    if (s.stream)   { cudaStreamSynchronize(s.stream); }
    if (s.mstream)  { cudaStreamSynchronize(s.mstream); cudaStreamDestroy(s.mstream); s.mstream = nullptr; }
    s.free_slots.clear();
    if (s.done)     { cudaEventDestroy(s.done);   s.done = nullptr; }
    if (s.stream)   { cudaStreamDestroy(s.stream); s.stream = nullptr; }
    if (s.arena)    { cudaFree(s.arena);    s.arena = nullptr; }
    if (s.d_act)    { cudaFree(s.d_act);    s.d_act = nullptr; }
    if (s.d_act_q8) { cudaFree(s.d_act_q8); s.d_act_q8 = nullptr; }
    if (s.d_out)    { cudaFree(s.d_out);    s.d_out = nullptr; }
    if (s.d_ids)    { cudaFree(s.d_ids);    s.d_ids = nullptr; }
    if (s.h_staging){ cudaFreeHost(s.h_staging); s.h_staging = nullptr; }
    if (s.h_act)    { cudaFreeHost(s.h_act); s.h_act = nullptr; }
    if (s.h_ids)    { cudaFreeHost(s.h_ids); s.h_ids = nullptr; }
    if (s.h_out)    { cudaFreeHost(s.h_out); s.h_out = nullptr; }
    s.claimed = false;
    s.model = nullptr;
    s.n_slots = 0;
    s.node_live = false;
}

// heat file: "<layer> <expert> <count>" lines (tools/expert-store/generate-heat.py)
std::map<std::pair<int32_t, int64_t>, double> es2_load_heat(const char * path) {
    std::map<std::pair<int32_t, int64_t>, double> heat;
    FILE * f = fopen(path, "r");
    if (!f) {
        return heat;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        long layer, expert; double count;
        if (line[0] == '#') continue;
        if (sscanf(line, "%ld %ld %lf", &layer, &expert, &count) == 3) {
            heat[{(int32_t) layer, (int64_t) expert}] = count;
        }
    }
    fclose(f);
    return heat;
}

// ---- M3 migrate hooks: slots + async copies on the migration stream ----
// Called only from the engine worker thread (plus post_reserve/release under
// the engine's stop ordering), so free_slots needs no extra lock.
int es2_mig_slot_acquire(void * backend, void * dev_parts[3], void ** slot) {
    es2_state & s = *(es2_state *) backend;
    if (s.free_slots.empty()) return 0;
    const int64_t idx = s.free_slots.back();
    s.free_slots.pop_back();
    char * base = s.arena + (size_t) idx * s.slot_stride;
    for (int r = 0; r < 3; ++r) dev_parts[r] = base + s.role_off[r];
    *slot = (void *) (intptr_t) (idx + 1);
    return 1;
}
void es2_mig_slot_release(void * backend, void * slot) {
    es2_state & s = *(es2_state *) backend;
    const int64_t idx = (int64_t) (intptr_t) slot - 1;
    if (idx >= 0 && idx < s.n_slots) s.free_slots.push_back(idx);
}
void * es2_mig_staging(void * backend, size_t * bytes) {
    es2_state & s = *(es2_state *) backend;
    *bytes = s.h_staging_bytes; // idle after the initial claim upload
    return s.h_staging;
}
int es2_mig_h2d_begin(void * backend, void * slot, const void * staging, const size_t part_bytes[3], void ** op) {
    es2_state & s = *(es2_state *) backend;
    const int64_t idx = (int64_t) (intptr_t) slot - 1;
    if (idx < 0 || idx >= s.n_slots || !es2_cuda_ok(cudaSetDevice(s.device), "mig set device")) return 0;
    char * base = s.arena + (size_t) idx * s.slot_stride;
    const char * st = (const char *) staging;
    cudaEvent_t ev = nullptr;
    if (!es2_cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "mig event")) return 0;
    for (int r = 0; r < 3; ++r) {
        if (part_bytes[r] > s.role_bytes[r] ||
            !es2_cuda_ok(cudaMemcpyAsync(base + s.role_off[r], st, part_bytes[r], cudaMemcpyHostToDevice, s.mstream), "mig H2D")) {
            cudaEventDestroy(ev);
            return 0;
        }
        st += part_bytes[r];
    }
    if (!es2_cuda_ok(cudaEventRecord(ev, s.mstream), "mig H2D record")) { cudaEventDestroy(ev); return 0; }
    *op = (void *) ev;
    return 1;
}
int es2_mig_d2h_begin(void * backend, void * const dev_parts[3], const size_t part_bytes[3], void * staging, void ** op) {
    es2_state & s = *(es2_state *) backend;
    if (!es2_cuda_ok(cudaSetDevice(s.device), "mig set device")) return 0;
    char * st = (char *) staging;
    cudaEvent_t ev = nullptr;
    if (!es2_cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "mig event")) return 0;
    for (int r = 0; r < 3; ++r) {
        if (!es2_cuda_ok(cudaMemcpyAsync(st, dev_parts[r], part_bytes[r], cudaMemcpyDeviceToHost, s.mstream), "mig D2H")) {
            cudaEventDestroy(ev);
            return 0;
        }
        st += part_bytes[r];
    }
    if (!es2_cuda_ok(cudaEventRecord(ev, s.mstream), "mig D2H record")) { cudaEventDestroy(ev); return 0; }
    *op = (void *) ev;
    return 1;
}
int es2_mig_poll(void * backend, void * op) {
    (void) backend;
    cudaEvent_t ev = (cudaEvent_t) op;
    const cudaError_t err = cudaEventQuery(ev);
    if (err == cudaErrorNotReady) return 0;
    cudaEventDestroy(ev);
    return err == cudaSuccess ? 1 : -1;
}

double es2_env_double(const char * name, double dflt) {
    if (const char * e = getenv(name)) { const double v = atof(e); if (v > 0) return v; }
    return dflt;
}

int es2_post_reserve(const void * model, int32_t n_layers, int64_t n_experts) {
    if (!es2_enabled()) {
        return 1;
    }
    ggml_expert_model_source * source = ggml_expert_store_v2_gpu_source();
    std::lock_guard<std::mutex> lock(g_es2.mu);
    es2_state & s = g_es2;
    if (s.claimed && s.model == model) {
        return 1; // idempotent for repeated sched_reserve on the same model
    }
    if (s.claimed) {
        ES2_LOG("[expert-store-v2] second concurrent model claim fails closed\n");
        return 0;
    }
    // Unit-test injection: claim ordering fail-closed.
    if (getenv("LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL")) {
        ES2_LOG("[expert-store-v2] injected post-reserve claim failure (fail-closed)\n");
        return 0;
    }
    double coverage = 0.0;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_COVERAGE")) {
        coverage = atof(e) / 100.0;
    }
    if (coverage <= 0.0) {
        return 1; // host-only: nothing to claim, dispatcher stays inactive
    }
    coverage = std::min(coverage, 1.0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        ES2_LOG("[expert-store-v2] coverage requested but no CUDA device: fail closed\n");
        return 0;
    }
    s.device = 0;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_DEVICE")) {
        s.device = atoi(e);
    }
    if (s.device < 0 || s.device >= n_dev || !es2_cuda_ok(cudaSetDevice(s.device), "set device")) {
        return 0;
    }

    // Slot geometry: per-layer part sizes may differ (k-quant mixes assign
    // e.g. q6_K down projections to some layers), so the slot stride and
    // fixed role offsets are computed from the per-role maxima across all
    // layers; uploads use each bundle's own part sizes.
    // The slot-indexed matvec requires slot_stride % type_size == 0, so the
    // alignment is the LCM of every weight type size across layers/roles.
    size_t align = 16;
    for (int32_t layer = 0; layer < n_layers; ++layer) {
        ggml_expert_store_pin probe = {};
        int32_t types[3] = {0, 0, 0};
        if (!ggml_expert_store_pin_read(model, layer, 0, &probe) ||
            !ggml_expert_store_bundle_types(model, layer, 0, types)) {
            ES2_LOG("[expert-store-v2] cannot probe bundle (%d,0) for slot geometry\n", layer);
            return 0;
        }
        for (int r = 0; r < 3; ++r) {
            s.role_bytes[r] = std::max(s.role_bytes[r], probe.part_bytes[r]);
            const size_t ts = ggml_type_size((ggml_type) types[r]);
            if (ts == 0) {
                ggml_expert_store_unpin_read(model, &probe);
                return 0;
            }
            const size_t g = std::__gcd(align, ts);
            if (align / g > SIZE_MAX / ts) {
                ggml_expert_store_unpin_read(model, &probe);
                return 0;
            }
            align = align / g * ts;
        }
        ggml_expert_store_unpin_read(model, &probe);
    }
    size_t stride = 0;
    for (int r = 0; r < 3; ++r) {
        s.role_off[r] = stride;
        stride += (s.role_bytes[r] + align - 1) / align * align;
    }
    s.slot_stride = stride;

    const int64_t per_layer = std::max<int64_t>(0, (int64_t) (coverage * (double) n_experts + 0.5));
    const int64_t per_layer_arena = std::min<int64_t>(per_layer, n_experts);
    // M3: the initial fill may cover fewer slots than the arena; the
    // remainder forms the migration free list.
    double init_cov = coverage;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_INITIAL_COVERAGE")) {
        init_cov = std::min(atof(e) / 100.0, coverage);
    }
    const int64_t per_layer_init = std::max<int64_t>(0,
        std::min<int64_t>((int64_t) (init_cov * (double) n_experts + 0.5), per_layer_arena));
    const int64_t want_slots = (int64_t) n_layers * per_layer_arena;
    if (want_slots <= 0) {
        return 1;
    }

    // Fixed pinned/device node buffers.
    const size_t act_bytes = (size_t) es2_max_rows * es2_act_row_cap * sizeof(float);
    const size_t q8_rows   = (es2_act_row_cap + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING / QK8_1;
    const size_t q8_bytes  = (size_t) es2_max_rows * q8_rows * sizeof(block_q8_1);
    const size_t out_bytes = (size_t) es2_max_rows * es2_out_row_cap * sizeof(float);
    const size_t ids_bytes = (size_t) es2_max_rows * 2 * sizeof(int32_t);
    const size_t staging_bytes = 32ull << 20;

    size_t reserve = 3ull << 30;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_RESERVE_MIB")) {
        reserve = (size_t) atoll(e) << 20;
    }
    size_t free_b = 0, total_b = 0;
    if (!es2_cuda_ok(cudaMemGetInfo(&free_b, &total_b), "mem info")) {
        return 0;
    }
    const size_t fixed = act_bytes + q8_bytes + out_bytes + ids_bytes;
    const size_t need  = (size_t) want_slots * stride + fixed;
    if (free_b < reserve || free_b - reserve < need) {
        ES2_LOG("[expert-store-v2] arena claim fails closed: need %zu MiB (+%zu MiB reserve), free %zu MiB\n",
                need >> 20, reserve >> 20, free_b >> 20);
        return 0;
    }

    if (!es2_cuda_ok(cudaMalloc((void **) &s.arena, (size_t) want_slots * stride), "arena alloc") ||
        !es2_cuda_ok(cudaMalloc((void **) &s.d_act, act_bytes), "act alloc") ||
        !es2_cuda_ok(cudaMalloc(&s.d_act_q8, q8_bytes), "q8 alloc") ||
        !es2_cuda_ok(cudaMalloc((void **) &s.d_out, out_bytes), "out alloc") ||
        !es2_cuda_ok(cudaMalloc((void **) &s.d_ids, ids_bytes), "ids alloc") ||
        !es2_cuda_ok(cudaHostAlloc((void **) &s.h_staging, staging_bytes, cudaHostAllocPortable), "staging alloc") ||
        !es2_cuda_ok(cudaHostAlloc((void **) &s.h_act, act_bytes, cudaHostAllocPortable), "pinned act alloc") ||
        !es2_cuda_ok(cudaHostAlloc((void **) &s.h_ids, ids_bytes, cudaHostAllocPortable), "pinned ids alloc") ||
        !es2_cuda_ok(cudaHostAlloc((void **) &s.h_out, out_bytes, cudaHostAllocPortable), "pinned out alloc") ||
        !es2_cuda_ok(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "stream create") ||
        !es2_cuda_ok(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "event create")) {
        es2_free_all_locked(s);
        return 0;
    }
    {
        // migration stream at low priority: migration copies never order
        // ahead of the compute stream's wave work (design §5.2)
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        if (!es2_cuda_ok(cudaStreamCreateWithPriority(&s.mstream, cudaStreamNonBlocking, least), "mig stream create")) {
            es2_free_all_locked(s);
            return 0;
        }
    }
    s.arena_bytes     = (size_t) want_slots * stride;
    s.h_staging_bytes = staging_bytes;

    // Static placement: heat file if present, else uniform prior
    // (lowest-index experts per layer, design §6.3).
    std::map<std::pair<int32_t, int64_t>, double> heat;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_HEAT")) {
        heat = es2_load_heat(e);
        if (heat.empty()) {
            ES2_LOG("[expert-store-v2] heat file '%s' unreadable/empty: uniform prior\n", e);
        }
    }

    // Transactional claim (review m2-anchor HIGH): bundle bytes are uploaded
    // and every ticket is *prepared* during the loop, but nothing is
    // published until every upload has completed and verified. Any failure
    // cancels all prepared tickets and rolls back any published device copy
    // to HOST authority before freeing device memory, so a failed claim
    // leaves the model placement exactly as it was.
    int64_t slot = 0;
    size_t staged = 0;
    long long uploaded_ok = 0;
    std::vector<ggml_expert_store_ticket> pending;            // prepared, unpublished
    std::vector<int64_t> pending_slots;                       // arena slot per pending ticket
    std::vector<std::pair<int32_t, int64_t>> pending_keys;
    std::vector<size_t> pending_unsynced;                     // indices awaiting stream sync
    std::vector<std::pair<int32_t, int64_t>> published;       // rollback list
    std::vector<ggml_expert_store_slot_txn> txns;
    long long fail_after = -1;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL_AFTER")) {
        fail_after = atoll(e);
    }
    auto rollback = [&]() {
        cudaStreamSynchronize(s.stream); // quiesce in-flight uploads first
        for (auto & t : pending) {
            ggml_expert_store_cancel_copy(model, &t);
        }
        for (auto & k : published) {
            if (!ggml_expert_store_demote_device_authority(model, k.first, k.second)) {
                // pins cannot exist during claim; this is unreachable, but a
                // stuck rollback must be loud rather than dangling.
                ES2_LOG("[expert-store-v2] ROLLBACK FAILED for (%d,%" PRId64 ")\n", k.first, k.second);
            }
        }
        pending.clear();
        published.clear();
        es2_free_all_locked(s);
    };
    // A staging-ring reuse point: the stream sync is the upload completion
    // event for every bundle staged so far (slot txn UPLOADING -> UPLOADED).
    auto flush = [&]() -> bool {
        if (!pending_unsynced.empty() || staged) {
            if (!es2_cuda_ok(cudaStreamSynchronize(s.stream), "upload sync")) {
                return false;
            }
            for (size_t i : pending_unsynced) {
                if (!ggml_expert_store_slot_txn_upload_complete(&txns[i], /*verified=*/1)) {
                    return false;
                }
            }
            pending_unsynced.clear();
            staged = 0;
        }
        return true;
    };

    for (int32_t layer = 0; layer < n_layers && slot < want_slots; ++layer) {
        // rank experts for this layer
        std::vector<int64_t> order(n_experts);
        for (int64_t e = 0; e < n_experts; ++e) order[e] = e;
        if (!heat.empty()) {
            std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                auto ha = heat.find({layer, a}), hb = heat.find({layer, b});
                const double va = ha == heat.end() ? 0.0 : ha->second;
                const double vb = hb == heat.end() ? 0.0 : hb->second;
                return va > vb;
            });
        }
        for (int64_t k = 0; k < per_layer_init && slot < want_slots; ++k, ++slot) {
            const int64_t expert = order[k];
            // Original-format bundle bytes come from the persistent GGUF
            // source (verified against the first-read xxh3); the host arena
            // may hold repacked bytes that the GPU kernels cannot consume.
            ggml_expert_store_pin szpin = {};
            if (!ggml_expert_store_pin_read(model, layer, expert, &szpin)) {
                ES2_LOG("[expert-store-v2] size pin failed for (%d,%" PRId64 ")\n", layer, expert);
                es2_free_all_locked(s);
                return 0;
            }
            size_t part_bytes[3];
            size_t bundle_bytes = 0;
            bool ok = source != nullptr;
            for (int r = 0; r < 3; ++r) {
                part_bytes[r] = szpin.part_bytes[r];
                bundle_bytes += part_bytes[r];
                ok = ok && part_bytes[r] <= s.role_bytes[r];
            }
            ggml_expert_store_unpin_read(model, &szpin);
            ok = ok && bundle_bytes <= s.h_staging_bytes;
            if (ok && bundle_bytes > s.h_staging_bytes - staged) {
                ok = flush();
            }
            char * st = s.h_staging + staged;
            size_t got = 0;
            if (ok) {
                ok = ggml_expert_model_source_recovery_read(source, (uint64_t) layer, expert,
                                                            st, bundle_bytes, &got) != 0 &&
                     got == bundle_bytes;
                if (!ok) ES2_LOG("[expert-store-v2] recovery_read step failed (got=%zu want=%zu)\n", got, bundle_bytes);
            } else {
                ES2_LOG("[expert-store-v2] staging step failed (staged=%zu)\n", staged);
            }
            char * base = s.arena + (size_t) slot * stride;
            void * dev_parts[3];
            size_t part_off = 0;
            for (int r = 0; ok && r < 3; ++r) {
                dev_parts[r] = base + s.role_off[r];
                ok = es2_cuda_ok(cudaMemcpyAsync(dev_parts[r], st + part_off, part_bytes[r],
                                                 cudaMemcpyHostToDevice, s.stream), "bundle upload");
                part_off += part_bytes[r];
            }
            staged += bundle_bytes;
            ggml_expert_store_ticket ticket = {};
            if (ok) {
                ok = ggml_expert_store_prepare_copy(model, layer, expert, GGML_EXPERT_STORE_DEVICE, dev_parts, &ticket) != 0;
                if (!ok) ES2_LOG("[expert-store-v2] prepare_copy step failed\n");
            }
            if (ok && fail_after >= 0 && uploaded_ok >= fail_after) {
                ES2_LOG("[expert-store-v2] injected mid-claim failure after %lld uploads\n", uploaded_ok);
                ggml_expert_store_cancel_copy(model, &ticket);
                ok = false;
            }
            if (!ok) {
                ES2_LOG("[expert-store-v2] source upload failed for (%d,%" PRId64 "), rolling back claim\n", layer, expert);
                rollback();
                return 0;
            }
            txns.push_back({});
            ggml_expert_store_slot_txn & txn = txns.back();
            if (!ggml_expert_store_slot_txn_reserve(&txn) ||
                !ggml_expert_store_slot_txn_upload_begin(&txn)) {
                rollback();
                return 0;
            }
            pending_unsynced.push_back(txns.size() - 1);
            pending.push_back(ticket);
            pending_slots.push_back(slot);
            pending_keys.push_back({layer, expert});
            uploaded_ok++;
        }
        if (!flush()) {
            rollback();
            return 0;
        }
    }
    if (!flush()) {
        rollback();
        return 0;
    }
    // Publish phase: placement becomes visible only after ALL uploads have
    // completed and verified. The slot txn enforces the ordering contract.
    long long publish_fail_after = -1;
    if (const char * e = getenv("LLAMA_EXPERT_STORE_TEST_CLAIM_PUBLISH_FAIL_AFTER")) {
        publish_fail_after = atoll(e);
    }
    for (size_t i = 0; i < pending.size(); ++i) {
        const bool injected = publish_fail_after >= 0 && (long long) i >= publish_fail_after;
        if (injected || !ggml_expert_store_slot_txn_publish(&txns[i]) ||
            !ggml_expert_store_publish_copy_keep_host(model, &pending[i])) {
            ES2_LOG("[expert-store-v2] publish failed for (%d,%" PRId64 "), rolling back claim\n",
                    pending_keys[i].first, pending_keys[i].second);
            // cancel the not-yet-published tail (including this one), then
            // roll back the published prefix
            std::vector<ggml_expert_store_ticket> tail(pending.begin() + i, pending.end());
            pending = tail;
            rollback();
            return 0;
        }
        published.push_back(pending_keys[i]);
    }

    // M3: migration engine over the remaining free slots (opt-in). Failure
    // here is fail-closed like any claim failure: published placement is
    // rolled back and the context creation fails.
    if (getenv("LLAMA_EXPERT_STORE_M3")) {
        s.free_slots.clear();
        for (int64_t i = want_slots - 1; i >= slot; --i) s.free_slots.push_back(i);
        ggml_expert_store_policy_cfg pc;
        ggml_expert_store_policy_cfg_default(&pc);
        pc.n_layers          = n_layers;
        pc.n_experts         = (int32_t) n_experts;
        pc.slots_per_layer   = (int32_t) per_layer_arena;
        pc.decay             = es2_env_double("LLAMA_EXPERT_STORE_M3_DECAY",  pc.decay);
        pc.admit_margin      = es2_env_double("LLAMA_EXPERT_STORE_M3_MARGIN", pc.admit_margin);
        pc.admit_delay       = (int64_t) es2_env_double("LLAMA_EXPERT_STORE_M3_DELAY", (double) pc.admit_delay);
        pc.max_promote_delay = (int64_t) es2_env_double("LLAMA_EXPERT_STORE_M3_K",     (double) pc.max_promote_delay);
        ggml_expert_store_limiter_cfg lc2;
        ggml_expert_store_limiter_cfg_default(&lc2);
        lc2.bytes_per_sec  = es2_env_double("LLAMA_EXPERT_STORE_M3_BPS", lc2.bytes_per_sec);
        lc2.guard_floor_us = (int64_t) es2_env_double("LLAMA_EXPERT_STORE_M3_GUARD_US", (double) lc2.guard_floor_us);
        lc2.idle_after_us  = (int64_t) es2_env_double("LLAMA_EXPERT_STORE_M3_IDLE_US",  (double) lc2.idle_after_us);
        ggml_expert_store_engine_cfg ec;
        ggml_expert_store_engine_cfg_default(&ec);
        ec.n_layers      = n_layers;
        ec.n_experts     = (int32_t) n_experts;
        ec.max_inflight  = (int32_t) es2_env_double("LLAMA_EXPERT_STORE_M3_INFLIGHT", (double) ec.max_inflight);
        ec.churn_period  = (int64_t) es2_env_double("LLAMA_EXPERT_STORE_M3_CHURN_PERIOD",  0.0);
        ec.churn_bundles = (int32_t) es2_env_double("LLAMA_EXPERT_STORE_M3_CHURN_BUNDLES", 0.0);
        const ggml_expert_store_migrate_hooks mh = {
            &s, es2_mig_slot_acquire, es2_mig_slot_release, es2_mig_staging,
            es2_mig_h2d_begin, es2_mig_d2h_begin, es2_mig_poll,
        };
        s.policy  = ggml_expert_store_policy_create(&pc);
        s.limiter = ggml_expert_store_limiter_create(&lc2);
        s.engine  = (s.policy && s.limiter && source)
            ? ggml_expert_store_engine_create(model, source, s.policy, s.limiter, &mh, &ec) : nullptr;
        bool eng_ok = s.engine != nullptr;
        for (size_t i = 0; eng_ok && i < pending_keys.size(); ++i) {
            eng_ok = ggml_expert_store_engine_note_resident(s.engine,
                pending_keys[i].first, (int32_t) pending_keys[i].second,
                (void *) (intptr_t) (pending_slots[i] + 1)) != 0;
        }
        if (!eng_ok) {
            ES2_LOG("[expert-store-v2] M3 engine creation failed, rolling back claim\n");
            if (s.engine)  { ggml_expert_store_engine_free(s.engine); s.engine = nullptr; }
            if (s.policy)  { ggml_expert_store_policy_free(s.policy); s.policy = nullptr; }
            if (s.limiter) { ggml_expert_store_limiter_free(s.limiter); s.limiter = nullptr; }
            pending.clear();
            rollback();
            return 0;
        }
        // heat warm start: reuse the M2 heat-file format/path (design §6.3)
        if (const char * h = getenv("LLAMA_EXPERT_STORE_HEAT")) {
            ggml_expert_store_policy_load(s.policy, h);
        }
        ggml_expert_store_engine_start(s.engine);
        ggml_expert_store_m3_set_engine(s.engine);
        ES2_LOG("[expert-store-v2] M3 engine: arena_slots=%" PRId64 " placed=%" PRId64 " free=%zu inflight_cap=%d churn=%lld/%d\n",
                want_slots, slot, s.free_slots.size(), ec.max_inflight,
                (long long) ec.churn_period, ec.churn_bundles);
    }
    pending.clear();

    if (!s.lc) {
        s.lc = ggml_expert_store_lifecycle_init();
        if (!s.lc) {
            rollback();
            return 0;
        }
    }
    ggml_expert_store_lifecycle_reset(s.lc);
    s.n_slots = want_slots; // arena capacity (kernel slot table + migration free list), not just the placed count
    s.model   = model;
    s.claimed = true;
    s.fatal   = false;
    ES2_LOG("[expert-store-v2] M2 claim: device=%d slots=%" PRId64 " placed=%" PRId64 " (%.1f%% coverage) arena=%zu MiB rings=%zu KiB stride=%zu placement=%s\n",
            s.device, s.n_slots, slot, 100.0 * coverage, s.arena_bytes >> 20, fixed >> 10,
            s.slot_stride, heat.empty() ? "uniform" : "heat");
    return 1;
}

void es2_release(const void * model) {
    {
        std::lock_guard<std::mutex> lock(g_es2.mu);
        if (!g_es2.claimed || g_es2.model != model) {
            return;
        }
    }
    // M3: stop the migration engine before any teardown of the state its
    // hooks touch (mstream, free_slots, staging). engine_free drains
    // in-flight copies and pin drains bounded-ly.
    if (g_es2.engine) {
        ggml_expert_store_m3_set_engine(nullptr);
        ggml_expert_store_engine_counters ec = {};
        ggml_expert_store_engine_counters_get(g_es2.engine, &ec);
        ggml_expert_store_limiter_counters lcnt = {};
        ggml_expert_store_limiter_counters_get(g_es2.limiter, &lcnt);
        int64_t rows_total = 0, rows_dev = 0;
        ggml_expert_store_m3_hit_counters(&rows_total, &rows_dev);
        ES2_LOG("[expert-store-v2] M3 stats: tokens=%lld promotes=%lld (forced=%lld) demotes_drop=%lld demotes_restore=%lld "
                "rolled_back=%lld verify_fail=%lld deferred_drain=%lld deferred_limiter=%lld bytes_promoted=%lld bytes_demoted=%lld "
                "numa_local=%lld numa_remote=%lld overdue_max=%lld limiter{adm=%lld ses=%lld win=%lld grd=%lld bud=%lld forced=%lld}\n",
                (long long) ggml_expert_store_policy_tokens(g_es2.policy),
                ec.promotes, ec.forced_promotes, ec.demotes_drop, ec.demotes_restore,
                ec.rolled_back, ec.verify_fail, ec.deferred_drain, ec.deferred_limiter,
                ec.bytes_promoted, ec.bytes_demoted, ec.bytes_local, ec.bytes_remote,
                ggml_expert_store_policy_overdue_max(g_es2.policy),
                lcnt.admitted, lcnt.refused_session, lcnt.refused_window, lcnt.refused_guard, lcnt.refused_budget, lcnt.forced);
        if (const char * sp = getenv("LLAMA_EXPERT_STORE_HEAT_SAVE")) {
            if (!ggml_expert_store_policy_save(g_es2.policy, sp)) {
                ES2_LOG("[expert-store-v2] heat save to '%s' failed\n", sp);
            } else {
                ES2_LOG("[expert-store-v2] heat saved to '%s'\n", sp);
            }
        }
        ggml_expert_store_engine_free(g_es2.engine);   g_es2.engine  = nullptr;
        ggml_expert_store_policy_free(g_es2.policy);   g_es2.policy  = nullptr;
        ggml_expert_store_limiter_free(g_es2.limiter); g_es2.limiter = nullptr;
    }
    // Block new nodes and wait for the in-flight node to end before touching
    // any state the node path uses (stream, event, rings, arena).
    ggml_expert_store_lifecycle_release_drain(g_es2.lc);
    std::lock_guard<std::mutex> lock(g_es2.mu);
    if (!g_es2.claimed || g_es2.model != model) {
        return;
    }
    cudaSetDevice(g_es2.device);
    ES2_LOG("[expert-store-v2] M2 stats: nodes=%lld gpu_rows=%lld act_dedup=%lld shape_refusals=%lld enqueue_us_mean=%.1f sync_wait_us_mean=%.1f\n",
            g_es2.nodes, g_es2.rows, g_es2.act_dedup, g_es2.refused_shape,
            g_es2.nodes ? g_es2.enqueue_us / g_es2.nodes : 0.0,
            g_es2.nodes ? g_es2.sync_wait_us / g_es2.nodes : 0.0);
    es2_free_all_locked(g_es2);
    ES2_LOG("[expert-store-v2] M2 arena released\n");
}

// Locking protocol (review r3 item 2): every dispatcher entry point takes
// g_es2.mu, so claimed/model/n_slots/fatal/node_live/counters are never read
// or written unlocked concurrently with post_reserve/release writes. The
// lifecycle guard additionally orders release against the *span* of a node
// (mu is not held across the enqueue->sync gap; release_drain waits for
// node_end before release may take mu and free resources).
static int es2_active_locked(const es2_state & s, const void * model) {
    // NULL matches the (single) claimed model: the CPU coordinator sees only
    // tensors, not the llama model pointer.
    return s.claimed && (model == nullptr || s.model == model) && s.n_slots > 0 && !s.fatal;
}

int es2_active(const void * model) {
    std::lock_guard<std::mutex> lock(g_es2.mu);
    return es2_active_locked(g_es2, model);
}

int es2_node_begin(const void * model, int wtype, int64_t n_in, int64_t n_out, int n_rows, void ** node) {
    es2_state & s = g_es2;
    std::lock_guard<std::mutex> lock(s.mu);
    if (!node || !es2_active_locked(s, model) || s.node_live) {
        return 0;
    }
    if (n_rows <= 0 || n_rows > es2_max_rows ||
        n_in <= 0 || n_in > es2_act_row_cap || n_in % QK8_1 != 0 ||
        n_out <= 0 || n_out > es2_out_row_cap ||
        ggml_blck_size((ggml_type) wtype) <= 0) {
        s.refused_shape++;
        return 0; // shape refusal is a clean host fallback, not an error
    }
    if (!ggml_expert_store_lifecycle_node_begin(s.lc)) {
        return 0; // release in progress: clean host fallback
    }
    s.node_live  = true;
    s.node_wtype = wtype;
    s.node_rows  = n_rows;
    s.node_n_in  = n_in;
    s.node_n_out = n_out;
    *node = &s;
    return 1;
}

int es2_node_enqueue_impl(es2_state & s, int wtype, int n_rows, const void * const * dev_parts, const float * const * acts) {
    if (!es2_cuda_ok(cudaSetDevice(s.device), "set device")) {
        return 0;
    }
    // Resolve slot indices and validate every row against the arena. All
    // rows of one node reference the same role (one weight tensor).
    size_t role_rem = SIZE_MAX;
    for (int i = 0; i < n_rows; ++i) {
        const char * p = (const char *) dev_parts[i];
        if (p < s.arena || p >= s.arena + s.arena_bytes) {
            return 0;
        }
        const size_t off  = (size_t) (p - s.arena);
        const size_t slot = off / s.slot_stride;
        const size_t rem  = off % s.slot_stride;
        if (role_rem == SIZE_MAX) {
            role_rem = rem;
            if (rem != s.role_off[0] && rem != s.role_off[1] && rem != s.role_off[2]) {
                return 0;
            }
        } else if (rem != role_rem) {
            return 0;
        }
        s.h_ids[i] = (int32_t) slot;
    }
    // Activation dedup + copy into the pinned staging ring (§5.1c (a)).
    int n_act = 0;
    const float * uniq[es2_max_rows];
    for (int i = 0; i < n_rows; ++i) {
        int j = 0;
        while (j < n_act && uniq[j] != acts[i]) {
            j++;
        }
        if (j == n_act) {
            uniq[n_act++] = acts[i];
            memcpy(s.h_act + (size_t) j * s.node_n_in, acts[i], (size_t) s.node_n_in * sizeof(float));
        }
        s.h_ids[es2_max_rows + i] = j;
    }
    s.act_dedup += n_rows - n_act;

    const int64_t padded_n_in = (s.node_n_in + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
    bool ok =
        es2_cuda_ok(cudaMemcpyAsync(s.d_ids, s.h_ids, sizeof(int32_t) * es2_max_rows * 2,
                                    cudaMemcpyHostToDevice, s.stream), "ids H2D") &&
        es2_cuda_ok(cudaMemcpyAsync(s.d_act, s.h_act, (size_t) n_act * s.node_n_in * sizeof(float),
                                    cudaMemcpyHostToDevice, s.stream), "act H2D");
    if (ok) {
        quantize_row_q8_1_cuda((const float *) s.d_act, nullptr, s.d_act_q8, (ggml_type) wtype,
                               s.node_n_in, s.node_n_in, (int64_t) n_act * s.node_n_in,
                               (int64_t) n_act * s.node_n_in, padded_n_in, n_act, 1, 1, s.stream);
        ok = es2_cuda_ok(cudaPeekAtLastError(), "activation quantize");
    }
    if (ok) {
        ggml_cuda_moe_cache_mmv(s.arena + role_rem, (ggml_type) wtype, (const char *) s.d_act_q8,
                                s.d_ids, s.d_ids + es2_max_rows, s.d_out,
                                s.node_n_in, s.node_n_out, s.n_slots, (int64_t) s.slot_stride,
                                n_rows, n_act, s.stream);
        ok = es2_cuda_ok(cudaPeekAtLastError(), "expert matvec launch");
    }
    ok = ok &&
        es2_cuda_ok(cudaMemcpyAsync(s.h_out, s.d_out, (size_t) n_rows * s.node_n_out * sizeof(float),
                                    cudaMemcpyDeviceToHost, s.stream), "result D2H") &&
        es2_cuda_ok(cudaEventRecord(s.done, s.stream), "event record");
    if (!ok) {
        cudaStreamSynchronize(s.stream);
        s.fatal = true;
        return 0;
    }
    return 1;
}

int es2_node_enqueue(void * node, int n_rows, const void * const * dev_parts, const float * const * acts) {
    es2_state & s = g_es2;
    std::lock_guard<std::mutex> lock(s.mu);
    if (node != &s || !s.node_live || s.fatal || n_rows != s.node_rows || !dev_parts || !acts) {
        return 0;
    }
    if (getenv("LLAMA_EXPERT_STORE_TEST_FAIL_ENQUEUE")) {
        ES2_LOG("[expert-store-v2] injected enqueue failure\n");
        s.fatal = true;
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!es2_node_enqueue_impl(s, s.node_wtype, n_rows, dev_parts, acts)) {
        s.fatal = true;
        return 0;
    }
    s.enqueue_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return 1;
}

int es2_node_sync_scatter(void * node, int n_rows, float * const * dst_rows) {
    es2_state & s = g_es2;
    std::lock_guard<std::mutex> lock(s.mu);
    if (node != &s || !s.node_live || n_rows != s.node_rows || !dst_rows) {
        s.fatal = true;
        return 0;
    }
    bool ok = !s.fatal;
    if (ok && getenv("LLAMA_EXPERT_STORE_TEST_FAIL_SYNC")) {
        ES2_LOG("[expert-store-v2] injected post-overlap GPU failure\n");
        cudaEventSynchronize(s.done); // quiesce so the latched-fatal state is inert
        ok = false;
    }
    if (ok) {
        const auto t0 = std::chrono::steady_clock::now();
        ok = es2_cuda_ok(cudaEventSynchronize(s.done), "done event sync");
        s.sync_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    if (ok) {
        for (int i = 0; i < n_rows; ++i) {
            memcpy(dst_rows[i], s.h_out + (size_t) i * s.node_n_out, (size_t) s.node_n_out * sizeof(float));
        }
        s.nodes++;
        s.rows += n_rows;
    } else {
        s.fatal = true;
    }
    s.node_live = false;
    return ok ? 1 : 0;
}

void es2_node_end(void * node) {
    es2_state & s = g_es2;
    std::lock_guard<std::mutex> lock(s.mu);
    if (node == &s) {
        s.node_live = false;
        ggml_expert_store_lifecycle_node_end(s.lc);
    }
}

} // namespace

extern "C" void ggml_expert_store_v2_gpu_register(void) {
    static const ggml_expert_store_gpu_hooks hooks = {
        /*post_reserve      =*/ es2_post_reserve,
        /*release           =*/ es2_release,
        /*active            =*/ es2_active,
        /*node_begin        =*/ es2_node_begin,
        /*node_enqueue      =*/ es2_node_enqueue,
        /*node_sync_scatter =*/ es2_node_sync_scatter,
        /*node_end          =*/ es2_node_end,
    };
    ggml_expert_store_set_gpu_hooks(&hooks);
}
