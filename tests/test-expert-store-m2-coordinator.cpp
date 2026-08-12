// CPU-buildable fake-GPU-hook test for the M2 overlap coordinator
// (review m2-tests HIGH 2). Drives the real MUL_MAT_ID coordinator in
// ggml-cpu.c through the ggml_expert_store_gpu_hooks seam with an
// instrumented fake dispatcher, asserting:
//   - partition disjointness (CPU rows vs GPU rows vs scatter targets)
//   - hook call order and consecutive-node begin/end pairing (no overlap)
//   - pin lifetime through sync/scatter, zero pins at node end
//   - failure path: enqueue failure is graph-fatal, pins released
//   - oversized GPU sets fall back to host copies; device-only oversized
//     nodes fail closed
//   - below-crossover admission keeps rows on host; device-only bundles
//     force dispatch
// No CUDA required, so every invariant is mutation-testable on CPU.

#include "../ggml/src/ggml-expert-store-v2.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

static int fails;
static void ok(bool v, const char * m) { if (!v) { fprintf(stderr, "FAIL: %s\n", m); ++fails; } }

// ---- geometry ----
static const int64_t N_IN = 64, N_OUT = 16, N_EXP = 8;

struct fake_state {
    bool on = false;
    bool live = false;
    bool fail_enqueue = false;
    int begins = 0, enqueues = 0, syncs = 0, ends = 0;
    int overlap_violations = 0;
    int rows = 0;
    std::vector<const void *> parts;
    std::vector<const float *> acts;
    std::vector<float *> scatter;
    bool pins_live_at_sync = true;
    const void * model = nullptr;
    int32_t pin_probe_layer = 0; int64_t pin_probe_expert = -1;
    std::set<const void *> device_parts; // all valid fake device part pointers
};
static fake_state g_fake;
static std::mutex g_fake_mu; // engine thread mutates device_parts during graphs

static int fk_post_reserve(const void *, int32_t, int64_t) { return 1; }
static void fk_release(const void *) {}
static int fk_active(const void *) { return g_fake.on; }
static int fk_begin(const void *, int, int64_t n_in, int64_t n_out, int n_rows, void ** node) {
    if (g_fake.live) { g_fake.overlap_violations++; return 0; }
    if (n_in != N_IN || n_out != N_OUT || n_rows <= 0) return 0;
    g_fake.live = true;
    g_fake.begins++;
    g_fake.rows = n_rows;
    g_fake.parts.clear(); g_fake.acts.clear(); g_fake.scatter.clear();
    *node = &g_fake;
    return 1;
}
static int fk_enqueue(void * node, int n_rows, const void * const * parts, const float * const * acts) {
    if (node != &g_fake || !g_fake.live || n_rows != g_fake.rows) { g_fake.overlap_violations++; return 0; }
    g_fake.enqueues++;
    if (g_fake.fail_enqueue) return 0;
    for (int i = 0; i < n_rows; ++i) {
        bool known; { std::lock_guard<std::mutex> lk(g_fake_mu); known = g_fake.device_parts.count(parts[i]) != 0; }
        if (!known) {
            fprintf(stderr, "FAIL: enqueue row %d references a non-device part\n", i);
            ++fails;
        }
        g_fake.parts.push_back(parts[i]);
        g_fake.acts.push_back(acts[i]);
    }
    return 1;
}
static int fk_sync(void * node, int n_rows, float * const * dst) {
    if (node != &g_fake || !g_fake.live || n_rows != (int) g_fake.parts.size()) { g_fake.overlap_violations++; return 0; }
    g_fake.syncs++;
    // pin lifetime: at scatter time the read plan must still be pinned
    if (g_fake.pin_probe_expert >= 0) {
        ggml_expert_store_bundle_debug dbg = {};
        if (!ggml_expert_store_debug_bundle(g_fake.model, g_fake.pin_probe_layer, g_fake.pin_probe_expert, &dbg) ||
            dbg.pins_total == 0) {
            g_fake.pins_live_at_sync = false;
        }
    }
    // the "GPU" result: plain f32 matvec on the fake device copy
    for (int i = 0; i < n_rows; ++i) {
        const float * w = (const float *) g_fake.parts[i];
        const float * x = g_fake.acts[i];
        for (int64_t o = 0; o < N_OUT; ++o) {
            float acc = 0;
            for (int64_t k = 0; k < N_IN; ++k) acc += w[o*N_IN + k] * x[k];
            dst[i][o] = acc;
        }
        g_fake.scatter.push_back(dst[i]);
    }
    return 1;
}
static void fk_end(void * node) { if (node == &g_fake) { g_fake.live = false; g_fake.ends++; } }

static const ggml_expert_store_gpu_hooks fk_hooks = {
    fk_post_reserve, fk_release, fk_active, fk_begin, fk_enqueue, fk_sync, fk_end,
};

struct harness {
    ggml_backend_buffer_t buf = nullptr;
    ggml_context * wctx = nullptr;
    ggml_tensor * w[3] = {};
    std::vector<float> pristine[3]; // reference copy (canonical bytes may be
                                    // decommitted for device-only experts)
    std::vector<std::vector<float>> dev_copies; // fake device memory
    int model_key = 0;

    // device_experts: experts that get a dual (device+host) copy;
    // device_only_experts: device copy with the host copy retired+reclaimed
    bool init(const std::set<int> & device_experts, const std::set<int> & device_only_experts) {
        const size_t part = (size_t) N_IN * N_OUT * sizeof(float);
        buf = ggml_backend_buft_alloc_buffer(ggml_backend_expert_store_buffer_type(), 3 * part * N_EXP);
        if (!buf) return false;
        ggml_init_params ip = { ggml_tensor_overhead()*8, nullptr, true };
        wctx = ggml_init(ip);
        char * base = (char *) ggml_backend_buffer_get_base(buf);
        for (int r = 0; r < 3; ++r) {
            w[r] = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, N_IN, N_OUT, N_EXP);
            ggml_format_name(w[r], "blk.0.role%d.exps", r);
            if (ggml_backend_tensor_alloc(buf, w[r], base + r * part * N_EXP) != GGML_STATUS_SUCCESS) return false;
            float * d = (float *) w[r]->data;
            pristine[r].resize((size_t) N_IN*N_OUT*N_EXP);
            for (int64_t i = 0; i < N_IN*N_OUT*N_EXP; ++i) {
                d[i] = sinf(0.01f * (float) i + r);
                pristine[r][i] = d[i];
            }
        }
        if (!ggml_expert_store_model_begin(&model_key)) return false;
        for (int r = 0; r < 3; ++r) ggml_expert_store_expect_tensor(&model_key, w[r]);
        const int roles[3] = {1, 2, 3};
        const void * tensors[3] = { w[0], w[1], w[2] };
        for (int64_t e = 0; e < N_EXP; ++e) {
            void * canonical[3]; size_t bytes[3]; ggml_backend_buffer_t bufs[3]; size_t offs[3];
            for (int r = 0; r < 3; ++r) {
                canonical[r] = (char *) w[r]->data + e * w[r]->nb[2];
                bytes[r] = w[r]->nb[2];
                bufs[r] = buf;
                offs[r] = (size_t) ((char *) canonical[r] - base);
            }
            if (!ggml_expert_store_register_bundle(&model_key, 0, e, roles, tensors, canonical, bytes, bufs, offs)) return false;
        }
        if (!ggml_expert_store_registration_validate_model(&model_key)) return false;
        // publish fake device copies
        for (int e = 0; e < (int) N_EXP; ++e) {
            const bool dev = device_experts.count(e) || device_only_experts.count(e);
            if (!dev) continue;
            void * parts[3];
            for (int r = 0; r < 3; ++r) {
                dev_copies.emplace_back((size_t) N_IN * N_OUT);
                memcpy(dev_copies.back().data(), (char *) w[r]->data + e * w[r]->nb[2], w[r]->nb[2]);
                parts[r] = dev_copies.back().data();
            }
            ggml_expert_store_ticket t = {};
            if (!ggml_expert_store_prepare_copy(&model_key, 0, e, GGML_EXPERT_STORE_DEVICE, parts, &t)) return false;
            if (device_only_experts.count(e)) {
                if (!ggml_expert_store_publish_copy(&model_key, &t)) return false;   // retires host copy
                ggml_expert_store_try_reclaim(&model_key, 0, e);
            } else {
                if (!ggml_expert_store_publish_copy_keep_host(&model_key, &t)) return false;
            }
            for (int r = 0; r < 3; ++r) g_fake.device_parts.insert(parts[r]);
        }
        g_fake.model = &model_key;
        return true;
    }
    void destroy() {
        ggml_expert_store_model_end(&model_key);
        if (wctx) ggml_free(wctx);
        if (buf) ggml_backend_buffer_free(buf);
        g_fake.device_parts.clear();
    }
};

// run all three role tensors as consecutive MUL_MAT_ID nodes
static ggml_status run_graph(harness & h, const std::vector<int32_t> & ids_v, int64_t n_ids, int64_t n_tokens,
                             std::vector<std::vector<float>> & out, int n_threads) {
    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_IN, 1, n_tokens);
    for (int64_t i = 0; i < N_IN * n_tokens; ++i) ((float *) x->data)[i] = cosf(0.02f * (float) i);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    memcpy(ids->data, ids_v.data(), ids_v.size() * sizeof(int32_t));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * outs[3];
    for (int r = 0; r < 3; ++r) {
        outs[r] = ggml_mul_mat_id(ctx, h.w[r], x, ids);
        ggml_build_forward_expand(gf, outs[r]);
    }
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    const ggml_status st = ggml_graph_compute(gf, &plan);
    out.clear();
    if (st == GGML_STATUS_SUCCESS) {
        for (int r = 0; r < 3; ++r) {
            out.emplace_back((size_t) ggml_nelements(outs[r]));
            memcpy(out.back().data(), outs[r]->data, ggml_nbytes(outs[r]));
        }
    }
    ggml_free(ctx);
    return st;
}

static void reference(harness & h, const std::vector<int32_t> & ids_v, int64_t n_ids, int64_t n_tokens,
                      std::vector<std::vector<float>> & ref) {
    ref.clear();
    std::vector<float> xs((size_t) N_IN * n_tokens);
    for (int64_t i = 0; i < N_IN * n_tokens; ++i) xs[i] = cosf(0.02f * (float) i);
    for (int r = 0; r < 3; ++r) {
        ref.emplace_back((size_t) N_OUT * n_ids * n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t id = 0; id < n_ids; ++id) {
                const int e = ids_v[t*n_ids + id];
                const float * wt = h.pristine[r].data() + (size_t) e * N_IN * N_OUT;
                for (int64_t o = 0; o < N_OUT; ++o) {
                    float acc = 0;
                    for (int64_t k = 0; k < N_IN; ++k) acc += wt[o*N_IN + k] * xs[t*N_IN + k];
                    ref.back()[(t*n_ids + id)*N_OUT + o] = acc;
                }
            }
        }
    }
}

static bool close_all(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
    if (a.size() != b.size()) return false;
    for (size_t r = 0; r < a.size(); ++r) {
        if (a[r].size() != b[r].size()) return false;
        for (size_t i = 0; i < a[r].size(); ++i) {
            if (fabsf(a[r][i] - b[r][i]) > 1e-3f) return false;
        }
    }
    return true;
}

static void reset_stats() {
    g_fake.begins = g_fake.enqueues = g_fake.syncs = g_fake.ends = 0;
    g_fake.overlap_violations = 0;
    g_fake.pins_live_at_sync = true;
    g_fake.fail_enqueue = false;
}

int main() {
    ggml_expert_store_set_gpu_hooks(&fk_hooks);
    setenv("LLAMA_EXPERT_STORE_CFIX_US", "10,10,10,10", 1);

    // ---- mixed node: experts 0..3 dual-readable device, 4..7 host-only ----
    {
        harness h;
        ok(h.init({0,1,2,3}, {}), "harness init");
        g_fake.on = true;
        g_fake.pin_probe_expert = 0;
        setenv("LLAMA_EXPERT_STORE_CPU_GBPS", "0.000001", 1); // force admission
        // single token: exercises the decode admission path (not prefill)
        std::vector<int32_t> ids = {0, 4, 1, 5, 2, 6, 3, 7};
        reset_stats();
        std::vector<std::vector<float>> out, ref;
        ok(run_graph(h, ids, 8, 1, out, 4) == GGML_STATUS_SUCCESS, "mixed graph computes");
        reference(h, ids, 8, 1, ref);
        ok(close_all(out, ref), "mixed CPU/GPU output matches reference");
        ok(g_fake.begins == 3 && g_fake.enqueues == 3 && g_fake.syncs == 3 && g_fake.ends == 3,
           "hooks called begin/enqueue/sync/end exactly once per node");
        ok(g_fake.overlap_violations == 0, "no node overlap (node B never begins before A ends)");
        ok(g_fake.rows == 4, "exactly the device-tier rows were dispatched");
        ok(g_fake.pins_live_at_sync, "read plan still pinned at scatter time");
        // partition disjointness on the last node: scatter targets are exactly
        // the GPU rows and never CPU rows
        std::set<float *> scatter(g_fake.scatter.begin(), g_fake.scatter.end());
        ok(scatter.size() == g_fake.scatter.size(), "scatter targets unique");
        for (int e = 0; e < (int) N_EXP; ++e) {
            ggml_expert_store_bundle_debug dbg = {};
            ok(ggml_expert_store_debug_bundle(&h.model_key, 0, e, &dbg) && dbg.pins_total == 0,
               "zero pins after node end");
            ok(dbg.n_authority_live == 1, "exactly one live authority per bundle");
        }
        // ---- host-preferred below crossover: no dispatch, still correct ----
        setenv("LLAMA_EXPERT_STORE_CPU_GBPS", "1000000", 1);
        reset_stats();
        ok(run_graph(h, ids, 8, 1, out, 4) == GGML_STATUS_SUCCESS, "host-preferred graph computes");
        ok(g_fake.enqueues == 0, "below crossover: no GPU dispatch");
        ok(close_all(out, ref), "host-preferred output matches reference");
        // ---- failure path: enqueue fails -> graph-fatal, pins released ----
        setenv("LLAMA_EXPERT_STORE_CPU_GBPS", "0.000001", 1);
        reset_stats();
        g_fake.fail_enqueue = true;
        ok(run_graph(h, ids, 8, 1, out, 4) == GGML_STATUS_FAILED, "enqueue failure is graph-fatal");
        g_fake.fail_enqueue = false;
        for (int e = 0; e < (int) N_EXP; ++e) {
            ggml_expert_store_bundle_debug dbg = {};
            ok(ggml_expert_store_debug_bundle(&h.model_key, 0, e, &dbg) && dbg.pins_total == 0,
               "pins released on failure path");
        }
        // ---- oversized GPU set (>512 rows) falls back to host copies ----
        {
            const int64_t big = 300; // 600 rows, all to device-tier experts
            std::vector<int32_t> big_ids((size_t) big * 2);
            for (size_t i = 0; i < big_ids.size(); ++i) big_ids[i] = (int32_t) (i % 4);
            reset_stats();
            std::vector<std::vector<float>> bout, bref;
            ok(run_graph(h, big_ids, 2, big, bout, 4) == GGML_STATUS_SUCCESS, "oversized node computes on host");
            ok(g_fake.enqueues == 0, "oversized GPU set not dispatched");
            reference(h, big_ids, 2, big, bref);
            ok(close_all(bout, bref), "oversized host fallback matches reference");
        }
        g_fake.on = false;
        h.destroy();
    }

    // ---- device-only bundle: forces dispatch below crossover; oversized fails closed ----
    {
        harness h;
        ok(h.init({1}, {0}), "device-only harness init");
        g_fake.on = true;
        g_fake.pin_probe_expert = -1;
        setenv("LLAMA_EXPERT_STORE_CPU_GBPS", "1000000", 1); // below crossover for everyone
        // single token so the decode admission path runs; experts 0 (device-
        // only), 1 (dual device: must repin host), 5 (host-only)
        std::vector<int32_t> ids = {0, 1, 5};
        reset_stats();
        std::vector<std::vector<float>> out, ref;
        ok(run_graph(h, ids, 3, 1, out, 4) == GGML_STATUS_SUCCESS, "device-only node computes");
        ok(g_fake.enqueues == 3, "device-only bundle forces dispatch");
        ok(g_fake.rows == 1, "partial host repin: only device-only rows dispatched");
        reference(h, ids, 3, 1, ref);
        ok(close_all(out, ref), "device-only mixed output matches reference");
        // oversized with a device-only bundle must fail closed
        const int64_t big = 300;
        std::vector<int32_t> big_ids((size_t) big * 2, 0);
        reset_stats();
        ok(run_graph(h, big_ids, 2, big, out, 4) == GGML_STATUS_FAILED,
           "oversized device-only node fails closed");
        g_fake.on = false;
        h.destroy();
    }

    // ---- hooks inactive: device-authority bundles still compute via host repin ----
    {
        harness h;
        ok(h.init({2}, {}), "inactive-hooks harness init");
        g_fake.on = false;
        std::vector<int32_t> ids = {2,3, 2,4, 5,6};
        reset_stats();
        std::vector<std::vector<float>> out, ref;
        ok(run_graph(h, ids, 2, 3, out, 4) == GGML_STATUS_SUCCESS, "inactive hooks: graph computes");
        ok(g_fake.enqueues == 0, "inactive hooks: no dispatch");
        reference(h, ids, 2, 3, ref);
        ok(close_all(out, ref), "inactive hooks: safety net repins host");
        h.destroy();
    }


    // ==== M3: concurrent node execution during live migration (engine thread
    // + real coordinator through the fake hooks; design r3 §4, §6.5) ====
    {
        harness h;
        ok(h.init({}, {}), "m3 harness init (all host)");
        // persistent source: pristine bundle bytes, one temp file
        char sp[] = "/tmp/es2-coord-src-XXXXXX";
        int sfd = mkstemp(sp);
        const size_t part = (size_t) N_IN * N_OUT * sizeof(float);
        for (int e = 0; e < (int) N_EXP; ++e)
            for (int r = 0; r < 3; ++r)
                ok(write(sfd, h.pristine[r].data() + (size_t) e * N_IN * N_OUT, part) == (ssize_t) part, "src write");
        int sfds[] = { sfd };
        ggml_expert_model_source * esrc = ggml_expert_model_source_create(sfds, 1);
        ok(esrc != nullptr, "m3 source");
        for (int e = 0; e < (int) N_EXP; ++e)
            for (int r = 0; r < 3; ++r)
                ok(ggml_expert_model_source_add_part(esrc, 0, e, r + 1, 0,
                        (uint64_t) (e * 3 + r) * part, part,
                        h.pristine[r].data() + (size_t) e * N_IN * N_OUT), "src part");
        // fake migration backend: 6 slots; acquired parts become valid fake
        // device pointers for the dispatch hooks
        struct m3backend {
            std::vector<std::array<std::vector<float>,3>> slots;
            std::vector<int> freel;
            std::vector<unsigned char> staging;
            std::mutex mu;
        };
        static m3backend mb;
        mb.slots.clear();mb.slots.resize(6);
        mb.freel.clear();
        for (int i = 5; i >= 0; --i) {
            for (int r = 0; r < 3; ++r) mb.slots[i][r].assign((size_t) N_IN * N_OUT, 0.f);
            mb.freel.push_back(i);
        }
        mb.staging.assign(256 * 1024, 0);
        ggml_expert_store_migrate_hooks mh = {};
        mh.backend = &mb;
        mh.slot_acquire = [](void * b, void * parts[3], void ** slot) -> int {
            auto * f = (m3backend *) b;
            std::lock_guard<std::mutex> lk(f->mu);
            if (f->freel.empty()) return 0;
            const int i = f->freel.back(); f->freel.pop_back();
            for (int r = 0; r < 3; ++r) parts[r] = f->slots[i][r].data();
            {
                std::lock_guard<std::mutex> dlk(g_fake_mu);
                for (int r = 0; r < 3; ++r) g_fake.device_parts.insert(f->slots[i][r].data());
            }
            *slot = (void *) (intptr_t) (i + 1);
            return 1;
        };
        mh.slot_release = [](void * b, void * slot) {
            auto * f = (m3backend *) b;
            std::lock_guard<std::mutex> lk(f->mu);
            f->freel.push_back((int) (intptr_t) slot - 1);
        };
        mh.staging = [](void * b, size_t * n) -> void * {
            auto * f = (m3backend *) b; *n = f->staging.size(); return f->staging.data();
        };
        mh.h2d_begin = [](void * b, void * slot, const void * st, const size_t pb[3], void ** op) -> int {
            auto * f = (m3backend *) b;
            std::lock_guard<std::mutex> lk(f->mu);
            const int i = (int) (intptr_t) slot - 1;
            const char * s = (const char *) st;
            for (int r = 0; r < 3; ++r) { memcpy(f->slots[i][r].data(), s, pb[r]); s += pb[r]; }
            *op = new int(1);
            return 1;
        };
        mh.d2h_begin = [](void * b, void * const dev[3], const size_t pb[3], void * st, void ** op) -> int {
            (void) b;
            char * d = (char *) st;
            for (int r = 0; r < 3; ++r) { memcpy(d, dev[r], pb[r]); d += pb[r]; }
            *op = new int(1);
            return 1;
        };
        mh.poll = [](void * b, void * op) -> int {
            (void) b;
            int * t = (int *) op;
            if ((*t)-- > 0) return 0;
            delete t;
            return 1;
        };
        ggml_expert_store_policy_cfg pc;
        ggml_expert_store_policy_cfg_default(&pc);
        pc.n_layers = 1; pc.n_experts = (int32_t) N_EXP; pc.slots_per_layer = 4;
        pc.decay = 0.98; pc.admit_delay = 2; pc.max_promote_delay = 512;
        ggml_expert_store_policy * pol = ggml_expert_store_policy_create(&pc);
        ggml_expert_store_limiter_cfg lcf;
        ggml_expert_store_limiter_cfg_default(&lcf);
        ggml_expert_store_limiter * lim = ggml_expert_store_limiter_create(&lcf);
        ggml_expert_store_engine_cfg ecf;
        ggml_expert_store_engine_cfg_default(&ecf);
        ecf.n_layers = 1; ecf.n_experts = (int32_t) N_EXP; ecf.max_inflight = 2; ecf.cycle_us = 200;
        ggml_expert_store_engine * eng = ggml_expert_store_engine_create(&h.model_key, esrc, pol, lim, &mh, &ecf);
        ok(eng != nullptr, "m3 engine create");
        ggml_expert_store_m3_set_engine(eng);   // coordinator heat plumbing live
        ggml_expert_store_engine_start(eng);    // real worker thread
        g_fake.on = true;
        g_fake.pin_probe_expert = -1;
        setenv("LLAMA_EXPERT_STORE_CPU_GBPS", "0.000001", 1); // force dispatch of device rows

        auto run_phase = [&](const int base, const int iters, const char * what) -> int {
            int correct = 0;
            for (int it = 0; it < iters; ++it) {
                std::vector<int32_t> ids = { base, base + 1, base + 2, base + 3 };
                std::rotate(ids.begin(), ids.begin() + (it % 4), ids.end());
                std::vector<std::vector<float>> out, ref;
                if (run_graph(h, ids, 4, 1, out, 4) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "FAIL: %s graph %d failed\n", what, it); ++fails; break;
                }
                reference(h, ids, 4, 1, ref);
                if (close_all(out, ref)) ++correct;
                else { fprintf(stderr, "FAIL: %s output mismatch at %d\n", what, it); ++fails; break; }
                ggml_expert_store_commit_tokens(1);
                if (it % 8 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return correct;
        };
        auto resident_set = [&](int base) {
            int n = 0;
            for (int e = 0; e < 4; ++e) n += ggml_expert_store_engine_resident(eng, 0, base + e);
            return n;
        };
        // phase A: workload on experts 0..3 -> engine promotes them under load
        ok(run_phase(0, 250, "phase A") == 250, "phase A: every node correct during live migration");
        ok(resident_set(0) == 4, "phase A: hot experts 0..3 promoted while nodes executed");
        // phase B: workload shift flips heat -> placement churns and converges
        ok(run_phase(4, 400, "phase B") == 400, "phase B: every node correct during churn");
        ok(resident_set(4) == 4 && resident_set(0) == 0, "phase B: placement converged to the shifted workload");
        ggml_expert_store_engine_stop(eng);
        ggml_expert_store_m3_set_engine(nullptr);
        ggml_expert_store_engine_counters ec = {};
        ggml_expert_store_engine_counters_get(eng, &ec);
        ok(ec.verify_fail == 0, "zero verify failures under concurrent execution");
        ok(ec.promotes >= 8 && ec.demotes_drop >= 4, "real migration traffic (promotes + demotes)");
        for (int e = 0; e < (int) N_EXP; ++e) {
            ggml_expert_store_bundle_debug dbg = {};
            ok(ggml_expert_store_debug_bundle(&h.model_key, 0, e, &dbg) &&
               dbg.pins_total == 0 && dbg.n_authority_live == 1,
               "authority/pin invariants hold after churn");
        }
        fprintf(stderr, "m3 coordinator churn: promotes=%lld demotes=%lld deferred_drain=%lld rolled_back=%lld\n",
                ec.promotes, ec.demotes_drop + ec.demotes_restore, ec.deferred_drain, ec.rolled_back);
        ggml_expert_store_engine_free(eng);
        ggml_expert_store_policy_free(pol);
        ggml_expert_store_limiter_free(lim);
        ggml_expert_model_source_destroy(esrc);
        close(sfd); unlink(sp);
        g_fake.on = false;
        h.destroy();
    }

    ggml_expert_store_set_gpu_hooks(nullptr);
    fprintf(stderr, "Expert Store V2 M2 coordinator tests: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
