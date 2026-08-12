// M2 gate harness: greedy decode, prints one token id per line plus a final
// timing summary line to stderr. Used for token-identity parity and decode
// throughput at fixed conditions.
//
// Differential-parity extensions (review m2-anchor MED):
//   M2_REPLAY=tokens.txt  teacher-force this token stream instead of argmax
//   M2_LOGITS=out.bin     dump full logits at every generated/forced step
//                         (u32 n_steps, u32 n_vocab, then f32 rows)
//   M3_TOKTIMES=path      append per-decode-token latencies in us (one/line)
//   M3_SHIFT_TEXT=text    after M3_SHIFT_AT generated tokens, teacher-force
//                         this text token-by-token (workload shift for the
//                         churn gate), then resume greedy generation
//   M3_SHIFT_AT=n
//   M2_CLAIM_RETRY=mode   first context creation runs with an injected
//                         mid-claim ('upload') or publish-phase ('publish')
//                         failure and must fail; the second context on the
//                         same model must then succeed (transactional-claim
//                         recovery test)
#include "llama.h"
#include "../ggml/src/ggml-expert-store-v2.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL N_TOKENS PROMPT...\n", argv[0]);
        return 2;
    }
    const int n_gen = atoi(argv[2]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 3;
    const llama_vocab * v = llama_model_get_vocab(m);
    std::vector<llama_token> replay;
    if (const char * rp = getenv("M2_REPLAY")) {
        FILE * f = fopen(rp, "r");
        if (!f) return 11;
        long t;
        while (fscanf(f, "%ld", &t) == 1) replay.push_back((llama_token) t);
        fclose(f);
    }
    FILE * logits_out = nullptr;
    if (const char * lp = getenv("M2_LOGITS")) {
        logits_out = fopen(lp, "wb");
        if (!logits_out) return 12;
        const uint32_t hdr[2] = { 0, (uint32_t) llama_vocab_n_tokens(v) };
        fwrite(hdr, 4, 2, logits_out);
    }
    uint32_t logits_steps = 0;
    if (const char * mode = getenv("M2_CLAIM_RETRY")) {
        // transactional-claim recovery: inject a failure after >=1 layer of
        // successful uploads (or in the publish phase), expect fail-closed
        // context creation, then a clean second claim on the same model
        setenv(strcmp(mode, "publish") == 0 ? "LLAMA_EXPERT_STORE_TEST_CLAIM_PUBLISH_FAIL_AFTER"
                                            : "LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL_AFTER", "20", 1);
        auto cp = llama_context_default_params();
        llama_context * c = llama_init_from_model(m, cp);
        unsetenv("LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL_AFTER");
        unsetenv("LLAMA_EXPERT_STORE_TEST_CLAIM_PUBLISH_FAIL_AFTER");
        if (c) { fprintf(stderr, "M2_CLAIM_RETRY: injected claim unexpectedly succeeded\n"); return 13; }
        fprintf(stderr, "M2_CLAIM_RETRY: injected claim failed closed, retrying clean\n");
    }
    for (int a = 3; a < argc; ++a) {
        std::string p = argv[a];
        int32_t n = llama_tokenize(v, p.data(), p.size(), nullptr, 0, true, true);
        if (n >= 0) return 5;
        std::vector<llama_token> tok(-n);
        if (llama_tokenize(v, p.data(), p.size(), tok.data(), tok.size(), true, true) < 0) return 6;
        auto cp = llama_context_default_params();
        cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512;
        const char * th = getenv("M2_THREADS");
        cp.n_threads = cp.n_threads_batch = th ? atoi(th) : 16;
        llama_context * c = llama_init_from_model(m, cp);
        if (!c) return 7;
        llama_batch b = llama_batch_get_one(tok.data(), tok.size());
        // explicit caller-signaled prefill phase (design r3 §7.2): reset to
        // DECODE happens automatically on the first n_tokens==1 batch
        ggml_expert_store_set_phase(GGML_EXPERT_STORE_PHASE_PREFILL);
        const auto t0 = std::chrono::steady_clock::now();
        if (llama_decode(c, b)) { llama_free(c); llama_model_free(m); llama_backend_free(); return 8; }
        const auto t1 = std::chrono::steady_clock::now();
        const int n_vocab = llama_vocab_n_tokens(v);
        FILE * tt = nullptr;
        if (const char * tp = getenv("M3_TOKTIMES")) tt = fopen(tp, "a");
        std::vector<llama_token> shift_toks;
        int shift_at = -1;
        if (const char * st = getenv("M3_SHIFT_TEXT")) {
            const char * sa = getenv("M3_SHIFT_AT");
            shift_at = sa ? atoi(sa) : n_gen / 2;
            std::string sp2 = st;
            int32_t sn = llama_tokenize(v, sp2.data(), sp2.size(), nullptr, 0, false, true);
            if (sn < 0) {
                shift_toks.resize(-sn);
                llama_tokenize(v, sp2.data(), sp2.size(), shift_toks.data(), shift_toks.size(), false, true);
            }
        }
        size_t shift_idx = 0;
        bool shifting = false;
        llama_token cur = 0;
        int made = 0;
        for (; made < n_gen; ++made) {
            const float * l = llama_get_logits_ith(c, -1);
            if (!l) return 9;
            if (logits_out) {
                fwrite(l, sizeof(float), n_vocab, logits_out);
                logits_steps++;
            }
            cur = 0;
            for (int i = 1; i < n_vocab; ++i) if (l[i] > l[cur]) cur = i;
            if (!replay.empty()) {
                if ((size_t) made >= replay.size()) break;
                cur = replay[made]; // teacher forcing for differential parity
            }
            if (shift_at >= 0 && made >= shift_at && shift_idx < shift_toks.size()) {
                if (!shifting) { shifting = true; if (tt) fprintf(tt, "# shift begin\n"); fprintf(stderr, "M3_SHIFT begin at token %d (%zu shift tokens)\n", made, shift_toks.size()); }
                cur = shift_toks[shift_idx++]; // teacher-forced workload shift
                if (shift_idx == shift_toks.size()) { if (tt) fprintf(tt, "# shift end\n"); fprintf(stderr, "M3_SHIFT end at token %d\n", made); }
            }
            printf("%d\n", cur);
            const auto d0 = std::chrono::steady_clock::now();
            llama_batch nb = llama_batch_get_one(&cur, 1);
            if (llama_decode(c, nb)) { llama_free(c); llama_model_free(m); llama_backend_free(); return 10; }
            if (tt) fprintf(tt, "%lld\n", (long long) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - d0).count());
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double pp_s = std::chrono::duration<double>(t1 - t0).count();
        const double tg_s = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "M2_TIMING prompt_tokens=%zu prefill_s=%.4f gen_tokens=%d decode_s=%.4f decode_tps=%.3f\n",
                tok.size(), pp_s, made, tg_s, made / tg_s);
        if (tt) fclose(tt);
        llama_free(c);
    }
    if (logits_out) {
        fseek(logits_out, 0, SEEK_SET);
        fwrite(&logits_steps, 4, 1, logits_out);
        fclose(logits_out);
    }
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
