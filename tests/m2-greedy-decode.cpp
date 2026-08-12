// M2 gate harness: greedy decode, prints one token id per line plus a final
// timing summary line to stderr. Used for token-identity parity and decode
// throughput at fixed conditions.
#include "llama.h"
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
        const auto t0 = std::chrono::steady_clock::now();
        if (llama_decode(c, b)) { llama_free(c); llama_model_free(m); llama_backend_free(); return 8; }
        const auto t1 = std::chrono::steady_clock::now();
        const int n_vocab = llama_vocab_n_tokens(v);
        llama_token cur = 0;
        int made = 0;
        for (; made < n_gen; ++made) {
            const float * l = llama_get_logits_ith(c, -1);
            if (!l) return 9;
            cur = 0;
            for (int i = 1; i < n_vocab; ++i) if (l[i] > l[cur]) cur = i;
            printf("%d\n", cur);
            llama_batch nb = llama_batch_get_one(&cur, 1);
            if (llama_decode(c, nb)) { llama_free(c); llama_model_free(m); llama_backend_free(); return 10; }
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double pp_s = std::chrono::duration<double>(t1 - t0).count();
        const double tg_s = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "M2_TIMING prompt_tokens=%zu prefill_s=%.4f gen_tokens=%d decode_s=%.4f decode_tps=%.3f\n",
                tok.size(), pp_s, made, tg_s, made / tg_s);
        llama_free(c);
    }
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
