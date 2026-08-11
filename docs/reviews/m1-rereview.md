 20s)

 ... (396 earlier lines, ctrl+o to expand)
 i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
 ggml/src/ggml-cpu/ggml-cpu.c:1229:                const char * src0_row =
 (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);
 ggml/src/ggml-cpu/ggml-cpu.c:1310:                                     (const
 char *)src0->data + i12/r2*nb02 + i13/r3*nb03,

 Took 0.0s



 $ cd /tmp/m1-review-383a6c62f && git diff 879885d22..383a6c62f --
 ggml/src/ggml-backend.cpp ggml/src/ggml-cpu/ggml-cpu.c
 ggml/src/ggml-cpu/repack.cpp src/llama-model-loader.cpp src/llama-model.cpp
 src/llama-context.cpp (timeout 20s)

 ... (547 earlier lines, ctrl+o to expand)
 "M1_LOAD_PROFILE_MS=%.3f\n",
 std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-m1_l
 oad_profile_start).count());
      return true;
  }

 Took 0.0s



 read /tmp/m1-review-383a6c62f/artifacts/m1-r4-final/manifest.json



 $ cd /tmp/m1-review-383a6c62f && grep -RIn "expert_store_is_buffer"
 ggml/src/ggml-backend.cpp ggml/src | head -100 && grep -n
 "ggml_backend_tensor_copy" ggml/src/ggml-backend.cpp (timeout 20s)

 ... (52 earlier lines, ctrl+o to expand)
 * dst) {
 587:    ggml_backend_tensor_copy(src, dst);
 1752:                ggml_backend_tensor_copy(input, input_cpy);
 1856:                        ggml_backend_tensor_copy(input, input_cpy);
 2289:        ggml_backend_tensor_copy(src, dst);

 Took 0.0s


 Identifying potential CPU path overflow

 Examining provider pin reset logic


 read /tmp/m1-review-383a6c62f/ggml/src/ggml-cpu/ggml-cpu.c:1640-2089


 Analyzing cache and repack path dependencies

 Inspecting memory residency and access protections

 Identifying concurrency issue in add_part operation

 Verifying destructor placement and edge cases


 $ cd /tmp/m1-review-383a6c62f && grep -RIn
 "model_begin\|model_end\|expect_tensor" src/llama-model.cpp
 tests/test-expert-store-v2.cpp && nl -ba ggml/src/ggml-backend.cpp | sed -n
 '535,565p' && nl -ba ggml/src/ggml-cpu/ggml-cpu.c | sed -n '1918,1970p'
 (timeout 20s)

 ... (134 earlier lines, ctrl+o to expand)
   1967                   if (use_row_mask) {
   1968                       GGML_ASSERT(logical_row < MOE_CACHE_MAX_TOPK);
   1969                       if ((row_mask & (UINT64_C(1) << logical_row)) ==
 0) {
   1970                           continue;

 Took 0.0s



 read /tmp/m1-review-383a6c62f/tests/test-expert-store-v2.cpp



 $ cd /tmp/m1-review-383a6c62f && git diff 879885d22..383a6c62f --
 common/sampling.cpp && grep -RIn
 "expert_hash_worker_pool\|capture_expert_source" src/llama-model-loader.cpp
 (timeout 20s)

 ... (75 earlier lines, ctrl+o to expand)
 expert_hash_worker_pool(8));
 1459:    auto capture_expert_source = [&](ggml_tensor * cur, const
 llama_tensor_weight * weight, const void * identity_data) {
 1610:            capture_expert_source(cur, weight, data);
 1619:                    capture_expert_source(cur, weight, read_buf.data());

 Took 0.0s


 Planning local and remote builds


 $ cd /tmp/m1-review-383a6c62f && cmake -S . -B build-review -DGGML_CUDA=OFF
 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
 -DCMAKE_BUILD_TYPE=Release >/tmp/m1-cmake.log && cmake --build build-review
 --target test-expert-store-v2 test-moe-expert-store -j8 (timeout 1200s)

 /bin/bash: line 1: cmake: command not found


 Command exited with code 127

 Took 0.0s


 Using remote existing build run


 $ ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 &&
 ./build-m1/bin/test-expert-store-v2 && ./build-m1/bin/test-moe-expert-store'
 (timeout 300s)

 ... (160 earlier lines, ctrl+o to expand)
 m1/bin/libggml-base.so.0
 #7  0x00005600fa7baeb3 in main ()
 [Inferior 1 (process 2813918) detached]
 Expert Store V2 tests: OK
 MoE expert-store tests passed

 Took 16.5s


 Planning remote repository copying and mutation testing

 Refining mutation tests for generation validation


 $ ssh ai@100.122.19.117 'rm -rf /tmp/m1-rereview && git clone -q
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2
 /tmp/m1-rereview && cd /tmp/m1-rereview && git checkout -q 383a6c62f && cmake
 -S . -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON
 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
 >/tmp/m1-rereview-cmake.log && cmake --build build --target
 test-expert-store-v2 -j8 >/tmp/m1-rereview-build.log' (timeout 1200s)

 CMAKE_BUILD_TYPE=Release
 error: Could not read f31e9b7c7d9d5ce8c5d5bf23ce0cf13bb712fe98
 fatal: Failed to traverse parents of commit
 e3096b046bb809f7f80bc47801f6579aed1cbc60

 Took 103.0s


 Verifying build-info script success


 $ ssh ai@100.122.19.117 'test -x
 /tmp/m1-rereview/build/bin/test-expert-store-v2; echo executable=$?; tail -10
 /tmp/m1-rereview-build.log' (timeout 20s)

 ... (11 earlier lines, ctrl+o to expand)
 [100%] Built target llama-common
 [100%] Building CXX object
 tests/CMakeFiles/test-expert-store-v2.dir/test-expert-store-v2.cpp.o
 [100%] Linking CXX executable ../bin/test-expert-store-v2
 [100%] Built target test-expert-store-v2

 Took 0.2s


 Adjusting generation increment in backend mutation script


 $ ssh ai@100.122.19.117 'cd /tmp/m1-rereview && cp ggml/src/ggml-backend.cpp
 /tmp/backend.orig && cp ggml/src/ggml-expert-store-v2.cpp /tmp/store.orig &&
 python3 - <<"PY"
 p="ggml/src/ggml-backend.cpp"
 s=open(p).read(); old="ggml_backend_buffer_is_host(src_buf) &&
 !ggml_expert_store_is_buffer(src_buf)"; assert
 s.count(old)==1;open(p,"w").write(s.replace(old,"ggml_backend_buffer_is_host(s
 rc_buf)"))
 PY
 cmake --build build --target test-expert-store-v2 -j8 >/tmp/mut-copy-build.log
 2>&1 && ./build/bin/test-expert-store-v2 >/tmp/mut-copy-run.log 2>&1; echo
 copy_bypass_exit=$?; cp /tmp/backend.orig ggml/src/ggml-backend.cpp; python3 -
 <<"PY"
 p="ggml/src/ggml-expert-store-v2.cpp"
 s=open(p).read(); old="p->generation=c.generation;p->tier=c.tier"; assert
 s.count(old)==2;open(p,"w").write(s.replace(old,"p->generation=c.generation+1;
 p->tier=c.tier"))
 PY
 cmake --build build --target test-expert-store-v2 -j8 >/tmp/mut-gen-build.log
 2>&1 && ./build/bin/test-expert-store-v2 >/tmp/mut-gen-run.log 2>&1; echo
 generation_exit=$?; cp /tmp/store.orig ggml/src/ggml-expert-store-v2.cpp; grep
 -E "FAIL:|tests:" /tmp/mut-copy-run.log | tail -5; grep -E "FAIL:|tests:"
 /tmp/mut-gen-run.log | tail -8' (timeout 1200s)

 ... (4 earlier lines, ctrl+o to expand)
 FAIL: real placement pin returns location
 FAIL: old generation unpin
 FAIL: canonical host republished after drain
 FAIL: concurrent pin publish unpin stress
 Expert Store V2 tests: FAILED

 Took 9.9s


 Assessing gaming load metric validity

 Analyzing timing discrepancies and profiling overhead

 Inspecting arena allocation failure handling

 Initiating function inspection


 $ cd /tmp/m1-review-383a6c62f && grep -RIn "ggml_backend_buffer_init("
 ggml/src/ggml-backend.cpp ggml/src | head -20 && nl -ba src/llama-model.cpp |
 sed -n '1038,1070p;1848,1870p' && nl -ba src/llama-model-loader.cpp | sed -n
 '1605,1630p' (timeout 20s)

 ... (157 earlier lines, ctrl+o to expand)
   1627                   }
   1628               } else {
   1629                   // If upload_backend is valid load the tensor in
 chunks to pinned memory and upload the buffers asynchronously to the GPU.
   1630                   if (upload_backend) {

 Took 0.1s



 read /tmp/m1-review-383a6c62f/ggml/src/ggml-backend.cpp:100-134


 Tracing mmap leak and counter inconsistency

 Identifying constructor exception causing model leak

 Verdict: AMEND

 Reviewed 383a6c62fa853d06b289caa15e6ce77e49bf7418 in an isolated scratch
 clone. Production :8012 was untouched.

 ### HIGH — Stock CPU MUL_MAT_ID still bypasses the pinned read plan and can
 leak pins

 Evidence:

 - ggml/src/ggml-cpu/ggml-cpu.c:1701-1704
 - ggml/src/ggml-cpu/ggml-cpu.c:1926-1930
 - ggml/src/ggml-cpu/ggml-cpu.c:1958-1962
 - ggml/src/ggml-cpu/ggml-cpu.c:2007
 - ggml/src/ggml-cpu/ggml-cpu.c:2077

 The real stock CPU path does not complete the claimed pin → qualified location
 → read → unpin lifecycle:

 1. At :1701, matrix_row_counts and store_valid are cleared.
 2. Pins are attempted at :1926-1930 only for experts whose matrix_row_counts
    are already nonzero.
 3. In the normal no-provider/non-multiwave path, counts have not yet been
    populated, so no expert is pinned.
 4. At :1958-1962, rows are finally grouped, but store_valid is cleared again.
 5. At :2007, execution consequently falls back to raw src0->data + cur_a*nb02.

 If a provider path did populate and pin rows earlier, :1961 forgets those pins
 without unpinning them, producing a pin leak before the raw fallback.

 The repack path is correctly integrated at
 ggml/src/ggml-cpu/repack.cpp:4474-4522, which explains why the selected-hole
 gate passes. It does not prove the stock path. A configuration where repack is
 unavailable or not selected can read canonical storage without a pin and
 becomes unsafe after HOST demotion.

 Also, mmid_provider_shared stores only MOE_CACHE_MAX_TOPK (64) pins but
 indexes them using all n_as experts (ggml-cpu.c:1462,1927,2077). Models with
 more than 64 experts will overrun these arrays.

 Required: construct the stock read plan after final row grouping, retain it
 through the worker barrier, unpin every acquired copy on all exits, and size
 storage by n_as. Add a stock-kernel hole/device-location test—not only the
 repack test.

 ### HIGH — The 9.51% load-time qualification is not statistically persuasive

 Evidence:

 - scripts/m1/run-m1-gates.py:22-51
 - artifacts/m1-r4-final/manifest.json:25-151

 The runner does not discard unfavorable runs, and its pairing and alternating
 order are implemented honestly. However, the passing estimator is selectively
 favorable:

 - Paired median: 9.51%
 - Arithmetic means: (3254.90 / 2930.96) - 1 = 11.05%
 - Ratio of individual medians is approximately 11.4%
 - Five paired regressions are 15.7%, 33.3%, 37.0%, 37.1%, 44.2%.
 - The paired median passes only because the two central observations are
   approximately 3.37% and 15.65%.

 With only ten extremely noisy pairs and a result immediately below the
 threshold, this does not establish a ≤10% regression. The claim that paired
 median was “predeclared” is not independently evidenced because the script and
 result were committed together.

 Full source hashing is still present: every routed expert part is hashed from
 the source bytes in src/llama-model-loader.cpp:1459-1467,1617-1620, and all
 1,024 bundles are re-read by the gate. The performance gate should be rerun
 under controlled load with enough samples and a predeclared
 estimator/confidence criterion.

 ### MEDIUM — Allocation-failure cleanup still corrupts the ledger and leaks
 the arena descriptor

 Evidence:

 - ggml/src/ggml-expert-store-v2.cpp:90-106
 - ggml/src/ggml-backend.cpp:112-126

 arena_alloc() increments all global ledgers and calls:

 ```cpp
   ggml_backend_buffer_init(..., a.release(), rounded)
 ```

 ggml_backend_buffer_init() allocates its descriptor with throwing new. If that
 allocation throws, arena_alloc() catches and unmaps the mapping, but ownership
 of expert_arena has already been released and the global counters are not
 rolled back.

 Thus the original mmap leak is closed, but the larger fail-closed allocation
 requirement is not fully resolved: allocation failure leaves a leaked
 descriptor and permanently false memory accounting.

 ### MEDIUM — Constructor failure can leave a stale model registration

 Evidence:

 - src/llama-model.cpp:1052-1060
 - src/llama-model.cpp:1063-1065
 - ggml/src/ggml-expert-store-v2.cpp:192-197

 The model is inserted into g_models at the start of its constructor. Later
 constructor work, including tensor_split_owned.assign(), may throw. C++ does
 not run the object’s destructor when its constructor throws, so
 ggml_expert_store_model_end() is never called.

 The stale pointer-keyed entry can retain memory and make a later model
 allocated at the same address fail model_begin(). Use constructor-local RAII
 or delay publication until construction cannot fail.

 Prior findings verified as resolved

 - Generic copy bypass: fixed at ggml/src/ggml-backend.cpp:546-554; store
   sources no longer use the raw host shortcut. Source and destination hole
   tests exist at tests/test-expert-store-v2.cpp:29-31.
 - Residency transitions: demotion now applies PROT_NONE, clears
   residency/ledger, then discards at ggml-expert-store-v2.cpp:123-136; a
   failed discard remains inaccessible. Overflow and initial mmap cleanup are
   substantially improved, subject to the allocation finding above.
 - Model-scoped identity: expected/registered sets and closure are model-scoped
   at ggml-expert-store-v2.cpp:187-200; duplicate and late registration tests
   exist. Constructor cleanup remains defective.
 - Bitwise parity: tests/m1-logits-dump.cpp requests logits for every prompt
   token and writes all vocabulary floats. The runner byte-compares complete
   files. The three prompts are reasonably routing-diverse, and the SHA claim
   is reproducible in principle.
 - Repack lifecycle: actual routed experts are pinned at repack.cpp:4474, read
   from the qualified part at :4485, and unpinned after the worker barrier at
   :4522.

 Execution and mutation probes

 Commands/results:

 - ./build-m1/bin/test-expert-store-v2 — PASS
 - ./build-m1/bin/test-moe-expert-store — PASS
 - Mutation: restore generic host raw-pointer shortcut — killed, test failed at
   “generic source copy uses get callback”.
 - Mutation: corrupt returned pin generation (generation + 1) — killed,
   placement, unpin, canonical-reuse, and concurrency assertions failed.

 The full gate was not rerun because it includes twenty model loads and a
 256-token generation. Its committed runner and artifacts were inspected
 directly.

 M1 should not proceed to M2 until the stock CPU read path is genuinely
 pin-qualified and the load-time gate is demonstrated robustly.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m1-rereview
↑74k ↓6.2k R570k CH98.0% $0.839 (sub) 24.3%/272k (auto)        gpt-5.6-sol • low
