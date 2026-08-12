
 Planning remote build with rsync and ssh


 $ gmux -- ssh ai@100.122.19.117 'command -v cmake; nvidia-smi
 --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>/dev/null ||
 true; nvidia-smi --query-gpu=index,memory.used,utilization.gpu
 --format=csv,noheader 2>/dev/null || true' (timeout 60s)

 ... (5 earlier lines, ctrl+o to expand)
 3016408, /app/llama-server, 22662 MiB
 0, 23048 MiB, 0 %
 1, 23144 MiB, 0 %
 2, 23118 MiB, 0 %
 3, 22862 MiB, 0 %

 Took 2.5s


 Planning remote scratch build setup


 $ gmux -- ssh ai@100.122.19.117 'rm -rf /tmp/m2-review-agent && mkdir
 /tmp/m2-review-agent && rsync -a --exclude=.git --exclude="build*"
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2/
 /tmp/m2-review-agent/ && cd /tmp/m2-review-agent && cmake -S . -B build
 -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
 -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build -j8 --target
 test-expert-store-v2 test-moe-expert-store' | tail -40 (timeout 1200s)

 ... (38 earlier lines, ctrl+o to expand)
 -- Performing Test OPENSSL_VERSION_SUPPORTED
 -- Performing Test OPENSSL_VERSION_SUPPORTED - Success
 -- OpenSSL found: 3.6.3
 -- Generating embedded license file for target: llama-app
 -- Configuring incomplete, errors occurred!

 Took 3.6s


 Inspecting rsync ignored files and build-info


 $ ssh ai@100.122.19.117 'ls -l
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2/cmake/
 build-info.cmake
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2/common
 /build-info.cpp.in; find
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2
 -maxdepth 1 -type d -name "build*" -print'

 ... (13 earlier lines, ctrl+o to expand)
 m1-asan-r5
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2/build-
 m1-stock-asan
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2/build-
 m2-tools

 Took 0.3s


 Refining build directory exclusions


 $ gmux -- ssh ai@100.122.19.117 'rm -rf /tmp/m2-review-agent && mkdir
 /tmp/m2-review-agent && rsync -a --exclude="/build*/" --exclude=.git
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2/
 /tmp/m2-review-agent/ && cd /tmp/m2-review-agent && cmake -S . -B build
 -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGGML_CCACHE=OFF >/tmp/m2-agent-cmake.log
 && cmake --build build -j8 --target test-expert-store-v2
 test-moe-expert-store' | tail -40 (timeout 1200s)

 ... (48 earlier lines, ctrl+o to expand)
 [ 98%] Built target llama-common
 [100%] Building CXX object
 tests/CMakeFiles/test-moe-expert-store.dir/test-moe-expert-store.cpp.o
 [100%] Linking CXX executable ../bin/test-moe-expert-store
 [100%] Built target test-moe-expert-store

 Took 119.9s


 Planning CPU mutation tests with CUDA exceptions

 Identifying critical CPU mutation targets for testing


 $ gmux -- ssh ai@100.122.19.117 'cd /tmp/m2-review-agent/build && for i in 1 2
 3; do echo RUN$i; ctest --output-on-failure -R
 "^(test-expert-store-v2|test-moe-expert-store)$" || exit; done' | tail -50
 (timeout 300s)

 ... (35 earlier lines, ctrl+o to expand)

 Label Time Summary:
 main    =   2.16 sec*proc (2 tests)

 Total Test time (real) =   2.16 sec

 Took 8.9s


 Planning automated mutation backups


 $ ssh ai@100.122.19.117 'cd /tmp/m2-review-agent; cp
 ggml/src/ggml-expert-store-v2.cpp /tmp/es.cpp.orig; perl -0777 -pi -e
 "s/if\(got!=it->second\.xxh3\)/if(false)/" ggml/src/ggml-expert-store-v2.cpp;
 cmake --build build -j8 --target test-expert-store-v2 >/dev/null &&
 build/bin/test-expert-store-v2 >/tmp/mut1.out 2>&1; rc=$?; echo
 MUT_HASH_RC=$rc; tail -4 /tmp/mut1.out; cp /tmp/es.cpp.orig
 ggml/src/ggml-expert-store-v2.cpp; cmake --build build -j8 --target
 test-expert-store-v2 >/dev/null' (timeout 300s)

 ... (75 earlier lines, ctrl+o to expand)
 /tmp/m2-review-agent/ggml/src/ggml-expert-store-v2.cpp:239:23: note: ...this
 statement, but the latter is misleadingly indented as if it were guarded by
 the 'if'
   239 |     if(costs)*costs=c;if(cpu_gbps)*cpu_gbps=bw;
       |                       ^~

 Took 9.2s


 Analyzing test invocation discrepancies


 $ ssh ai@100.122.19.117 'cd /tmp/m2-review-agent; cp
 ggml/src/ggml-expert-store-v2.cpp /tmp/es.cpp.orig; perl -0777 -pi -e "s/int
 ggml_expert_store_admit_gpu_rows\([^\{]+\)\{ /$&return rows > 0; /"
 ggml/src/ggml-expert-store-v2.cpp; cmake --build build -j8 --target
 test-expert-store-v2 >/dev/null 2>&1 && build/bin/test-expert-store-v2
 >/tmp/mut2.out 2>&1; rc=$?; echo MUT_ADMIT_RC=$rc; grep -E "FAIL:|tests:"
 /tmp/mut2.out; cp /tmp/es.cpp.orig ggml/src/ggml-expert-store-v2.cpp; cmake
 --build build -j8 --target test-expert-store-v2 >/dev/null 2>&1' (timeout
 300s)

 MUT_ADMIT_RC=1
 FAIL: small dual-readable node host preferred
 Expert Store V2 tests: FAILED

 Took 9.0s


 Enabling host authority bypass


 $ ssh ai@100.122.19.117 'cd /tmp/m2-review-agent; cp
 ggml/src/ggml-expert-store-v2.cpp /tmp/es.cpp.orig; perl -0777 -pi -e
 "s/if\(!host_auth\)return 0;/if(false)return 0;/"
 ggml/src/ggml-expert-store-v2.cpp; cmake --build build -j8 --target
 test-expert-store-v2 >/dev/null 2>&1 && build/bin/test-expert-store-v2
 >/tmp/mut3.out 2>&1; rc=$?; echo MUT_KEEPHOST_RC=$rc; grep -E "FAIL:|tests:"
 /tmp/mut3.out; cp /tmp/es.cpp.orig ggml/src/ggml-expert-store-v2.cpp; cmake
 --build build -j8 --target test-expert-store-v2 >/dev/null 2>&1' (timeout
 300s)

 MUT_KEEPHOST_RC=1
 FAIL: keep-host requires HOST authority
 Expert Store V2 tests: FAILED

 Took 9.0s


 Removing old pin check logic


 $ ssh ai@100.122.19.117 'cd /tmp/m2-review-agent; cp
 ggml/src/ggml-expert-store-v2.cpp /tmp/es.cpp.orig; perl -0777 -pi -e
 "s/if\(c\.tier==GGML_EXPERT_STORE_HOST&&c\.retired&&c\.pins\)return
 0;/if(false)return 0;/" ggml/src/ggml-expert-store-v2.cpp; cmake --build build
 -j8 --target test-expert-store-v2 >/dev/null 2>&1 &&
 build/bin/test-expert-store-v2 >/tmp/mut4.out 2>&1; rc=$?; echo
 MUT_PIN_DRAIN_RC=$rc; grep -E "FAIL:|tests:" /tmp/mut4.out; cp
 /tmp/es.cpp.orig ggml/src/ggml-expert-store-v2.cpp; cmake --build build -j8
 --target test-expert-store-v2 >/dev/null 2>&1' (timeout 300s)

 MUT_PIN_DRAIN_RC=1
 FAIL: canonical reuse deferred by exact old pin
 FAIL: canonical host republished after drain
 Expert Store V2 tests: FAILED

 Took 9.2s


 Planning mutation event concurrency tests


 $ grep -n 'cudaEvent\|cudaStream\|g_es2\|slot\|pending\|recovery_read'
 /tmp/m2-review/ggml/src/ggml-cuda/expert-store-v2.cu | head -120; grep -n
 'std::mutex\|lock_guard\|pin_tensor_read_tier\|publish_copy_impl\|try_reclaim\
 |model_end' /tmp/m2-review/ggml/src/ggml-expert-store-v2.cpp | tail -40

 ... (311 earlier lines, ctrl+o to expand)
 ggml_tensor*)i->second.tensors[r];if(!t)return
 0;types[r]=(int32_t)t->type;}return 1;}
 251:
 if(!ggml_expert_store_pin_tensor_read_tier(tensor,expert,GGML_EXPERT_STORE_HOS
 T,&host_pin,&host_role))return 0;

 Took 0.0s


 Analyzing arena deadlock and data races

 Planning concurrency testing with TSAN consideration

 Verdict: AMEND

 Reviewed 1ea66c0ec..effcd5c83 at effcd5c83e51233547c727cd81033a512a5ff3b6.

 M2’s basic placement-table synchronization is coherent, and the CPU unit suite
 is deterministic. However, the tests do not adequately protect the overlap
 machinery that M3 will mutate concurrently. Three of four CPU mutation probes
 were caught; the checksum-verification mutation escaped the ordinary unit
 suite. GPU overlap/ring/event invariants remain largely system-test-only and
 could not be exercised because all four GPUs were occupied by production.

 Also, the literal M2 token-parity gate remains failed as documented in
 docs/M2-RESULTS.md; accepting a revised numerical gate is a project decision,
 not evidence that the original gate passed.

 ──────────────────────────────────────────────────────────────────────────────

 Ranked gaps

 1. High: dispatcher state has no synchronization against release or future
 migration

 Evidence: ggml/src/ggml-cuda/expert-store-v2.cu:384-393, 400-425, 497-551

 es2_release() holds g_es2.mu, but:

 - es2_active()
 - es2_node_begin()
 - es2_node_enqueue()
 - es2_node_sync_scatter()
 - es2_node_end()

 access and mutate the same non-atomic g_es2 fields without that mutex. These
 include claimed, fatal, node_live, ring pointers, stream/event handles,
 dimensions, and statistics.

 Current correctness therefore depends on an external lifecycle rule: model
 release must never overlap a node. There is no happens-before edge in this
 implementation enforcing that rule. A release overlapping node_enqueue or
 node_sync_scatter can destroy the stream, event, arena, or pinned rings while
 they are being used.

 That may be acceptable under a strictly single-session teardown contract, but
 it is not encoded or tested and is directly hazardous for M3’s runtime
 migration/control threads.

 Required amendment: define and enforce dispatcher ownership/lifetime. Options
 include locking all node/release transitions, an in-flight node reference with
 release drain, or explicit session serialization. Add a deterministic
 release-versus-live-node test.

 ──────────────────────────────────────────────────────────────────────────────

 2. High: no tests for event/ring reuse or scatter exclusion

 The implementation uses one global arena, one stream, one event, and depth-one
 rings:

 - event creation/destruction: expert-store-v2.cu:98-100, 252-253
 - node_live reuse gate: 405-423
 - event record: 488
 - event wait before bounce read: 516-540

 The claimed invariant is “event synchronization quiesces the rings before the
 next node,” but no unit test drives:

 1. enqueue node A;
 2. attempt node B before A sync;
 3. sync/scatter A;
 4. begin/enqueue B;
 5. verify no A/B activation, ID, or result cross-contamination;
 6. repeat across failure and cancellation paths.

 There is also no test proving GPU scatter targets are disjoint from CPU rows.
 Both coordinators construct raw v2_dst[] pointers and then clear GPU experts
 from matrix_row_counts; this is the only exclusion mechanism:

 - stock coordinator: ggml-cpu.c:2050-2089
 - repack coordinator: repack.cpp:4502-4538

 A partitioning error would produce concurrent CPU writes and post-barrier GPU
 overwrite. This needs a fake GPU-hook test that is CPU-buildable; real CUDA is
 not necessary to validate coordinator partitioning and barrier order.

 ──────────────────────────────────────────────────────────────────────────────

 3. High: placement stress does not verify snapshot contents or reclamation
 safety

 The existing stress at tests/test-expert-store-v2.cpp:59 runs readers while
 repeatedly publishing HOST/DEVICE copies, but readers only assert:

 - parts[0] != nullptr
 - unpin succeeds

 It does not verify that:

 - all three parts belong to one generation/copy;
 - tier and pointers form an expected tuple;
 - pinned data remains unchanged until unpin;
 - reclaim never mutates or removes a pinned copy;
 - exactly one authority is visible;
 - old and new generations coexist correctly;
 - concurrent keep-host publication and tier-specific pinning work;
 - model teardown waits for or rejects outstanding pins.

 The store mutex currently serializes pin/publish/unpin/reclaim, so no internal
 placement-table race was found in careful review. The test, however, is too
 weak to protect M3 changes that relax or split that mutex.

 ──────────────────────────────────────────────────────────────────────────────

 4. Medium-high: slot arena mutation is completely untested

 M2 only uploads static placement during post_reserve; M3 will reuse these
 slots dynamically. Missing coverage includes:

 - no slot reuse before all copy pins and CUDA users drain;
 - slot generation/ownership validation;
 - migration into a slot while an earlier node references it;
 - upload completion event before placement publication;
 - cancellation after slot allocation/upload;
 - slot leak or double allocation after failed publish;
 - per-role offset/stride correctness under reuse.

 The initial upload does have a stream synchronization before publication at
 expert-store-v2.cu:275-288, which establishes CUDA completion before the store
 mutex publishes pointers. There is no equivalent tested abstraction yet for
 runtime slot replacement.

 ──────────────────────────────────────────────────────────────────────────────

 5. Medium: checksum verification is not protected by the ordinary unit
 invocation

 The recovery hash check is at ggml-expert-store-v2.cpp:186-188. The tamper
 fixture exists only behind the special:

 ```text
   test-expert-store-v2 --fixture-tamper INPUT_GGUF OUTPUT_GGUF
 ```

 path. Normal CTest does not execute it. Removing the hash comparison left the
 standard unit executable passing.

 The gate script may invoke the fixture with a model, but this guarantee should
 have a small self-contained unit test using the already-created temporary
 source file. Publishing unverified source bytes is corruption-class behavior
 and is relevant to M3 migration.

 ──────────────────────────────────────────────────────────────────────────────

 6. Medium: admission coverage is narrow

 Covered:

 - zero rows rejected;
 - measured one-row admission;
 - low-cost dual-readable row stays host;
 - device-only forcing;
 - environment defaults.

 Missing:

 - interpolation boundaries 1/8/32/64;
 - exactly-equal cost boundary;
 - malformed environment values;
 - GGML_EXPERT_STORE_V2_MAX_GPU_ROWS at 512 and 513;
 - oversized node with all host copies;
 - oversized node with one device-only copy;
 - partial host-repin failure;
 - prefill through ggml_expert_store_m2_admit, not merely the scalar helper.

 ──────────────────────────────────────────────────────────────────────────────

 Invariant-to-test map

 ┌───────────────────────────┬──────────────────────────┬─────────────────────┐
 │ M2 invariant              │ Existing evidence        │ Adequacy            │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Pin returns one verified  │ direct pin assertions    │ Partial             │
 │ authoritative copy        │ and stress               │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Publish ticket            │ prepared publish/cancel  │ Good for serial     │
 │ identity/generation       │ tests                    │ paths               │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Old pinned copy prevents  │ explicit assertion       │ Good                │
 │ canonical reuse           │                          │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Keep-host only DEVICE     │ explicit                 │ Good                │
 │ over HOST authority       │ positive/negative        │                     │
 │                           │ assertions               │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ HOST and DEVICE copies    │ explicit tier-pin        │ Good, serial only   │
 │ remain tier-pinnable      │ assertions               │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Concurrent                │ four-reader stress       │ Weak semantic       │
 │ pin/publish/unpin does    │                          │ assertions          │
 │ not fail                  │                          │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Admission                 │ scalar helper assertions │ Partial             │
 │ crossover/device-only     │                          │                     │
 │ forcing                   │                          │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Oversized ring fallback   │ No focused unit test     │ Untested            │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ GPU enqueue overlaps CPU  │ performance measurements │ Untested            │
 │ rows                      │ only                     │ behaviorally        │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ CPU/GPU row sets are      │ No fake-hook/coordinator │ Untested            │
 │ disjoint                  │ test                     │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Exactly one event sync    │ Code inspection and GPU  │ Untested by unit    │
 │ before scatter            │ gate claims              │ suite               │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Event/rings cannot be     │ node_live mechanism only │ Untested            │
 │ reused while live         │                          │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Failure after enqueue is  │ GPU injection claims     │ GPU-only, not       │
 │ graph-fatal               │                          │ mutation-protected  │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Pins remain held through  │ Code ordering in both    │ No deterministic    │
 │ event/scatter             │ coordinators             │ test                │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Upload finishes before    │ upload stream sync       │ No event-order test │
 │ publish                   │ before publish           │                     │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ xxh3 recovery             │ special model-backed     │ Not in normal unit  │
 │ verification before use   │ fixture                  │ suite               │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Slot stride/role offsets  │ startup path/system      │ No reuse/mutation   │
 │ valid                     │ gates                    │ test                │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ Release cannot overlap    │ No enforcing edge        │ Untested/probable   │
 │ live node                 │                          │ race                │
 ├───────────────────────────┼──────────────────────────┼─────────────────────┤
 │ CPU barriers publish plan │ coordinator structure    │ No TSAN/fake-hook   │
 │ and delimit pin lifetime  │                          │ test                │
 └───────────────────────────┴──────────────────────────┴─────────────────────┘

 ──────────────────────────────────────────────────────────────────────────────

 Mutation probes

 CPU-buildable probes executed

 ┌─────────────────────────┬─────────────────────────┬────────────────────────┐
 │ Mutation                │ Result                  │ Protecting assertion   │
 ├─────────────────────────┼─────────────────────────┼────────────────────────┤
 │ Make admission always   │ Caught                  │ small dual-readable    │
 │ dispatch                │                         │ node host preferred    │
 ├─────────────────────────┼─────────────────────────┼────────────────────────┤
 │ Remove keep-host        │ Caught                  │ keep-host requires     │
 │ requirement that        │                         │ HOST authority         │
 │ current authority be    │                         │                        │
 │ HOST                    │                         │                        │
 ├─────────────────────────┼─────────────────────────┼────────────────────────┤
 │ Permit canonical-host   │ Caught                  │ canonical reuse        │
 │ preparation while old   │                         │ deferred by exact old  │
 │ HOST copy remains       │                         │ pin and subsequent     │
 │ pinned                  │                         │ republish assertion    │
 ├─────────────────────────┼─────────────────────────┼────────────────────────┤
 │ Skip xxh3 comparison in │ Not caught by normal    │ Tamper path is not     │
 │ recovery_read           │ test-expert-store-v2    │ part of ordinary unit  │
 │                         │                         │ invocation             │
 └─────────────────────────┴─────────────────────────┴────────────────────────┘

 Thus the CPU mutation score was 3/4 caught.

 GPU-only/high-value mutations not run

 All GPUs were occupied by /app/llama-server; production was not touched.

 ┌──────────────────────────────────┬─────────────────────────────────────────┐
 │ Mutation                         │ Expected current coverage               │
 ├──────────────────────────────────┼─────────────────────────────────────────┤
 │ Remove                           │ Requires CUDA to manifest; no CPU       │
 │ cudaEventSynchronize(done)       │ fake-hook test. Existing parity may     │
 │ before bounce scatter            │ catch corruption nondeterministically,  │
 │                                  │ but is already non-token-identical by   │
 │                                  │ design.                                 │
 ├──────────────────────────────────┼─────────────────────────────────────────┤
 │ Redirect GPU scatter to rows     │ Likely changes logits, but the literal  │
 │ also assigned to CPU             │ parity gate already fails and there is  │
 │                                  │ no row-disjointness assertion.          │
 ├──────────────────────────────────┼─────────────────────────────────────────┤
 │ Remove the 512-row overflow      │ No focused unit test; large-prefill     │
 │ guard                            │ system run might catch overflow or      │
 │                                  │ corruption.                             │
 ├──────────────────────────────────┼─────────────────────────────────────────┤
 │ Reuse/record the event           │ No direct lifecycle test; may manifest  │
 │ incorrectly between consecutive  │ only under CUDA scheduling.             │
 │ nodes                            │                                         │
 ├──────────────────────────────────┼─────────────────────────────────────────┤
 │ Publish uploaded slot pointers   │ No deterministic migration/upload       │
 │ before upload-stream completion  │ ordering test.                          │
 └──────────────────────────────────┴─────────────────────────────────────────┘

 These should be converted into CPU fake-hook tests so they are continuously
 mutation-testable without GPU availability.

 ──────────────────────────────────────────────────────────────────────────────

 Synchronization assessment

 ### Placement store

 pin, publish, unpin, tier-pin, reclaim, and preparation are serialized by
 model_placement::mu at ggml-expert-store-v2.cpp:194, 208-228. Within the
 current implementation, publication and pin acquisition therefore have a C++
 mutex happens-before relationship.

 The CPU threadpool barriers also correctly delimit:

 1. thread-0 pin/partition/enqueue;
 2. CPU row access;
 3. event wait/scatter;
 4. unpin and next-node progress.

 No obvious missing CPU-worker happens-before edge was found in the coordinator
 sequence.

 ### CUDA data path

 Within one node, stream ordering provides:

 ```text
   IDs/activation H2D
   → quantization
   → matvec
   → result D2H
   → done event
 ```

 and cudaEventSynchronize(done) precedes host bounce reads. That ordering is
 correct.

 ### Missing edge

 There is no edge between the dispatcher’s unlocked node operations and
 mutex-protected es2_release(). Nor is there yet a mechanism connecting future
 M3 migration-stream completion, placement publication, slot reuse, and active
 node pins. This is the principal concurrency amendment.

 TSAN was not run; CUDA resources are not meaningfully covered by ordinary
 TSAN, and the most material issue is visible directly from inconsistent
 locking.

 ──────────────────────────────────────────────────────────────────────────────

 Determinism and commands

 CPU-only scratch build, leaving the reviewed worktree and production
 untouched:

 ```text
   cmake -S . -B build \
     -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
     -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON \
     -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
   cmake --build build -j8 \
     --target test-expert-store-v2 test-moe-expert-store
   ctest -R '^(test-expert-store-v2|test-moe-expert-store)$'
 ```

 The two-test unit selection passed 3/3, each run taking approximately 2.16
 seconds.

 Minimum amendments before M3

 1. Add a CPU fake GPU-hook coordinator test covering partition, barrier, pin
    lifetime, failure, and scatter.
 2. Add consecutive-node ring/event lifecycle tests, including attempted
    overlap.
 3. Strengthen placement stress to verify complete pointer/generation tuples
    and reclamation safety.
 4. Put tamper/hash verification into ordinary CTest.
 5. Define and enforce release-versus-node synchronization.
 6. Add explicit 512/513-row and device-only overflow tests.
 7. Before runtime migration, specify and test the chain: slot reservation →
    async upload → completion event → verified publish → pin drain → old-slot
    reuse.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m2-review-tests
↑83k ↓6.8k R539k CH87.8% $0.887 (sub) 19.7%/272k (auto)        gpt-5.6-sol • low
