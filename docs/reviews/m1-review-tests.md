 or directory


 Command exited with code 2

 Took 0.1s


 Investigating symlink cloning issue with submodules


 $ ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && ls
 -l cmake/build-info.cmake common/build-info.cpp.in && git status --short &&
 git ls-files cmake/build-info.cmake common/build-info.cpp.in'

 -rw-r--r-- 1 ai ai 1319 Aug 11 21:22 cmake/build-info.cmake
 -rw-r--r-- 1 ai ai  922 Aug 11 21:22 common/build-info.cpp.in
 cmake/build-info.cmake
 common/build-info.cpp.in

 Took 0.1s


 Diagnosing rsync exclusion issue


 $ scp
 ai@100.122.19.117:/mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expe
 rt-store-v2/cmake/build-info.cmake /tmp/m1-review/cmake/ && scp
 ai@100.122.19.117:/mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expe
 rt-store-v2/common/build-info.cpp.in /tmp/m1-review/common/ && rsync -a
 /tmp/m1-review/cmake/build-info.cmake /tmp/m1-review/common/build-info.cpp.in
 ai@100.122.19.117:/tmp/m1-test-review/PLACEHOLDER (timeout 120s)

 (no output)

 Took 0.4s


 Correcting destination directories


 $ scp /tmp/m1-review/cmake/build-info.cmake
 ai@100.122.19.117:/tmp/m1-test-review/cmake/ && scp
 /tmp/m1-review/common/build-info.cpp.in
 ai@100.122.19.117:/tmp/m1-test-review/common/ && ssh ai@100.122.19.117 'rm -f
 /tmp/m1-test-review/PLACEHOLDER; cd /tmp/m1-test-review && rm -rf build &&
 cmake -S . -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON
 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
 >/tmp/m1-review-cmake.log && cmake --build build --target test-expert-store-v2
 test-moe-expert-store -j8' (timeout 1200s)

 ... (47 earlier lines, ctrl+o to expand)
 tests/CMakeFiles/test-expert-store-v2.dir/rule] Error 2
 make: *** [Makefile:998: test-expert-store-v2] Error 2


 Command exited with code 2

 Took 28.3s


 Listing remote build-related files


 $ ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && git
 ls-files "*build*"' | head -50

 ... (37 earlier lines, ctrl+o to expand)
 examples/sycl/win-build-sycl.bat
 scripts/build-info.sh
 scripts/snapdragon/windows/setup-build.ps1
 tools/ui/scripts/vite-plugin-build-info.ts
 tools/ui/src/lib/stores/build-info.svelte.ts

 Took 0.1s


 Copying header content


 $ scp
 ai@100.122.19.117:/mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expe
 rt-store-v2/common/build-info.h ai@100.122.19.117:/tmp/m1-test-review/common/
 && ssh ai@100.122.19.117 'cd /tmp/m1-test-review && cmake --build build
 --target test-expert-store-v2 test-moe-expert-store -j8' (timeout 1200s)

 ... (279 earlier lines, ctrl+o to expand)
 [100%] Built target llama-common
 [100%] Building CXX object
 tests/CMakeFiles/test-moe-expert-store.dir/test-moe-expert-store.cpp.o
 [100%] Linking CXX executable ../bin/test-moe-expert-store
 [100%] Built target test-moe-expert-store

 Took 90.3s


 Testing mutation backups and recovery scenarios

 Planning targeted mutation failure tests


 $ ssh ai@100.122.19.117 'cd /tmp/m1-test-review && for i in 1 2 3; do echo
 RUN=$i; ./build/bin/test-expert-store-v2 >/tmp/v2.$i.out 2>&1; echo v2=$?;
 ./build/bin/test-moe-expert-store >/tmp/v1.$i.out 2>&1; echo v1=$?; done; tail
 -3 /tmp/v2.3.out; tail -3 /tmp/v1.3.out' (timeout 300s)

 ... (9 earlier lines, ctrl+o to expand)
 [Inferior 1 (process 2666691) detached]
 expert-store: recovery hash mismatch owner=9 expert=4
 expected=e7a76f7d829df37b got=45b7308cf9b9bc19
 Expert Store V2 tests: OK
 MoE expert-store tests passed

 Took 1.1s


 Implementing automated mutation testing workflow


 $ ssh ai@100.122.19.117 'cd /tmp/m1-test-review && cp
 ggml/src/ggml-expert-store-v2.cpp /tmp/esv2.orig && cat > /tmp/mutate.py
 <<"PY"
 from pathlib import Path
 import sys
 p=Path("ggml/src/ggml-expert-store-v2.cpp")
 s=Path("/tmp/esv2.orig").read_text()
 old,new=sys.argv[1],sys.argv[2]
 assert s.count(old)==1,(s.count(old),old)
 p.write_text(s.replace(old,new))
 PY
 runmut(){ name="$1"; old="$2"; new="$3"; python3 /tmp/mutate.py "$old" "$new"
 || return; cmake --build build --target test-expert-store-v2 -j8
 >/tmp/build.$name.log 2>&1 || { echo "$name BUILD_FAIL"; cp /tmp/esv2.orig
 ggml/src/ggml-expert-store-v2.cpp; return; }; ./build/bin/test-expert-store-v2
 >/tmp/run.$name.log 2>&1; echo "$name exit=$?"; grep -E "FAIL:|tests:"
 /tmp/run.$name.log | tail -5; cp /tmp/esv2.orig
 ggml/src/ggml-expert-store-v2.cpp; }
 runmut drain "if(c.tier==0&&c.retired&&c.pins)return 0;"
 "if(c.tier==0&&c.retired&&false)return 0;"
 runmut offset "p.offset,(char*)dst+at,p.size"
 "p.offset+1,(char*)dst+at,p.size"
 runmut loudfail "static void arena_get(ggml_backend_buffer_t b, const
 ggml_tensor * t, void * p, size_t o, size_t n) {
 require_tensor_range(b,t,o,n,\"get\"); memcpy(p,(char*)t->data+o,n); }"
 "static void arena_get(ggml_backend_buffer_t b, const ggml_tensor * t, void *
 p, size_t o, size_t n) { memcpy(p,(char*)t->data+o,n); }"
 runmut generation
 "++e.generation;e.authority=s->next_id;e.copies.push_back({s->next_id++,e.gene
 ration,1,0,false,nullptr});"
 "e.authority=s->next_id;e.copies.push_back({s->next_id++,e.generation,1,0,fals
 e,nullptr});"
 cmake --build build --target test-expert-store-v2 -j8 >/tmp/build.restore.log
 2>&1 && cmp -s ggml/src/ggml-expert-store-v2.cpp /tmp/esv2.orig && echo
 RESTORED' (timeout 1200s)

 ... (10 earlier lines, ctrl+o to expand)
 generation exit=1
 FAIL: publish new authoritative copy
 FAIL: canonical address reused only after drain
 Expert Store V2 tests: FAILED
 RESTORED

 Took 12.8s


 Designing invariant mapping for M1 section


 $ cd /tmp/m1-review && grep -nE '^## 6|^## 7|^### 7|^### 9|M1|G-'
 docs/EXPERT-STORE-V2-DESIGN.md | tail -100

 ... (89 earlier lines, ctrl+o to expand)
 definition per milestone, pinned throughput protocol, M5 minimum arena bytes,
 G-FAULT) |
 1392:| Anchor LOW: unverified-readable vs parity language | Confirmed | §3.2
 explicit detection-after-use stance, tainted-window record, strict mode,
 G-FAULT honest scope |

 Took 0.0s



 read /tmp/m1-review/docs/EXPERT-STORE-V2-DESIGN.md:874-1143



 read /tmp/m1-review/docs/EXPERT-STORE-V2-DESIGN.md:1236-1267


 Identifying gguf format and auditing test inconsistencies


 $ ssh ai@100.122.19.117 'find /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km
 -maxdepth 2 -type f -name "*.gguf" -printf "%p %s\n"'

 /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
 4213512672

 Took 0.1s


 Assessing reflink requirements for tamper run


 $ ssh ai@100.122.19.117 'cd /tmp/m1-test-review &&
 ./build/bin/test-expert-store-v2 --fixture-tamper
 /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
 /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/.m1-review-tamper.gguf; rc=$?; rm -f
 /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/.m1-review-tamper.gguf; echo
 exit=$rc' (timeout 300s)

 expert-store: recovery hash mismatch owner=0 expert=0
 expected=4c4937e4cff8b8ed got=cfd01da97265bd24
 fixture_expert_offset=169841120 bytes=1179648 tamper_detected=1
 exit=0

 Took 0.2s


 Planning code search with line numbers


 $ cd /tmp/m1-review && grep -RIn
 "registration_\|model_source_add\|expert_store_buffer_type\|EXPERT_STORE"
 src/llama-model.cpp src/llama-model-loader.cpp src/llama-context.cpp | head
 -100; nl -ba tests/test-expert-store-v2.cpp | head -130; nl -ba
 ggml/src/ggml-expert-store-v2.cpp | grep -E
 'require_tensor_range|recovery_read|try_demote|unpin|registration_validate|are
 na_free'

 ... (204 earlier lines, ctrl+o to expand)
 0;e.copies.erase(std::remove_if(e.copies.begin(),e.copies.end(),[](const
 copy_obj&c){return
 c.retired&&!c.pins;}),e.copies.end());for(auto&c:e.copies)if(c.id==e.authority
 )c.retired=true;++e.generation;e.authority=s->next_id;e.copies.push_back({s->n
 ext_id++,e.generation,0,0,false,e.canonical});return 1;}

 Took 0.0s


 Formulating risk mapping with test gaps

 Verdict: AMEND

 Reviewed revision b841fb8d1843b274465ca2f099be039caf3aad16 in an isolated
 scratch copy. Production :8012 was untouched; no GPU was used.

 Material findings

 ### High — M1 parity gate does not test the invariant specified by the design

 The design requires bitwise-identical logits for M1
 (docs/EXPERT-STORE-V2-DESIGN.md:1100,1247), but the results compare greedy
 sampled token arrays (docs/M1-RESULTS.md, “Strict greedy parity”;
 artifacts/m1-parity/manifest.json).

 Token equality can survive small or substantial logit errors whenever the
 argmax remains unchanged. The repetitive prompts further reduce sensitivity.
 Thus this harness would not reliably catch subtle offset, quantization, or
 partial-load corruption.

 Required amendment: compare complete logits bitwise, or document and approve a
 changed numerical tolerance before running the gate. Include routing-diverse
 inputs rather than only repetitive generation prompts.

 ### Medium — Several M1 gates are artifact dumps, not reproducible harnesses

 No committed runner reconstructs the parity, alternating RSS, lifecycle, or
 padding-audit procedures. The manifest contains worktree-specific absolute
 paths. Consequently the reviewer cannot establish details such as exact flags,
 environment sanitization, RSS sampler, comparison logic, failure thresholds,
 or whether stale outputs could be accepted.

 The fixture-tamper path is reproducible because it is implemented in
 test-expert-store-v2.cpp:18-21; I reran it successfully. The other reported
 gates require manually reconstructing commands from prose/artifacts.

 Required amendment: commit read-only gate scripts/configuration that generate
 their own manifests and fail on threshold violations.

 ### Medium — RSS result does not meet the literal M1 milestone gate

 M1 states “peak ≤ stock peak” (docs/EXPERT-STORE-V2-DESIGN.md:1247-1248).
 Reported maxima are:

 - OFF: 4,917,544 KiB
 - ON: 4,938,516 KiB
 - Delta: +20,972 KiB / +0.426%

 The results instead apply the generic 2% tolerance. That may be reasonable,
 but it is a gate-definition change and must be explicitly approved rather than
 reported as the original M1 gate passing.

 ### Medium — Audit does not establish absence of stray accesses inside expert
 ranges

 The audit protects only 16 tail pages outside each logical allocation.
 docs/M1-RESULTS.md acknowledges that expert bytes remain accessible. It
 catches whole-arena overruns but cannot catch:

 - wrong-expert or wrong-part offsets that remain in bounds;
 - full scans confined to logical tensor ranges;
 - accesses to future device-resident expert slices;
 - direct dereferences bypassing callbacks.

 The synthetic hole test does validate callback loud-fail behavior, but it does
 not prove every runtime path uses those callbacks.

 Design invariant → evidence map

 ┌────────────────────────┬───────────────────────────────┬───────────────────┐
 │ M1-relevant invariant  │ Test/evidence                 │ Adequacy          │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Stable full virtual    │ test-expert-store-v2.cpp:23-3 │ Good model-free   │
 │ range and canonical    │ 0                             │ check             │
 │ tensor base            │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Expert buffer reports  │ :24-25                        │ Covered           │
 │ host                   │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Callback access to     │ :31-34                        │ Covered;          │
 │ nonresident pages      │                               │ mutation-sensitiv │
 │ aborts loudly          │                               │ e                 │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Resident callback      │ :30                           │ Covered only for  │
 │ get/set works          │                               │ one byte          │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Persistent FD survives │ :37-40                        │ Covered           │
 │ path replacement       │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ First-read XXH3        │ :38-40                        │ Covered           │
 │ identity exists        │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Bundle index combines  │ :59-63                        │ Covered for two   │
 │ split parts in order   │                               │ parts/one file    │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Recovery rejects       │ :63; fixture mode :18-21      │ Covered and       │
 │ changed source bytes   │                               │ fixture rerun     │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Every store tensor     │ :42-47                        │ Count equality    │
 │ registered before      │                               │ covered           │
 │ fence                  │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Late registration      │ No direct test                │ Untested          │
 │ fails                  │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Registration is        │ Claimed by integration        │ Untested          │
 │ complete before        │ ordering; no graph-level test │                   │
 │ graph/session          │                               │                   │
 │ construction           │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Per-copy pin survives  │ :49-57                        │ Covered in        │
 │ authority publication  │                               │ standalone        │
 │                        │                               │ copy-store        │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Canonical HOST reuse   │ :54-57                        │ Covered;          │
 │ waits for exact        │                               │ mutation-sensitiv │
 │ retired copy drain     │                               │ e                 │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Stale pin cannot unpin │ :55-57                        │ Covered           │
 │ replacement            │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Generation increments  │ :52-56                        │ Covered           │
 │ on authority/location  │                               │                   │
 │ change                 │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Runtime all-HOST       │ Token parity artifact only    │ Weak; not bitwise │
 │ natural-offset         │                               │ logits            │
 │ execution              │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Atomic gate/up/down    │ Source unit test has only two │ Partial           │
 │ bundle                 │ parts; runtime inventory      │                   │
 │ registration/load      │ count is indirect             │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Store mode disables    │ Results claim only; no        │ Untested          │
 │ incompatible V1        │ focused test identified       │                   │
 │ exclusive modes        │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Recovery count and     │ No independently executable   │ Untested          │
 │ verify failures remain │ assertion found               │                   │
 │ zero                   │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ Teardown returns every │ Lifecycle artifact, two loads │ Partial; no ASAN  │
 │ ledger class to zero   │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ G-LEAK                 │ No evidence found             │ Untested          │
 │ ASAN/compute-sanitizer │                               │                   │
 │ clean                  │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ RSS matches enumerated │ Report prints selected store  │ Partial           │
 │ ledger and             │ counters; no reproducible     │                   │
 │ /proc/self/smaps       │ ledger/smaps reconciliation   │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ M1 load-time           │ Reported +289.8%              │ Known failed gate │
 │ regression ≤10%        │                               │                   │
 ├────────────────────────┼───────────────────────────────┼───────────────────┤
 │ M1 bitwise logit       │ Token equality instead        │ Not tested        │
 │ parity                 │                               │                   │
 └────────────────────────┴───────────────────────────────┴───────────────────┘

 Mutation probes

 All mutations were applied one at a time in /tmp/m1-test-review, rebuilt, run,
 and restored.

 ┌─────────────────────────────────────────────┬──────────────────────────────┐
 │ Mutation                                    │ Result                       │
 ├─────────────────────────────────────────────┼──────────────────────────────┤
 │ Removed retired-HOST pin drain check in     │ Killed, exit 1: “demote      │
 │ ggml_expert_copy_store_try_demote_host      │ deferred…” and canonical     │
 │ (ggml-expert-store-v2.cpp:182)              │ reuse assertions failed      │
 ├─────────────────────────────────────────────┼──────────────────────────────┤
 │ Shifted every recovery index offset by +1   │ Killed, exit 1: verified     │
 │ in ggml_expert_model_source_recovery_read   │ recovery read failed         │
 │ (:166-169)                                  │                              │
 ├─────────────────────────────────────────────┼──────────────────────────────┤
 │ Removed nonresident-range validation from   │ Killed, exit 1:              │
 │ arena_get (:73)                             │ loud-fail/SIGABRT assertion  │
 │                                             │ failed                       │
 ├─────────────────────────────────────────────┼──────────────────────────────┤
 │ Removed generation increment during device  │ Killed, exit 1: generation-2 │
 │ publication (:181)                          │ publication and generation-3 │
 │                                             │ demotion assertions failed   │
 └─────────────────────────────────────────────┴──────────────────────────────┘

 Mutation score for selected probes: 4/4 killed. These focused unit tests do
 catch defects in the mechanisms they directly exercise.

 Isolation and determinism

 Fresh CPU-only Release scratch build:

 - test-expert-store-v2: 3/3 pass
 - test-moe-expert-store: 3/3 pass

 No intermittent output or outcome was observed. Tests use unique mkstemp paths
 and clean them normally. One limitation is that the test expects Linux fork,
 SIGABRT, FICLONE, and /tmp; this is appropriate for the stated Linux scope but
 should be surfaced as a skip/failure diagnostic when reflink is unavailable.

 Harness reproduction

 Cheap OLMoE fixture audit rerun:

 ```text
   fixture_expert_offset=169841120
   bytes=1179648
   tamper_detected=1
   exit=0
 ```

 Fixture:

 /opt/ai/cache/llama.cpp/olmoe-1b-7b-q4km/olmoe-1b-7b-0924-instruct-q4_k_m.gguf

 The disposable reflink was removed. Parity/RSS/audit could not be faithfully
 rerun because their generating harnesses and complete command lines are not
 committed.

 Untested invariants ranked by M2 risk

 1. Critical: Runtime accesses to device-nonresident expert ranges always pass
    through snapshot/pin rather than raw tensor->data.
 2. Critical: Actual loader offsets and gate/up/down role ordering are correct
    for every OLMoE bundle; current fixture probe validates only one gate
    slice.
 3. High: Registration-before-graph/session ordering, including no unregistered
    PENDING_LOAD tensor escaping to generic scheduler copy paths.
 4. High: Per-copy protocol is integrated into the real placement table.
    Current pin tests exercise a separate standalone ggml_expert_copy_store.
 5. High: Full callback contract: set, memset, source/destination cpy, and
    whole-buffer clear loud-fail correctly for holes. Only get was
    fault-probed.
 6. High: Bitwise logit parity; sampled-token parity is insufficient.
 7. High: Bundle atomicity under malformed, missing, duplicated, or reordered
    three-part source indexes.
 8. Medium: Concurrent pin/publish/unpin schedules; current sequence is
    single-threaded.
 9. Medium: Late registration, registration overcount, reset with live models,
    and process-global counter behavior.
 10. Medium: Recovery short reads, invalid file index, truncation, duplicate
     bundle/part registration, and multi-shard boundaries.
 11. Medium: V1/store-mode mutual exclusion through the public loading path.
 12. Medium: Ledger reconciliation against smaps, ASAN teardown, and allocation
     failure cleanup.

 The focused M1 unit tests are meaningfully mutation-sensitive, but the
 milestone-level parity, RSS, and audit claims are not yet strong or
 reproducible enough for PASS.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m1-review-tests
↑90k ↓6.1k R1.2M CH94.8% $1.212 (sub) 28.0%/272k (auto)        gpt-5.6-sol • low
