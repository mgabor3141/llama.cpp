version  v0.84.1  openai-codex           │ esc   interrupt     │ S-tab thinking
model    gpt-5.6-sol                     │ ^C    clear/exit    │ ^O    expand
think    low                             │ ^P    model         │ ^G    editor
                                         │ /     commands      │ ^V    paste
                                         │ !     bash          │
prompts  /finalize
skills   skill:adversarial-review  skill:chrome-devtools  skill:gmux  skill:g...
────────────────────────────────────────────────────────────────────────────────

 Adversarial code review of Milestone M2 (Expert Store V2: device slots +
 overlapped mixed CPU/GPU MUL_MAT_ID). Read-only for the worktree; scratch
 builds/tests allowed. Work alone.

 Repo:
 ai@100.122.19.117:/mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expe
 rt-store-v2, branch poc/expert-store-v2, review 1ea66c0ec..effcd5c83. Design:
 docs/EXPERT-STORE-V2-DESIGN.md r3 (§5.1a/b/c, §5.4, §6.1(2)). Claims:
 docs/M2-RESULTS.md, docs/M2-MICROBENCH.md.

 Attack:
 1. The overlap protocol: walk thread 0's sequence (pin -> partition -> async
    enqueue -> publish -> CPU work -> single event sync -> scatter -> unpin) in
    the actual coordinator code (both stock and repack). Races: can a CPU
    worker read a row the GPU owns? Can scatter overwrite CPU-written dst rows?
    Is the event sync really after ALL CPU work (barrier placement)? Error
    paths: GPU failure mid-node -> graph-fatal claimed — verify
    pins/rings/arena state on that path, and that no partial dst escapes.
 2. Ring buffers: staging/activation/result ring sizing vs worst case (n_tokens
    x topk rows); wraparound/overflow handling — fail-closed or silent
    corruption? Concurrent nodes (graph has 16 MoE layers sequentially — but
    any pipelining)?
 3. Device upload path: original-format bytes streamed from GGUF source while
    host arena holds repacked bytes — verify the device kernel actually
    consumes the original format correctly (type/stride/LCM alignment commit
    03a4378f8), and the xxh3 verification happens before publish.
 4. Admission rule: constants derived from microbench actually applied;
    below-crossover nodes provably skip GPU.
 5. Parity gate failure: verify the honest-failure analysis — reproduce cheaply
    if possible (their harness): is divergence really rounding-class (compare
    against the repack-vs-stock control), is PPL-within-1% real, any sign of
    wrong-expert/wrong-offset corruption masked as rounding (e.g. check
    max|dlogit| distribution shape, top-k overlap at divergence positions)? The
    owner intends to accept a re-baselined gate (logit-envelope + PPL) — state
    whether the evidence supports that.
 6. Post-reserve arena claim: ordering vs graph_reserve honest? fail-closed
    multi-context?
 7. Throughput methodology: 5 reps, CI — any warmup/caching asymmetry favoring
    the ON arms? M1 gates rerun claim.
 8. Default-OFF path regressions in the diff (coordinator restructure touches
    shared code).
    Verdict PASS/AMEND/REJECT + findings HIGH/MED/LOW with file:line.
    Production :8012 untouched; you may NOT stop production — CPU-only
    verification plus reading their artifacts is sufficient (GPU reruns only if
    a free GPU window exists without touching production).


 Planning remote repo inspection


 [skill] adversarial-review (ctrl+o to expand)


 Assessing read-only SSH access options


 $ pwd; ls -la; git status --short --branch 2>/dev/null || true; git remote -v
 2>/dev/null || true (timeout 20s)

 ... (65 earlier lines, ctrl+o to expand)
 ?? stacks/openclaw/data/workspace/scripts/extract_pdf_text.mjs
 ?? stacks/orianna-standalone/
 ?? stacks/sidecar-watchdog/.fuse_hidden000001b200068992
 origin   https://github.com/mgabor3141/apps.git (fetch)
 origin   https://github.com/mgabor3141/apps.git (push)

 Took 0.4s



 $ ssh -o BatchMode=yes -o ConnectTimeout=8 ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && git
 status --short --branch && git rev-parse HEAD && git log --oneline --decorate
 -5' (timeout 20s)

 ... (4 earlier lines, ctrl+o to expand)
 311e0f9cb expert-store: M2 gate harness, overlap stats, injection cleanup
 03a4378f8 expert-store: per-layer slot geometry + type-size LCM stride
 alignment
 21babd05e expert-store: repack coordinator overlap + GGUF-source device upload
 763f0cb69 expert-store: M2 store-owned mixed CPU/GPU MUL_MAT_ID dispatch

 Took 0.4s


 Exploring untracked local paths


 $ cd stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && git status
 --short --branch && git rev-parse HEAD (timeout 20s)

 ... (1 earlier lines, ctrl+o to expand)
 stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2: No such file or
 directory


 Command exited with code 1

 Took 0.0s


 Planning repository cloning via SSH


 $ rm -rf /tmp/m2-review && git clone --no-checkout
 ai@100.122.19.117:/mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expe
 rt-store-v2 /tmp/m2-review && cd /tmp/m2-review && git checkout --detach
 effcd5c83 (timeout 120s)

 ... (2 earlier lines, ctrl+o to expand)
 reading: No such file or directory
 fatal: fetch-pack: invalid index-pack output


 Command exited with code 128

 Took 9.5s


 Evaluating git archive over ssh approach


 $ rm -rf /tmp/m2-review; mkdir /tmp/m2-review; ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && git
 archive effcd5c83' | tar -x -C /tmp/m2-review; du -sh /tmp/m2-review (timeout
 120s)

 167M   /tmp/m2-review

 Took 2.9s


 Planning git diff analysis


 $ ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && git
 diff --stat 1ea66c0ec..effcd5c83 && git diff --name-only 1ea66c0ec..effcd5c83'
  (timeout 30s)

 ... (39 earlier lines, ctrl+o to expand)
 tests/CMakeLists.txt
 tests/m2-greedy-decode.cpp
 tests/test-expert-store-v2.cpp
 tools/expert-store/generate-heat.py
 tools/expert-store/m2-microbench.cu

 Took 0.1s



 read /tmp/m2-review/docs/EXPERT-STORE-V2-DESIGN.md:1-500

 ENOENT: no such file or directory, access
 '/tmp/m2-review/docs/EXPERT-STORE-V2-DESIGN.md'



 read /tmp/m2-review/docs/M2-RESULTS.md:1-500

 ENOENT: no such file or directory, access '/tmp/m2-review/docs/M2-RESULTS.md'



 read /tmp/m2-review/docs/M2-MICROBENCH.md:1-500

 ENOENT: no such file or directory, access
 '/tmp/m2-review/docs/M2-MICROBENCH.md'


 Listing potentially nested archive files


 $ find /tmp/m2-review -maxdepth 2 -type f | head -30; ls -la /tmp/m2-review |
 head

 ... (35 earlier lines, ctrl+o to expand)
 drwxr-xr-x  3 mgabor 1000   340 Aug 11 21:22 .devops
 -rw-r--r--  1 mgabor 1000   261 Aug 11 21:22 .dockerignore
 -rw-r--r--  1 mgabor 1000    97 Aug 11 21:22 .ecrc
 -rw-r--r--  1 mgabor 1000  1217 Aug 11 21:22 .editorconfig
 -rw-r--r--  1 mgabor 1000   565 Aug 11 21:22 .flake8

 Took 0.0s


 Checking gitignore status of docs directory


 $ find /tmp/m2-review -name '*M2*' -o -name '*EXPERT*'; ssh ai@100.122.19.117
 'cd /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 &&
 ls docs/*M2* docs/*EXPERT* && git status --short docs' (timeout 30s)

 ... (5 earlier lines, ctrl+o to expand)
 /tmp/m2-review/docs/M2-MICROBENCH.md
 /tmp/m2-review/docs/EXPERT-STORE-V2-DESIGN.md
 docs/EXPERT-STORE-V2-DESIGN.md
 docs/M2-MICROBENCH.md
 docs/M2-RESULTS.md

 Took 0.2s


 Investigating race condition in file reads


 read /tmp/m2-review/docs/EXPERT-STORE-V2-DESIGN.md:160-459



 read /tmp/m2-review/docs/M2-RESULTS.md:1-300



 read /tmp/m2-review/docs/M2-MICROBENCH.md:1-300



 read /tmp/m2-review/ggml/src/ggml-cpu/ggml-cpu.c:9900-10299

 Offset 9900 is beyond end of file (4859 lines total)



 read /tmp/m2-review/ggml/src/ggml-cpu/repack.cpp:1-300



 $ cd /tmp/m2-review && rg -n
 'm2_|expert_store.*dispatch|gpu_rows|overlap|FAIL_SYNC|eventSynchronize|manage
 d_begin|post.reserve|post_reserve|ring|512' ggml/src/ggml-cpu/ggml-cpu.c
 ggml/src/ggml-cpu/repack.cpp ggml/src/ggml-cuda/expert-store-v2.cu
 ggml/src/ggml-expert-store-v2.cpp src/llama-context.cpp src/llama-model.cpp |
 head -300

 ... (353 earlier lines, ctrl+o to expand)
 ggml/src/ggml-cpu/ggml-cpu.c:4591:#if defined(__AVX512VBMI__)
 ggml/src/ggml-cpu/ggml-cpu.c:4598:int ggml_cpu_has_avx512_vnni(void) {
 ggml/src/ggml-cpu/ggml-cpu.c:4599:#if defined(__AVX512VNNI__)
 ggml/src/ggml-cpu/ggml-cpu.c:4606:int ggml_cpu_has_avx512_bf16(void) {
 ggml/src/ggml-cpu/ggml-cpu.c:4607:#if defined(__AVX512BF16__)

 Took 0.0s


 Examining code regions


 read /tmp/m2-review/ggml/src/ggml-cpu/ggml-cpu.c:1980-2254



 read /tmp/m2-review/ggml/src/ggml-cpu/repack.cpp:4440-4649



 read /tmp/m2-review/ggml/src/ggml-cuda/expert-store-v2.cu:1-590



 read /tmp/m2-review/ggml/src/ggml-expert-store-v2.cpp:180-309



 read /tmp/m2-review/src/llama-context.cpp:660-824


 Tracing CPU compute loop return causing barrier deadlock

 Analyzing partial enqueue failure and device pointer leaks

 Investigating model poisoning from upload claim failure

 Inspecting upload staging batching issues

 Investigating partial allocation failures


 read /tmp/m2-review/scripts/m2/run-m2-gates.py:1-260



 read /tmp/m2-review/tests/m2-greedy-decode.cpp:1-180



 $ ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 &&
 find artifacts/m2-gates artifacts/m1-post-m2 -maxdepth 2 -type f -printf "%p
 %s\n" | head -100' (timeout 30s)

 artifacts/m2-gates/manifest.json 3355
 artifacts/m1-post-m2/logits-off.bin 8451096
 artifacts/m1-post-m2/logits-on.bin 8451096
 artifacts/m1-post-m2/lifecycle.txt 620
 artifacts/m1-post-m2/manifest.json 6130

 Took 0.1s



 $ ssh ai@100.122.19.117 'cd
 /mnt/user/apps/stacks/ai/bespin/bench/moe-cache-lab/src-expert-store-v2 && git
 diff 1ea66c0ec..effcd5c83 -- ggml/src/ggml-cpu/repack.cpp | grep -n -C3
 "src0_cur_start >=" || true' (timeout 30s)

 (no output)

 Took 0.1s


 Evaluating throughput caching asymmetry

 Investigating potential repack deadlock


 $ cd /tmp/m2-review && nl -ba ggml/src/ggml-cuda/expert-store-v2.cu | awk
 'NR>=320&&NR<=375 || NR>=510&&NR<=550'; nl -ba scripts/m2/run-m2-gates.py |
 awk 'NR>=50&&NR<=120'; nl -ba ggml/src/ggml-cpu/repack.cpp | awk
 'NR>=4570&&NR<=4620'; nl -ba ggml/src/ggml-cpu/ggml-cpu.c | awk
 'NR>=2185&&NR<=2230'

 ... (323 earlier lines, ctrl+o to expand)
   2226       if (ith == 0 && moe_cache_node) {
   2227           if (!moe_provider_managed && moe_cache_n_hits > 0) {
   2228               const bool collected = ggml_moe_cache.collect(
   2229                       moe_cache_node, moe_cache_n_hits,
   2230                       moe_cache_rows, ne0) != 0;

 Took 0.0s


 Assessing hash upload consistency

 Identifying throughput gate comparison bug

 Findings

 ### HIGH — Failed arena claims can permanently poison model placement state

 Revision: effcd5c83
 Evidence: ggml/src/ggml-cuda/expert-store-v2.cu:320-370,
 ggml/src/ggml-expert-store-v2.cpp:214-226

 Uploads are committed incrementally by flush(). On a later source read,
 allocation, upload-sync, or publish failure, es2_free_all_locked() frees the
 entire CUDA arena but does not:

 - cancel pending prepared-copy tickets;
 - roll back already-published device copies;
 - restore HOST authority.

 Published placement entries can therefore remain authoritative and verified
 while their parts[] point into freed CUDA memory. A pending bundle can also
 remain preparing=true, causing subsequent prepare_copy() attempts to fail.

 Trigger: Any mid-claim failure after at least one successful per-layer flush,
 including an actual CUDA error, GGUF read/hash failure, or later publish
 failure.

 Impact: Context creation fails closed initially, but the model object is left
 inconsistent. A second context/claim using the same model cannot reliably
 recover and may encounter dangling device placement. This contradicts the
 graph-fatal/fail-clean and fail-closed multi-context claims.

 Required amendment: Treat the entire claim as transactional. Track every
 prepared and published copy, cancel pending tickets, explicitly
 retire/rollback published device copies to HOST, and only publish placement
 after all uploads and verification succeed. Add failure injection after at
 least one successful layer flush and then create a second context on the same
 model.

 ──────────────────────────────────────────────────────────────────────────────

 ### MED — The proposed parity re-baseline is not supported by the checked-in
 gate evidence

 Evidence: scripts/m2/run-m2-gates.py:54-72; docs/M2-RESULTS.md:93-118

 The actual M2 gate records only token IDs and first divergence. It does not
 produce or retain:

 - logits at divergence positions;
 - max/quantile |Δlogit| distributions;
 - top-k overlap at divergence positions;
 - wrong-expert/wrong-offset diagnostics;
 - repack-vs-stock control logits;
 - perplexity measurements.

 Only artifacts/m2-gates/manifest.json is present for M2; the
 numerical-envelope and PPL claims are not reproducible from checked-in
 artifacts or the harness.

 Additionally, the reported PPL point estimates, 78.89 versus 79.71, differ by
 approximately 1.03%, not “within 1%.” The large overlapping error bars show
 lack of detectable degradation, but do not establish a 1% equivalence bound.

 Deterministic divergences make a timing race less likely, but deterministic
 wrong offsets or wrong expert selection are also possible. The current
 evidence does not distinguish those from rounding.

 Required amendment: Add a reproducible differential harness that dumps logits
 for:

 1. stock CPU;
 2. repack CPU;
 3. mixed GPU placement.

 Evaluate per-position max/mean/quantiles, divergence-position top-k overlap
 and margins, and enforce an equivalence-style PPL bound. Until then, accepting
 the proposed logit-envelope + PPL gate is premature.

 ──────────────────────────────────────────────────────────────────────────────

 ### LOW — Throughput gate implementation does not enforce its stated
 CI-separation rule

 Evidence: scripts/m2/run-m2-gates.py:88-97

 For coverage ≥50%, the script compares:

 ```python
   mixed_mean - mixed_ci < host_mean - host_ci
 ```

 The stated claim is CI separation, which requires the mixed lower bound to
 exceed the host upper bound, not its lower bound. The published measurements
 happen to satisfy the stronger condition, but the gate would pass materially
 overlapping intervals.

 The arms are also always run in ascending coverage order
 (scripts/m2/run-m2-gates.py:74-84), with no randomized/interleaved
 repetitions. This leaves thermal/frequency drift as an uncontrolled systematic
 effect that the within-arm CI does not capture.

 Required amendment: Compare against host['mean'] + host['ci95'] and randomize
 or interleave coverage arms.

 ──────────────────────────────────────────────────────────────────────────────

 Mechanism assessment

 - Overlap protocol: In both stock and repack coordinators, GPU-owned experts
   have their row counts zeroed before workers start. CPU workers therefore
   cannot read GPU-owned rows, and CPU/GPU destination rows are disjoint. The
   event synchronization and scatter occur after the all-worker CPU barrier:
     - stock: ggml/src/ggml-cpu/ggml-cpu.c:2208-2225
     - repack: ggml/src/ggml-cpu/repack.cpp:4603-4617
 - Failure after CPU work: Sync failure sets graph status failed, does not
   scatter GPU output, then unpins. Partial CPU dst exists internally but
   should not escape the failed graph.
 - Ring bounds: Node admission caps GPU rows at 512, and shape checks cap
   input/output widths at 4096. Depth one is consistent with per-node
   synchronization and sequential graph execution. Oversized sets repin to HOST
   or fail closed.
 - Original-format upload: recovery_read() re-reads original GGUF parts and
   verifies XXH3 before the H2D copy and publication. The CUDA kernel receives
   the original tensor type and aligned slot stride. I found no format/stride
   mismatch in the reviewed path.
 - Admission: The checked-in defaults match the microbenchmark table.
   Below-crossover dual-readable bundles are repinned to HOST; device-only
   bundles force GPU.
 - Post-reserve ordering: The arena claim occurs after PP/TG graph reservations
   in src/llama-context.cpp:710-808. Concurrent different-model claims fail
   closed. The transactional failure defect above remains.
 - Default-OFF path: I found no new default-OFF correctness regression
   attributable to this diff.
 - M1 claims: The M1 manifest is present, but I did not rerun the
   model-dependent suite.

 Verdict: AMEND

 The core overlap partition/barrier protocol appears sound, but arena-claim
 rollback is unsafe after partial publication, and the evidence does not yet
 justify replacing token parity with the proposed numerical gate.

 ### Review execution

 Read-only review of 1ea66c0ec..effcd5c83; inspected source, design/results
 documents, scripts, and available artifacts. No production process was
 touched. No GPU tests were run, and model-dependent CPU reproduction was not
 attempted because the model/build artifacts were remote and the material
 defects were established by mechanism trace.



────────────────────────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
/mnt/user/apps (main) • m2-review-anchor
↑73k ↓4.5k R176k CH90.7% $0.587 (sub) 20.7%/272k (auto)        gpt-5.6-sol • low
