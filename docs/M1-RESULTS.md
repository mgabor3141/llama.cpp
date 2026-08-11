# Expert Store V2 M1 results

Date: 2026-08-11. Baseline: `591165d11`. Fixture SHA-256 was verified as
`8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`.
The root filesystem had 14 GiB free before building, so no old review build
directories were deleted. Production was not stopped or reconfigured; CUDA
qualification was avoided because all four devices were nearly full.

## Delivered

* Explicit `LLAMA_EXPERT_STORE=1` OLMoE-only loader selection; default path is
  unchanged and V1 exclusive flags fail closed when combined with V2.
* Store-owned anonymous sparse-VA host buffer, stable natural offsets,
  `MADV_NOHUGEPAGE`, page residency inventory, and loud-fail generic callbacks.
* O_RDONLY stable-FD source primitive with file identity and XXH3 first-read
  content hashing.
* Registration fence after complete routed inventory registration and before
  context/graph construction.
* Deterministic arena, synthetic `PROT_NONE` hole, callback-abort, source
  replacement, and registration tests. Existing V1 inventory and lifecycle
  tests remain green.

## Gates

| Gate | Result | Evidence / measurement |
|---|---|---|
| Build | PASS | CUDA Release build: `test-expert-store-v2`, `test-moe-expert-store`, `llama-cli`, and `llama-perplexity`. |
| Unit tests | PASS | Both expert-store binaries pass; synthetic hole emits the expected fatal diagnostic/SIGABRT. |
| Default-off behavior | PASS | Opt-in is environment gated; non-expert buft selection is untouched. |
| Greedy parity | **INCOMPLETE** | Three distinct prompts produced byte-identical text ON/OFF with `-n 256`, greedy, `--load-mode none`; some stopped at EOS and the harness did not capture token IDs, so this is not accepted as the requested exact 256 token-ID proof. |
| RSS ledger / leak | **INCOMPLETE** | Peak sampled RSS: OFF 5,364,024 KiB; ON 5,370,460 KiB (+6,436 KiB, +0.12%). Five load/free processes per arm completed. A same-process two-cycle teardown ledger and `/proc/self/smaps` class enumeration are not implemented. |
| Load time <= 10% | PASS | Five warm runs, OFF mean 4.544 s, ON mean 3.673 s (-19.2%). This measures load+startup with `-n 0`; same command/build and `--load-mode none`. |
| Perplexity unchanged | PASS (smoke) | CPU-only (`CUDA_VISIBLE_DEVICES=`), ON: `Final estimate: PPL = 1.0092 +/- 0.00506`, one 128-token chunk. |
| No post-read under load-mode none | INCOMPLETE | Runs use `--load-mode none`; V1-style syscall monitoring was not captured. |
| PROT_NONE audit | INCOMPLETE | Synthetic callback audit passes. No whole-model configurable-page audit was completed. |
| Recovery / source | INCOMPLETE | Stable-FD and hash primitive is tested, but model ownership, per-bundle index/hash inventory, and recovery publication are not wired. |

Raw local qualification data is intentionally not committed (`m1-runs/`).

## Design deviations and open review issues

1. The M1 placement table still uses the V1 metadata state machine. The r3
   per-copy `copy_id`/generation pin redesign and canonical promote/demote
   drain schedule are not implemented. This is the largest blocker.
2. Generic loader streaming writes directly into the store arena, but the
   model does not yet own `llama_expert_gguf_source`; per-bundle offsets and
   first-read XXH3 values are not persisted for recovery.
3. Residency is page-granular and correctly fail-closed, but allocation-class
   logging, descriptor-page accounting, boundary-page ledger, and smaps audit
   are missing.
4. Registration tracking is process-global and therefore suitable only for
   the M1 single-model fixture. It must become model/store scoped before
   multi-model or multi-context use.
5. The requested end-to-end audit, strict token-ID harness, same-process
   double load/free test, and syscall monitor remain acceptance blockers.

Accordingly this report does **not** claim M1 acceptance. It records the
implemented seam and reproducible partial results for review.
