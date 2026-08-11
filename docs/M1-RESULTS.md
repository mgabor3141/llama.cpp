# Expert Store V2 M1 final results after rereview

This qualification supersedes the r4 results. The AMEND review is committed as `docs/reviews/m1-rereview.md` (`9a8c4caaf`). Fixture SHA-256: `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`. Production was observed only and remained running.

## Rereview findings

| Finding | Resolution | Result |
|---|---|---|
| Stock CPU MUL_MAT_ID read plan | The stock kernel now allocates pin, role and validity workspace by `n_as`, not `MOE_CACHE_MAX_TOPK`. Thread 0 builds the plan only after final row grouping. A store tensor cannot use `src0->data`; every active expert must have an authoritative pinned location. Partial-plan failure releases every acquired pin after a worker barrier, and successful reads retain pins until all workers cross the release barrier. | **PASS** |
| Stock-kernel test gap | `scripts/m1/run-stock-kernel-gate.sh` configures `GGML_CPU_REPACK=OFF`. Protecting every expert in layer 15 fails with `expert-store: stock read plan pin failed for expert 0`. A separate run publishes copied layer-15 locations as DEVICE, demotes their canonical host ranges, and produces bitwise-identical logits. Stock ASAN also passes. | **PASS** |
| Load-time evidence | Estimator and acceptance rule were committed in `57ed03914` before the measured run: 20 warmed alternating pairs, 10% trimmed mean of paired regressions, winsorized one-sided 95% t upper bound; PASS requires point <=10% and upper bound <=15%. Final point estimate is **-20.11%**, upper bound **-19.63%**. | **PASS** |
| Arena allocation failure | `expert_arena` ownership remains in a `unique_ptr` through backend-buffer descriptor creation. Counters are incremented only after the backend descriptor durably owns the arena. Exceptions and null returns unmap and leave every ledger class unchanged. An injected descriptor-stage failure test compares the complete report before/after. | **PASS** |
| Constructor failure registration | Constructor-local RAII removes the model registration unless construction completes. The lifecycle test injects a throw immediately after `model_begin` and observes `constructor_failure_active_models=0` before two normal cycles. | **PASS** |

## Load-time investigation and final numbers

The r4 33–44% pairs were not page-cache misses in the model fixture. During investigation, a stale three-hour M1 `llama-cli` process retained 4,675,532 KiB on this no-swap host while `kswapd0`/compaction were active alongside production. Removing that abandoned benchmark and running idle diagnostics eliminated the extreme bidirectional outliers. With the old implementation under otherwise idle conditions, ON was still consistently about 18–21% slower: major faults were normally zero and model disk `read_bytes` was zero, identifying the mandatory second 3.72-GiB hash traversal—not storage I/O—as the remaining intrinsic cost.

The loader was then changed rather than weakening the statistic. A transient read-only source mapping is established from the model-owned duplicate FD. Eight workers hash complete gate/up/down bundles while normal tensor loading proceeds. Store tensor repack reads the same mapped source bytes, removing the staging copy and duplicate source traversal. Each tensor range is dropped with `MADV_DONTNEED` only after its hash role and repack read complete; all mappings are gone before readiness. Recovery continues to use the retained O_RDONLY FD and independently verifies XXH3.

Controlled-run preconditions: load1 1.19 on 32 CPUs, memory PSI 0.00, approximately 23 GiB available, production approximately 1.1% CPU. All 20 paired regressions were between -23.30% and -17.71%; there are no residual 33–44% outliers.

| Statistic | Value |
|---|---:|
| OFF arithmetic mean | 1,539.431 ms |
| ON arithmetic mean | 1,227.975 ms |
| Predeclared 10% trimmed paired mean | **-20.108%** |
| One-sided 95% upper confidence bound | **-19.626%** |
| Acceptance | point <=10%, upper <=15% — **PASS** |

## Final gate table

| Gate | Result | Evidence |
|---|---|---|
| Stock and repack generation-qualified reads | **PASS** | Stock protected-hole/device-copy gate; main selected-hole gate; exact-copy release barriers. |
| >64-expert workspace safety | **PASS** | All stock pin arrays are `n_as` workspace allocations and workspace sizing includes each dynamic array; no expert-indexed pin storage remains capped at 64. |
| Full-logit parity | **PASS** | OFF/ON each 8,451,096 bytes, identical SHA-256 `4fbe0bcc3e4decddd9967d5c1dccd4f32925f6a29766bf3ce21d9a2600118e1b`. Stock canonical/device copies also match SHA-256 `d06f1cc5ddf53ef2cce41c4a27672795ec1fb779efc5019773725a42ea8f6d4c`. |
| Load time | **PASS** | Point -20.108%; one-sided 95% upper -19.626%. |
| Peak RSS | **PASS** | ON 4,927,604 KiB <= OFF 4,932,096 KiB. |
| Source ranges/roles/identity | **PASS** | All 1,024 bundles re-read from retained FD and verified; async synthetic range/recovery and fixture tamper tests pass. Capture mappings are removed before readiness. |
| Arena failure/ledger | **PASS** | Injected allocation failure leaves ownership and all counters unchanged. |
| Constructor failure/lifecycle | **PASS** | No stale model after injected throw; two-cycle drift 516 KiB; all persistent store ledger classes return to zero. |
| Audit | **PASS** | 256-token padding audit; selected in-range repack hole; all-layer-expert stock hole. |
| Concurrency/publication | **PASS** | Existing four-reader/200-publication stress remains green. |
| V1/V2 exclusion and default-off | **PASS** | Public load rejects both modes; default paths unchanged. |
| Release tests | **PASS** | Expert Store V2 and existing MoE store suites pass. |
| ASAN | **PASS** | Main CPU Debug ASAN suites and stock non-repack graph gate pass with leak detection and `halt_on_error=1`. |
| Perplexity | **PASS** | `PPL = 1.0092 +/- 0.00497`. |

Reproducers:

```sh
scripts/m1/run-m1-gates.py --model <fixture> --output artifacts/m1-r5-final
scripts/m1/run-stock-kernel-gate.sh <fixture> build-m1-stock artifacts/m1-r5-stock
scripts/m1/run-unit-asan.sh build-m1-asan-r5
```

Committed evidence is under `artifacts/m1-r5-final/` and `artifacts/m1-r5-stock/`. Generated logit binaries are omitted; the committed runners regenerate and byte-compare them.
