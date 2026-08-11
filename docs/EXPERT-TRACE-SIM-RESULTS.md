# DeepSeek V4 Flash expert-routing trace simulation

## Superseded result

The earlier 29-layer analysis is **superseded**. Its nominal all-layer budget rows were optimistic because the CPU coordinator only observed layers 0-28. Do not use those numbers for a design decision.

## All-43-layer capture (2026-08-11)

An env-gated hook now reads back the materialized `ffn_moe_argsort` result on CUDA (and disables top-k fusion only while tracing), so routing is observed independent of expert-weight placement. The capture contains layers 0-42. During this first capture both the old CPU and new CUDA hooks were present; replay uses CPU records only for layers 0-2 and CUDA records for layers 3-42, removing the overlap exactly. The old CPU hook has since been removed.

Four workloads used temperature 0.6/top-p 0.95 and 1,200/1,200/800/1,200 requested completion tokens: code, narrative, agentic, and distinct code. The latter two enabled DSpark and therefore include target verify nodes. Capture ran on port 18290, context 16384, parallel 1, and `n-cpu-moe 29`. Exact line ranges and usage are in `artifacts/expert-traces/sidecar43.json`.

Production was stopped at 20:17:27 and healthy again at 21:11:10. **This was 53m43s and violated the requested <45-minute bound**, primarily because each target-model load took about 14 minutes. Production was restored, `/health` passed, and a completion smoke exercised target and draft generation (it produced valid reasoning but hit the deliberately short 12-token cap before `smoke-ok`). Swap remained zero; kernel logs showed no OOM or Xid.

## Live V1 reconciliation

`moe-cache.cu` increments `hits` or `misses` once for every valid selected expert row passed to `moe_cache_plan`, independently for gate, up, and down. Thus one routed bundle is three separately keyed probes. Non-managed nodes with `n_tokens > 8` bypass the cache before accounting; decode and DSpark verify nodes (`n_tokens <= 8`) count, while larger prefill does not. Admission demand is also per weight/expert key. Replay models these rules, `ADMIT_AFTER=64`, the live pool capacities 240/1003/184/134 slots, and the contiguous `--tensor-split 26,6,5,6` layer assignment; only layers 0-28 have cache-eligible canonical CPU weights.

The resulting immediate-fill LRU estimate is **53.5%**, still **21.7 points above** the measured 31.8%; therefore the requested five-point reconciliation was not achieved. The remaining modeled-vs-live mechanism is asynchronous admission: reaching 64 only queues a copy, bounded by `inserts_per_plan`, queue bytes/jobs, and worker completion; probes while a slot is `copying` remain misses, and replacement cannot use pinned slots. The simulator currently makes the entry resident immediately at threshold, so this residual can only bias simulated h upward. A workload-composition difference between the four-corpus replay and the original live probe can move either way. No defensible scalar latency was available to tune the async model, so fitting it to 31.8% would be circular.

## V2 policy comparison

Assumptions: all 43 layers eligible; each layer receives an even share of bundles (the V2 placement design); decode plus verify accesses (`n_tokens <= 8`); bundle size 13,369,344 B. Static-cross fits code+narrative and tests agentic+code2.

| GiB | bundles | coverage | static oracle | static cross | LRU | LRU + admit-64 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1,285 | 11.7% | 56.3% | 45.7% | 80.3% | 70.3% |
| 32 | 2,570 | 23.3% | 74.6% | 63.0% | 89.2% | 76.1% |
| 45 | 3,614 | 32.8% | **83.5%** | **72.2%** | **92.9%** | **77.9%** |
| 64 | 5,140 | 46.7% | 91.7% | 81.9% | 96.0% | 78.9% |

At 45 GiB, static-oracle per-layer h has mean 83.8%, minimum 60.3%, and maximum 90.3% (full table is in `results43.json`). The hottest 10% of experts serve 53.3% of accesses on average (layer range 29.2%-64.8%); the hottest 32.8% serve 83.8% (59.9%-90.3%). Early layers are materially flatter, explaining the spread.

## Bandwidth-model decode projections

Using `ms/token = 14.5 + 66.3*(1-h)`:

| 45-GiB policy | h | ms/token | projected tok/s |
|---|---:|---:|---:|
| static oracle | 83.5% | 25.4 | 39.4 |
| static cross | 72.2% | 32.9 | 30.4 |
| LRU | 92.9% | 19.2 | 52.1 |
| LRU + admit-64 | 77.9% | 29.2 | 34.3 |

## Recommendation

A static MVP is viable only as a conservative bring-up path: cross-workload static placement still projects about 30 tok/s and removes most CPU expert bytes. It is not the performance endpoint. Plain replay LRU beats static-cross by 20.7 points (about 52 versus 30 tok/s in the bandwidth model), while delayed admission loses much of that advantage. V2 should therefore retain the M3 migration engine and measure/optimize real asynchronous admission; do not claim the 92.9% ideal-LRU result until queue/copy delay is reproduced against the 31.8% live counter.
