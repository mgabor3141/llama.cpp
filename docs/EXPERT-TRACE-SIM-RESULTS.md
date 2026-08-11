# DeepSeek V4 Flash expert-routing trace simulation

## Capture

Captured 2026-08-11 on `bespin` with DeepSeek-V4-Flash-0731 UD-Q8_K_XL, CUDA sm86, context 16384, parallelism 1, `--n-cpu-moe 29`, no speculative decoder, temperature 0.6/top-p 0.95. Metadata reports 256 experts and **top-k 6**. Bundle size is 13,369,344 bytes (gate+up+down). Production was restored with `bespin-deepseek-prod` and moe-cache 8192 before analysis; `/health` and a completion smoke request succeeded. Swap remained zero and no OOM/Xid occurred.

The four captures contain 1,200 / 1,200 / 800 / 1,200 decode tokens (code, narrative, agentic transcript, distinct Rust code task), respectively. Actual prompt token counts were 1,058 / 706 / 660 / 874. `artifacts/expert-traces/sidecar.json` records exact line ranges and API usage. Decode records are those with `n_tokens == 1`; prefill records have `n_tokens > 1`.

**Important scope limitation:** the CPU hook sees exactly layers 0-28 because the requested launch places 29 MoE layers on CPU; layers 29-42 execute MUL_MAT_ID on CUDA. Thus this run does not provide an honest all-43-layer result. The table below uses the requested all-43 budget-to-bundle conversion but replays only observed reads, so its coverage of observed layers is larger and results are optimistic. The equal-coverage comparison below is the defensible result from this capture.

## Nominal budget sweep (29 observed layers)

| GiB | bundles | nominal coverage (43 layers) | actual observed coverage | static oracle | static cross (a+b -> c+d) | LRU | LRU admit-after-64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 642 | 5.83% | 8.65% | 42.95% | 33.01% | 57.11% | 47.78% |
| 16 | 1,285 | 11.67% | 17.31% | 60.25% | 47.65% | 72.54% | 55.84% |
| 24 | 1,927 | 17.51% | 25.96% | 72.11% | 60.33% | 82.05% | 59.28% |
| 32 | 2,570 | 23.35% | 34.62% | 80.88% | 69.27% | 88.42% | 60.41% |
| 45 | 3,614 | 32.83% | 48.68% | 90.65% | 81.28% | 94.64% | 60.57% |
| 64 | 5,140 | 46.69% | 69.23% | 97.92% | 93.03% | 98.23% | 60.57% |

At a true 32.8% of the observed 29-layer bundle population (2,435 bundles), static-oracle is 79.24%, **static-cross is 67.27%**, LRU is **87.18%**, and delayed-admission LRU is 60.29%.

## 45 GiB static-oracle layer spread

Mean 90.65%, minimum 86.59%, maximum 94.78%:

| layer | hit rate |
|---:|---:|
| 0 | 94.42% |
| 1 | 94.78% |
| 2 | 93.59% |
| 3 | 86.59% |
| 4 | 89.45% |
| 5 | 88.53% |
| 6 | 90.37% |
| 7 | 89.18% |
| 8 | 91.42% |
| 9 | 90.54% |
| 10 | 91.37% |
| 11 | 89.70% |
| 12 | 90.67% |
| 13 | 89.42% |
| 14 | 92.30% |
| 15 | 91.93% |
| 16 | 91.53% |
| 17 | 92.13% |
| 18 | 92.20% |
| 19 | 91.03% |
| 20 | 91.58% |
| 21 | 91.28% |
| 22 | 89.32% |
| 23 | 90.84% |
| 24 | 89.82% |
| 25 | 89.05% |
| 26 | 89.23% |
| 27 | 89.02% |
| 28 | 87.53% |
## Frequency skew

Across observed layers, the hottest 10% (26/256 experts per layer) serve 46.21% of reads on average (layer range 23.13%-59.02%). The hottest 32.8% (84/256) serve 78.98% on average (52.05%-87.63%).

## Sanity check and verdict

The requested live-probe sanity check does **not** pass: bundle-granularity global LRU at nominal 16 GiB is 72.54%, not approximately 32%. This is not a small discrepancy. Likely contributors are (1) only 29 layers being represented while capacity was computed for 43, and (2) the live cache counting/admission unit differing from this bundle-level replay. Even prorating to equal coverage does not reconcile it, so no all-layer number should be used for a build commitment without a CUDA-side routing capture or a run that routes all 43 layers through a safe coordinator.

**Verdict:** on the valid equal-coverage 29-layer subset, realistic static-cross reaches **67.27% at 32.8% coverage and loses to LRU by 19.90 percentage points** (rather than beating it). The nominal 45 GiB row gives 81.28% versus 94.64%, but that row has 48.68% coverage of the observed population and is not the requested all-43 result. These data do not support static frequency placement over LRU, and the failed live sanity check blocks a stronger conclusion.

No DSpark drafter was used. This avoids speculative decode ambiguity; accepted target tokens should have unchanged target routing, but a drafter can alter batching/timing and therefore performance measurements. Trace throughput was about 7.3-7.6 generated tokens/s with no visible stalls; there was no directly comparable no-trace/non-draft baseline in the bounded window, so trace overhead cannot be quantified precisely.
