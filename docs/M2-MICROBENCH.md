# M2 mixed-dispatch microbenchmark

Measured 2026-08-12 on GPU0 (RTX 3090), production stopped. `scripts/m2/run-microbench.sh` runs 2,000 samples after 20 warmups. OLMoE has 64 experts and top-8 routing. The prototype stages 2,048-float activations, launches one packed row block, transfers a compact 256-float result per row, waits once, and scatters.

|rows|source|plan p50/p99 us|H2D|kernel|D2H|event|scatter|total|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|1|pinned|0.040/0.251|4.896/5.280|6.880/7.648|2.880/3.584|1.472/1.793|0.160/0.461|16.468/19.187|
|8|pinned|0.050/0.070|13.408/13.856|6.624/7.648|3.904/4.512|1.403/1.733|0.732/1.323|26.154/28.056|
|32|pinned|0.060/0.100|42.912/43.264|6.400/7.168|7.680/8.224|1.403/1.734|3.026/3.556|61.459/63.172|
|64|pinned|0.080/0.120|82.208/82.560|6.400/7.168|12.704/13.280|1.423/1.613|5.690/6.262|108.521/109.769|

Pageable total p50: 20.445, 33.607, 77.716, 136.231 us. Admission uses pinned p50 totals and linear interpolation. Against the design anchor of 257 us per avoided CPU row, every nonempty measured node is admitted. Dual-readable rows stay on CPU when avoided CPU cost is no greater than dispatch cost; DEVICE-only and prefill force dispatch. Raw data: `artifacts/m2-microbench.csv`.
