# DeepSeek V4 Flash dynamic-exclusive experiment (2026-08-11)

## Scope

This stage manages only the routed MXFP4 gate/up/down tensors in the 30 layers
selected by `--n-cpu-moe 30`. The other 13 routed layers remain ordinary static
GPU weights. Shared experts, non-routed tensors, DSpark, loader streaming, and
all-expert ownership are not enabled.

The review amendments are:

- `4a85561ad` — preserve active target routing across an unrelated model
  unregister, add causal worker/planner fairness coverage, independently compare
  every restored MXFP4 part byte, apply explicit THP opt-out to cache-off, and
  correct the provider's 512 MiB transaction contract.
- `38880e3f8` — warm both real-model arms through identical full-shape inference
  before measurement and retain process I/O, faults, maps, FDs, commands,
  environments, mapped runtime hashes, and quality/long-context gates.
- `58ec27f8d`, `e40156098` — require a clean rebuild from committed source and
  match the build's configured abbreviated revision width.

The exact real-model rerun used committed revision
`e401560980da75281e6af2b5b35bc4f7844e9379`. The clean-built server reported
`version: 43 (e40156098)`. No uncommitted patch was present.

## Focused CUDA evidence

`test-moe-cache` passed at the tested revision before the real-model arms. In
addition to the existing failure-injection and multi-wave matrix, the amended
binary reported:

- `cache-dynamic-unrelated-unregister-isolation: OK` — target T retained its
  same-layer/tensor route after unrelated U unregister while T's deliberately
  decommitted page remained nonresident and device-authoritative;
- `cache-dynamic-worker-planner-fairness: OK` — lock owner, waiting planner, and
  queue-draining worker followed the intended order;
- `cache-mxfp4-exclusive-full-byte-restore: OK` — all three independently
  retained MXFP4 byte arrays exactly matched after decommit and restore.

Removing the production dispatch-waiter yield made the fairness test fail.
Restoring unconditional assignment clearing made the unrelated-unregister test
fail. The final exact-revision test log is
`qualification-e40156098-review/unit-test-moe-cache.log`.

## Exact retained artifact

The retained directory is
`artifacts/deepseek-v4/qualification-e40156098-review/`. Its 85-file
`MANIFEST.sha256` has SHA256
`c699d4b3da01ddf0dccbf5e8362483cf0c319d90cb017a1f08e25620967de6a4`.
It includes the complete clean build log, source commit/archive checksum, server
and perplexity versions and hashes, hashes of all five model shards, link-time
libraries, actual mapped executable/runtime-library hashes from the completed
control, full commands/environments, GPU/CPU/OS topology, and before/after proc
and path evidence. A concise tracked copy is
`docs/backend/DEEPSEEK-V4-DYNAMIC-MANIFEST.txt`.

Both 8K commands used identical four-GPU placement, `--n-cpu-moe 30`, context
8192, batch/ubatch 4096, parallel 1, no-mmap loading, and the same explicit
remaining-layer overrides. The dynamic arm differed only by the fixed
1024 MiB/device cache and dynamic-exclusive opt-in. Both environments set a
4096 MiB/device reserve and `GGML_CUDA_MOE_EXCLUSIVE_THP_DISABLE=1`.
`/proc/<pid>/status` recorded `THP_enabled: 0` at readiness in both arms.
AnonHugePages was recorded continuously: 109,051,904 bytes in control and
104,857,600 bytes in dynamic, with no control-arm growth across the measured
interval. These pre-existing process huge pages mean the harness's strict
zero-AnonHugePages gate is not satisfied; they are not hidden.

## Cache-off 8K control

The cache-off process reached readiness and then completed the identical
8,033-token, one-token full-graph warmup. First use was reported separately:
9,265,152 read bytes and 11 major faults. After that warmup, the measured
8,033-token deterministic prompt, 16-token completion, and four fixed logit
probes produced exactly:

- measured process read bytes: **0**;
- measured major faults: **0**;
- peak swap: **0**;
- peak/steady RSS: **104,949,354,496 bytes**;
- process THP opt-out: **enabled** (`THP_enabled: 0`).

The retained result includes completion token IDs/probabilities plus exact
before/after `/proc/io`, stat faults, maps, smaps rollup, status, mountinfo,
open-FD targets/positions, process executable path, and diskstats. Thus first-use
traffic is no longer mislabeled as measured inference traffic.

## Dynamic 8K boundary

The dynamic process reached readiness with zero swap, created four 79-bundle
pools (1,056,178,176 bytes/device), and began the identical 8,033-token warmup.
It completed the first 3,937-token graph segment but did not return the warmup
HTTP response within the explicit 3,600-second inference deadline. This is the
same honest large-prefill progress boundary, not an OOM or authority failure.
The cgroup peaked at 117.2 GiB; the process itself peaked at 104,772,247,552
bytes. Independent workers overlapped (`worker-peak=3`).

Cancellation and shutdown still completed checksummed restoration. Final
per-device promotion/exchange counts were 371/292, 330/251, 343/264, and
344/265. Every device reported zero failures, and every teardown restored all
79 attempted bundles with zero device-authoritative bundles remaining. Because
the warmup never returned, no post-warmup dynamic measurement baseline exists
and no dynamic I/O/fault or quality pass is claimed.

## Honest outcome and stop boundary

The implementation/focused tests pass and the cache-off measured I/O/fault/swap
criteria pass after an explicitly separated full-shape warmup. The required 8K
pair does **not** pass: the dynamic arm exceeded the one-hour warmup deadline,
and the strict zero-AnonHugePages gate also observes about 100 MiB in both
processes despite successful process THP opt-out. There was no authority,
checksum, restore, swap, provider, CUDA-pool, cgroup-OOM, or global-OOM defect.

Because both 8K arms did not pass, canonical perplexity/logit comparison was not
run and the conditional 262,144-context startup, 10K prefill, and 250K prefill
were not run. Ubatch therefore remained 4096; DSpark remained disabled. The
failure boundary is dynamic full-shape warmup completion, after one successful
3,937-token segment and before a measured dynamic baseline.
