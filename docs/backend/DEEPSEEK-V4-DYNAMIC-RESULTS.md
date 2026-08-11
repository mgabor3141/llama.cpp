# DeepSeek V4 Flash dynamic-exclusive experiment (2026-08-11)

## Scope and revisions

This stage manages only the routed MXFP4 gate/up/down tensors in the 30 layers
selected by `--n-cpu-moe 30`. The other 13 routed layers remain ordinary static
GPU weights. Shared experts, non-routed tensors, DSpark, loader streaming, and
all-expert ownership are not enabled.

Implementation stack, based on reviewed `1e85ed5f0`:

- `27e5e3f34` — DeepSeek inventory/release and per-device dynamic authority.
- `d7b2996ad` — multi-device/MXFP4 tests and target harness.
- `71f2d7e9b` — process-scoped THP opt-out for the near-capacity host load.
- `f79e0fbb9` — per-device waiter fairness after the first 8K attempt exposed
  fill-worker starvation behind an unfair dispatch mutex.
- `c24c03c6f` — final tested source and explicit input-embedding placement.

Raw logs, commands, patches, JSON, cgroup output, and checksums are retained in
`artifacts/deepseek-v4/`; `MANIFEST.sha256` covers 86 files. DSpark variables
were not enabled in any run.

## Automated CUDA tests

`build-exclusive-store-cuda/bin/test-moe-cache` passed at `f79e0fbb9` (the only
later changes are qualification/common setup). The retained log is
`artifacts/deepseek-v4/unit-f79e0fbb9.log`. This includes:

- MXFP4 shared-pool numerical coverage;
- 512 MiB transactional multi-wave boundaries;
- model-free two-device authority/spec isolation;
- thousands of bundle exchanges;
- failure injection for H2D, D2H, commit, each release role, slab/tracker
  allocation, later-wave publication, teardown fail-stop, invalidation, and
  model lifetime;
- exact restored-weight comparisons and zero remaining teardown authority.

## Successful four-device target probe

`artifacts/deepseek-v4/startup-8k-dio-working/` is a reproducible intermediate
probe: base `27e5e3f34` plus the retained 193-line patch (the patch became the
next reviewed stages), binary build string `b30-27e5e3f34`. Placement was 30
managed host layers, the remaining expert layers explicitly round-robined over
four RTX 3090s, context 8192, ubatch 4096, parallel 1, and 1024 MiB cache/device.
It loaded under `MemoryMax=124G`, `MemorySwapMax=0`, ran a 15-token prompt, and
shut down cleanly.

Exact per-device results were:

| CUDA | assigned bundles | bundle capacity | capacity bytes | exchanges | released bytes | teardown restored/attempted |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2048 | 79 | 1,056,178,176 | 106 | 1,055,207,424 | 79/79 |
| 1 | 2048 | 79 | 1,056,178,176 | 107 | 1,055,207,424 | 79/79 |
| 2 | 1792 | 79 | 1,056,178,176 | 82 | 1,055,207,424 | 79/79 |
| 3 | 1792 | 79 | 1,056,178,176 | 96 | 1,055,207,424 | 79/79 |

All devices reported zero exchange/restore failures and zero post-teardown
device authority. Worker peak was 2, proving simultaneous independent device
exchanges. The process restored and checksum-verified all 316 resident bundles.
This probe is not the required 8K quality qualification and is not represented
as one.

## 8K qualification boundary

The cache-off arm at `f0af0a781` completed a deterministic 8,053-token prompt
and 16-token greedy decode. It retained token IDs and logits in
`qualification-f0af0a781/cache-off/result.json`, but already violated the strict
post-readiness I/O gate: 79,945,728 read bytes and 78 major faults (swap was
zero). Peak/steady RSS were 105,854,287,872 / 105,843,818,496 bytes.

The matching dynamic arm created all four 79-bundle pools and completed the
first 3,957-token ubatch without an authority error. It then exceeded the
original 1,800-second HTTP deadline while an unfair worker mutex repeatedly
ran queued exchanges ahead of the next managed node. The harness cancelled the
request; no successful checksummed teardown result was claimed. This mechanism
was amended in `f79e0fbb9` and all CUDA tests passed, but subsequent identical
cache-off startup attempts hit the host's reproducible global-OOM boundary
while loading the 97,920 MiB managed tensor allocation:

- `qualification-f79e0fbb9`: global OOM during cache-off load, 101.7 GiB cgroup peak.
- `qualification-64a133302`: global OOM during cache-off load, 120.6 GiB peak.
- `qualification-c24c03c6f`: input embedding moved to CUDA1, leaving CPU model
  bytes exactly 97,920 MiB (the 30 routed layers); global OOM still occurred at
  120.6 GiB cgroup peak.

Kernel logs classify these as `CONSTRAINT_NONE` global OOM, not provider or CUDA
pool OOM. No swap was configured. Lowering `--n-cpu-moe` would violate this
stage's explicit 30-layer placement, and lowering ubatch is disallowed, so the
qualification stops here.

## Honest outcome

The implementation and focused lifetime/authority tests pass, and the small
real target probe proves four-device MXFP4 release, exchange, independent worker
overlap, and checksummed restoration. The required real 8K cache-off/dynamic
pair did **not** pass the strict qualification gate. Therefore there is no
canonical perplexity/logit-tolerance or greedy-divergence claim for a passing
pair, and the 262,144-context startup, 10K prefill, and 250K prefill were not
run. DSpark remains disabled.
