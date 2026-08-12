#!/usr/bin/env python3
# Expert Store V2 M2 gates: parity (token-identical greedy, design r3 §7.4
# G-PARITY M2 definition), decode throughput vs static coverage, failure
# injection, admission wiring. Requires one CUDA device and an idle host.
import argparse, json, math, os, re, statistics, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--build', default='build-m1')
ap.add_argument('--heat', default='artifacts/m2/heat-olmoe.txt')
ap.add_argument('--output', default='artifacts/m2-gates')
ap.add_argument('--tokens', type=int, default=512)
ap.add_argument('--reps', type=int, default=5)
a = ap.parse_args()

root = Path(__file__).resolve().parents[2]
build = (root/a.build).resolve()
out = (root/a.output).resolve(); out.mkdir(parents=True, exist_ok=True)
heat = (root/a.heat).resolve()
harness = build/'bin/m2-greedy-decode'

prompts = ['Explain Rayleigh scattering and why sunsets are red.',
           'Prove carefully that the sum of two even integers is even.',
           'Diagnose a slow Linux server using CPU, memory, storage, and network evidence.']
coverages = [0, 25, 50, 75]

load1 = float(Path('/proc/loadavg').read_text().split()[0])
if load1/(os.cpu_count() or 1) > .25:
    raise SystemExit(f'REFUSE: host not idle: load1={load1}')

def env_for(cov):
    e = os.environ.copy()
    e.pop('LLAMA_EXPERT_STORE_TRACE', None)
    e.update(LLAMA_EXPERT_STORE='1', LLAMA_EXPERT_STORE_M2='1',
             LLAMA_EXPERT_STORE_COVERAGE=str(cov), LLAMA_EXPERT_STORE_HEAT=str(heat),
             CUDA_VISIBLE_DEVICES='0', M2_THREADS='16')
    return e

def run_decode(cov, n_tokens, prompt):
    p = subprocess.run(['taskset', '-c', '0-15', str(harness), a.model, str(n_tokens), prompt],
                       env=env_for(cov), capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f'FAIL: decode rc={p.returncode} cov={cov}\n{p.stderr[-2000:]}')
    toks = [l for l in p.stdout.split() if l.strip()]
    m = re.search(r'M2_TIMING .*decode_tps=([0-9.]+)', p.stderr)
    claim = re.search(r'M2 claim: .*slots=(\d+)', p.stderr)
    stats = re.search(r'M2 stats: nodes=(\d+) gpu_rows=(\d+)', p.stderr)
    return toks, float(m.group(1)), (int(claim.group(1)) if claim else 0), \
           (dict(nodes=int(stats.group(1)), gpu_rows=int(stats.group(2))) if stats else {})

manifest = {'model': a.model, 'tokens': a.tokens, 'reps': a.reps, 'prompts': prompts}

# --- Gate (a): token-identical greedy parity, 512 tokens x 3 prompts, mixed placement.
parity = {}
base_tokens = {}
for pi, prompt in enumerate(prompts):
    toks, _, _, _ = run_decode(0, a.tokens, prompt)
    base_tokens[pi] = toks
for cov in coverages[1:]:
    ok = True
    detail = {}
    for pi, prompt in enumerate(prompts):
        toks, _, slots, stats = run_decode(cov, a.tokens, prompt)
        first_div = next((i for i, (x, y) in enumerate(zip(base_tokens[pi], toks)) if x != y),
                         None if len(toks) == len(base_tokens[pi]) else min(len(toks), len(base_tokens[pi])))
        detail[pi] = {'identical': first_div is None, 'first_divergence': first_div,
                      'slots': slots, **stats}
        ok = ok and first_div is None
    parity[cov] = {'pass': ok, 'prompts': detail}
    print(f'parity cov={cov}: {"PASS" if ok else "FAIL"} {detail}')
manifest['parity'] = parity

# --- Gate (b): decode throughput vs coverage (mean ± 95% CI over reps, 1 warmup).
throughput = {}
for cov in coverages:
    run_decode(cov, 64, prompts[0])  # warmup (page cache, driver)
    tps = []
    for r in range(a.reps):
        _, t, slots, stats = run_decode(cov, 256, prompts[0])
        tps.append(t)
    mean = statistics.mean(tps)
    ci = 2.776 * statistics.stdev(tps)/math.sqrt(len(tps)) if len(tps) > 1 else 0.0
    throughput[cov] = {'tps': tps, 'mean': mean, 'ci95': ci, 'slots': slots, **stats}
    print(f'throughput cov={cov}: {mean:.2f} ± {ci:.2f} t/s {stats}')
manifest['throughput'] = throughput

host = throughput[0]
tp_pass = True
prev = None
for cov in coverages:
    t = throughput[cov]
    if prev is not None and t['mean'] + t['ci95'] < prev['mean'] - prev['ci95']:
        tp_pass = False  # decreasing beyond CI overlap
    if cov >= 50 and t['mean'] - t['ci95'] < host['mean'] - host['ci95']:
        tp_pass = False
    prev = t
manifest['throughput_pass'] = tp_pass
print(f'throughput gate: {"PASS" if tp_pass else "FAIL"}')

# --- Gate (d) system-level: overlap failure injection is graph-fatal, clean teardown.
inject = {}
for name, envk in [('sync', 'LLAMA_EXPERT_STORE_TEST_FAIL_SYNC'),
                   ('enqueue', 'LLAMA_EXPERT_STORE_TEST_FAIL_ENQUEUE')]:
    e = env_for(25); e[envk] = '1'
    p = subprocess.run([str(harness), a.model, '4', 'x'], env=e, capture_output=True, text=True)
    fatal = p.returncode != 0
    released = 'M2 arena released' in p.stderr
    no_tokens = len(p.stdout.split()) == 0
    inject[name] = {'graph_fatal': fatal, 'clean_release': released, 'no_tokens': no_tokens}
    if not (fatal and released and no_tokens):
        raise SystemExit(f'FAIL: injection {name}: {inject[name]}\n{p.stderr[-1500:]}')
    print(f'inject {name}: PASS {inject[name]}')
e = env_for(25); e['LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL'] = '1'
p = subprocess.run([str(harness), a.model, '4', 'x'], env=e, capture_output=True, text=True)
if p.returncode == 0 or 'post-reserve claim failure' not in p.stderr:
    raise SystemExit('FAIL: claim-ordering fail-closed')
inject['claim'] = {'fail_closed': True}
print('inject claim: PASS')
manifest['inject'] = inject

manifest['result'] = 'PASS' if (all(v['pass'] for v in parity.values()) and tp_pass) else 'FAIL'
json.dump(manifest, open(out/'manifest.json', 'w'), indent=2)
print(json.dumps({k: manifest[k] for k in ('throughput_pass', 'result')}))
print('M2 gates:', manifest['result'])
