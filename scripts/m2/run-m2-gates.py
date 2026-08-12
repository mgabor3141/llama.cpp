#!/usr/bin/env python3
# Expert Store V2 M2 gates (post-review r2):
#  (a) owner-approved re-baselined parity gate (see docs/M2-RESULTS.md,
#      deviation from the design-doc token-identity definition):
#      (i)  mixed-GPU |dlogit| divergence distribution within 2x the
#           repack-vs-stock CPU control envelope,
#      (ii) top-1 agreement at all probed positions, or documented
#           rounding-class exceptions (baseline top1-top2 margin within the
#           2x control envelope),
#      (iii) paired-NLL perplexity equivalence: 95% CI of the PPL ratio
#           within [1/1.02, 1.02] (stated bound: 2%).
#      Evidence: full-logits differential dumps for stock CPU / repack CPU /
#      mixed GPU arms via the teacher-forced replay harness.
#  (b) decode throughput vs coverage, interleaved randomized arms; >=50%
#      coverage must beat the host-only UPPER CI bound.
#  (c/d) failure injections: enqueue/sync graph-fatal, claim-ordering
#      fail-closed, and transactional mid-claim/publish-phase recovery
#      (second context on the same model after an injected claim failure).
# Requires numpy and one idle CUDA device.
import argparse, json, math, os, random, re, statistics, subprocess, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--build', default='build-m1')
ap.add_argument('--stock-build', default='build-m1-stock')
ap.add_argument('--heat', default='artifacts/m2/heat-olmoe.txt')
ap.add_argument('--output', default='artifacts/m2-gates')
ap.add_argument('--tokens', type=int, default=512)
ap.add_argument('--reps', type=int, default=5)
a = ap.parse_args()

root = Path(__file__).resolve().parents[2]
build = (root/a.build).resolve()
stock_build = (root/a.stock_build).resolve()
out = (root/a.output).resolve(); out.mkdir(parents=True, exist_ok=True)
heat = (root/a.heat).resolve()

# Calibration prompts define the CPU-kernel control envelope (stock-vs-
# repack); the parity gate is evaluated on the disjoint held-out prompts, so
# the gate never self-calibrates on its own data.
prompts_cal = ['Explain Rayleigh scattering and why sunsets are red.',
               'Prove carefully that the sum of two even integers is even.',
               'Diagnose a slow Linux server using CPU, memory, storage, and network evidence.']
prompts_gate = ['Summarize the causes and consequences of the 1929 stock market crash.',
                'Write a short story about a lighthouse keeper who discovers a message in a bottle.',
                'Explain how public key cryptography enables secure communication over untrusted networks.']
prompts = prompts_cal  # throughput uses the first calibration prompt as before
coverages = [0, 25, 50, 75]

load1 = float(Path('/proc/loadavg').read_text().split()[0])
if load1/(os.cpu_count() or 1) > .25:
    raise SystemExit(f'REFUSE: host not idle: load1={load1}')

def env_for(cov, extra=None):
    e = os.environ.copy()
    e.pop('LLAMA_EXPERT_STORE_TRACE', None)
    e.update(LLAMA_EXPERT_STORE='1', LLAMA_EXPERT_STORE_M2='1',
             LLAMA_EXPERT_STORE_COVERAGE=str(cov), LLAMA_EXPERT_STORE_HEAT=str(heat),
             CUDA_VISIBLE_DEVICES='0', M2_THREADS='16')
    if extra:
        e.update(extra)
    return e

def run_decode(cov, n_tokens, prompt, harness=None, extra=None, check=True):
    p = subprocess.run(['taskset', '-c', '0-15', str(harness or (build/'bin/m2-greedy-decode')),
                        a.model, str(n_tokens), prompt],
                       env=env_for(cov, extra), capture_output=True, text=True)
    if check and p.returncode:
        raise SystemExit(f'FAIL: decode rc={p.returncode} cov={cov}\n{p.stderr[-2000:]}')
    toks = [int(l) for l in p.stdout.split() if l.strip()]
    m = re.search(r'M2_TIMING .*decode_tps=([0-9.]+)', p.stderr)
    stats = re.search(r'M2 stats: nodes=(\d+) gpu_rows=(\d+)', p.stderr)
    return p, toks, (float(m.group(1)) if m else 0.0), \
           (dict(nodes=int(stats.group(1)), gpu_rows=int(stats.group(2))) if stats else {})

def load_logits(path):
    with open(path, 'rb') as f:
        n, nv = np.fromfile(f, dtype=np.uint32, count=2)
        x = np.fromfile(f, dtype=np.float32, count=int(n)*int(nv)).reshape(int(n), int(nv))
    return x

def nll(logits, tokens):
    # NLL of the forced next token at each position
    logits = logits.astype(np.float64)
    mx = logits.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(logits - mx).sum(axis=1))
    return lse - logits[np.arange(len(tokens)), tokens]

manifest = {'model': a.model, 'tokens': a.tokens, 'reps': a.reps,
            'prompts_calibration': prompts_cal, 'prompts_gate': prompts_gate}

# ---------------- (a) differential parity ----------------
TOPK = 8
evidence = out/'evidence'; evidence.mkdir(exist_ok=True)

def new_arm_stats():
    return {'pos_max': [], 'elem_sum': 0.0, 'elem_n': 0, 'top1_disagree': [],
            'dnll': [], 'topk_overlap_at_div': [], 'margins_at_div': []}

def run_parity_set(set_name, prompt_set, arms, per_arm):
    for pi, prompt in enumerate(prompt_set):
        tok_f = evidence/f'{set_name}-base-tokens-{pi}.txt'
        base_lg = out/f'logits-base-{set_name}-{pi}.bin'
        p, toks, _, _ = run_decode(0, a.tokens, prompt, extra={'M2_LOGITS': str(base_lg)})
        tok_f.write_text('\n'.join(map(str, toks)))
        base = load_logits(base_lg)
        btok = np.array(toks[:len(base)])
        base_nll = nll(base, btok)
        b_top1 = base.argmax(axis=1)
        b_sorted = np.sort(base, axis=1)
        b_margin = b_sorted[:, -1] - b_sorted[:, -2]
        b_topk = np.argsort(base, axis=1)[:, -TOPK:]
        for name, (harness, cov) in arms.items():
            lg = out/f'logits-{name}-{set_name}-{pi}.bin'
            run_decode(cov, a.tokens, prompt, harness=harness,
                       extra={'M2_LOGITS': str(lg), 'M2_REPLAY': str(tok_f)})
            arm = load_logits(lg)
            n = min(len(base), len(arm))
            d = np.abs(arm[:n] - base[:n])
            pos_max = d.max(axis=1)
            a_top1 = arm[:n].argmax(axis=1)
            arm_nll = nll(arm[:n], btok[:n])
            div = np.nonzero(a_top1 != b_top1[:n])[0]
            overlaps = np.array([len(set(np.argsort(arm[i])[-TOPK:].tolist()) &
                                     set(b_topk[i].tolist())) for i in div], dtype=np.int32)
            # immutable per-position evidence, sufficient for independent
            # re-verification of every gate quantity (committed under artifacts/)
            np.savez_compressed(evidence/f'{set_name}-{name}-{pi}.npz',
                                pos_max=pos_max.astype(np.float32),
                                base_nll=base_nll[:n].astype(np.float32),
                                arm_nll=arm_nll.astype(np.float32),
                                base_top1=b_top1[:n].astype(np.int32),
                                arm_top1=a_top1.astype(np.int32),
                                base_margin=b_margin[:n].astype(np.float32),
                                div_positions=div.astype(np.int32),
                                div_topk_overlap=overlaps,
                                elem_mean=np.float64(d.mean()))
            st = per_arm[name]
            st['pos_max'].extend(pos_max.tolist())
            st['elem_sum'] += float(d.sum()); st['elem_n'] += d.size
            st['dnll'].extend((arm_nll - base_nll[:n]).tolist())
            st['top1_disagree'].extend((pi, int(i)) for i in div)
            for k, i in enumerate(div):
                st['topk_overlap_at_div'].append(int(overlaps[k]))
                st['margins_at_div'].append(float(b_margin[i]))
            lg.unlink()  # raw logits are regenerable; per-position stats retained
        base_lg.unlink()

cal_arms  = {'control_stock_cpu': (stock_build/'bin/m2-greedy-decode', 0)}
gate_arms = {'mixed_gpu_50': (build/'bin/m2-greedy-decode', 50),
             'mixed_gpu_75': (build/'bin/m2-greedy-decode', 75)}
per_arm = {k: new_arm_stats() for k in {**cal_arms, **gate_arms}}
run_parity_set('cal', prompts_cal, cal_arms, per_arm)
run_parity_set('gate', prompts_gate, gate_arms, per_arm)

def q(v, p): s = sorted(v); return s[min(len(s)-1, int(p*(len(s)-1)))]
parity = {}
for name, st in per_arm.items():
    dn = st['dnll']
    mean_dnll = statistics.mean(dn)
    ci_dnll = 1.96*statistics.stdev(dn)/math.sqrt(len(dn))
    parity[name] = {
        'positions': len(st['pos_max']),
        'dlogit_pos_max': {'p50': q(st['pos_max'], .5), 'p90': q(st['pos_max'], .9),
                           'p99': q(st['pos_max'], .99), 'max': max(st['pos_max'])},
        'dlogit_elem_mean': st['elem_sum']/st['elem_n'],
        'top1_disagreements': len(st['top1_disagree']),
        'top1_disagree_positions': st['top1_disagree'][:50],
        'topk_overlap_at_divergence': st['topk_overlap_at_div'],
        'base_margins_at_divergence': st['margins_at_div'],
        'paired_dnll_mean': mean_dnll, 'paired_dnll_ci95': ci_dnll,
        'ppl_ratio': math.exp(mean_dnll),
        'ppl_ratio_ci95': [math.exp(mean_dnll-ci_dnll), math.exp(mean_dnll+ci_dnll)],
    }

ctrl = parity['control_stock_cpu']  # calibration-set control envelope (provenance: manifest prompts_calibration)
manifest['envelope_provenance'] = {'set': 'cal', 'prompts': prompts_cal,
                                   'arm': 'control_stock_cpu (stock CPU vs repack CPU, coverage 0)',
                                   'evidence': 'artifacts/m2-gates/evidence/cal-control_stock_cpu-*.npz'}
PPL_BOUND = 1.02  # stated equivalence bound: 2% on perplexity ratio
gate_a = {'ppl_bound': PPL_BOUND, 'arms': {}}
for name in ('mixed_gpu_50', 'mixed_gpu_75'):
    px = parity[name]
    envelope = 2*ctrl['dlogit_pos_max']['p99']
    g_i = (px['dlogit_pos_max']['p99'] <= 2*ctrl['dlogit_pos_max']['p99'] and
           px['dlogit_pos_max']['max'] <= 2*ctrl['dlogit_pos_max']['max'])
    # (ii) every top-1 disagreement must be a near-tie within the control envelope
    exceptions = [m for m in px['base_margins_at_divergence'] if m > envelope]
    g_ii = len(exceptions) == 0
    lo, hi = px['ppl_ratio_ci95']
    g_iii = lo >= 1/PPL_BOUND and hi <= PPL_BOUND
    gate_a['arms'][name] = {'i_envelope_2x': g_i, 'ii_top1_or_rounding_class': g_ii,
                            'ii_exception_margins': exceptions,
                            'iii_ppl_equivalence': g_iii, 'pass': g_i and g_ii and g_iii}
    print(f'parity {name}: i={g_i} ii={g_ii} (divs={px["top1_disagreements"]}, '
          f'exceptions={len(exceptions)}) iii={g_iii} ppl_ratio={px["ppl_ratio"]:.5f} '
          f'CI=[{lo:.5f},{hi:.5f}] p99|dl|={px["dlogit_pos_max"]["p99"]:.4f} '
          f'(ctrl {ctrl["dlogit_pos_max"]["p99"]:.4f})')
gate_a['pass'] = all(v['pass'] for v in gate_a['arms'].values())
manifest['parity_control'] = ctrl
manifest['parity'] = parity
manifest['gate_a'] = gate_a
print(f'parity gate (re-baselined): {"PASS" if gate_a["pass"] else "FAIL"}')

# ---------------- (b) throughput, interleaved randomized arms ----------------
tp_runs = {c: [] for c in coverages}
tp_meta = {}
for cov in coverages:  # one warmup per arm
    run_decode(cov, 64, prompts[0])
rng = random.Random(20260812)
for rep in range(a.reps):
    order = coverages[:]
    rng.shuffle(order)
    for cov in order:
        _, _, tps, stats = run_decode(cov, 256, prompts[0])
        tp_runs[cov].append(tps)
        tp_meta[cov] = stats
throughput = {}
for cov in coverages:
    v = tp_runs[cov]
    mean = statistics.mean(v)
    ci = 2.776*statistics.stdev(v)/math.sqrt(len(v)) if len(v) > 1 else 0.0
    throughput[cov] = {'tps': v, 'mean': mean, 'ci95': ci, **tp_meta.get(cov, {})}
    print(f'throughput cov={cov}: {mean:.2f} ± {ci:.2f} t/s')
host = throughput[0]
tp_pass = True
prev = None
for cov in coverages:
    t = throughput[cov]
    if prev is not None and t['mean'] + t['ci95'] < prev['mean'] - prev['ci95']:
        tp_pass = False  # decreasing beyond CI overlap
    if cov >= 50 and t['mean'] - t['ci95'] < host['mean'] + host['ci95']:
        tp_pass = False  # must clear the host UPPER bound (CI separation)
    prev = t
manifest['throughput'] = throughput
manifest['throughput_pass'] = tp_pass
print(f'throughput gate: {"PASS" if tp_pass else "FAIL"}')

# ---------------- (c/d) failure injections ----------------
inject = {}
for name, envk in [('sync', 'LLAMA_EXPERT_STORE_TEST_FAIL_SYNC'),
                   ('enqueue', 'LLAMA_EXPERT_STORE_TEST_FAIL_ENQUEUE')]:
    p, toks, _, _ = run_decode(25, 4, 'x', extra={envk: '1'}, check=False)
    okv = {'graph_fatal': p.returncode != 0, 'clean_release': 'M2 arena released' in p.stderr,
           'no_tokens': len(toks) == 0}
    inject[name] = okv
    if not all(okv.values()):
        raise SystemExit(f'FAIL: injection {name}: {okv}\n{p.stderr[-1500:]}')
    print(f'inject {name}: PASS')
p, toks, _, _ = run_decode(25, 4, 'x', extra={'LLAMA_EXPERT_STORE_TEST_CLAIM_FAIL': '1'}, check=False)
if p.returncode == 0 or 'post-reserve claim failure' not in p.stderr:
    raise SystemExit('FAIL: claim-ordering fail-closed')
inject['claim_order'] = {'fail_closed': True}
print('inject claim_order: PASS')
# transactional mid-claim + publish-phase recovery: injected failure after
# >=1 successful layer of uploads, then a second context on the same model
for mode in ('upload', 'publish'):
    p, toks, _, stats = run_decode(25, 32, prompts[0], extra={'M2_CLAIM_RETRY': mode}, check=False)
    okv = {'rc0': p.returncode == 0,
           'rolled_back': 'rolling back claim' in p.stderr,
           'retried': 'retrying clean' in p.stderr,
           'second_claim': 'M2 claim:' in p.stderr,
           'tokens': len(toks) >= 32,
           'gpu_rows': stats.get('gpu_rows', 0) > 0}
    inject[f'claim_recovery_{mode}'] = okv
    if not all(okv.values()):
        raise SystemExit(f'FAIL: claim recovery {mode}: {okv}\n{p.stderr[-2500:]}')
    print(f'inject claim_recovery_{mode}: PASS')
manifest['inject'] = inject

manifest['result'] = 'PASS' if (gate_a['pass'] and tp_pass) else 'FAIL'
json.dump(manifest, open(out/'manifest.json', 'w'), indent=2, default=float)
print('M2 gates:', manifest['result'])
sys.exit(0 if manifest['result'] == 'PASS' else 1)
