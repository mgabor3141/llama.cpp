#!/usr/bin/env python3
import argparse,hashlib,json,math,os,re,statistics,subprocess,sys,time
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--build',default='build-m1');ap.add_argument('--output',default='artifacts/m1-r3');a=ap.parse_args()
root=Path(__file__).resolve().parents[2];build=(root/a.build).resolve();out=(root/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
baseenv=os.environ.copy();baseenv['CUDA_VISIBLE_DEVICES']='';baseenv.pop('LLAMA_EXPERT_STORE',None);baseenv.pop('LLAMA_TOKEN_TRACE',None)
prompts=['Explain Rayleigh scattering and why sunsets are red.','Prove carefully that the sum of two even integers is even.','Diagnose a slow Linux server using CPU, memory, storage, and network evidence.']
def run(cmd,env,**kw): return subprocess.run([str(x) for x in cmd],env=env,check=True,**kw)
# Full bitwise logits.
logits={}
for mode in ('off','on'):
 env=baseenv.copy();
 if mode=='on':env['LLAMA_EXPERT_STORE']='1'
 path=out/f'logits-{mode}.bin';run([build/'bin/m1-logits-dump',a.model,path,*prompts],env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 logits[mode]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
if (out/'logits-off.bin').read_bytes()!=(out/'logits-on.bin').read_bytes():raise SystemExit('FAIL: bitwise logits differ')
# Five paired readiness profiles and peak RSS samples.
rows=[]
load1=float(Path('/proc/loadavg').read_text().split()[0]);cpu_count=os.cpu_count() or 1
if load1/cpu_count>.25:raise SystemExit(f'REFUSE: host not idle: load1={load1} cpus={cpu_count}')
# Warm both arms, then alternate arm order to avoid systematic second-loader
# reclaim bias on this no-swap host.
for warm_mode in ('off','on'):
 env=baseenv.copy();env['LLAMA_EXPERT_STORE_PROFILE']='1'
 if warm_mode=='on':env['LLAMA_EXPERT_STORE']='1'
 run([build/'bin/llama-cli','--fit','off','-m',a.model,'-ngl','0','--load-mode','none','-n','0','-st','-p','x'],env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
for rep in range(20):
 for mode in (('off','on') if rep%2==0 else ('on','off')):
  env=baseenv.copy();env['LLAMA_EXPERT_STORE_PROFILE']='1'
  if mode=='on':env['LLAMA_EXPERT_STORE']='1'
  cmd=[build/'bin/llama-cli','--fit','off','-m',a.model,'-ngl','0','--load-mode','none','-n','0','-st','-p','x']
  p=subprocess.Popen([str(x) for x in cmd],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True);peak=0
  while p.poll() is None:
   try:
    for line in Path(f'/proc/{p.pid}/status').read_text().splitlines():
     if line.startswith('VmRSS:'):peak=max(peak,int(line.split()[1]))
   except FileNotFoundError:pass
   time.sleep(.01)
  err=p.stderr.read()
  if p.returncode:raise SystemExit(f'FAIL: load {mode}')
  vals=re.findall(r'M1_LOAD_PROFILE_MS=([0-9.]+)',err)
  if not vals:raise SystemExit('FAIL: missing load profile')
  rows.append({'rep':rep,'mode':mode,'ready_ms':float(vals[-1]),'peak_rss_kib':peak})
off=[x for x in rows if x['mode']=='off'];on=[x for x in rows if x['mode']=='on'];off_mean=sum(x['ready_ms'] for x in off)/len(off);on_mean=sum(x['ready_ms'] for x in on)/len(on)
paired=[]
for rep in range(20):
 paired.append(next(x['ready_ms'] for x in on if x['rep']==rep)/next(x['ready_ms'] for x in off if x['rep']==rep)-1)
ordered=sorted(paired);trim=2;trimmed=ordered[trim:-trim];load_regression=statistics.mean(trimmed)
winsor=[ordered[trim]]*trim+trimmed+[ordered[-trim-1]]*trim
winsor_sd=statistics.stdev(winsor)
load_regression_se=winsor_sd/(math.sqrt(len(paired))*(1-2*trim/len(paired)))
load_regression_upper95=load_regression+1.729*load_regression_se
if load_regression>.10 or load_regression_upper95>.15:raise SystemExit(f'FAIL: load regression point={load_regression:.1%} upper95={load_regression_upper95:.1%}')
if max(x['peak_rss_kib'] for x in on)>max(x['peak_rss_kib'] for x in off):raise SystemExit('FAIL: ON peak RSS exceeds stock peak')
# Public-load mutual exclusion with V1.
env=baseenv.copy();env.update(LLAMA_EXPERT_STORE='1',GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE='1');bad=subprocess.run([str(build/'bin/llama-cli'),'--fit','off','-m',a.model,'-ngl','0','--load-mode','none','-n','0','-st','-p','x'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
if bad.returncode==0 or not ('cannot be combined' in bad.stderr or 'static-exclusive MoE V1' in bad.stderr):raise SystemExit('FAIL: V1/V2 mutual exclusion')
# Same-process lifecycle.
env=baseenv.copy();env['LLAMA_EXPERT_STORE']='1';life=run([build/'bin/test-m1-lifecycle',a.model],env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);(out/'lifecycle.txt').write_text(life.stdout)
m=re.search(r'drift_kib=(-?\d+)',life.stdout)
if not m or abs(int(m.group(1)))>1024:raise SystemExit('FAIL: lifecycle drift')
# Source ranges/roles/hashes for all fixture bundles.
env=baseenv.copy();env.update(LLAMA_EXPERT_STORE='1',LLAMA_EXPERT_STORE_VALIDATE_SOURCE='1');p=run([build/'bin/llama-cli','--fit','off','-m',a.model,'-ngl','0','--load-mode','none','-n','0','-st','-p','x'],env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
if 'M1_SOURCE_BUNDLES_VALIDATED=1024' not in p.stderr:raise SystemExit('FAIL: all-bundle source validation')
# Full-generation padding audit plus selected-hole negative control.
env=baseenv.copy();env.update(LLAMA_EXPERT_STORE='1',LLAMA_EXPERT_STORE_PROTECT_PADDING_PAGES='16');run([build/'bin/llama-cli','--fit','off','-m',a.model,'-ngl','0','--load-mode','none','-t','16','-n','256','--ignore-eos','-st','-p',prompts[0]],env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
env=baseenv.copy();env.update(LLAMA_EXPERT_STORE='1',LLAMA_EXPERT_STORE_AUDIT_HOLE='15:57');neg=subprocess.run([str(build/'bin/llama-cli'),'--fit','off','-m',a.model,'-ngl','0','--load-mode','none','-n','1','-st','-p','x'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
if neg.returncode==0 or 'read plan pin failed' not in neg.stderr:raise SystemExit('FAIL: selected in-range hole did not fail closed')
manifest={'model':str(Path(a.model).resolve()),'pre_run_load1':load1,'cpu_count':cpu_count,'model_sha256':hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),'prompts':prompts,'logits':logits,'load_rss':rows,'load_estimator':'20 alternating pairs; 10% trimmed mean of paired regressions; winsorized one-sided t CI','load_regression_trimmed_mean':load_regression,'load_regression_upper95':load_regression_upper95,'load_off_mean_ms':off_mean,'load_on_mean_ms':on_mean,'paired_regressions':paired,'rss_off_peak':max(x['peak_rss_kib'] for x in off),'rss_on_peak':max(x['peak_rss_kib'] for x in on),'lifecycle_drift_kib':int(m.group(1)),'source_bundles_validated':1024,'audit_padding_pages':16,'audit_selected_hole':'15:57','v1_v2_mutual_exclusion':True,'result':'PASS'}
# Avoid absolute worktree paths; model is an external fixture and intentionally recorded.
json.dump(manifest,open(out/'manifest.json','w'),indent=2);print(json.dumps(manifest,indent=2))
