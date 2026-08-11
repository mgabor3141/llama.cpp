#!/usr/bin/env python3
"""Replay all-layer MoE routes using the live V1 and proposed V2 accounting."""
import argparse, collections, json, math
from pathlib import Path
BUNDLE=13_369_344; GIB=1<<30; BUDGETS=(16,32,45,64); NLAYERS=43; NEXPERTS=256

def load(trace, sidecar):
    lines=Path(trace).read_text().splitlines(); meta=json.loads(Path(sidecar).read_text()); out={}
    for m in meta:
        rec=[]
        for line in lines[m['trace_line_start_0based']:m['trace_line_end_exclusive']]:
            a=list(map(int,line.split())); layer,nt,k=a[:3]; ids=a[3:]
            if len(ids)!=nt*k: raise ValueError('malformed trace record')
            # This capture temporarily had both hooks: CUDA argsort owns layers 3-42;
            # retain only the CPU hook's otherwise-unrepresented layers 0-2.
            source='cpu' if layer < 3 else 'cuda'
            rec.append((layer,nt,[ids[i:i+k] for i in range(0,len(ids),k)],source))
        out[m['workload']]=rec
    return out,meta

def accesses(groups,names,max_tokens=8,layers=range(NLAYERS)):
    eligible=set(layers); out=[]
    for name in names:
      for l,nt,rows,_ in groups[name]:
        if l in eligible and nt<=max_tokens:
          for row in rows: out.extend((l,e) for e in row)
    return out

def cap(g): return int(g*GIB//BUNDLE)
def static_per_layer(train,total):
    q,r=divmod(total,NLAYERS); by=collections.defaultdict(collections.Counter)
    for l,e in train: by[l][e]+=1
    return {(l,e) for l in range(NLAYERS) for e,_ in by[l].most_common(q+(l<r))}
def hit_static(a,s): return sum(x in s for x in a)/len(a)
def lru_per_layer(a,total,delay=1):
    q,r=divmod(total,NLAYERS); caches=[collections.OrderedDict() for _ in range(NLAYERS)]; seen=collections.Counter(); h=0
    for key in a:
      l,e=key; c=caches[l]; seen[key]+=1
      if e in c: h+=1; c.move_to_end(e)
      elif seen[key]>=delay:
        c[e]=None
        if len(c)>q+(l<r): c.popitem(last=False)
    return h/len(a)
def assign_live(layers,caps):
    # Production --tensor-split 26,6,5,6 places the 43 repeating layers
    # contiguously; only layers 0-28 have canonical CPU expert weights.
    bounds=(26,32,37,43); out={l:next(i for i,b in enumerate(bounds) if l<b) for l in layers}
    counts=[sum(d==i for d in out.values()) for i in range(len(caps))]
    return out,counts
def lru_live(a,caps,delay=64):
    route,counts=assign_live(range(29),caps); caches=[collections.OrderedDict() for _ in caps]; seen=collections.Counter(); h=0
    for key in a:
      l,e=key[:2]; d=route[l]; c=caches[d]; seen[key]+=1
      if key in c: h+=1;c.move_to_end(key)
      elif seen[key]>=delay and caps[d]>0:
        c[key]=None
        if len(c)>caps[d]: c.popitem(last=False)
    return h/len(a),route,counts

def per_layer(a,resident):
 d=collections.Counter();n=collections.Counter()
 for x in a:d[x[0]]+=1;n[x[0]]+=x in resident
 return {str(l):n[l]/d[l] for l in sorted(d)}
def skew(a):
 by=collections.defaultdict(collections.Counter)
 for l,e in a:by[l][e]+=1
 out={}
 for frac,label in ((.1,'top_10pct'),(.328,'top_32_8pct')):
  vals=[sum(v for _,v in by[l].most_common(math.ceil(256*frac)))/sum(by[l].values()) for l in range(NLAYERS)]
  out[label]={'mean':sum(vals)/len(vals),'min':min(vals),'max':max(vals)}
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('trace');ap.add_argument('sidecar');ap.add_argument('--json-out');args=ap.parse_args()
 groups,meta=load(args.trace,args.sidecar);names=list(groups); allacc=accesses(groups,names);train=accesses(groups,names[:2]);test=accesses(groups,names[2:])
 rows={}
 for b in BUDGETS:
  n=cap(b);oracle=static_per_layer(allacc,n);cross=static_per_layer(train,n)
  rows[str(b)]={'bundles':n,'coverage':n/(NLAYERS*NEXPERTS),'static_oracle':hit_static(allacc,oracle),'static_cross':hit_static(test,cross),'lru':lru_per_layer(allacc,n),'lru_admit64':lru_per_layer(allacc,n,64)}
 n=cap(45);oracle=static_per_layer(allacc,n);pl=per_layer(allacc,oracle)
 livebundles=accesses(groups,names,max_tokens=8,layers=range(29))
 liveacc=[(l,e,p) for l,e in livebundles for p in range(3)]; live_h,route,counts=lru_live(liveacc,[240,1003,184,134],64)
 result={'bundle_bytes':BUNDLE,'layers':NLAYERS,'accounting':'one probe per selected expert row for each of gate/up/down; V1 replays three independent weight keys per bundle; n_tokens<=8 includes decode/verify and bypasses larger prefill','workloads':meta,'v1_live':{'capacities':[240,1003,184,134],'assigned_layer_counts':counts,'layer_device':route,'admit_after':64,'hit_rate':live_h,'measured_hit_rate':.318,'delta_points':100*(live_h-.318),'accesses':len(liveacc)},'v2_rows':rows,'v2_45_static_oracle_per_layer':pl,'v2_45_spread':{'mean':sum(pl.values())/len(pl),'min':min(pl.values()),'max':max(pl.values())},'frequency_skew':skew(allacc),'eligible_accesses':len(allacc)}
 text=json.dumps(result,indent=2);print(text)
 if args.json_out:Path(args.json_out).write_text(text+'\n')
if __name__=='__main__':main()
