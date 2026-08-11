#!/usr/bin/env python3
"""Replay GGML_MOE_EXPERT_TRACE records at expert-bundle granularity."""
import argparse,json,collections,math
from pathlib import Path
BUNDLE=13_369_344
GIB=1<<30
BUDGETS=(8,16,24,32,45,64)

def load(trace, sidecar):
    lines=Path(trace).read_text().splitlines(); meta=json.loads(Path(sidecar).read_text()); out={}
    for m in meta:
        records=[]
        for line in lines[m["trace_line_start_0based"]:m["trace_line_end_exclusive"]]:
            a=list(map(int,line.split())); layer,nt,topk=a[:3]; ids=a[3:]
            if len(ids)!=nt*topk: raise ValueError("malformed record")
            if nt==1: records.append([(layer,x) for x in ids])
        out[m["workload"]]=records
    return out,meta

def flat(groups,names): return [x for n in names for r in groups[n] for x in r]
def capacity(gib): return int(gib*GIB//BUNDLE)
def static_set(access,n): return {x for x,_ in collections.Counter(access).most_common(n)}
def hit_static(access,resident): return sum(x in resident for x in access)/len(access)
def hit_lru(access,n,delay=0):
    cache=collections.OrderedDict(); seen=collections.Counter(); hit=0
    for x in access:
        seen[x]+=1
        if x in cache:
            hit+=1; cache.move_to_end(x)
        elif seen[x]>=max(1,delay):
            cache[x]=None
            if len(cache)>n: cache.popitem(last=False)
    return hit/len(access)
def per_layer(access,resident):
    num=collections.Counter(); den=collections.Counter()
    for x in access: den[x[0]]+=1; num[x[0]]+=x in resident
    return {str(l):num[l]/den[l] for l in sorted(den)}
def skew(access,layers):
    by=collections.defaultdict(collections.Counter)
    for l,e in access: by[l][e]+=1
    vals={}
    for frac,label in ((.10,"top_10pct"),(.328,"top_32_8pct")):
        hs=[]
        for l in layers:
            n=max(1,math.ceil(256*frac)); c=by[l]; hs.append(sum(v for _,v in c.most_common(n))/sum(c.values()))
        vals[label]={"mean":sum(hs)/len(hs),"min":min(hs),"max":max(hs)}
    return vals

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("sidecar"); ap.add_argument("--json-out"); args=ap.parse_args()
    groups,meta=load(args.trace,args.sidecar); names=list(groups); allacc=flat(groups,names); train=flat(groups,names[:2]); test=flat(groups,names[2:])
    layers=sorted({l for l,e in allacc}); rows={}
    for b in BUDGETS:
        n=capacity(b); oracle=static_set(allacc,n); cross=static_set(train,n)
        rows[str(b)]={"bundles":n,"coverage_all_43":n/(43*256),"coverage_observed_29":n/(len(layers)*256),
          "static_oracle":hit_static(allacc,oracle),"static_cross_c+d":hit_static(test,cross),
          "lru":hit_lru(allacc,n),"lru_admit64":hit_lru(allacc,n,64)}
    n45=capacity(45); resident=static_set(allacc,n45); pl=per_layer(allacc,resident)
    result={"bundle_bytes":BUNDLE,"top_k":6,"observed_layers":layers,"workloads":meta,"rows":rows,
      "per_layer_static_oracle_45":pl,"per_layer_spread_45":{"min":min(pl.values()),"max":max(pl.values()),"mean":sum(pl.values())/len(pl)},
      "frequency_skew":skew(allacc,layers),"decode_expert_reads":len(allacc)}
    text=json.dumps(result,indent=2); print(text)
    if args.json_out: Path(args.json_out).write_text(text+"\n")
if __name__=="__main__": main()
