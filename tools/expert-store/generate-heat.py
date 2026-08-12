#!/usr/bin/env python3
import argparse,re
from collections import Counter
p=argparse.ArgumentParser();p.add_argument('trace');p.add_argument('-o','--output',required=True);p.add_argument('--layers',type=int,default=16);p.add_argument('--experts',type=int,default=64);a=p.parse_args();c=Counter();pat=re.compile(r'(?:layer|l)[=: ](\d+).*?(?:expert|e)[=: ](\d+)',re.I)
for line in open(a.trace,errors='replace'):
 m=pat.search(line)
 if m:c[int(m.group(1)),int(m.group(2))]+=1
with open(a.output,'w') as f:
 f.write('# expert-store-v2 heat v1 layer expert count\n')
 for l in range(a.layers):
  for e in range(a.experts):f.write(f'{l} {e} {c[l,e]}\n')
