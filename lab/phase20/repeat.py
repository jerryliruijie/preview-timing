"""Post-review diagnostic. Two preview bits with first occurrences only.
An observed stay (known from preview) cannot suppress a moving direction.
Among moving frames the priority order is chronological because ties favor
the oldest. For these policies, the full stay/move mask fixes which moving
indices are read. Precise outputs on stays can be reconstructed for free.
"""
from pathlib import Path
from itertools import product
from functools import lru_cache
from math import gcd
import sys,json
from collections import defaultdict
from design import M,scale,record
P=Path(__file__).resolve().parent

def selected(w,rule):
    pool=[];indices=[]
    for t in range(40):
        if not t%4:pool.append(t//4)
        if rule=='all':clock=range(3,40,4)
        elif rule=='now':clock=(3,11,19,23,31,39)
        else:clock=(4,12,19,24,32,39)
        if t in clock:
            j=pool[0] if rule=='fifo' else max(pool,key=lambda i:(w[i],-i))
            if w[j]:indices.append(j)
            pool.remove(j)
        if len(pool)>1:
            j=pool[0] if rule=='fifo' else min(pool,key=lambda i:(w[i],i))
            pool.remove(j)
    assert sorted(indices)==indices
    return tuple(0 if not x else 2 if j in indices else 1 for j,x in enumerate(w))

@lru_cache(85000)
def edges(v,seen,step):
    groups=defaultdict(dict)
    for cell,value in v:
        for label,u in M[cell]:
            if (label==4)!=(step==0):continue
            next_seen=seen|1<<label if step==2 else seen
            out=label if step==2 and not seen>>label&1 else None
            group=groups[next_seen,label%2,out]
            group[u]=max(group.get(u,0),value*scale[cell])
    for_emit=[]
    for (n,axis,out),g in groups.items():
        div=gcd(*g.values())
        for_emit.append((div,n,tuple(sorted((k,w//div) for k,w in g.items()))))
    return tuple(for_emit)

@lru_cache(250000)
def score(v,seen,s):
    if not s:return max(w for x,w in v)
    return sum(k*score(y,n,s[1:]) for k,n,y in edges(v,seen,s[0]))

def run():
    out={}
    for rule in ('fifo','now','defer','all'):
        seqs=[selected(w,rule) for w in product((0,1),repeat=10)]
        total=0
        for start,mul in ((0,4),(1,8),(2,4),(6,4),(7,4),(12,1)):
            total+=mul*sum(score(((start,1),),0,s) for s in seqs)
        out[rule]=record(total,25*60**10)
        print(rule,out[rule],flush=True)
        score.cache_clear()
    f=P/'repeat.json'
    raw=json.dumps(out,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert raw==f.read_text('utf8')
if __name__=='__main__':
    assert __debug__
    run()
