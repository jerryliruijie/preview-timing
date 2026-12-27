"""Retrospective comparison. All adaptive choices of six distinct frames,
conditioned on the start and earlier precise directions only. Previews
available to the final decoder. No timing or storage constraints.
"""
from pathlib import Path
from itertools import combinations
from math import gcd
from functools import lru_cache
from collections import defaultdict
import sys,json
from design import M,scale,record
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'tmp/phase2-lib'))
import numpy as np

@lru_cache(None)
def split(v,read):
    out=defaultdict(dict)
    for p,w in v:
        for j,q in M[p]:
            ch=j if read or j==4 else j%2
            out[ch][q]=max(w*scale[p],out[ch].get(q,0))
    ys=[]
    for j,t in out.items():
        d=gcd(*t.values())
        ys.append((j,d,tuple(sorted((p,n//d) for p,n in t.items()))))
    return ys

@lru_cache(85000)
def terminal(v,s):
    # Array axes store precise labels of selected positions in chronological
    # order. Sum over final previews AFTER maximizing over compatible words.
    if not s:return np.array(max(w for _,w in v),dtype=np.int64)
    y=np.zeros((5,)*sum(s),dtype=np.int64)
    for j,d,u in split(v,s[0]):
        z=d*terminal(u,s[1:])
        if s[0]:y[j]=z
        else:y+=z
    return y

def orbit(p):
    x,y=divmod(p,5)
    return tuple(sorted((min(x,4-x),min(y,4-y))))

def solve(start,ref):
    values={}
    for c in combinations(range(10),6):
        a=terminal(((start,1),),tuple(i in c for i in range(10)))
        assert int(a.sum())==ref['static'][''.join(map(str,c))][start]
        values[c]=a
    fixed=max(int(t.sum()) for t in values.values())
    for k in reversed(range(6)):
        prev={}
        for c in combinations(range(10),k):
            options=[]
            for i in range(10):
                if i in c:continue
                child=tuple(sorted(c+(i,)))
                options.append(values[child].sum(axis=child.index(i)))
            if k==0:first=[int(x) for x in options]
            prev[c]=np.maximum.reduce(options)
        values=prev
    result=int(prev[()])
    assert fixed<=result<=60**10
    return dict(best=result,static=fixed,first=first)

def main():
    ref=json.loads((P/'design.json').read_text('utf8'))
    groups=defaultdict(list)
    for i in range(25):groups[orbit(i)].append(i)
    rows=[]
    for group in groups.values():
        sol=solve(group[0],ref)
        rows.append(dict(group=group,**sol))
        print(group[0],sol['best']/60**10,terminal.cache_info(),flush=True)
        terminal.cache_clear()
    rates={k:record(sum(len(row['group'])*row[k] for row in rows),25*60**10) for k in ('best','static')}
    assert rates['static']==ref['lines']['best_by_start']
    print(rates,flush=True)
    f=P/'adaptive.json'
    raw=json.dumps(dict(rates=rates,rows=rows),indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as out:out.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
