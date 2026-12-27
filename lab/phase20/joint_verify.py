"""Separate vectorized ten-step check for the adaptive filtered-access value.
Batch preview sequences by counts. Include queries of known, constant signs
if they change the set of seen symbols. Use exact integer path weights.
"""
import json,sys
from functools import lru_cache
from fractions import Fraction
from itertools import product
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'tmp/phase2-lib'))
import numpy as np

@lru_cache(None)
def trajectories(start,n):
    m=np.array(list(product((-1,1),repeat=n)),dtype=np.int16)
    pos=np.column_stack((np.zeros(len(m),np.int16),m.cumsum(axis=1)))+start
    ok=((pos>=0)&(pos<5)).all(axis=1)
    boundary=((pos[ok]==0)|(pos[ok]==4)).astype(np.int16)
    # State = compatible paths plus sign inventory. A constant query
    # revealing a new sign can be included once. A constant known answer
    # changing nothing cannot improve a maximum.
    s=m[ok]
    nodes=[]
    @lru_cache(None)
    def construct(ids,seen):
        choices=set()
        for k in range(n):
            groups={}
            for t in ids:
                z=int(s[t,k])+2
                reply=0 if z in seen else z
                groups.setdefault(reply,[]).append(t)
            if len(groups)==1 and 0 in groups:continue
            choices.add(tuple(sorted(construct(tuple(g),tuple(sorted(seen+(o,))) if o else seen)
                                     for o,g in groups.items())))
        j=len(nodes)
        nodes.append((np.array(ids,int),list(choices)))
        return j
    root=construct(tuple(range(len(s))),())
    assert root==len(nodes)-1
    construct.cache_clear()
    return boundary,nodes

def batch(x,y,h,v,steps):
    a,A=trajectories(x,h)
    b,B=trajectories(y,v)
    n=len(steps)
    u=np.zeros(n,int);z=np.zeros(n,int)
    # For each pair of legal sign words, positions before every step
    # determine the exact inverse-degree product including stays.
    w=np.ones((len(a),len(b),n),dtype=np.int64)
    for k in range(10):
        deg=5-a[:,u][:,None,:]-b[:,z][None,:,:]
        w*=60//deg
        u+=steps[:,k]==0;z+=steps[:,k]==1
    table=np.zeros((len(A),len(B),n),dtype=np.int64)
    for i,(rows,left) in enumerate(A):
        for j,(cols,right) in enumerate(B):
            t=table[i,j]
            if not left and not right:
                t[:]=w[rows[:,None],cols[None,:]].max(axis=(0,1))
            for pair in left:
                a0=table[pair[0],j]
                np.maximum(t,a0 if len(pair)==1 else a0+table[pair[1],j],out=t)
            for pair in right:
                b0=table[i,pair[0]]
                np.maximum(t,b0 if len(pair)==1 else b0+table[i,pair[1]],out=t)
    return int(table[-1,-1].sum()),int(w.sum())

def main():
    whole=np.array(list(product(range(3),repeat=10)),np.int16)
    h=(whole==0).sum(axis=1);v=(whole==1).sum(axis=1)
    masks={(i,j):whole[(h==i)&(v==j)] for i in range(11) for j in range(11-i)}
    out=[]
    goal=(416883403279108800,354809681374548420,314204599590085800,
          305269072882980192,271241523255909312,241264606589761536)
    for x in range(3):
        for y in range(x,3):
            value=mass=0
            for (i,j),steps in masks.items():
                a,b=batch(x,y,i,j,steps)
                value+=a;mass+=b
            assert mass==60**10 and goal[len(out)]==value
            out.append(value)
            print('PASS',x,y,value,flush=True)
    p=Fraction(sum(k*t for k,t in zip((4,8,4,4,4,1),out)),25*60**10)
    assert str(p)=='4809106743992179/8748000000000000'
    print('PASS',p,float(p))
if __name__=='__main__':
    assert __debug__
    main()
