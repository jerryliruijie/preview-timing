"""Exploratory exact audit. Marginalize all MAP paths for full, noise-free reads.
The two-bit preview is either stay, horizontal or vertical. Blind comparators
are granted ANY 6 indices, even strategies infeasible at the given clock.
"""
from itertools import product,combinations
from collections import defaultdict,Counter
from functools import cache
from fractions import Fraction as F
from math import gcd,comb
from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent
D=((1,0),(0,1),(-1,0),(0,-1),(0,0))
states=range(25)
def inside(p,j):
    x,y=divmod(p,5);dx,dy=D[j]
    return 0<=x+dx<5 and 0<=y+dy<5
M={p:[(j,p+5*dx+dy) for j,(dx,dy) in enumerate(D) if inside(p,j)] for p in states}
scale=[60//len(M[p]) for p in states]
def try_rule(w,carry,k=1):
    pool=[];read=[]
    for i in range(10):
        pool.append(i)
        if carry and i in (1,3,6,8):
            j=max(pool,key=lambda j:(w[j],-j));read.append(j);pool.remove(j)
        if len(pool)>k:pool.remove(min(pool,key=lambda j:(w[j],j)))
        if i in (4,9) or (not carry and i in (0,2,5,7)):
            j=max(pool,key=lambda j:(w[j],-j));read.append(j);pool.remove(j)
    assert len(read)==6
    return frozenset(j for j in read if w[j])

# S = known stay, D = nonstay and sign read, A = only axis read.
# R/P = full/preview at unconstrained indices, stay allowed.
@cache
def advance(vector,s):
    out=defaultdict(dict)
    for p,value in vector:
        for j,u in M[p]:
            if (s=='S' and j!=4) or (s in 'DA' and j==4):continue
            label=j if s in 'RDS' or j==4 else j%2
            out[label][u]=max(value*scale[p],out[label].get(u,0))
    ans=Counter()
    for dest in out.values():
        mult=gcd(*dest.values())
        ans[tuple(sorted((u,v//mult) for u,v in dest.items()))]+=mult
    return tuple(ans.items())

@cache
def total(vector,s):
    if not s:return max(v for p,v in vector)
    return sum(k*total(y,s[1:]) for y,k in advance(vector,s[0]))

def record(num,den):
    return dict(exact=str(F(num,den)),rate=num/den)
def exposure(f):
    vec=[((p,1),) for p in states]
    return [sum(total(v,s) for s in f) for v in vec]
def main():
    den=25*60**10
    masks=list(product((0,1),repeat=10))
    families=[[] for _ in range(4)]
    strict=Counter()
    for w in masks:
        a,b,c,d=[try_rule(w,c,k) for k in (1,2) for c in range(2)]
        f=frozenset(j for j in (0,2,4,5,7,9) if w[j])
        assert f<=a<=b
        strict.update({'exp_fifo':int(f<a),'def_exp':int(a<b),'def_fifo':int(f<b)})
        for i,y in enumerate((a,b,c,d)):
            families[i].append(''.join('S' if not w[j] else 'D' if j in y else 'A' for j in range(10)))
    lines={}
    for key,fam in zip(('expire','carry','expire2','carry2'),families):
        lines[key]=record(sum(exposure(fam)),den)
        print(key,lines[key],total.cache_info(),flush=True)
        total.cache_clear()
    allsets={}
    for c in combinations(range(10),6):
        s=''.join('R' if i in c else 'P' for i in range(10))
        allsets[''.join(map(str,c))]=exposure([s])
    high=max(allsets,key=lambda k:sum(allsets[k]))
    lines.update(fifo=record(sum(allsets['024579']),den),
                 fixed=record(sum(allsets[high]),den),fixed_set=high,
                 best_by_start=record(sum(map(max,zip(*allsets.values()))),den),
                 preview_only=record(sum(exposure(['P'*10])),den))
    assert sum(exposure(['R'*10]))==den
    print(lines,strict,flush=True)
    res=dict(lines=lines,den=den,strict=strict,static=allsets)
    raw=json.dumps(res,separators=(',',':'))+'\n'
    f=P/'design.json'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as out:out.write(raw)
    else:assert f.read_text('utf8')==raw

if __name__=='__main__':
    assert __debug__
    main()
