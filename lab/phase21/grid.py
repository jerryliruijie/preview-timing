"""Exact control with early and terminal-only previews on two physical clocks.
Keep joint path weights as integers. Run with python -B grid.py to check."""
from pathlib import Path
import sys,json
from math import gcd
from functools import cache
from collections import defaultdict
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'phase20'))
from adaptive import M,scale,terminal,record,np
from design import total,product
starts=[(0,4),(1,8),(2,4),(6,4),(7,4),(12,1)]
clocks=((3,11,19,23,31,39),(4,12,19,24,32,39))
def early(start,Q,channel):
    # The priority policy uses only stay versus movement for control.
    assert channel in ('axis','priority')
    def reduce(groups,key,cell,mass):
        x=groups[key]
        x[cell]=max(mass,x.get(cell,0))
    def norm(x,fn):
        d=gcd(*x.values())
        return d*fn(tuple(sorted((*cell,p//d) for cell,p in x.items())))
    @cache
    def val(t,v):
        if t==40:return max(w for *_,w in v)
        # candidate tuples in arrival order. '-1' is never an image.
        if t%4==0:
            groups=defaultdict(dict)
            for u,p,w in v:
                for a,d in M[p]:
                    k=a%2 if a!=4 else 4
                    reduce(groups,k,(u+(a,),d),w*scale[p])
            return sum(norm(x,lambda y:choose(t,y)) for x in groups.values())
        return choose(t,v)
    @cache
    def choose(t,v):
        cand=v[0][0]
        if t in Q:
            options=[]
            choices=range(len(cand))
            if channel=='priority':
                choices=[max(choices,key=lambda i:(cand[i]!=4,-i))]
            for i in choices:
                groups=defaultdict(dict)
                for u,p,w in v:reduce(groups,u[i],(u[:i]+u[i+1:],p),w)
                options.append(sum(norm(x,lambda y:val(t+1,y)) for x in groups.values()))
            return max(options)
        if len(cand)<=1:return val(t+1,v)
        keep=range(2)
        if channel=='priority':
            keep=[max(keep,key=lambda i:(cand[i]!=4,i))]
        options=[]
        for i in keep:
            x=defaultdict(dict)
            for u,p,w in v:reduce(x,0,((u[i],),p),w)
            options.append(norm(x[0],lambda y:val(t+1,y)))
        return max(options)
    v=val(0,(((),start,1),))
    val.cache_clear()
    choose.cache_clear()
    return v

def late(start,Q):
    @cache
    def solve(t,pool,I):
        if t==40:
            return terminal(((start,1),),tuple(i in I for i in range(10)))
        if t%4==0:pool=pool+(t//4,)
        if t in Q:
            vectors=[]
            for j in pool:
                J=tuple(sorted(I+(j,)))
                vectors.append(solve(t+1,tuple(k for k in pool if k!=j),J).sum(axis=J.index(j)))
            return np.maximum.reduce(vectors)
        if len(pool)<2:return solve(t+1,pool,I)
        return np.maximum.reduce([solve(t+1,(j,),I) for j in pool])
    v=int(solve(0,(),()))
    solve.cache_clear()
    return v
def main():
    baseline=json.loads((P.parent/'phase20/design.json').read_text('utf8'))['lines']
    results={}
    for title,Q in zip(('immediate','deferred'),clocks):
        lines=[]
        for p,k in starts:
            row=[p,k,late(p,Q),early(p,Q,'priority'),early(p,Q,'axis')]
            print(title,row,flush=True)
            assert row[4]>=max(row[2:4])
            lines.append(row)
            terminal.cache_clear()
        rates={s:record(sum(row[1]*row[i] for row in lines),25*60**10) for i,s in enumerate(('late','priority','axis'),2)}
        assert rates['priority']==baseline['expire' if title=='immediate' else 'carry']
        results[title]=dict(rows=lines,rates=rates)
        print(rates,flush=True)
    raw=json.dumps(results,indent=1)+'\n'
    f=P/'grid.json'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
