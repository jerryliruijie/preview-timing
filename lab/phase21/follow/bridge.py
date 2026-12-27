"""Keep the grid's total move-count prior, replace the masks and signs.
Average over move counts without revealing the count. Exact mass recursions
include full previous labels. The signs are iid fair, so only read flags
affect beliefs and each unread move incurs a factor 1/2 at the end."""
from collections import defaultdict
from fractions import Fraction as F
from math import comb
from itertools import product
from functools import cache
from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'phase20'))
from design import M,scale
def prior():
    live={(x,0):1 for x in range(25)}
    for i in range(10):
        nxt=defaultdict(int)
        for (x,m),w in live.items():
            for j,z in M[x]:
                nxt[z,m+(j!=4)]+=w*scale[x]
        live=nxt
    v=[F(sum(w for (x,a),w in live.items() if a==m),25*60**10) for m in range(11)]
    assert sum(v)==1
    return v
def split_table(d,weights,clock):
    W=list(product((0,1),repeat=10))
    x=[weights[sum(w)]/comb(10,sum(w))/2**sum(w) for w in W]
    @cache
    def solve(t,saved,worlds):
        if t==10:return sum(x[i] for i in worlds)
        def action(S,j):
            if t not in clock:return solve(t+1,j,S)
            carry=(saved if j==t else t) if clock[t] else None
            return sum(2**h*solve(t+1,carry,tuple(i for i in S if W[i][j]==h)) for h in range(2))
        if not worlds:return 0
        cells=defaultdict(list)
        for i in worlds:cells[None if t<d else W[i][t-d]].append(i)
        return sum(max(action(tuple(S),j) for j in ([t] if saved is None else [saved,t])) for S in cells.values())
    res=solve(0,None,tuple(range(len(W))))
    solve.cache_clear()
    return res
def blocks(d,weights):
    total=0
    for a in product(*[range(l+1) for l in (1,2,2,1,2,2)]):
        m=sum(a)
        term=weights[m]/comb(10,m)
        for l,n in zip((1,2,2,1,2,2),a):
            s=l if d==0 else (l+d-1)//d
            term*=F(2*comb(l,n)-comb(l-s,n),2**n)
        total+=term
    return total
def main():
    p=prior()
    r={'move_prior':list(map(str,p))}
    for name,clock in [('immediate',{j:False for j in (0,2,4,5,7,9)}),('deferred',{j:j not in (4,9) for j in (1,3,4,6,8,9)})]:
        vals=[split_table(d,p,clock) for d in range(11)]
        if name=='immediate':assert [blocks(d,p) for d in range(11)]==vals
        assert vals[0]==vals[1] and all(x>=y for x,y in zip(vals,vals[1:]))
        print(name,[round(100*float(x),6) for x in vals])
        r[name]=list(map(str,vals))
    raw=json.dumps(r,indent=2)+'\n'
    f=P/'bridge.json'
    if '--write' in sys.argv:f.write_text(raw,encoding='utf8')
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':main()
