"""Theorem 4 and the two-command exception. All masses are exact."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import comb
from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'phase20'))
from design import M
def check():
    L,m,q=100,5,2
    counts=[comb(L,k)*comb(L-k,m-2*k)*2**(m-2*k) for k in range(m//2+1)]
    weights=[F(n,comb(2*L,m)) for n in counts]
    assert sum(weights)==1
    p1=sum(v/F(q**k) for k,v in enumerate(weights))
    p2=sum(v/F(q**k)*F(q+1,2*q)**(m-2*k) for k,v in enumerate(weights))
    assert p1==F(152887,156812) and p2==F(296037,1254496)
    # Starting at (1,1), enumerate all two-step words and both read choices.
    hist=defaultdict(lambda:defaultdict(F))
    def axis(i):return 'HVHVS'[i]
    for a,y in M[6]:
        for b,z in M[y]:
            for pos,key in enumerate((a,b)):
                masses=hist[pos,axis(a),axis(b)]
                masses[key]=max(masses[key],F(1,len(M[6])*len(M[y])))
    val={k:sum(v.values()) for k,v in hist.items()}
    table={x+y:[int(100*val[i,x,y]) for i in range(2)] for x,y in product('HVS',repeat=2)}
    results=[]
    for d in range(3):
        choices=defaultdict(lambda:[0,0])
        for xy,v in table.items():
            for j in (0,1):choices[xy[:2-d]][j]+=v[j]
        results.append(sum(max(v) for v in choices.values()))
    assert results==[76,74,68]
    return dict(pair=[str(p1),str(p2)],grid=table,optimal_percent=results)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(check(),indent=1))
