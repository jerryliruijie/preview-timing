"""One deliberately chosen contrast at length 11. No fitted quantities."""
from collections import defaultdict
from fractions import Fraction as F
from math import comb
from match import read,P
from compare import peak
def law(n):
    mass={(i,j,0):1 for i in range(5) for j in range(5)}
    for _ in range(n):
        nxt=defaultdict(int)
        for (i,j,m),w in mass.items():
            valid=[(i+a,j+b) for a,b in [(0,0),(0,1),(0,-1),(1,0),(-1,0)] if 0<=i+a<5 and 0<=j+b<5]
            for r,c in valid:
                nxt[r,c,m+int((i,j)!=(r,c))]+=w*(60//len(valid))
        mass=nxt
    result=[F(sum(v for (i,j,l),v in mass.items() if m==l),25*60**n) for m in range(n+1)]
    assert sum(result)==1
    return result

def estimate(k,d,weights):
    coeff=[1]
    for l in map(int,k):
        s=(l+d-1)//d if d else l
        new=[0]*(len(coeff)+l)
        for j in range(l+1):
            for i,v in enumerate(coeff):
                new[i+j]+=v*(2*comb(l,j)-comb(l-s,j))
        coeff=new
    return sum(weights[m]*v/F(comb(11,m)*2**m) for m,v in enumerate(coeff))

if __name__=='__main__':
    import sys
    assert __debug__
    assert law(10)==list(map(F,read(P.parent/'phase21/follow/bridge.json')['move_prior']))
    w=law(11)
    pred=[estimate("3332",d,w) for d in range(12)]
    assert peak(pred)==(3,)
    print("prediction",*[round(float((a-b)*100),6) for a,b in zip(pred,pred[1:])])
    if '--prediction' not in sys.argv:
        y=read(P/'diagnostic/eleven.json')
        assert sorted(y)==['2333','3233','3323','3332']
        for k,row in sorted(y.items()):
            v=list(map(F,row))
            assert len(v)==12
            print(k,peak(v),*[round(float((a-b)*100),6) for a,b in zip(v,v[1:])])
