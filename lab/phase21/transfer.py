"""Post hoc transport of the oldest-pending rule to the legal grid generator.
Exhaust all 10-bit movement masks. The mask is known to the final decoder.
Read once after retention locks, at most K distinct moving frames."""
from grid import P,total,product,json,starts,record
from lag.lag import OnlineCache,success
from fractions import Fraction as F
from functools import cache

def choose(w,k,d,old):
    pool=[]
    a=OnlineCache(k,d)
    for t in range(10):
        a.step(w[t-d] if t>=d else None)
        pool.append(t)
        known=[i for i in pool if i<=t-d and w[i]]
        pending=[i for i in pool if i>t-d]
        if not old:pending.sort(reverse=True)
        pool=(sorted(known)+pending)[:k]
        if old:assert set(pool)=={i-1 for i in (*a.active,*a.pending)}
    chosen=tuple(sorted(i for i in pool if w[i]))
    if old:assert chosen==tuple(i-1 for i in a.finish(w[10-d:],k))
    return chosen
@cache
def mass(key):
    return sum(k*total(((p,1),),key) for p,k in starts)
def main():
    rows=[]
    masks=list(product((0,1),repeat=10))
    den=25*60**10
    for k in range(1,7):
        for d in range(11):
            line=dict(k=k,d=d)
            ideal=F(0)
            for method in ('old','new'):
                num=0
                for w in masks:
                    z=choose(w,k,d,method=='old')
                    key=''.join('S' if not f else 'D' if i in z else 'A' for i,f in enumerate(w))
                    num+=mass(key)
                    if method=='old':ideal+=F(1,2**(sum(w)-len(z)))
                line[method]=record(num,den)
            ref=sum(success(10,m,k,k,d)*__import__('math').comb(10,m) for m in range(11))
            assert ref==ideal
            line['iid']=record(ideal.numerator,ideal.denominator*1024)
            rows.append(line)
            if d in (0,10):print(k,d,*(round(line[x]['rate']*100,4) for x in ('iid','old','new')),flush=True)
        total.cache_clear()
    f=P/'transfer.json'
    raw=json.dumps(rows,indent=1)+'\n'
    import sys
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
