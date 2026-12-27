"""Post-review exact controls. Partition into six blocks and keep one image
inside each. Inspect it after the last retention in that block. Compare the
pair schedule with two triples or with a single five-frame block at either end."""
from pathlib import Path
from itertools import accumulate
from functools import cache
from fractions import Fraction as F
import json,sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from enumerate_grid import words,lut,np

def solve(start,partitions):
    xl,xr,weight=words(start)
    @cache
    def table(J):
        a,b=lut(J)
        v=np.zeros(5**6*81,np.int64)
        np.maximum.at(v,a[xl]+b[xr],weight)
        return v.reshape((5,)*6+(3,)*4)
    def run(lengths,delay):
        reads=set(accumulate(lengths))
        def axes(t,I):
            return tuple(i for i in range(t) if i in I or i<t-delay)
        @cache
        def backward(t,held,I):
            if t==10:
                kept=tuple(i for i in range(t) if i not in I and i<t-delay)
                return table(I).sum(axis=tuple(range(6+len(kept),10))).transpose(np.argsort(I+kept))
            opts=[]
            # after eviction a surviving image is read iff a block ends now
            for j in ((held,t) if held is not None else (t,)):
                if t+1 in reads:
                    J=I+(j,)
                    u=backward(t+1,None,J)
                    k=axes(t+1,J).index(j)
                    if j<=t-delay:
                        u=np.stack([u.take([h,h+2],axis=k).sum(axis=k) for h in (0,1)]
                                   +[u.take(4,axis=k)],axis=k)
                    else:u=u.sum(axis=k)
                else:u=backward(t+1,j,I)
                opts.append(u)
            best=np.maximum.reduce(opts)
            if t>=delay and t-delay not in I:
                best=best.sum(axis=axes(t+1,I).index(t-delay))
            return best
        res=int(backward(0,None,()))
        backward.cache_clear()
        return res
    ans={s:[run(map(int,s),d) for d in range(11)] for s in partitions}
    table.cache_clear()
    return ans
if __name__=='__main__':
    p=['122122','131131','511111','111115']
    out={k:[0]*11 for k in p}
    ref=json.loads((P.parent/'delays.json').read_text('utf8'))['immediate']
    for start,mult,check in ref['rows']:
        t=solve(start,p)
        assert t[p[0]]==check
        print(start,flush=True)
        for k in p:out[k]=[i+mult*j for i,j in zip(out[k],t[k])]
    for k,v in out.items():
        assert all(a>=b for a,b in zip(v,v[1:]))
        out[k]=list(map(str,[F(x,25*60**10) for x in v]))
        print(k,[round(100*x/(25*60**10),4) for x in v])
    raw=json.dumps(out,indent=1)+'\n'
    f=P/'spacing.json'
    if '--write' in sys.argv:f.write_text(raw,encoding='utf8')
    else:assert f.read_text('utf8')==raw
