"""All eleven preview delays on the physical ten-command task. One lag step
is an inter-command interval. A frame i first reveals its axis at i+d.
All remaining labels arrive after the last decision, before decoding."""
from pathlib import Path
import sys,json
from functools import cache
from enumerate_grid import words,lut,np,P
from fractions import Fraction

def curve(start,immediate,policies=None,schedules=None):
    x,y,w=words(start)
    @cache
    def table(J):
        a,b=lut(J)
        v=np.zeros(5**6*81,np.int64)
        np.maximum.at(v,a[x]+b[y],w)
        return v.reshape((5,)*6+(3,)*4)

    def solve(delay):
        due=tuple(i+(delay if isinstance(delay,int) else delay[i]) for i in range(10))
        assert list(due)==sorted(due)
        # At entry only probes I and previews i <= t-1-delay are known.
        @cache
        def state(t,held,I):
            def keys(t,I):
                return tuple(i for i in range(t) if i in I or due[i]<t)
            if t==10:
                rest=tuple(i for i in range(t) if i not in I)
                retained=tuple(i for i in rest if due[i]<t)
                a=table(I)
                b=a.sum(axis=tuple(range(6+len(retained),10)))
                return b.transpose(np.argsort(I+retained))
            actions=[]
            for j in ((held,t) if held is not None else (t,)):
                if t in ((0,2,4,5,7,9) if immediate else (1,3,4,6,8,9)):
                    # Noncoincident reads have just one retained image.
                    keep=None if immediate or t in (4,9) else (t if j==held else held)
                    J=tuple(sorted(I+(j,)))
                    u=state(t+1,keep,J)
                    a=keys(t+1,J).index(j)
                    if due[j]<=t:
                        # The current choice may condition on the axis.
                        u=np.stack([u.take([0,2],axis=a).sum(axis=a),
                            u.take([1,3],axis=a).sum(axis=a),u.take(4,axis=a)],axis=a)
                    else:u=u.sum(axis=a)
                else:u=state(t+1,j,I)
                actions.append(u)
            best=np.maximum.reduce(actions)
            if policies is not None and len(actions)==2:
                policies[delay][t,held,I]=actions[1]>actions[0]
            for i in reversed(range(t+1)):
                if due[i]==t and i not in I:
                    best=best.sum(axis=keys(t+1,I).index(i))
            return best
        res=int(state(0,None,()))
        state.cache_clear()
        return res
    out=[solve(d) for d in (schedules if schedules is not None else policies if policies is not None else range(11))]
    if schedules is None:assert all(i>=j for i,j in zip(out,out[1:]))
    table.cache_clear()
    return out
if __name__=='__main__':
    assert __debug__
    baseline=json.loads((P/'grid.json').read_text('utf8'))
    data={}
    for title in ('immediate','deferred'):
        rows=[]
        for p,k,late,_,early in baseline[title]['rows']:
            vs=curve(p,title=='immediate')
            assert vs[0]==early and vs[-1]==late
            rows.append([p,k,vs])
            print(title,p,vs,flush=True)
        exact=[Fraction(sum(k*v[i] for p,k,v in rows),25*60**10) for i in range(11)]
        print(title,[round(100*float(x),6) for x in exact],flush=True)
        data[title]=dict(rows=rows,exact=list(map(str,exact)),rates=list(map(float,exact)))
    f=P/'delays.json'
    raw=json.dumps(data,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
