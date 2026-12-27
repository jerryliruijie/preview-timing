"""Find a strict change in the first keep/drop choice under the two suffix conditions."""
from collections import defaultdict
from functools import cache
from fractions import Fraction as F
from context.context_check import CELLS, SCALE, paths, terminal_tables
from pathlib import Path
import sys,json

def find():
    tails=[{word:w for word,_,_,w in paths(e)} for e in CELLS]
    @cache
    def evidence(pairs):
        best={}
        for e,w in pairs:
            for word,v in tails[e].items():
                best[word]=max(best.get(word,0),w*v)
        return sum(best.values())
    def values(table,delay):
        rows=table
        for t in range(5,1,-1):
            merge=defaultdict(lambda:[0]*t)
            for labels,vec in rows.items():
                pre=labels[:max(0,t-delay)]
                for i,w in enumerate(vec):merge[pre][i]+=w
            if t==2:return merge
            rows={k:[max(old,v[-1]) for old in v[:-1]] for k,v in merge.items()}
    for start in CELLS:
        a,b=terminal_tables(start,evidence)
        for d in range(3):
            u,v=values(a,d),values(b,d)
            for k,(left,right) in sorted(u.items()):
                x,y=v[k]
                if (x-y)*(left-right)<0:
                    total=sum(w for _,pre,_,w in paths(start) if pre.startswith(k))
                    assert 0<left<=total and 0<right<=total and max(x,y)<=total*SCALE**5
                    return dict(cell=divmod(start,5),d=d,prefix=k,
                                hidden=[str(F(i,total)) for i in (left,right)],
                                shown=[str(F(i,total*SCALE**5)) for i in (x,y)])
    raise AssertionError("No first-choice reversal")

if __name__=='__main__':
    result=find()
    assert result['cell']==(1,1) and result['d']==0 and result['prefix']=='HV'
    assert result['hidden']==['5443/17280','5473/17280']
    assert result['shown']==['1445108587081/3110400000000','25947376270963/55987200000000']
    print(result)
    for key in ['hidden','shown']:print(key,[round(float(F(s))*100,4) for s in result[key]])
