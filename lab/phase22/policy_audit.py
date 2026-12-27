"""Appendix C.5. Lexicographic optima under alternate terminal scoring."""
from context.context_check import paths,terminal_tables,CELLS,SCALE
from collections import defaultdict,Counter
from fractions import Fraction as F
from functools import cache
from pathlib import Path
import sys,json

def bounds(a,b,d):
    # Per compatible history and current physical state track the best
    # primary score, then lower and upper secondary scores over its maximizers.
    r={k:[(x,y,y) for x,y in zip(a[k],b[k])] for k in a}
    def choose(x,y):
        if x[0]!=y[0]:return max(x,y)
        return (x[0],min(x[1],y[1]),max(x[2],y[2]))
    for t in range(5,1,-1):
        pool=defaultdict(lambda:[[0,0,0] for _ in range(t)])
        for labels,vec in r.items():
            out=pool[labels[:max(0,t-d)]]
            for row,entry in zip(out,vec):
                for j,v in enumerate(entry):row[j]+=v
        r={k:[choose(x,v[-1]) for x in v[:-1]] for k,v in pool.items()}
    return tuple(map(sum,zip(*(row[0] for row in r.values()))))

def run():
    tail=[{y:w for y,_,_,w in paths(c)} for c in CELLS]
    @cache
    def score(weights):
        by_word=defaultdict(int)
        for e,x in weights:
            for y,p in tail[e].items():by_word[y]=max(by_word[y],x*p)
        return sum(by_word.values())
    data=[terminal_tables(c,score) for c in CELLS]
    orig=json.loads(Path(__file__).with_name('context').joinpath('results.json').read_text())['conditions']
    def local_peak(pair,p):
        vals=[bounds(pair[p],pair[1-p],d)[0] for d in range(6)]
        gaps=[a-b for a,b in zip(vals,vals[1:])]
        assert gaps.count(max(gaps))==1
        return gaps.index(max(gaps))+1
    switches=Counter((local_peak(pair,0),local_peak(pair,1)) for pair in data)
    print("Start-specific peaks",switches)
    assert switches=={(1,5):12,(5,5):9,(2,4):4}
    for p in (0,1):
        rows=[]
        for d in range(6):
            a,lo,hi=map(sum,zip(*(bounds(pair[p],pair[1-p],d) for pair in data)))
            assert F(a,25*SCALE**(5+5*p))==F(orig['uniform_suffix'+str(5*p)]['success_probability'][d])
            if d==0 and p==0:
                opt=F(orig["uniform_suffix5"]["success_probability"][0])
                gains=[opt-F(x,25*SCALE**10) for x in (hi,lo)]
                print("Gain from reoptimization at zero delay in points",*[float(k)*100 for k in gains])
                assert [round(100*float(g),3) for g in gains]==[1.863,3.295]
            rows.append((lo,hi))
        res=[(F(100*(x-v),25*SCALE**(10-5*p)),F(100*(y-u),25*SCALE**(10-5*p))) for (x,y),(u,v) in zip(rows,rows[1:])]
        print("policy optimized for suffix",bool(p),"decoder sees suffix",not p)
        for j,(a,b) in enumerate(res):print(j+1,round(float(a),6),round(float(b),6))
        rounded=[[round(float(x),6) for x in row] for row in res]
        expected=[
            [[-1.142889,0.290014],[1.150675,1.151398],[1.164864,1.164864],[1.011901,1.011901],[2.951622,2.963238]],
            [[0.801324,0.801324],[1.433206,1.433206],[1.155913,1.155913],[0.895567,0.895567],[1.823361,1.823361]]]
        assert rounded==expected[p]
        assert all(a<=b for a,b in res)
        assert min(res[-1])>max(y for _,y in res[:-1])
if __name__=='__main__':run()
