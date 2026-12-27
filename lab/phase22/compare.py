"""Compare the exact control and three fixed predictors at all read budgets 2..6."""
from match import F, Q, P, read, evaluate, combinations, save, Counter
from functools import lru_cache
from math import comb
import sys

def peak(v):
    losses=[a-b for a,b in zip(v,v[1:])]
    assert min(losses)>=0 and max(losses)>0
    return tuple(i+1 for i,x in enumerate(losses) if x==max(losses))

weights=list(map(F,read(Q/'follow/bridge.json')['move_prior']))
@lru_cache(None)
def control(k):
    by_d=[evaluate(k,d) for d in range(11)]
    mixed=[sum(x*p for x,p in zip(row,weights)) for row in by_d]
    return peak(mixed),[peak(v) for v in list(zip(*by_d))[1:-1]]

def compare(data,b):
    keys=[''.join(str(y-x) for x,y in zip((0,)+cuts,cuts+(10,))) for cuts in combinations(range(1,10),b-1)]
    assert len(keys)==comb(9,b-1)
    assert set(keys)=={k for k in data if len(k)==b}
    mult={}
    metrics=dict(n=len(keys),grid_ties=0,control_ties=0,control=0,two=0,short=0,long=0,disagree=0,control_only=0,short_only=0)
    for k in keys:
        group=''.join(sorted(k,reverse=True))
        guess,per_count=control(group)
        short=(min(int(l) for l in group if l!='1'),)
        actual=peak(list(map(F,data[k])))
        if b==6:
            assert short==guess and all(v==guess for v in per_count[3:8])
        row=mult.setdefault(group,dict(guess=guess,short=short,per_count=per_count,grid=Counter()))
        row['grid'][','.join(map(str,actual))]+=1
        metrics['grid_ties']+=int(len(actual)>1)
        metrics['control_ties']+=int(len(guess)>1)
        for label,v in dict(control=guess,two=(2,),short=short,long=(int(group[0]),)).items():
            metrics[label]+=int(actual==v)
        if short!=guess:
            metrics['disagree']+=1
            metrics['control_only']+=int(actual==guess)
            metrics['short_only']+=int(actual==short)
    metrics['best_order_blind']=sum(max(d['grid'].values()) for d in mult.values())
    print(b,metrics)
    for g,r in mult.items():
        if r['guess']!=r['short'] or len(r['grid'])>1:print(g,r['guess'],r['short'],dict(r['grid']))
    return dict(metrics=metrics,groups=mult)

if __name__=='__main__':
    assert __debug__
    base=read(P/'sweep/curves.json')
    mechanism=read(P/'context/results.json')['conditions']
    for k,setting in [('511111','uniform_suffix5'),('111115','after5_suffix0')]:
        a=mechanism[setting]['success_probability']
        assert base[k]==a+[a[-1]]*5
    result={6:compare(base,6)}
    if '--six' not in sys.argv:
        grid=read(P/'stress/curves.json')
        assert len(grid)==255
        result.update({b:compare(grid,b) for b in range(2,6)})
        save(P/'compare.json',result)
