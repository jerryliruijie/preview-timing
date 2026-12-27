"""Post-review factorial intervention. Same physical deferred clock and final decoder.
Read priority and eviction priority are independently switched on/off."""
from design import total,record,P,product,sys,json
from fractions import Fraction
def pattern(w,select,evict):
    pool=[];indices=set()
    for t in range(40):
        if t%4==0:pool.append(t//4)
        if t in (4,12,19,24,32,39):
            i=max(pool,key=lambda j:(w[j]*select,-j))
            indices.add(i);pool.remove(i)
        if len(pool)>1:
            i=min(pool,key=lambda j:(w[j]*evict,j))
            pool.remove(i)
    assert len(indices)==6
    return ''.join('S' if not f else 'D' if j in indices else 'A' for j,f in enumerate(w))

def solve():
    d=json.loads((P/'design.json').read_text('utf8'))['lines']
    records={}
    for a,b in product((0,1),repeat=2):
        r=0
        for w in product((0,1),repeat=10):
            s=pattern(w,a,b)
            r+=sum(k*total(((p,1),),s) for p,k in [(0,4),(1,8),(2,4),(6,4),(7,4),(12,1)])
        records[str(a)+str(b)]=record(r,25*60**10)
        total.cache_clear()
    assert records['00']==d['fifo'] and records['11']==d['carry'] and records['01']==d['expire']
    values=[Fraction(records[k]['exact']) for k in ('00','01','10','11')]
    interaction=values[0]+values[3]-values[1]-values[2]
    records['interaction']=record(interaction.numerator,interaction.denominator)
    print(records)
    f=P/'ablate.json'
    raw=json.dumps(records,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    solve()
