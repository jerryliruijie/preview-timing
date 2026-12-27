"""Restore cumulatively one preview at a time, then reverse the order.
Delay of the last command is immaterial. No data-dependent choice of indices."""
from delays import curve,json,P,sys
from fractions import Fraction as F
def main():
    baseline=json.loads((P/'delays.json').read_text('utf8'))
    schedules=[]
    for order in (list(range(9)),list(reversed(range(9)))):
        schedules.extend(tuple(1 if i in order[:k] else 2 for i in range(10)) for k in range(10))
    out={}
    for title in ('immediate','deferred'):
        totals=[0]*20
        for p,k,v in baseline[title]['rows']:
            vs=curve(p,title=='immediate',schedules=schedules)
            print(title,p,flush=True)
            for off in (0,10):
                assert vs[off]==v[2] and vs[off+9]==v[1]
                assert all(vs[j+1]>=vs[j] for j in range(off,off+9))
            totals=[x+k*y for x,y in zip(totals,vs)]
        fwd,rev=[[(totals[j+1]-totals[j]) for j in range(i,i+9)] for i in (0,10)]
        rev=rev[::-1]
        out[title]={'forward':fwd,'backward':rev,'den':25*60**10}
        for arr in (fwd,rev):print([round(100*x/(25*60**10),5) for x in arr])
    raw=json.dumps(out,indent=1)+'\n'
    f=P/'restore.json'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
