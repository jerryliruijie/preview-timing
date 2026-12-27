"""Two-bit previews, upper bound by granting all signs on one axis.
Group per preview string before taking the smaller of two oracle values.
On the remaining axis, any deterministic adaptive policy has a common
first probe given the oracle. For each initial sign there are at most
(c-1) histories with both signs, and at most one constant-sign word.
"""
from axis import words,maps,np,P,sys,json,Fraction
from math import comb
def solve(x,y,w,which):
    pv,seen,dh,dv=maps()
    a=np.arange(3125,dtype=np.int32)
    signs=np.zeros_like(a)
    for i in range(5):
        digit=(a//(5**i))%5
        signs+=np.int32(digit==which+2)*(1<<i)
    cue=pv[x]*243+pv[y]
    ch=dh if which else dv
    both=(10 if which==0 else 5)
    varying=((seen[x]|seen[y])&both)==both
    # Per preview and complete signs of the given axis. Constant-sign
    # words on the other axis all survive. Varying words compete for quota.
    key=cue*1024+signs[x]*32+signs[y]
    base=np.zeros(3**10,dtype=np.int64)
    np.add.at(base,cue[~varying],w[~varying])
    choose=np.flatnonzero(varying)
    i=choose[np.lexsort((-w[choose],key[choose]))]
    starts=np.flatnonzero(np.r_[True,key[i[1:]]!=key[i[:-1]]])
    fi=i[starts]
    cap=2*(ch[x[fi]]+ch[y[fi]]-1)
    assert cap.min()>0
    until=np.minimum(starts+cap,np.r_[starts[1:],len(i)])
    pref=np.r_[np.int64(0),np.cumsum(w[i])]
    np.add.at(base,cue[fi],pref[until]-pref[starts])
    return base

def main():
    times=0;rows=[]
    for p,m in zip([0,1,2,6,7,12],[4,8,4,4,4,1]):
        x,y,w=words(p)
        value=int(np.minimum(solve(x,y,w,0),solve(x,y,w,1)).sum())
        rows.append(value);times+=m*value
    t=Fraction(times,25*60**10)
    r={'bound':str(t),'rate':float(t),'values':rows}
    print(r)
    f=P/'oracle_axis.json'
    raw=json.dumps(r,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
