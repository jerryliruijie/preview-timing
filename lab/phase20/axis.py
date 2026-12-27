"""Post-review finite-length bound with two-bit previews for every frame.
Uses all legal words, grouped by the axes and directions actually present.
"""
from audit_adaptive import np,words,P
from fractions import Fraction
from math import comb,perm
import sys,json

def maps():
    value=np.arange(3125,dtype=np.int32)
    pv=np.zeros_like(value);seen=np.zeros_like(value)
    n_h=np.zeros_like(value);n_v=np.zeros_like(value)
    for k in range(4,-1,-1):
        x=value//(5**k)%5
        axis=np.array([0,1,0,1,2],np.int32)[x]
        n_h+=axis==0;n_v+=axis==1
        seen|=(1<<x)&15
        pv=pv*3+axis
    return pv,seen,n_h,n_v

def by_start(start):
    x,y,w=words(start)
    pv,seen,n_h,n_v=maps()
    key=(pv[x]*243+pv[y])*16+(seen[x]|seen[y])
    # Key order first. For each key sort path weights in descending order.
    index=np.lexsort((-w,key))
    k=key[index]
    offset=np.nonzero(np.r_[True,k[1:]!=k[:-1]])[0]
    codes=k[offset]
    a,b=x[index[offset]],y[index[offset]]
    ch=n_h[a]+n_h[b];cv=n_v[a]+n_v[b]
    masks=codes%16
    qh=np.where(masks&5==5,2*(ch-1),1)
    qv=np.where(masks&10==10,2*(cv-1),1)
    assert np.all((qh>0)&(qv>0))
    prefix=np.r_[np.int64(0),np.cumsum(w[index])]
    right=np.minimum(offset+qh*qv,np.r_[offset[1:],len(w)])
    value=int((prefix[right]-prefix[offset]).sum())
    return dict(start=start,n=len(w),groups=len(offset),taken=int((right-offset).sum()),num=value)

def main():
    rows=[by_start(i) for i in (0,1,2,6,7,12)]
    value=Fraction(sum(row['num']*m for row,m in zip(rows,(4,8,4,4,4,1))),25*60**10)
    rho=Fraction(json.loads((P/'coarse.json').read_text())['01012']['6']['exact'])
    def limit(n):
        return sum(perm(5,k)*comb(n-1,k-1) for k in range(1,6))*rho**(n//6)
    first=next(n for n in range(1,1000) if limit(n)<1)
    assert Fraction(json.loads((P/'repeat.json').read_text())['defer']['exact'])<=value
    out=dict(bound=str(value),rate=float(value),rows=rows,first=first,unclipped10=float(limit(10)))
    print(out)
    f=P/'axis.json'
    raw=json.dumps(out,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
