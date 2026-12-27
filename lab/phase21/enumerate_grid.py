"""Independent audit using complete words, no Markov compression. Collapse
physical histories in reverse in arrays indexed by the images' revealed labels.
Two tensor conventions share only enumeration of the leaves."""
from pathlib import Path
from functools import cache
import sys,json
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'phase20'))
from audit_adaptive import words,lut,np
def check(p,clock):
    x,y,w=words(p)
    # E means a read on arrival, L a read after retention, - no read.
    code='L-L-LL-L-L' if clock=='immediate' else '-E-EL-E-EL'
    def vmax(choices):
        a,b=zip(*choices)
        return np.maximum.reduce(a),np.maximum.reduce(b)
    def merge_sign(value,index):
        return np.stack([np.take(value,j,axis=index)+np.take(value,j+2,axis=index)
                         for j in (0,1)]+[np.take(value,4,axis=index)],axis=index)
    @cache
    def leaf(I):
        a,b=lut(I)
        v=np.zeros(5**6*81,np.int64)
        np.maximum.at(v,a[x]+b[y],w)
        v=v.reshape((5,)*6+(3,)*4)
        perm=I+tuple(i for i in range(10) if i not in I)
        return v.transpose(np.argsort(perm)),v.sum(axis=(6,7,8,9))
    @cache
    def process(i,saved,I):
        if i==10:
            assert len(I)==6
            return leaf(I)
        pool=([saved] if saved!=-1 else [])+[i]
        choices=[]
        for j in pool:
            if code[i]=='-':
                choices.append(process(i+1,j,I))
            else:
                child=tuple(sorted(I+(j,)))
                carry=next((k for k in pool if k!=j),-1) if code[i]=='E' else -1
                a,b=process(i+1,carry,child)
                choices.append((merge_sign(a,j),b.sum(axis=child.index(j))))
        a,b=vmax(choices)
        return a.sum(axis=i),b
    a,b=process(0,-1,())
    print(clock,p,len(w),leaf.cache_info(),int(a),int(b),flush=True)
    process.cache_clear()
    leaf.cache_clear()
    return int(a),int(b)
if __name__=='__main__':
    assert __debug__
    baseline=json.loads((P/'grid.json').read_text('utf8'))
    for k in ('immediate','deferred'):
        for p,_,b,_,a in baseline[k]['rows']:
            assert check(p,k)==(a,b)
    print('PASS. Both optima on both clocks for all six start orbits.')
