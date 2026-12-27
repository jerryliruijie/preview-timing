"""Independent audit of delayed preview disclosure via flat word enumeration.
An array position encodes precise answers in chronological order then the
remaining four previews. No Viterbi pruning or recursive vector merging.
"""
from pathlib import Path
from itertools import combinations
import json,sys
from fractions import Fraction as F
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'tmp/phase2-lib'))
import numpy as np

def words(start):
    dx=[1,0,-1,0,0]
    dy=[0,1,0,-1,0]
    moves=[]
    for x in range(5):
        for y in range(5):
            moves.append([5*(x+a)+y+b if 0<=x+a<5 and 0<=y+b<5 else -1 for a,b in zip(dx,dy)])
    nxt=np.asarray(moves,dtype=np.int32)
    path=np.array([0],np.int32)
    cell=np.array([start],np.int32)
    w=np.array([1],np.int64)
    step=60//np.sum(nxt>=0,axis=1)
    for _ in range(10):
        i,j=np.nonzero(nxt[cell]>=0)
        w=(w*step[cell])[i]
        path=path[i]*5+j.astype(np.int32)
        cell=nxt[cell[i],j]
    assert w.sum()==60**10
    return path//3125,path%3125,w

def lut(indices):
    idx=tuple(indices)+tuple(j for j in range(10) if j not in indices)
    a=np.arange(3125,dtype=np.int32)
    lookup=np.zeros((2,len(a)),np.int32)
    for k,i in enumerate(idx):
        digit=a//(5**(4-i%5))%5
        lookup*=5 if k<6 else 3
        lookup[i//5]+=digit if k<6 else np.array([0,1,0,1,2],np.int32)[digit]
    return lookup

def main():
    data=json.loads((P/'adaptive.json').read_text('utf8'))
    static=json.loads((P/'design.json').read_text('utf8'))['static']
    masks={cs:lut(cs) for cs in combinations(range(10),6)}
    mass=0;walks=0
    for rec in data['rows']:
        start=rec['group'][0]
        x,y,w=words(start);walks+=len(w)
        h={}
        for cs,(left,right) in masks.items():
            ix=left[x]+right[y]
            a=np.zeros(5**6*81,np.int64)
            np.maximum.at(a,ix,w)
            b=a.reshape(-1,81).sum(axis=1)
            assert b.sum()==static[''.join(map(str,cs))][start]
            h[cs]=b
        # Propagate the value of one next measurement to all parent assignments.
        for k in range(6,0,-1):
            u={}
            for c,v in h.items():
                for j in range(k):
                    parent=c[:j]+c[j+1:]
                    opt=v.reshape(5**j,5,-1).sum(axis=1).reshape(-1)
                    if k==1:assert int(opt[0])==rec['first'][c[0]]
                    if parent not in u:u[parent]=opt
                    else:np.maximum(u[parent],opt,out=u[parent])
            h=u
        assert int(h[()][0])==rec['best']
        mass+=int(h[()][0])*len(rec['group'])
        print('PASS',start,len(w),rec['best'],flush=True)
    prob=F(mass,25*60**10)
    assert str(prob)==data['rates']['best']['exact'] and walks==18473786
    print('PASS',walks,prob,float(prob))
if __name__=='__main__':
    assert __debug__
    main()
