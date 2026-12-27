"""Bound adaptive recovery even with all two-bit previews via product majorants.
After factoring the weights, optimal full-query MAP values multiply across axes.
One axis sees sign changes until both signs have appeared. Remaining queries
are then uninformative. Horiz/vertical schedules are fixed by the given preview.
"""
from functools import lru_cache
from itertools import product
from fractions import Fraction
from math import comb
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent

@lru_cache(None)
def one(mask,start,kind):
    # Positions and times in this file count from zero. mask encodes move
    # ticks on this axis, the other ticks leave its position unchanged.
    a,b=((5,4),(4,3))[kind]
    words=[(0,start,1)]
    index=1
    for i in range(10):
        words=[(w,x,z*(a if x in (0,4) else b)) for w,x,z in words]
        if (mask>>i)&1:
            words=[(w+j*index,x+dx,z) for w,x,z in words for j,dx in ((0,-1),(1,1)) if 0<=x+dx<5]
            index*=2
    if index==1:return words[0][2]
    # For each first sign s, let d be positions of the other sign.
    # candidate[q,j] = best mass among words matching s on q, different on j.
    full=index-1
    first=[0]*index
    for s in (0,1):
        weights=[0]*index
        for w,x,z in words:weights[w if s==0 else w^full]=z
        V=[0]*index
        V[0]=weights[0]
        # Dynamic program indexed by remaining untested positions.
        for left in range(1,full):
            t=left
            while t:
                bit=t&-t;t-=bit
                best=0
                sub=left^bit
                while True:
                    if weights[sub|bit]>best:best=weights[sub|bit]
                    if not sub:break
                    sub=(sub-1)&(left^bit)
                V[left]=max(V[left],best+V[left^bit])
        for k in range(mask.bit_count()):
            first[k]+=V[full^(1<<k)]
    return max(first)

def main():
    # True integer multipliers are 20, 15, 12. The two product envelopes
    # are exact at corners and interiors and use 15 or 16 at other edges.
    rows=[];total=0
    for x,y,m in ((0,0,4),(0,1,8),(0,2,4),(1,1,4),(1,2,4),(2,2,1)):
        value=0
        for h in range(1024):
            v=1023^h
            left=one(h,x,0);right=one(h,x,1)
            while True:
                value+=min(left*one(v,y,1),right*one(v,y,0))
                if v==0:break
                v=(v-1)&(1023^h)
        rows.append(value);total+=m*value
        print(x,y,value/60**10,flush=True)
    q=Fraction(total,25*60**10)
    r=dict(bound=str(q),rate=float(q),rows=rows)
    print(r)
    f=P/'product_bound.json'
    raw=json.dumps(r,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    main()
