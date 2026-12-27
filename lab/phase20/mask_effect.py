"""Decompose timing effect over same masks and starts in primal probabilities."""
from repeat import score,selected,P,sys,json,product
from design import total,record
from fractions import Fraction as F

def exact():
    flat=json.loads((P/'repeat.json').read_text('utf8'))
    full=json.loads((P/'design.json').read_text('utf8'))['lines']
    results={}
    for mode in ('all','new'):
        rows=[]
        for w in product((0,1),repeat=10):
            vals=[]
            for rule in ('now','defer'):
                seq=selected(w,rule)
                v=0
                for x,k in ((0,4),(1,8),(2,4),(6,4),(7,4),(12,1)):
                    vec=((x,1),)
                    q=(total(vec,''.join('SAD'[a] for a in seq)) if mode=='all' else score(vec,0,seq))
                    v+=k*q
                vals.append(v)
            rows.append([''.join(map(str,w)),*vals])
        gain=sum(max(0,b-a) for _,a,b in rows)
        loss=sum(max(0,a-b) for _,a,b in rows)
        nplus=sum(a<b for _,a,b in rows);nminus=sum(a>b for _,a,b in rows)
        den=25*60**10
        for j,key in enumerate(('now','defer')):
            ref=flat[key] if mode=='new' else full[('expire','carry')[j]]
            assert str(F(sum(r[1+j] for r in rows),den))==ref['exact']
        out=dict(pos=nplus,neg=nminus,tie=1024-nplus-nminus,gain=gain/den,loss=loss/den)
        print(mode,out,flush=True)
        results[mode]=dict(out,rows=rows)
    w='0110010101'
    _,a,b=next(z for z in results['new']['rows'] if z[0]==w)
    assert a>b
    def enumerate_words(x,y,i,t):
        if i==len(w):return t
        moves=[(x+dx,y+dy) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)] if 0<=x+dx<5 and 0<=y+dy<5]
        r=t*(60//(1+len(moves)))
        return sum(enumerate_words(X,Y,i+1,r) for X,Y in (moves if int(w[i]) else [(x,y)]))
    mass=sum(enumerate_words(x,y,0,1) for x,y in product(range(5),repeat=2))
    results['example']=[w,a,b,mass,a/mass,b/mass]
    print(results['example'])
    return results
if __name__=='__main__':
    assert __debug__
    f=P/'mask_effect.json'
    raw=json.dumps(exact(),separators=(',',':'))+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
