"""Recompute trace checks, paired differences and an optimistic post-hoc comparator."""
import json,sys,math
from pathlib import Path
from itertools import combinations
from collections import Counter
P=Path(__file__).resolve().parent
def read(f):return json.loads((P/f).read_text(encoding='utf8'))
def compare(a,b):
    win,loss=map(sum,zip(*((x>y,x<y) for x,y in zip(a,b,strict=True))))
    n=len(a);t=win+loss
    # Paired normal interval with z=2.2414 for two primary comparisons
    z=2.241402727604947
    mean=(win-loss)/n
    width=z*math.sqrt(max(0,(t/n-mean**2)/(n-1)))
    return dict(w=win,l=loss,t=n-t,pp=round(100*mean,3),
        normal975=[round(100*q,3) for q in (mean-width,mean+width)],
        sign=min(1,2*sum(math.comb(t,i) for i in range(min(win,loss)+1))/2**t))
def table(n):
    obj=read('run%d.json'%n)
    labels,records=obj['conditions'],obj['records']
    assert len(records)==512 and len(set(labels))==len(labels)
    assert [r[0] for r in records]==list(range(20100000+n*1000,20100512+n*1000))
    data={};good={}
    for i,label in enumerate(labels):
        counts=[];drops=[];wrong=0
        for seed,xy,sha,plays,decisions in records:
            truth=decisions[0][0]
            word,order,tok,prev,drop=decisions[i]
            assert len(word)==len(truth)==len(prev)==n
            assert not set(order)&set(drop) and len(set(order))==len(order)==len(tok)
            assert len(set(drop))==len(drop)
            assert all(int(j,32)<n for j in order+drop)
            hits,info=plays[word]
            assert hits==next((i for i in range(n) if word[i]!=truth[i]),n)
            wrong+=int((hits==n)!=info)
            counts.append(hits);drops.append(len(drop))
        good[label]=[x==n for x in counts]
        data[label]=dict(success=counts.count(n),mean=sum(counts)/512,info_errors=wrong,
                         evicted=[min(drops),max(drops)],prefix=sorted(Counter(counts).items()))
    assert data[labels[0]]['success']==512
    pairs={'pair-seq':compare(good[labels[2]],good[labels[1]])}
    if n==10:
        for mode in ('all','new'):
            for a,b in [('wide.121','fifo.121'),('wide.121','wide.120'),('wide.221','wide.121'),
                        ('aware.121','wide.121'),('aware.121','fifo.121'),('wide.120','fifo.120')]:
                l,r=[good[mode+'.'+label+'.0.0'] for label in (a,b)]
                pairs[mode+'.'+a+'-'+b]=compare(l,r)
        for a in labels:
            if '.wide.121.' in a:pairs[a+'-fifo']=compare(good[a],good[a.replace('wide','fifo')])
    return dict(n=n,native=sum(len(r[3]) for r in records),data=data,pairs=pairs)

def passive():
    # Exploratory counterfactuals. Let every static set keep six directions, even
    # if no physical schedule fits. Always give the decoder all preview codes.
    from stream import best
    obj=read('run10.json')
    i=obj['conditions'].index('all.wide.121.0.0')
    trial=[(tuple(start),tuple(int(x,32) for x in d[i][3]),tuple(map(int,d[0][0])),
            d[i][0]==d[0][0]) for _,start,_,_,d in obj['records']]
    rows={}
    for c in combinations(range(10),6):
        passive=[best(start,pv,[1<<y if j in c else 31 for j,y in enumerate(truth)],2,0,0)==truth
                 for start,pv,truth,_ in trial]
        rows[''.join(map(str,c))]=dict(hits=sum(passive),**compare([r[3] for r in trial],passive))
    high=max(rows,key=lambda k:rows[k]['hits'])
    largest=max(rows[k]['sign'] for k in rows)
    assert len(rows)==210
    return dict(best=high,highest=rows[high],max_p=largest,bonferroni=min(1,210*largest),rows=rows)
def spatial():
    # If the decoded side bit is symmetrically flipped, the unmodified decision
    # flips. Conditional expectation over this noise on the 256 paired routes.
    pos=read('../phase19/native-coordinates.json')
    rec=read('../phase19/native.json')['records']
    assert len(pos)==len(rec)==256
    for a,r in zip(pos,rec):
        tr=r['trials']
        assert a['frames_sha']==tr['new_position']['frames_sha']
        assert a['turn']==int(a['wide_x'][a['target']]>3)==tr['new_north']['turn']
        assert a['turn'] in (0,1) and tr['new_position']['success']==1
        assert tr['new_wide']['success']==1-a['turn']
    return {str(p):1-p/100 for p in (0,5,15,25,50)}
def main():
    out=dict(series=[table(n) for n in (3,5,7,10,12,16)],spatial=spatial(),passive=passive())
    f=P/'results.json'
    raw=json.dumps(out,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as s:s.write(raw)
    else:assert f.read_text('utf8')==raw
    print('PASS',sum(x['native'] for x in out['series']),out['series'][3]['pairs'])
    print({k:v for k,v in out['passive'].items() if k!='rows'})
if __name__=='__main__':
    assert __debug__
    main()
