"""Causal command-frame policies and native replays. No training or game-state reads."""
from pathlib import Path
import sys,json,hashlib,random
from itertools import product
from functools import lru_cache
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'phase19'))
import mortar as m
D=m.DIRECTIONS
assert D==('right','down','left','up','stay')
delta=((1,0),(0,1),(-1,0),(0,-1),(0,0))
moves={(x,y):[(j,(x+a,y+b)) for j,(a,b) in enumerate(delta)
             if 0<=x+a<5 and 0<=y+b<5] for x,y in product(range(5),repeat=2)}
# Codes are masks over directions. Layout bits use (x,y) in array3d.
probes=[(),((34,42),),((34,42),(41,34)),((34,42),(33,39),(34,43))]
classes=[{0:31},{0:26,1:5},{0:16,1:5,2:10},{0:16,1:5,2:8,4:2}]
def preview(image,b):
    return classes[b][sum(1<<i for i,(x,y) in enumerate(probes[b]) if (image[x,y]==255).all())]

def code(a):return ''.join('x' if x is None else '0123456789abcdefghijklmnopqrstuv'[x] for x in a)

@lru_cache(None)
def weights(b,c,z,p,e):
    # Independent class-label noise p before scheduling, direction noise e before
    # suppression. An empty report says that the noisy label belongs to set z.
    q=len(classes[b])
    return tuple((1 if q==1 else (100-p)*(q-1) if c>>j&1 else p) *
          (4*(100-e)*(z>>j&1)+e*(z.bit_count()-(z>>j&1))) for j in range(5))

def best(start,features,allowed,b,p,e):
    # Max product scaled by constants per time step. Equal scores favor
    # lexicographically first sequence under the direction order D.
    live={start:(1,())}
    for c,z in zip(features,allowed,strict=True):
        nxt={}
        w=weights(b,c,z,p,e)
        for v,(score,seq) in live.items():
            scale=score*(60//len(moves[v]))
            for j,u in moves[v]:
                value=scale*w[j]
                if not value:continue
                word=seq+(j,)
                if u not in nxt or value>nxt[u][0] or (value==nxt[u][0] and word<nxt[u][1]):
                    nxt[u]=value,word
        live=nxt
    return min(live.values(),key=lambda row:(-row[0],row[1]))[1]

def conditions(n):
    for mode,rule in [('all','seq'),('new','seq'),('new','pair')]:
        yield mode,rule,1,0,0,0,0
    if n!=10:return
    for mode in ('all','new'):
        for k,b,carry,rule in product((1,2),(0,1,2,3),(0,1),('fifo','wide')):
            yield mode,rule,k,b,carry,0,0
        for p,e in [(0,5),(0,15),(5,0),(5,5),(5,15)]:
            yield mode,'seq',1,0,0,0,e if not p else 0  # deduplicated below
            for rule in ('fifo','wide'):
                yield mode,rule,1,2,1,p,e
        for k,carry in product((1,2),(0,1)):
            for rule in ('last','aware'):
                yield mode,rule,k,2,carry,0,0
        # Preview-only decoder. No scheduled full reads.
        yield mode,'skip',1,2,0,0,0

def name(args):
    mode,rule,k,b,carry,p,e=args
    return f'{mode}.{rule}.{k}{b}{carry}.{p}.{e}'

def decide(frames,start,coins,mode,rule,k,b,carry,p,e):
    n=len(frames)
    if rule=='seq':clock={4*i+3 for i in range(n)}
    elif rule=='pair':
        clock={4*i+j for i in range(1,n,2) for j in (0,1)}
        if n%2:clock.add(4*n-1)
    elif rule=='skip':clock=set()
    else:clock={3+carry,11+carry,19,23+carry,31+carry,39}
    filt=0
    features=[]
    allowed=[31]*n
    pool={}
    trace=[];evicted=[]
    def width(i):
        if rule=='aware' and mode=='new':
            return (features[i]&~filt).bit_count()+int(bool(features[i]&filt))
        return features[i].bit_count() if rule in ('wide','aware') else 0
    for t in range(4*n):
        if t%4==0:
            i=t//4
            pool[i]=frames[i]
            u,a,_,_=coins[i]
            c=preview(pool[i],b)
            if u<p:
                others=[x for x in classes[b].values() if x!=c]
                c=others[a%len(others)]
            features.append(c)
        if t in clock:
            if rule in ('last','pair'):i=max(pool)
            else:i=max(pool,key=lambda x:(width(x),-x))
            token=D.index(m._decode(pool.pop(i)))
            _,_,u,a=coins[i]
            if u<e:token=(token+1+a)%5
            z=(filt if mode=='new' and filt>>token&1 else 1<<token)
            allowed[i]=z
            trace.append((i,None if mode=='new' and filt>>token&1 else token))
            filt|=1<<token
        if len(pool)>k:
            i=min(pool,key=lambda x:(width(x),-x if rule=='last' else x))
            pool.pop(i)
            evicted.append(i)
        assert len(pool)<=k
    assert len(trace)==len(clock) and not pool.keys() & {i for i,_ in trace}
    if len(clock)==6 and n==10:
        assert len(evicted)>=2 and len(evicted)+len(pool)==4
    assert all(0<=t-4*i<=39 for t,(i,_) in zip(sorted(clock),trace,strict=True))
    word=best(start,features,allowed,b,p,e)
    return word,[code(i for i,_ in trace),code(v for _,v in trace),code(features),code(evicted)]

def actions(word):
    face=0
    for j,d in enumerate(word):
        seq=[]
        if d!=4:
            goal=(3,2,1,0)[d]
            turns=(goal-face)%4
            seq=([2] if turns==3 else [1]*turns)+[3]
            face=goal
        yield from seq
        yield from [0]*((7 if j==0 else 6)-len(seq))
        if j+1<len(word):yield from (0,0)

def show(seed,n):
    game=m._environment()
    im,_=game.reset(seed=seed,options={'command_count':[n]})
    frames=[]
    for t in range(4*n):
        if t%4==0:frames.append(im.copy())
        if t==3:start=m._spawn(im)
        if t<4*n-1:
            im,r,done,limit,_=game.step(0)
            assert not (r or done or limit)
    sha=hashlib.sha256(b''.join(f.tobytes() for f in frames)).hexdigest()
    return start,sha,frames

def act(word):
    hits=0
    for action in actions(word):
        _,r,done,limit,info=m._environment().step(action)
        hits+=int(r>0)
        if done or limit:break
    assert done and not limit
    return hits,int(info['success'])

def episode(seed,n,opts):
    start,sha,frames=show(seed,n)
    rng=random.Random(seed+713195)
    coins=[(rng.randrange(100),rng.randrange(12),rng.randrange(100),rng.randrange(4)) for _ in frames]
    # The runner has all display frames. The online loop offers arrivals
    # strictly in time order. The evaluator alone sees the unfiltered word.
    decisions=[decide(frames,start,coins,*opt) for opt in opts]
    truth=tuple(D.index(m._decode(f)) for f in frames)
    assert truth==decisions[0][0]
    for im,x in zip(frames,truth):
        assert all(preview(im,b)>>x&1 for b in range(4))
    replays={}
    for word,_ in decisions:
        if word in replays:continue
        if replays:assert show(seed,n)[:2]==(start,sha)
        hits,flag=act(word)
        assert hits==next((i for i,(a,b) in enumerate(zip(word,truth)) if a!=b),n)
        replays[word]=[hits,flag]
    return [seed,start,sha,{code(w):v for w,v in replays.items()},[[code(w)]+tr for w,tr in decisions]]

def run(n):
    opts=list(dict.fromkeys(conditions(n)))
    seeds=range(20100000+1000*n,20100000+1000*n+512)
    rows=[]
    try:
        for seed in seeds:
            rows.append(episode(seed,n,opts))
            if len(rows)%128==0:print(n,len(rows),flush=True)
    finally:m.close()
    data=dict(n=n,conditions=list(map(name,opts)),records=rows)
    raw=json.dumps(data,separators=(',',':'))+'\n'
    f=P/f'run{n}.json'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as out:out.write(raw)
    else:assert f.read_text('utf8')==raw
    print('PASS',n,len(opts),sum(len(row[3]) for row in rows),flush=True)
if __name__=='__main__':
    assert __debug__
    for arg in sys.argv[1:]:
        if arg.isdigit():run(int(arg))
