"""Native replay of offline-compiled Bayes policies on an independent seed panel.
At a decision, a table index contains just the physical history and released labels."""
from delays import P,curve,json,sys
from collections import defaultdict
import stream as env
from math import sqrt
delays=(0,1,2,10)
def run_policy(images,start,d,early,policy):
    read={}
    held=None
    features=[];trace=[]
    for t,image in enumerate(images):
        features.append(env.preview(image,2))
        available=tuple(sorted(read))
        obs=tuple(read[i] if i in read else {5:0,10:1,16:2}[features[i]]
                  for i in range(t+1) if i in read or i<=t-d)
        use_latest=held is None or bool(policy[t,held,available][obs])
        j=t if use_latest else held
        trace.append(j)
        if t in ((0,2,4,5,7,9) if early else (1,3,4,6,8,9)):
            read[j]=env.D.index(env.m._decode(images[j]))
            held=None if early or t in (4,9) else (held if j==t else t)
        else:held=j
    assert len(read)==6
    word=env.best(start,features,[1<<read[j] if j in read else 31 for j in range(10)],2,0,0)
    return word,env.code(trace)
def run():
    ref=json.loads((P/'delays.json').read_text('utf8'))
    groups=defaultdict(list)
    logs={}
    for seed in range(21100000,21100512):
        xy,sha,_=env.show(seed,10)
        groups[xy].append(seed)
        logs[seed]=[xy,sha,{}]
    for (x,y),seeds in sorted(groups.items()):
        a,b=sorted((min(x,4-x),min(y,4-y)))
        rules={}
        for early,title in ((True,'immediate'),(False,'deferred')):
            rules[early]={d:{} for d in delays}
            vals=curve(5*x+y,early,rules[early])
            orbit=next(row[2] for row in ref[title]['rows'] if row[0]==5*a+b)
            assert vals==[orbit[d] for d in delays]
        print('Compiled',x,y,len(seeds),flush=True)
        for seed in seeds:
            start,sha,images=env.show(seed,10)
            assert logs[seed][:2]==[start,sha]
            policies={key+str(d):run_policy(images,start,d,early,rules[early][d])
                      for early,key in ((True,'I'),(False,'D')) for d in delays}
            truth=tuple(env.D.index(env.m._decode(image)) for image in images)
            outcomes={}
            for name,(word,trace) in policies.items():
                if word not in outcomes:
                    if outcomes:assert env.show(seed,10)[:2]==(start,sha)
                    hits,flag=env.act(word)
                    assert hits==next((i for i,(a,b) in enumerate(zip(word,truth)) if a!=b),10)
                    outcomes[word]=hits
                logs[seed][2][name]=[env.code(word),trace,outcomes[word]]
            logs[seed].append(len(outcomes))
    scores={key:[int(log[2][key][2]==10) for log in logs.values()] for key in policies}
    paired={}
    for prefix in ('I','D'):
        for a,b in [(0,1),(1,2),(0,10)]:
            diff=[i-j for i,j in zip(scores[prefix+str(a)],scores[prefix+str(b)])]
            mean=sum(diff)/len(diff)
            se=sqrt(sum((x-mean)**2 for x in diff)/511/512)
            paired[prefix+str(a)+'v'+str(b)]=[diff.count(1),diff.count(-1),mean,se]
    stats=dict(wins={key:sum(y) for key,y in scores.items()},paired=paired,plays=sum(row[-1] for row in logs.values()))
    print(stats,flush=True)
    raw=json.dumps(dict(stats=stats,logs=logs),separators=(',',':'))+'\n'
    f=P/'native.json'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as dest:dest.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    try:run()
    finally:env.m.close()
