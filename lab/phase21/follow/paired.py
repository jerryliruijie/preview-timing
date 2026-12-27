"""Reconstruct the paired contrasts and approximate 97.5% intervals in Section 4."""
from pathlib import Path
import statistics,math,json
a=json.loads(Path(__file__).resolve().parents[1].joinpath('native.json').read_text('utf8'))
for key in ('I','D'):
    zs=[]
    for seed,(_,_,t,_) in a['logs'].items():
        x,y,z=(int(t[key+suffix][2]==10) for suffix in '012')
        zs.append(2*y-x-z)
    assert len(zs)==512
    mean=100*statistics.mean(zs)
    width=100*2.241402727604947*statistics.stdev(zs)/math.sqrt(len(zs))
    result=[round(n,2) for n in (mean,mean-width,mean+width)]
    print(key,result)
    assert result==([16.41,8.56,24.25] if key=='I' else [15.43,8.89,21.97])
