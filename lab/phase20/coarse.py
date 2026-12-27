"""A block bound for any noninjective command preview. Standard library only."""
from design import scale,M,states,record
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent
def block(code,length):
    # Reveal preview and endpoint of each block freely. Sum the largest
    # path mass for every such report. Use the worst starting cell.
    a=[]
    for start in states:
        values={(start,0):1}
        for _ in range(length):
            new=defaultdict(int)
            for (x,vis),weight in values.items():
                for j,y in M[x]:
                    obs=(y,vis*5+code[j])
                    new[obs]=max(new[obs],weight*scale[x])
            values=new
        a.append(sum(values.values()))
    return record(max(a),60**length)
def run():
    codes=['01234','01012','01023','01011','00000']
    for i,j in combinations(range(5),2):
        codes.append(''.join(str(i if k==j else k) for k in range(5)))
    data={c:{str(b):block(list(map(int,c)),b) for b in (2,4,6)} for c in codes}
    assert data['01234']['6']['rate']==1
    assert max(data[c]['6']['rate'] for c in codes[1:])<=1-5**(-6)
    print({c:data[c]['6']['rate'] for c in codes})
    f=P/'coarse.json'
    raw=json.dumps(data,indent=1)+'\n'
    if '--write' in sys.argv:
        with f.open('x',encoding='utf8',newline='\n') as s:s.write(raw)
    else:assert f.read_text('utf8')==raw
if __name__=='__main__':
    assert __debug__
    run()
