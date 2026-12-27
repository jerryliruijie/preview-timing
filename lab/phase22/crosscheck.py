"""Check the shared continuation solver by uncompressed clock-by-clock recursion.
All 210 leaf sets can require more than 2 GiB. No writes to the data files."""
from pathlib import Path
from itertools import product
from fractions import Fraction
import json,sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'phase21/follow'))
from spacing import solve
def main():
    data=json.loads((P/'sweep/starts.json').read_text('utf8'))
    keys=[''.join(map(str,x)) for x in product(range(1,6),repeat=6) if sum(x)==10]
    assert len(keys)==126
    if '--quick' in sys.argv:
        keys=['222211','322111','331111','421111','511111','111115']
    for p,ref in data.items():
        got=solve(int(p),keys)
        for k in keys:
            assert ref[k]==got[k],(p,k)
        print('PASS',p,len(keys)*11,flush=True)
if __name__=='__main__':
    assert __debug__
    main()
