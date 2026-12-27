"""Extra checks in the revision. Use reproduce.py --full for the base results."""
from pathlib import Path
import subprocess,sys,hashlib,json
P=Path(__file__).resolve().parent
def run(name,needle=None):
    args=['node'] if name.endswith('.js') else [sys.executable,'-s','-B','-X','utf8']
    c=subprocess.run(args+[str(P/name)],capture_output=True,encoding='utf8',errors='replace')
    if c.returncode:print(c.stderr,c.stdout);c.check_returncode()
    if needle is not None:assert all(q in c.stdout for q in needle),name
    print('PASS',name,flush=True)
if __name__=='__main__':
    assert __debug__
    lock=P.parents[1]/'files.sha256.json'
    if lock.exists():
        hashes=json.loads(lock.read_text('utf8'))
        for name,h in hashes.items():
            assert hashlib.sha256((lock.parent/name).read_bytes()).hexdigest()==h,name
        print('PASS package',len(hashes),'files')
    run('factorcheck/joint.js',['4809106743992179/8748000000000000'])
    run('joint_verify.py',['4809106743992179/8748000000000000'])
    run('factorcheck/short_check.py',['length 6 matches'])
    run('factorcheck/six.js',['67818453','8374708504506320892','9268158720404652264'])
    run('factorcheck/recheck.py',['15732657761286077/26244000000000000'])
    for cmd in ('ablate','repeat','mask_effect','axis','oracle_axis','product_bound','audit_adaptive'):
        run(cmd+'.py')
    print('All additional checks passed.')
