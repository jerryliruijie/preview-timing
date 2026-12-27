"""Exact calculations and optional native replay. Run inside the released bundle."""
from pathlib import Path
import subprocess,sys,json,hashlib
root=Path(__file__).resolve().parents[2]
def integrity():
    path=root/'files.sha256.json'
    if path.exists():
        records=json.loads(path.read_text('utf8'))
        for k,v in records.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v,k
        print('PASS archive',len(records),flush=True)
def run(cmd):
    k,*args=cmd.split()
    result=subprocess.run([sys.executable,'-s','-B','-X','utf8',str(root/'lab'/k),*args],
        cwd=root,capture_output=True,encoding='utf8',errors='replace')
    if result.returncode:
        print(result.stdout,result.stderr)
        result.check_returncode()
    print('PASS',cmd,flush=True)
if __name__=='__main__':
    assert __debug__
    integrity()
    for cmd in ('phase21/follow/paired.py','phase21/follow/bridge.py','phase22/match.py','phase22/choice.py','phase22/policy_audit.py',
                'phase22/context/context_check.py','phase22/sweep/stats.py','phase22/compare.py',
                'phase22/longer.py','phase22/diagnostic/check.py --compare-only','phase22/single.py'):
        run(cmd)
    if '--grid' in sys.argv:
        for cmd in ('phase22/sweep/sweep.py --workers 2','phase22/stress/stress.py --workers 2',
                    'phase22/diagnostic/check.py --workers 2','phase22/diagnostic/eleven.py','phase22/crosscheck.py'):
            run(cmd)
    integrity()
