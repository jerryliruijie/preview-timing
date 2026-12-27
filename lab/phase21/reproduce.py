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
    if '--native' in sys.argv:
        run('phase21/native.py')
    elif '--prior' in sys.argv:
        for cmd in ['analyze20.py','exact/verify.py','check_revision.py','design.py','adaptive.py','coarse.py']:
            run('phase20/'+cmd)
        if '--replay' in sys.argv:run('phase20/stream.py 10')
    else:
        for cmd in ['pairs.py','proof/check_sparse.py --check','lag/verify.py','transfer.py','grid_red/check.py',
                    'delays.py','restore.py','enumerate_grid.py','grid.py']:
            run('phase21/'+cmd)
    integrity()
