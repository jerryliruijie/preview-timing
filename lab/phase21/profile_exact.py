"""Separate engineering note. Profile a fresh Windows process running delays.py."""
from pathlib import Path
import json,time,subprocess,sys,ctypes
P=Path(__file__).resolve().parent
class Counters(ctypes.Structure):
    _fields_=[('cb',ctypes.c_ulong),('pageFaults',ctypes.c_ulong),
              ('peak',ctypes.c_size_t),('working',ctypes.c_size_t),
              ('pp',ctypes.c_size_t),('p',ctypes.c_size_t),('pn',ctypes.c_size_t),
              ('n',ctypes.c_size_t),('usage',ctypes.c_size_t),('pusage',ctypes.c_size_t)]
def run():
    t=time.perf_counter()
    proc=subprocess.Popen([sys.executable,'-s','-B','-X','utf8',str(P/'delays.py')],stdout=subprocess.DEVNULL)
    peak=0
    while proc.poll() is None:
        c=Counters();c.cb=ctypes.sizeof(c)
        if ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(int(proc._handle)),ctypes.byref(c),c.cb):
            peak=max(peak,c.peak)
        time.sleep(.1)
    assert proc.wait()==0 and peak>0
    record={'seconds':time.perf_counter()-t,'peak_working_set_bytes':peak,'seconds_tick':0.1,
            'configs':132,'job':'delays.py all 6 start orbits, 11 delays, 2 clocks including enumeration'}
    print(record)
    (P/'profile.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
if __name__=='__main__':run()
