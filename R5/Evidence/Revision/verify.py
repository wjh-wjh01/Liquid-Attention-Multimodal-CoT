"""Recompute all observations into a temporary directory, then compare every archived file."""
from pathlib import Path
import sys,subprocess,hashlib,json,tempfile
if not __debug__:raise RuntimeError('Run without -O')
p=Path(__file__).resolve().parent
assert hashlib.sha256((p/'switch.py').read_bytes()).hexdigest()==json.loads((p/'origins.json').read_bytes())['switch.py']
with tempfile.TemporaryDirectory() as tmp:
 subprocess.run([sys.executable,'-I','-B',str(p/'compute.py'),str(p.parents[1]),tmp],check=True,stdout=subprocess.DEVNULL)
 a=Path(tmp)
 def files(folder):return {v.name:v.read_bytes()for v in folder.iterdir() if v.is_file()}
 assert files(a)==files(p/'results')
 assert json.loads((a/'results.json').read_bytes())==json.loads((p/'reference.json').read_bytes())
 subprocess.run([sys.executable,'-I','-B',str(p/'follow.py'),str(p.parents[1]),str(a/'paired')],check=True)
 assert files(a/'paired')==files(p/'paired')
 assert (a/'paired/transitions.json').read_bytes()==(p/'follow_reference.json').read_bytes()
 print('Verified S5a, S10a, S16a through S16d and Fig. S3. Six times, both solvers, 443 shared trials and 57 paired template groups.')
