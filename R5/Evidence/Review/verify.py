"""Recompute Tables S16e and S19e-g using only the accompanying files."""
from pathlib import Path
import tempfile,sys,subprocess,csv,math
here=Path(__file__).resolve().parent
def load(p):
 with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.reader(f))
def same(a,b):
 if a==b:return True
 try:return math.isclose(float(a),float(b),abs_tol=1e-7,rel_tol=1e-9)
 except ValueError:return False
with tempfile.TemporaryDirectory() as d:
 for name in ('recheck','extra_checks'):
  subprocess.run([sys.executable,'-I','-B',str(here/(name+'.py')),str(here.parents[1]),d],check=True)
 for fn in ('cluster_sensitivity','refit','matched_dev','switch_counts'):
  p=fn+'.csv'
  u,v=load(here/p),load(Path(d)/p)
  if len(u)!=len(v) or any(len(a)!=len(b) or not all(same(x,y) for x,y in zip(a,b)) for a,b in zip(u,v)):raise ValueError(p)
  print('OK',p,len(v)-1,'rows')
