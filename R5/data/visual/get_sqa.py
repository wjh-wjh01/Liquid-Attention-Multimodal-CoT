from pathlib import Path
from urllib.request import urlopen,Request
from concurrent.futures import ThreadPoolExecutor
import time,hashlib,json,sys
U='https://huggingface.co/datasets/derek-thomas/ScienceQA/resolve/main/data/'
urls={'test.parquet':U+'test-00000-of-00001-f0e719df791966ff.parquet','train.parquet':U+'train-00000-of-00001-1028f23e353fbe3e.parquet','validation.parquet':U+'validation-00000-of-00001-6c7328ff6c84284c.parquet'}
urls.update({k:'https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/'+k for k in ['problems.json','pid_splits.json']})
def sha(f):
 with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def grab(name):
 f=Path('raw')/name
 for it in range(3):
  if f.is_file():return sha(f)
  try:
   temp=f.with_suffix('.download')
   with urlopen(urls[name],timeout=60) as r, temp.open('wb') as dest:
    total=int(r.headers.get('Content-Length',0))
    for buf in iter(lambda:r.read(1048576),b''):dest.write(buf)
   if total: assert temp.stat().st_size==total
   if name.endswith('.parquet'):
    with temp.open('rb') as src:
     assert src.read(4)==b'PAR1'
     src.seek(-4,2);assert src.read()==b'PAR1'
   else:json.loads(temp.read_bytes())
   temp.replace(f);print(name,f.stat().st_size,flush=True);return sha(f)
  except Exception as e:print(name,it,str(e)[:120],flush=True);time.sleep(1+it)
 raise ValueError(name)
if __name__=='__main__':
 Path('raw').mkdir(exist_ok=True)
 with ThreadPoolExecutor(4) as p: results=dict(zip(urls,p.map(grab,urls)))
 path=Path('input_hashes.json')
 if path.exists():assert results==json.loads(path.read_text())
 else:path.write_text(json.dumps(results,indent=2))
 print(results)
