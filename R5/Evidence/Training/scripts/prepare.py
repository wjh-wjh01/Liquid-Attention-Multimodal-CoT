import hashlib,io,json,sys,collections,datetime,os,itertools
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from ctmcot.data import save_jsonl,load,disjoint,prompt,draw,suffix
from prepare_data import convert
from ctmcot.config import Config
root=Path.cwd()
old=Path(os.environ['SCIENCEQA_DIR']).resolve()
out=Path(sys.argv[1]);out.mkdir()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
assert __debug__ and out.resolve().is_relative_to(root)
meta=read(Path(__file__).resolve().parents[1]/'input-sources.json')
ref=old/'problems.json';splits=old/'pid_splits.json'
assert sha(ref)==meta['official_problems_sha256'] and sha(splits)==meta['origins']['official_split_sha256']
truth=read(ref);ids=read(splits)
assert len(truth)==21208
report=dict(source=meta,scope='ScienceQA, official image-bearing multiple choice items. Preserve test first, then validation, then train. Group by image dimensions and decoded RGB. Retain repeated stimulus within split. No outcome-based filtering.',partitions={})
seen={};panels={};removed=[];images=out/'images';images.mkdir()
for role,part in [('test','test'),('dev','val'),('train','train')]:
 source=meta['panels'][role];p=old/Path(source['full_file']).name
 assert sha(p)==source['sha256']
 pf=pq.ParquetFile(p);used=collections.Counter();excluded=collections.Counter();rows=[];checks=[];idx=0
 for group in pf.iter_batches(batch_size=64,use_threads=False):
  for rec in group.to_pylist():
   i=idx;index=ids[part][i];idx+=1
   tr=truth[index]
   assert tr['split']==part and all(rec[k]==tr[k] for k in ['question','choices','hint','answer','solution'])
   buf=(rec['image'] or {}).get('bytes')
   assert bool(buf)==bool(tr.get('image'))
   if not buf:
    excluded['no_image']+=1;removed.append(dict(role=role,id=index,reason='no_image'));continue
   with Image.open(io.BytesIO(buf)) as im:
    v=im.convert('RGB');h=hash_bytes(str(v.size).encode()+v.tobytes())
   if h in seen and seen[h]!=role:
    excluded['shared_with_'+seen[h]]+=1;removed.append(dict(role=role,id=index,reason='shared_with_'+seen[h],rgb_sha256=h));continue
   seen[h]=role;used[h]+=1
   img=images/(index+'.png')
   img.write_bytes(buf)
   entry=convert('ScienceQA',tr,index,{index:[str(img.relative_to(out))]},{index:'ScienceQA:rgb:'+h},training=role=='train')
   rows.append(entry)
   checks.append(dict(id=index,source_index=i,rgb_sha256=h,image_sha256=hash_bytes(buf),official_record_sha256=hash_bytes(json.dumps(tr,sort_keys=True,ensure_ascii=False).encode())))
 assert idx==source['records']==len(ids[part])
 assert len(rows)==dict(train=4726,dev=1719,test=2017)[role]
 save_jsonl(out/(role+'.jsonl'),rows)
 save_jsonl(out/(role+'.audit.jsonl'),checks)
 panels[role]=load(out/(role+'.jsonl'))
 report['partitions'][role]=dict(rows=len(rows),source_rows=idx,stimulus_groups=len(used),manifest_sha256=sha(out/(role+'.jsonl')),excluded=dict(excluded))
 print(role,report['partitions'][role],flush=True)
for a,b in itertools.combinations(panels.values(),2):disjoint(a,b)
save_jsonl(out/'excluded.jsonl',removed)
write(out/'splits.json',report)
assert report['partitions']==meta['expected_partitions']
print('Verified regenerated split hashes.')
