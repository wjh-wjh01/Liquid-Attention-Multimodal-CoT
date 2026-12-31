"""Build the visual evidence study from officially identified ScienceQA pairs.
Inputs in ./raw are described in get_sqa.py. Requires DuckDB 1.4.3, Pillow and NumPy.
Do not distribute question text or image bytes with the output of this script.
"""
import sys,os,csv,io,json,re,hashlib,math
from pathlib import Path
import numpy as np
import duckdb
from PIL import Image
P=Path(__file__).resolve().parent
OUT=P/'evidence';OUT.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def words(q):
    terms=re.findall('[a-z0-9]+',q.lower())
    tokens=terms+[' '.join(z) for z in zip(terms,terms[1:])]
    z=np.zeros(2048)
    for s in tokens:z[int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],'little')%len(z)]+=1
    return norm(np.sqrt(z))
def pixels(data):
    with Image.open(io.BytesIO(data)) as image:
        im=image.convert('RGB')
        key=sha(str(im.size).encode()+im.tobytes())
        x=np.asarray(im.resize((32,32),Image.Resampling.BILINEAR),dtype=float)/255
    grid=x.reshape(4,8,4,8,3)
    edges=np.mean(x,axis=2)
    h=[np.histogram(z,bins=8,range=(0,1))[0]/z.size for z in list(x.transpose(2,0,1))+[np.abs(np.diff(edges,axis=i)) for i in [0,1]]]
    return key,np.concatenate([grid.mean((1,3)).ravel(),grid.std((1,3)).ravel(),*h])
def main():
    ids=json.loads(Path('raw/pid_splits.json').read_bytes())
    ref=json.loads(Path('raw/problems.json').read_bytes())
    assert len(ids['test'])==4241
    assert not set(ids['train'])&set(ids['test']) and not set(ids['val'])&set(ids['test']) and not set(ids['train'])&set(ids['val'])
    seen=set();audit=[];feat={};summary={};dig={}
    con=duckdb.connect()
    for split,src,N in [('train','train',2000),('val','validation',1000),('test','test',2000)]:
        path=Path('raw')/(src+'.parquet')
        data=con.execute("select file_row_number, question, choices, image.bytes from read_parquet(?,file_row_number=true) where file_row_number < ? order by file_row_number",[str(path),N]).fetchall()
        assert len(data)==N
        feats=[];members=[];hashlist=hashlib.sha256()
        for row,q,options,image in data:
            pid=ids[split][row];rec=ref[pid]
            assert rec['question']==q and rec['choices']==options and bool(rec['image'])==bool(image),(split,row,pid)
            hashlist.update(json.dumps([pid,q,options,sha(image or b'')],ensure_ascii=True).encode()+b'\n')
            flag='missing image';uid=''
            if image:
                uid,vec=pixels(image)
                if uid in seen:flag='repeat RGB'
                else:
                    flag='retain';seen.add(uid);members.append(len(audit))
                    feats.append((int(pid),words(q),words(' '.join([q,*options])),vec))
            audit.append(dict(split=split,row=row,pid=pid,source_rgb_sha256=uid,status=flag))
        dig[split]=hashlist.hexdigest()
        perm=np.random.default_rng({'train':8091,'val':8092,'test':8093}[split]).permutation(len(feats))
        n=len(perm) if split=='train' else len(perm)//4*4
        for x in perm[n:]:audit[members[x]]['status']='incomplete group'
        for j,key in enumerate(['pid','early','full','image']):feat[split+'_'+key]=np.array([feats[x][j] for x in perm[:n]])
        summary[split]={k:sum(a['split']==split and a['status']==k for a in audit) for k in ['missing image','repeat RGB','incomplete group','retain']}
    digest=OUT/'data_digest.json'
    if digest.exists():assert json.loads(digest.read_text())==dig
    else:digest.write_text(json.dumps(dig,indent=2))
    save('inclusion.csv',audit)
    print(summary,flush=True)
    (OUT/'counts.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(OUT/'features.npz',**feat)
if __name__=='__main__':main()
