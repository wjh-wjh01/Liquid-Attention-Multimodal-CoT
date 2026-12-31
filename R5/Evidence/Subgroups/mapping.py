"""Recreate the frozen, outcome-independent membership file using official ScienceQA metadata."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,io,json,sys
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def build(kit,raw):
    cfg=json.loads((kit/'input-sources.json').read_bytes())
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==cfg['official_problems_sha256']
    gold=json.loads(raw.read_bytes());split=read(kit/'splits.csv')
    d={x['question_id']:x for x in split}
    assert len(d)==len(split)==8462
    train=defaultdict(Counter);stems=set();skills=set();labels={}
    for x in split:
        i=x['question_id'];r=gold[i];t=x['template_id']
        assert r['split']=={'train':'train','dev':'val','test':'test'}[x['split']]
        key=(r['question'],r.get('hint',''),tuple(r['choices']))
        assert str(labels.setdefault(key,len(labels)+1))==t
        if x['split']=='train':
            train[t][r['answer']]+=1;stems.add(r['question']);skills.add(r['skill'])
    pairs={r[k]:r['pair'] for r in read(kit/'switch-design.csv') for k in ('a','b')}
    assert len(pairs)==186
    records=[]
    for x in split:
        if x['split']=='train':continue
        i=x['question_id'];r=gold[i];counts=train[x['template_id']];most=counts.most_common(2)
        mode=most[0][0] if most and (len(most)==1 or most[0][1]>most[1][1]) else ''
        records.append(dict(**x,train_count=sum(counts.values()),train_mode=mode,known_stem=int(r['question'] in stems),known_skill=int(r['skill'] in skills),subject=r['subject'],topic=r['topic'],skill=r['skill'],options=len(r['choices']),gold=r['answer'],static_pair=pairs.get(i,'')))
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return b.getvalue().encode('utf-8-sig')
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    if not __debug__ or len(sys.argv)!=2:raise SystemExit('Run without -O and supply the official problems.json.')
    assert build(here.parent/'Training',Path(sys.argv[1]))==(here/'membership.csv').read_bytes()
    print('Official metadata and all frozen group assignments match.')
