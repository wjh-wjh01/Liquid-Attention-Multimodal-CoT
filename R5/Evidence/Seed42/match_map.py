"""Rebuild the text-match indicators without disclosing text, answer strings or images."""
import csv,io,sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
def build(e,root):
    if not __debug__:raise ValueError('Use assertions')
    cfg=json.loads((e/'Training/input-sources.json').read_bytes())
    def get(split,n):
        p=root/(split+'.jsonl')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==cfg['expected_partitions'][split]['manifest_sha256']
        with p.open() as f:rs=list(map(json.loads,f))
        assert len(rs)==n==len({r['id'] for r in rs})
        return {r['id']:r for r in rs}
    train=get('train',4726);test=get('test',2017)
    with (e/'Subgroups/membership.csv').open(encoding='utf-8-sig',newline='') as f:
        meta={r['question_id']:r for r in csv.DictReader(f) if r['split']=='test'}
    assert test.keys()==meta.keys() and not {r['group'] for r in train.values()} & {r['group'] for r in test.values()}
    def key(r,order):
        return r['question'],r.get('context',''),tuple(r['choices'][i] for i in order)
    def unordered(r):
        return r['question'],r.get('context',''),tuple(sorted(r['choices']))
    bank=defaultdict(Counter)
    for r in train.values():bank[key(r,range(len(r['choices'])))][r['answer']]+=1
    bags=set(map(unordered,train.values()))
    buf=io.StringIO(newline='');out=csv.writer(buf)
    out.writerow(['question_id','unordered','original_count','original_mode','rotation_count','rotation_mode','reversal_count','reversal_mode'])
    for q in sorted(test,key=int):
        r=test[q];m=meta[q];idx=list(range(len(r['choices'])))
        assert r['group']==m['image_group'] and r['answer']==int(m['gold']) and len(idx)==int(m['options'])
        row=[q,int(unordered(r) in bags)]
        for perm in (idx,idx[1:]+idx[:1],idx[::-1]):
            cnt=bank.get(key(r,perm),Counter());top=cnt.most_common(2)
            unique=top and (len(top)==1 or top[0][1]>top[1][1])
            row.extend([sum(cnt.values()),perm[top[0][0]] if unique else -1])
        assert row[2:4]==[int(m['train_count']),int(m['train_mode'] or -1)]
        out.writerow(row)
    return buf.getvalue().encode('utf-8-sig')
if __name__=='__main__':
    d=Path(__file__).resolve().parent
    result=build(d.parent,Path(sys.argv[1]))
    if (d/'template_map.csv').read_bytes()!=result:raise ValueError('different item map')
    print('PASS: 4726 training and 2017 test items, three orderings, no RGB overlap')
