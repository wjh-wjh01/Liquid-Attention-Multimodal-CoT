"""Optional reconstruction from the authorized ScienceQA panel. No images or training needed."""
from collections import Counter,defaultdict
import sys,csv,json,hashlib
from pathlib import Path
if not __debug__:raise RuntimeError('Run without -O')
def load(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(e,freq,panel):
    pin={'train':'1880ab76be0b755853218a71bf00dffd617fbbb28fdc6a6787a83b324c4b60d7',
         'test':'502abb8f405293b565c835da4621884808fc1869fcdbeb3f88254d664d32efdd'}
    tr=defaultdict(Counter);seen={};keys={};stems=set()
    meta={r['question_id']:r for r in load(e/'Subgroups/membership.csv') if r['split']=='test'}
    tid={r['question_id']:r for r in load(e/'Training/splits.csv')}
    assert len(meta)==2017 and len(tid)==8462
    for s,n in [('train',4726),('test',2017)]:
        path=panel/(s+'.jsonl')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pin[s],s
        with path.open(encoding='utf-8') as src:rs=list(map(json.loads,src))
        assert len(rs)==len({r['id'] for r in rs})==n
        for r in rs:
            i=r['id'];k=(r['question'],r.get('context',''),tuple(r['choices']));t=tid[i]['template_id']
            assert tid[i]['split']==s and tid[i]['image_group']==r['group'] and keys.setdefault(t,k)==k and seen.setdefault(k,t)==t
            if s=='train':tr[t][r['answer']]+=1;stems.add(r['question']);continue
            m=meta[i];assert m['template_id']==t and int(m['gold'])==r['answer'] and int(m['known_stem'])==int(r['question'] in stems)
            assert int(m['train_count'])==sum(tr[t].values())
            most=tr[t].most_common(2)
            mode=str(most[0][0]) if most and (len(most)==1 or most[0][1]>most[1][1]) else ''
            assert mode==m['train_mode']
    want=[(t,j,c) for t in sorted({r['template_id'] for r in meta.values()},key=int) for j,c in sorted(tr[t].items())]
    assert want==[(r['template_id'],int(r['option_index']),int(r['train_n'])) for r in load(freq)]
    print('Checked 4,726 training records, 2,017 test keys and',len(want),'nonzero template/option counts.')
if __name__=='__main__':
    d=Path(__file__).resolve().parent
    check(d.parents[1],d/'frequencies.csv',Path(sys.argv[1]))

