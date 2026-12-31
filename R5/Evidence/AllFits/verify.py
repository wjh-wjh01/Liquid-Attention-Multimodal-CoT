"""Pure Python. Rebuild the final ledgers from the selected test predictions, without refitting."""
from pathlib import Path
from collections import Counter
import csv,json,io,sys,statistics
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def encoded(rows):
 stream=io.StringIO();out=csv.writer(stream,lineterminator='\n');out.writerows(rows);return stream.getvalue().encode()
def build(e):
 h=e/'History';c=e/'Consistency'
 items=read(c/'questions.csv');ref={r['question_id']:r for r in items};assert len(ref)==len(items)==2017
 dev=read(c/'dev.csv');checks=json.loads((h/'result.json').read_bytes())['checks']
 names={'R':'RK4-12','D':'Discrete-48','M':'Adapted MCOUT-Multi','I':'Instantaneous RK4','carry':'Boundary carry','reset':'Boundary reset'}
 base=read(e/'by-seed.csv')+read(e/'Instant/by_seed.csv')
 rows=[['cohort','configuration','seed','validation_update','correct_dev','n_dev','correct_test','n_test','errors','test_percent']]
 errors=[['cohort','configuration','seed','selected_step','question_id','image_group','skill','gold','prediction']]
 validators=[['cohort','configuration','seed','update','correct','n','selected']]
 stats={};pairs={};steps=(2250,2500,2750,3000);seeds=(13,21,42)
 for k,name in names.items():
  cohort='Table 3' if len(k)==1 else 'Appendix E'
  rates=[]
  for s in seeds:
   if cohort=='Table 3':
    vv={int(t['update']):int(t['correct'])for t in dev if t['method']==k and int(t['seed'])==s}
    selected,=[int(t['update'])for t in dev if t['method']==k and int(t['seed'])==s and t['selected']=='1']
    pred={i:r[k+str(s)]for i,r in ref.items()}
    raw,=[r for r in base if r.get('method','instant')==dict(R='rk4',D='discrete',M='mcout_multi',I='instant')[k]and int(r['seed'])==s]
    assert selected==int(raw.get('selected_step',raw.get('selected')))
   else:
    tag=f'{s}-{k}';q=checks[tag];selected=q['selected']
    vv={}
    for step in steps:
     z=read(h/f'{tag}-{step}.csv');assert len(z)==len({r['id']for r in z})==1719
     vv[step]=sum(r['answer']==r['prediction']for r in z)
     assert abs(vv[step]/1719-q['dev'][str(step)])<1e-10
    z=read(h/f'{tag}-test.csv');assert len(z)==2017
    assert all(int(r['step'])==selected and ref[r['id']]['gold']==r['answer']and ref[r['id']]['image_group']==r['group'] for r in z)
    pred={r['id']:r['prediction']for r in z};pairs[s,k]=pred
    log=read(h/f'{tag}-updates.csv');assert [int(r['step'])for r in log]==list(range(1,3001))
    assert all(int(r['active'])==(28159504 if int(r['step'])<=2000 else 29732368)for r in log)
    assert all(r['execution_host']==('23' if s==42 or s==13 and k=='reset' and int(r['step'])>1490 else '48' if s==13 else '56')for r in log)
    if k=='reset':
     a=read(h/f'{s}-carry-updates.csv')
     assert all(v['draw_sha256']==w['draw_sha256']for v,w in zip(a,log))
     assert q['initial']==checks[str(s)+'-carry']['initial']
   assert set(vv)==set(steps) and selected==max(steps,key=vv.get) and set(pred)==set(ref)
   for step in steps: validators.append([cohort,name,s,step,vv[step],1719,int(step==selected)])
   wrong=[i for i,r in ref.items()if r['gold']!=pred[i]];n=2017-len(wrong)
   if cohort=='Table 3':assert n==int(raw['correct'])
   for i in wrong:
    r=ref[i];errors.append([cohort,name,s,selected,i,r['image_group'],r['skill'],r['gold'],pred[i]])
   rows.append([cohort,name,s,selected,vv[selected],1719,n,2017,len(wrong),f'{100*n/2017:.8f}']);rates.append(100*n/2017)
  stats[k]=dict(mean_pct=statistics.mean(rates),sample_sd_pct=statistics.stdev(rates))
 for j in json.loads((h/'result.json').read_bytes())['summary']['pairs']:
  s=j['seed'];a=pairs[s,'carry'];b=pairs[s,'reset'];g={i:r['gold'] for i,r in ref.items()}
  assert (sum(a[i]!=b[i]for i in ref),sum(a[i]==g[i]!=b[i] for i in ref),sum(b[i]==g[i]!=a[i] for i in ref))==(j['changed'],j['win'],j['loss'])
 assert len(validators)==73 and len(rows)==19 and len(errors)==4257
 old={(r['method'],int(r['seed']),int(r['selected_step']),r['question_id'],r['gold'],r['prediction'])for r in read(c/'errors.csv')}
 lookup={v:k for k,v in names.items()}
 assert old=={(lookup[r[1]],*r[2:5],*r[-2:])for r in errors[1:]if r[0]=='Table 3'}
 counts=[]
 for tag in ('Table 3','Appendix E','All'):
  subset=[r for r in errors[1:] if tag=='All' or r[0]==tag];counts.append([tag,len(subset),len({r[4]for r in subset})])
 assert [x[1:] for x in counts]==[[2750,538],[1506,504],[4256,622]]
 return {'fits.csv':encoded(rows),'errors.csv':encoded(errors),'validation.csv':encoded(validators),'counts.csv':encoded([['cohort','incorrect_responses','affected_questions']]+counts),'summary.json':(json.dumps(stats,indent=2)+'\n').encode()}
if __name__=='__main__':
 d=Path(__file__).resolve().parent
 for fn,data in build(d.parent).items():
  if sys.argv[1:]==['--build']:
   with (d/fn).open('xb') as f:f.write(data)
  else:assert (d/fn).read_bytes()==data,fn
 print('Verified 18 selected fits, 72 validation evaluations and 36,306 test responses on 2,017 questions. 4,256 errors on 622 distinct questions.')
