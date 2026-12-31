"""No network or model dependencies. Rebuild the training and accuracy summaries."""
from pathlib import Path
import csv, json, math, statistics as st, hashlib, io, itertools
from collections import defaultdict,Counter
M=('rk4','discrete','mcout_multi');S=(13,21,42)
def need(x,why):
    if not x:raise ValueError(why)
def load(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(p,rows,write):
    h=io.StringIO(newline='');w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
    if write:
        with p.open('x',encoding='utf-8-sig',newline='')as f:f.write(h.getvalue())
    need(list(csv.DictReader(io.StringIO(h.getvalue())))==load(p),'summary mismatch '+p.name)
def compute(root,record,write=False):
    parent=root.parent
    full=record['verified_runs']==9
    seeds=S if full else (13,42)
    complete=M if full else M[:2]
    need(list(record['formal_test'])==list(complete) and record['verified_runs']==3*len(complete),'wrong evidence phase')
    w=defaultdict(list);warm=defaultdict(dict);loss=defaultdict(list)
    def idx(u):return u['method'],int(u['seed'])
    for name in [parent/'committed-updates.csv',root/'multi-updates.csv']:
        for u in load(name):w[idx(u)].append(u)
    need(set(w)==set(itertools.product(M,S)),'unrecognized run')
    src=load(root/'sources.csv')
    need([int(v['seed']) for v in src]==list(S),'source seed mismatch')
    schedule={(q['run'],int(q['step'])):q for q in load(parent/'Training/receipts/steps.csv')}
    need(len(schedule)==18000,'schedule')
    for q in load(root/'early-loss.csv'):
        series=loss[idx(q)]
        need(int(q['step'])==len(series)+1 and q['method'] in M[:2] and int(q['seed']) in seeds,'early sequence')
        series.append(float(q['loss']))
    for (m,s),seq in w.items():
        multi=m==M[2];n=3000 if m in complete else 10 if s==21 else 590
        need(len(seq)==n and [int(r['step']) for r in seq]==list(range(1,n+1)),'missing or duplicate update')
        if multi:
            receipt=src[S.index(s)]
            need(int(receipt['through'])==n and receipt['ordered_updates_sha256']==hashlib.sha256(''.join(i['source_sha256'] for i in seq).encode()).hexdigest(),'Multi journal chain')
            if s in seeds:loss[m,s]=[float(x['loss']) for x in seq[:590]]
        for step,r in enumerate(seq,1):
            need(0<float(r['seconds'])<math.inf and int(r['allocated_bytes'])>0 and r['host'] in ('A','B','C'),'training cost')
            if multi:
                ref=schedule[f'rk4-{s}',step]
                need(ref['draw_sha256']==r['draw_sha256'] and all(math.isclose(float(ref[k]),float(r[k]),rel_tol=1e-12) for k in ('lr_language','lr_new','lr_vision')),'Multi ordered draw or rate')
                need(int(r['attention_calls'])==640 and math.isfinite(float(r['loss'])) and (r['host']=='A' or (s,r['host']) in ((21,'C'),(42,'B'))),'Multi work')
            else:need(r['host']==('B' if s==42 and 101<=step<=(650 if m=='rk4' else 3000) else 'A'),'primary device')
    gold={r['question_id']:(r['image_group'],r['answer']) for r in load(parent/'validation-answers.csv') if r['method']=='rk4' and r['seed']=='13' and r['step']=='2250'}
    need(len(gold)==1719,'reference validation')
    for x in load(root/'dev100-answers.csv'):
        g=warm[idx(x)];i=x['question_id']
        need(i not in g and gold.get(i)==(x['image_group'],x['answer']) and int(x['correct'])==int(x['answer']==x['prediction']),'invalid validation prediction')
        g[i]=int(x['correct'])
    expected=set(itertools.product(M,seeds))
    need(set(warm)==set(loss)==expected,'window coverage')
    receipts=load(root/'dev100-sources.csv')
    need(len(receipts)==len(expected) and {idx(q) for q in receipts}==expected,'diagnostic coverage')
    for r in receipts:
        g=warm[idx(r)]
        need(g.keys()==gold.keys() and int(r['n'])==1719 and sum(g.values())==int(r['correct']),'warmup reconstruction')
    table=[];total=[];stages=[];summ=[];ratios=[]
    tests={idx(x):x for x in record['details']}
    need(set(tests)==set(itertools.product(complete,S)),'withhold incomplete runs')
    for m in M:
        for s in seeds:
            seq=w[m,s][100:590];series=loss[m,s][100:590]
            need(len(loss[m,s])==590 and all(math.isfinite(v) for v in loss[m,s]),'incomplete loss records')
            host='/'.join(sorted({r['host'] for r in seq}))
            if s!=21:need(host==('A' if s==13 else 'B'),'changed matched host window')
            corr=sum(warm[m,s].values())
            table.append(dict(method=m,seed=s,first_update=101,last_update=590,host=host,active_parameters=int(seq[0]['active_parameters']),
                mean_seconds=st.mean(float(x['seconds']) for x in seq),mean_loss=st.mean(series),dev100_correct=corr,dev100_n=1719,dev100_pct=100*corr/1719))
        for s in S:
            seq=w[m,s];first=int(seq[0]['active_parameters'])
            need(first==(85826048 if m==M[2] else 28159504) and all(int(u['active_parameters'])==first for u in seq[:2000]),'phase 1 and 2 parameters')
            if m not in complete:continue
            row=tests[m,s];t=[float(r['seconds']) for r in seq]
            last=int(seq[-1]['active_parameters'])
            need(last>first and all(int(u['active_parameters'])==last for u in seq[2000:]),'phase 3 parameters')
            need(0<=row['correct']<=row['test_n']==2017 and abs(row['correct']*100/2017-row['test_pct'])<1e-9,'accuracy')
            for stg in range(3):
                block=seq[1000*stg:1000*(stg+1)]
                for h in sorted({r['host'] for r in block}):
                    seg=[r for r in block if r['host']==h];secs=[float(r['seconds']) for r in seg]
                    stages.append(dict(method=m,seed=s,stage=stg+1,host=h,updates=len(seg),active_parameters=int(seg[0]['active_parameters']),mean_seconds=st.mean(secs),hours=math.fsum(secs)/3600))
            tot=math.fsum(t)
            total.append(dict(method=m,seed=s,updates=len(seq),active_1_2=first,active_3=last,seconds_per_update=st.mean(t),
                hours=tot/3600,draws_per_second=64*3000/tot,host_A=sum(x['host']=='A' for x in seq),host_B=sum(x['host']=='B' for x in seq),host_C=sum(x['host']=='C' for x in seq),
                selected=row['selected_step'],test_pct=row['test_pct'],correct=row['correct'],questions=2017))
        runs=[q for q in total if q['method']==m]
        summary=dict(method=m,active_1=int(w[m,13][0]['active_parameters']),active_3=None,hours=None,hours_sd=None,mean_seconds=None,pooled_draws_s=None,test_pct=None,test_sd=None)
        if runs:
            need(len(runs)==3 and len({r['active_3'] for r in runs})==1,'different active counts across seeds')
            values=[q['hours'] for q in runs];scores=[q['test_pct'] for q in runs]
            summary.update(active_3=runs[0]['active_3'],hours=st.mean(values),hours_sd=st.stdev(values),mean_seconds=st.mean(values)*1.2,
                pooled_draws_s=3*192000/(3600*math.fsum(values)),test_pct=st.mean(scores),test_sd=st.stdev(scores))
            need(abs(summary['test_pct']-record['formal_test'][m]['mean_pct'])<1e-9,'formal accuracy')
        summ.append(summary)
    for a,b in itertools.combinations(summ,2):
        ma,mb=a['method'],b['method'];c=record['contrasts'].get(ma+' - '+mb)
        need(bool(c)==(mb in complete),'contrast scope')
        gap=None if not c else c['delta_pp']
        if c:need(abs(a['test_pct']-b['test_pct']-gap)<1e-9,'signed gap')
        ratios.append(dict(left=ma,right=mb,active_ratio_initial=a['active_1']/b['active_1'],active_ratio_final=a['active_3']/b['active_3'] if c else None,
            hour_ratio=a['hours']/b['hours'] if c else None,hour_difference=a['hours']-b['hours'] if c else None,accuracy_gap_pp=gap,
            lower95_pp=c['ci95_fixed_seeds_pp'][0] if c else None,upper95_pp=c['ci95_fixed_seeds_pp'][1] if c else None))
    result={'stage':record['verified_runs'],'matched':table,'runs':total,'methods':summ,'pairs':ratios,'segments':stages}
    for name,key in [('matched-window','matched'),('cost-by-seed','runs'),('methods','methods'),('contrasts','pairs'),('stage-host','segments')]:
        emit(root/(name+'.csv'),result[key],write)
    if not write:need(record['efficiency']==result,'cost records changed')
    return result
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    q=compute(root,json.loads((root.parent/'results.json').read_bytes()))
    print('Verified training times, active parameters and accuracy for',len(q['runs']),'completed runs and',len(q['matched']),'early windows. Warm-up validation excluded from test and selection.')
