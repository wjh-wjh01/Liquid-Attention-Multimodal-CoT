"""Post hoc test skill size analysis. Never alters eligibility for the main comparison."""
import collections,itertools
import numpy as np
CUTS=(1,5,10,15,20,30,40,50)

def run(panel,methods,sk,boot,extra):
    a,_,v,idx=panel
    need=sk.need
    labels=[r['skill'] for r in a]
    size=collections.Counter(labels)
    need(len({r['question_id'] for r in a})==len(a)==2017 and len(size)==115,'distinct questions')
    count=np.array([size[k]for k in labels])
    keep=count>=10
    pair=np.isin(labels,[sk.PLANETS,sk.ISLANDS])
    match=np.array([int(r['train_count'])>0 for r in a])
    images=np.array([r['image_group']for r in a])
    need(int(keep.sum())==1790 and int(pair.sum())==81 and np.all(keep[pair]),'retained test membership')
    need(len(set(idx))==1587 and len(set(images))==1799,'test groups')
    members=[dict(skill=k,n=n,include_at_ten=int(n>=10),two_labels=int(k in (sk.PLANETS,sk.ISLANDS))) for k,n in sorted(size.items())]
    byseed=[r for r in extra['skills-by-seed.csv'] if r['split']=='test' and size[r['skill']]>=10]
    pairs=list(itertools.combinations(methods,2))
    need(len(byseed)==138*len(pairs),'retained seed rows')
    grid=[];subsets=[];joint=[]
    for l,r in pairs:
        same=dict(left=l,right=r)
        rows=[t for t in extra['skills-test.csv'] if (t['left'],t['right'])==(l,r)]
        x=v[l];y=v[r];d=(x-y).sum(1)
        def summary(m):
            z=sk.summary(x[m],y[m])
            for j,s in enumerate(sk.SEEDS):
                for name,arr in [('left',x),('right',y)]:
                    z[f'{name}_correct_{s}']=int(arr[m,j].sum())
                z[f'gap_{s}_pp']=100*z[f'net_{s}']/z['n']
            return dict(**same,skills=len({k for k,hit in zip(labels,m) if hit}),**z)
        for cut in CUTS:
            u=[t for t in rows if t['n']>=cut]
            z=summary(count>=cut)
            profiles=collections.Counter(t['profile'] for t in u)
            need(len(u)==z['skills'] and sum(t['net'] for t in u)==z['net'],'subset net')
            z.update(min_questions=cut,macro_pp=float(np.mean([t['gap_pp'] for t in u])),
                macro_left_pct=float(np.mean([t['left_pct']for t in u])),macro_right_pct=float(np.mean([t['right_pct']for t in u])),
                mean_higher=sum(t['net']>0 for t in u),mean_tied=sum(t['net']==0 for t in u),mean_lower=sum(t['net']<0 for t in u),
                perfect=sum(t['left_pct']==t['right_pct']==100 for t in u),
                perfect_n=sum(t['n']for t in u if t['left_pct']==t['right_pct']==100),
                **{k:profiles[k] for k in sk.PROFILES})
            for s in sk.SEEDS:
                z[f'macro_{s}_pp']=float(np.mean([100*t[f'net_{s}']/t['n'] for t in u]))
            need(abs(z['macro_pp']-np.mean([z[f'macro_{s}_pp']for s in sk.SEEDS]))<1e-10,'macro gap')
            grid.append(z)
        for scope,m in [('retained',keep),('excluded',~keep),('two_labels',pair),('other_44',keep&~pair),
                        ('matched',keep&match),('unmatched',keep&~match),('other_44_unmatched',keep&~pair&~match)]:
            z=dict(scope=scope,**summary(m))
            for key,g in [('image',images),('linked',idx)]:
                ids,inv=np.unique(g[m],return_inverse=True)
                mat=np.zeros((len(ids),2))
                np.add.at(mat[:,0],inv.reshape(-1),d[m]);np.add.at(mat[:,1],inv.reshape(-1),3)
                z[key+'_groups']=len(ids)
                lo=hi=''
                if scope in ('retained','other_44'):
                    pt,lo,hi=map(float,boot(mat,lambda t:(100*t[...,0]/t[...,1])[...,None])[0])
                    need(abs(pt-z['gap_pp'])<1e-10,'subset bootstrap')
                z[key+'_lo_pp']=lo;z[key+'_hi_pp']=hi
            z['linked_p']=float(sk.test(list(map(int,mat[:,0])))) if scope in ('retained','other_44') else ''
            subsets.append(z)
        mat=np.zeros((len(set(idx)),4))
        for j,m in enumerate((keep,~keep)):
            np.add.at(mat[:,2*j],idx[m],d[m]);np.add.at(mat[:,2*j+1],idx[m],3)
        def effect(t):
            u=t[...,0]/t[...,1];w=t[...,2]/t[...,3]
            return 100*np.stack([u,w,u-w],axis=-1)
        for tag,values in zip(('retained','excluded','retained_minus_excluded'),boot(mat,effect),strict=True):
            point,lo,hi=map(float,values)
            joint.append(dict(**same,scope=tag,linked_groups=len(mat),gap_pp=point,lo_pp=lo,hi_pp=hi))
        need([t['n'] for t in grid[-8:]]==[2017,1934,1790,1695,1608,1490,1286,1064],'threshold sizes')
        need(subsets[-7]['net']+subsets[-6]['net']==grid[-8]['net'] and subsets[-5]['net']+subsets[-4]['net']==subsets[-7]['net'],'partition')
    need(pairs[0]==('rk4','discrete'),'reference comparison')
    def pin(t,names,values):
        need([round(t[k],2)for k in names.split()]==values,'six-run size check '+names)
    pin(grid[2],'skills n left_pct right_pct net_13 net_21 net_42 gap_pp macro_pp macro_13_pp macro_21_pp macro_42_pp',[46,1790,91.15,90.65,8,2,17,.50,.42,-.35,-.07,1.70])
    pin(grid[2],'mean_higher mean_tied mean_lower higher_all higher_tied all_tied lower_tied lower_all mixed perfect perfect_n',[14,22,10,2,6,17,5,0,16,17,660])
    pin(subsets[0],'image_groups image_lo_pp image_hi_pp linked_groups linked_lo_pp linked_hi_pp linked_p',[1595,-.26,1.29,1386,-.35,1.36,.27])
    need(round(subsets[0]['linked_p'],3)==.272,'linked probability')
    pin(subsets[1],'skills n net gap_pp',[69,227,-7,-1.03])
    pin(subsets[2],'n net',[81,24])
    pin(subsets[3],'skills n net gap_pp image_lo_pp image_hi_pp',[44,1709,3,.06,-.69,.84])
    pin(joint[2],'gap_pp lo_pp hi_pp',[1.53,-.86,3.97])
    pin(grid[0],'macro_pp',[-1.80])
    return dict(grid=grid,subsets=subsets,joint=joint),{'size-membership.csv':members,'size-by-seed.csv':byseed,
            'size-thresholds.csv':grid,'size-contrasts.csv':subsets,'size-interaction.csv':joint}
