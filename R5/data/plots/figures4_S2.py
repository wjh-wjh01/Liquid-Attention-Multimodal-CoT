"""Figure 4 contrasts update and decoding choices.
Figure S2 shows the two directions of revision for public question--image pairs.
Use Python only, 178 mm wide, editable PDF/SVG and 600 dpi TIFF.
"""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
R=O.parent
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,'font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.labelpad':3,'axes.titlepad':6,'axes.edgecolor':'#4D4D4D','text.color':'#222536','axes.labelcolor':'#222536'})
blue='#0F4D92';teal='#34848C';gray='#687386';red='#AD482E';lilac='#484878'
def save(f,n):
 f.canvas.draw()
 for ext,dpi in [('pdf',300),('svg',300),('png',400),('tiff',600)]:
  kw=dict(pil_kwargs={'compression':'tiff_lzw'}) if ext=='tiff' else {}
  f.savefig(O/(n+'.'+ext),dpi=dpi,facecolor='white',**kw)
 f.savefig(O.parent/(n+'-qa.png'),dpi=145,facecolor='white')
 plt.close(f)
def style(a):
 a.set_axisbelow(True);a.grid(axis='y',color='#E1E5EB',lw=.52)
def load(p):
 with (R/p).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
def make():
 f=plt.figure(figsize=(178/25.4,72/25.4),dpi=140)
 f.text(.004,.983,'a',va='top',fontsize=10,fontweight='bold')
 f.text(.49,.983,'b',va='top',fontsize=10,fontweight='bold')
 l=f.add_axes([.092,.188,.335,.645]);r=f.add_axes([.575,.188,.396,.645])
 for a in [l,r]:style(a)
 return f,l,r
def main():
 f,a,b=make()
 v=json.loads((R/'analysis/budget_shift.json').read_text())
 a.axhline(0,color=gray,ls='--',lw=.75,zorder=1)
 for j,(seed,co,m) in enumerate(zip(v['seed_order'],[blue,teal,lilac],['o','s','^'])):
  a.plot(np.array([0,1])+(j-1)*.04,[v['gap32_pp'][j],v['gap48_pp'][j]],lw=1,marker=m,label=str(seed),ms=4.5,mec='white',mew=.4,color=co)
 a.set(xlim=(-.25,1.25),ylim=(-.62,1.1),ylabel='RK4 minus discrete (pp)',xlabel='Drive evaluations per graph',xticks=[0,1],xticklabels=['32','48'],yticks=[-.5,0,.5,1])
 a.set_title('Exact recovery at hop 4',fontsize=8.1,loc='left',fontweight='bold')
 a.legend(title='Seed',fontsize=6.6,title_fontsize=6.8,loc='upper right',borderaxespad=.2,handlelength=1.2,handletextpad=.4)
 data=load('analysis/query_results/summary.csv')
 for control,lab,co,m,ls in [('sign','Sign',teal,'o','-'),('state','Ridge',blue,'s','-'),('shift','Shifted',red,'^','--'),('start','Initial',gray,'d',':')]:
  y=[float(x['exact_pct']) for x in data if x['control']==control]
  b.plot(range(1,5),y,label=lab,color=co,marker=m,ms=4.4,ls=ls,lw=1.15,mfc='white' if control=='state' else co,mew=.85)
 b.set(xlim=(.84,4.16),ylim=(-4,105),xticks=[1,2,3,4],yticks=[0,25,50,75,100],xlabel='Hop',ylabel='Exact sets (%)')
 b.set_title('Training on a single terminal query',fontsize=8.1,loc='left',fontweight='bold')
 b.legend(fontsize=7,loc='center left',ncol=2,handletextpad=.45,handlelength=1.15,columnspacing=.85)
 save(f,'F4')
 if not (R/'visual/evidence/inputs.npz').is_file():return
 f,a,b=make()
 dat=np.load(R/'visual/evidence/inputs.npz',allow_pickle=False)
 s=json.loads((R/'visual/evidence/summary.json').read_text());tau=s['tau_selected']
 cases={r['transition']:r for r in load('visual/evidence/cases.csv')}
 t=np.linspace(0,1,151)
 for i,(ax,name,lab) in enumerate([(a,'miss_to_hit','Corrected'),(b,'hit_to_miss','Lost')]):
  ex=cases[name];pid=int(ex['pid']);j=int(np.where(dat['test_pid']==pid)[0][0]);gold=j%4
  u=dat['test_early'][j];v=dat['test_full'][j];z=v+(u-v)*np.exp(-t[:,None]/tau)
  gap=z[:,gold]-np.delete(z,gold,axis=1).max(1)
  lo,hi=0.,1.
  for _ in range(48):
   mid=(lo+hi)*.5;zz=v+(u-v)*np.exp(-mid/tau)
   if (zz[gold]>np.delete(zz,gold).max())==(gap[0]>0):lo=mid
   else:hi=mid
  co=blue if i==0 else red
  ax.axhline(0,color='#354358',lw=.8,ls='--')
  ax.axvline(lo,ls=':',color=gray,lw=.78)
  ax.plot(t,gap,color=co,lw=1.45)
  ax.plot([lo],[0],'o',color=co,mec='white',mew=.6,ms=5)
  ax.set_title(lab+'   /   ScienceQA '+str(pid),fontsize=8.1,fontweight='bold',loc='left')
  ax.set(xlim=(0,1),xlabel='Time after choices appear',ylabel='Source minus best rival',xticks=[0,.25,.5,.75,1.],xticklabels=['0','0.25','0.5','0.75','1'])
  ax.text(.96,.11 if not i else .80,'Tie at %.3f\nFinal gap %+.5f'%(lo,gap[-1]),ha='right',va='bottom' if not i else 'top',color=co,fontsize=7.2,transform=ax.transAxes)
  if not i:ax.set(ylim=(-.0054,.0064),yticks=[-.004,-.002,0,.002,.004,.006])
  else:ax.set(ylim=(-.022,.137),yticks=[0,.03,.06,.09,.12])
  print('crossing',pid,lo,gap[-1])
  style(ax)
 save(f,'S2')
if __name__=='__main__':main()
