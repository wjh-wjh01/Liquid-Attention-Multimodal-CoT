"""Reproduce the quantitative panels and numerical controls from the included source tables.
Python 3.8+ with NumPy, Matplotlib and Pillow. No checkpoint or external data is loaded.
"""
from pathlib import Path
import json, csv, math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
O=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,'font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.labelpad':3,'axes.titlepad':6,'axes.edgecolor':'#4D4D4D','text.color':'#222536','axes.labelcolor':'#222536','mathtext.fontset':'dejavusans'})
blue='#0F4D92';teal='#34848C';gray='#666773';accent='#AD482E';lilac='#484878'
def write(name,header,rows):
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
def save(fig,key):
 fig.canvas.draw()
 for t in fig.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  b=t.get_window_extent(fig.canvas.get_renderer())
  if b.x0< -1 or b.y0< -1 or b.x1>fig.bbox.width+1 or b.y1>fig.bbox.height+1:print('EDGE',key,t.get_text(),b.bounds)
 for ext,dpi in [('svg',100),('pdf',100),('png',385),('tiff',600)]:
  kw=dict(pil_kwargs={'compression':'tiff_lzw'}) if ext=='tiff' else {}
  fig.savefig(O/(key+'.'+ext),dpi=dpi,facecolor='white',**kw)
 fig.savefig(O.parent/(key+'-qa.png'),dpi=136,facecolor='white')
 plt.close(fig)
def grid(x):x.set_axisbelow(True);x.grid(axis='y',color='#E5E7EC',lw=.48)
def tag(f,x,s,y=.94):f.text(x,y,s,fontsize=9.6,fontweight='bold',va='top')
def canvas(h):return plt.figure(figsize=(178/25.4,h/25.4),dpi=142)

R=O.parent/'analysis'/'graph_results'
def read(f):
 with (R/(f+'.csv')).open(encoding='utf8') as h:return list(csv.DictReader(h))
test=read('test');strata=read('strata')
seeds=[13,21,42];modes=['RK4','Discrete','Instant','DP54']
cols=[blue,lilac,teal,accent]
f=canvas(74)
ax=f.add_axes([.149,.205,.31,.625]);ay=f.add_axes([.646,.205,.308,.625])
tag(f,.006,'a',.988);tag(f,.51,'b',.988)
ax.set_title('Fourth-hop set recovery',loc='left',fontsize=8.4,fontweight='bold')
ay.set_title('Adaptive work at degree 3',loc='left',fontsize=8.4,fontweight='bold')
for i,(mode,c) in enumerate(zip(modes,cols)):
 seq=np.array([100*np.mean([int(r['exact4']) for r in test if r['model']==mode and int(r['seed'])==s]) for s in seeds])
 ax.plot(seq,3-i+np.array([.10,0,-.10]),'o',ms=4.2,color=c,mec='white',mew=.47)
 ax.plot([seq.mean(),seq.mean()],[3-i-.21,3-i+.21],lw=1.1,color='#202536')
ax.set(yticks=[3,2,1,0],yticklabels=['RK4','Discrete','Instantaneous','Adaptive'],xticks=[94,96,98,100],xlim=(93.88,100.2),ylim=(-.48,3.48),xlabel='Exact sets (%)')
ax.tick_params(axis='y',length=0);ax.set_axisbelow(True);ax.grid(axis='x',color='#E5E7EC',lw=.5)
for j,s in enumerate(seeds):
 pair=[float(next(u['nfe_mean'] for u in strata if int(u['seed'])==s and int(u['degree'])==3 and int(u['exact'])==k)) for k in (1,0)]
 ay.plot([j-.09,j+.09],pair,c='#777F88',lw=.95)
 for l,c in enumerate((teal,accent)):
  ay.plot(j+(-.09 if l==0 else .09),pair[l],marker=['o','s'][l],color=c,mec='white',mew=.5,ms=5.2,ls='none',label=['Exact','Inexact'][l] if j==0 else None)
ay.set(xlim=(-.5,2.5),xticks=[0,1,2],xticklabels=seeds,ylim=(31,55),yticks=[32,36,40,44,48,52],ylabel='Mean function evaluations',xlabel='Training seed')
ay.legend(ncol=2,fontsize=7.1,loc='upper center',frameon=False,handletextpad=.2,columnspacing=1.1)
grid(ay)
save(f,'S1')

