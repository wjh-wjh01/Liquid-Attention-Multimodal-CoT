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
# Fig. 1. Persistent state is the architectural distinction. No measurements.
f=canvas(66);ax=f.add_axes([0,0,1,1]);ax.set_axis_off();ax.set_xlim(0,1);ax.set_ylim(0,1)
def box(x,y,w,h,title,sub,c,fill):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.005,rounding_size=0.015',lw=.8,ec=c,fc=fill,mutation_aspect=2.4))
 ax.text(x+w/2,y+h*.66,title,ha='center',va='center',weight='bold',fontsize=8,color=c)
 ax.text(x+w/2,y+h*.32,sub,ha='center',va='center',fontsize=7.2,linespacing=1.27)
def arrow(a,b,c=gray,rad=0):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',connectionstyle='arc3,rad='+str(rad),lw=1,mutation_scale=9,color=c))
box(.018,.33,.222,.37,'Fixed memory M','Text and image tokens\nOptional retrieved nodes',lilac,'#F3F3FA')
box(.344,.655,.30,.282,'Attention logits S(t)','Decay, current scores\nand spatial interactions',blue,'#EDF4FB')
box(.344,.082,.30,.282,'Thought slots H(t)','Gated update from\nattended memory values',teal,'#EBF6F5')
box(.76,.33,.22,.37,'Terminal readout','Final slots and context\nAnswer, optional rationale',lilac,'#F3F3FA')
for y in [.8,.22]:
 arrow((.246,.51),(.337,y));arrow((.65,y),(.755,.51))
arrow((.405,.377),(.405,.643),teal);arrow((.582,.643),(.582,.377),blue)
ax.text(.396,.504,'Query',ha='right',va='center',color=teal)
ax.text(.591,.504,'Context',ha='left',va='center',color=blue)
ax.text(.127,.185,'Encoded once',ha='center',color=gray)
ax.text(.87,.185,'Read at T',ha='center',color=gray)
ax.text(.49,.506,'Coupled\nflow',ha='center',va='center',fontweight='bold')
save(f,'F1')
# Fig. 2. Closed-form reversal and a fair scalar numerical check.
tau=[.1,.5,1.5]
ts=np.linspace(0,1,1001)
def z(t,tau):return 1-2*np.exp(-np.maximum(t-.25,0)/tau)
def test(tau,steps,kind):
 x=-1.;h=1/steps
 for i in range(steps):
  u=-1 if i*4<steps else 1
  if kind=='exact':x=u+(x-u)*math.exp(-h/tau)
  elif kind=='euler':x=x+h*(u-x)/tau
  else:
   deriv=lambda a:(u-a)/tau
   k1=deriv(x);k2=deriv(x+.5*h*k1);k3=deriv(x+.5*h*k2);k4=deriv(x+h*k3)
   x+=h*(k1+2*k2+2*k3+k4)/6
 return x
res=[]
for t in tau:
 for k,j in [('rk4',12),('euler',48),('exact',12)]:
  y=test(t,j,k);res.append([t,k,j,4*j if k=='rk4' else (j if k=='euler' else ''),.25+t*np.log(2),z(1,t),y,abs(y-z(1,t))])
write('reversal',['tau','update','steps','rhs_calls','crossing','exact_final','computed_final','abs_error'],res)
print('REVERSAL',res)
f=canvas(69);x=f.add_axes([.092,.205,.445,.64]);a=f.add_axes([.678,.205,.293,.64])
tag(f,.008,'a',.98);tag(f,.57,'b',.98)
x.axvline(.25,c=gray,ls=':',lw=.9);x.axhline(0,c='#ACAFBB',lw=.6)
for t,c,ls in zip(tau,[teal,blue,accent],['-','--','-.']):
 x.plot(ts,z(ts,t),color=c,lw=1.4,ls=ls,label=r'$\tau$ = %.1f'%t)
 q=.25+t*np.log(2)
 if q<=1:x.scatter([q],[0],s=15,color=c,zorder=3)
x.set(ylim=(-1.1,1.12),xlim=(0,1),xticks=[0,.25,.5,.75,1],ylabel='Correct minus distractor logit',xlabel='Reasoning time')
x.legend(loc='upper left',fontsize=6.9,handlelength=1.5,borderpad=0.1,labelspacing=.3)
x.set_title('Evidence reverses at t = 0.25',weight='bold',fontsize=8)
for j,c,m,l in [(0,blue,'o','RK4, 12 steps'),(1,accent,'s','Euler, 48 steps')]:
 a.plot(np.arange(3),[r[-1] for r in res[j::3]],marker=m,lw=1,c=c,label=l,ms=4)
a.set(yscale='log',xticks=[0,1,2],xticklabels=['0.1','0.5','1.5'],xlim=(-.25,2.25),ylim=(1e-9,1),xlabel='Time constant',ylabel='Absolute error at T = 1',yticks=[1e-9,1e-6,1e-3,1])
a.set_title('48 right-hand-side calls',weight='bold',fontsize=8)
a.legend(fontsize=6.8,loc='upper right',ncol=1,borderaxespad=0,labelspacing=.2)
grid(a);save(f,'F2')
# Fig. 3. Distinct sets can share a mean; orthogonal codes distinguish them.
f=canvas(57);x=f.add_axes([.09,.22,.39,.56]);a=f.add_axes([.607,.22,.35,.56])
tag(f,.008,'a',.975);tag(f,.51,'b',.975)
x.set_title('Identical means in one dimension',fontsize=8,fontweight='bold')
for k,points,c,m in [(1,[-2,2],blue,'o'),(0,[-1,1],teal,'s')]:
 x.plot(points,[k,k],color=c,marker=m,ms=6,lw=1)
 x.scatter([0],[k],color=accent,marker='X',s=30,zorder=4)
x.set(xlim=(-2.4,2.4),ylim=(-.65,1.55),yticks=[0,1],yticklabels=['{b, c}','{a, d}'],xticks=[-2,-1,0,1,2],xlabel='Node embedding')
x.text(0,.49,'mean = 0',color=accent,va='center',ha='center')
a.set_title('Distinct means with one-hot codes',fontsize=8,fontweight='bold')
mat=np.array([[.5,0,0,.5],[0,.5,.5,0]])
a.imshow(mat,cmap=LinearSegmentedColormap.from_list('ct',['#F2F4F8','#C2D9EF']),vmin=0,vmax=.5,aspect='auto')
a.set(xticks=range(4),xticklabels=list('abcd'),yticks=[0,1],yticklabels=['{a, d}','{b, c}'],xlabel='Embedding coordinate')
for i in range(2):
 for j in range(4):a.text(j,i,str(mat[i,j]),ha='center',va='center',color=blue if mat[i,j] else gray)
for h in [a,x]:h.spines['left'].set_visible(False);h.tick_params(axis='y',length=0)
save(f,'F3')
