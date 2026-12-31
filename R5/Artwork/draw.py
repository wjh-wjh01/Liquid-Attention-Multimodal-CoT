"""Regenerate from the archived records and the Figure 1 illustration.
Usage: python3 draw.py <replication root> <scene.png> <output dir>
"""
import csv,json,sys,os
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
src,photo,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True)
qa=out/'QA';qa.mkdir(exist_ok=True)
if os.getenv('FIGURE_QA'):
 sys.path.insert(0,os.environ['FIGURE_QA'])
 from audit_panel_alignment import require_matplotlib_panel_alignment
def read(name):
 with (src/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def js(name):return json.loads((src/name).read_text())
C='#1d59a7';O='#b95017';T='#00796c';P='#6556a6';G='#56677a';K='#132b41';L='#d6e0eb';B='#e9f2fc';A='#fff3e2';M='#e5f6f1'
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'CT-MCoT-R5','font.family':'Liberation Sans','font.size':7.6,'text.color':K,'axes.labelcolor':K,'axes.edgecolor':G,'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'xtick.color':K,'ytick.color':K,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.5,'ytick.major.pad':2.5,'axes.labelpad':3,'legend.frameon':False,'legend.fontsize':7.3,'lines.markersize':4.5,'lines.linewidth':1.2,'mathtext.fontset':'stix'})
W=322
def canvas(h):
 f=plt.figure(figsize=(W/72,h/72),dpi=300);f.H=h;return f
def area(f,x,y,w,h):
 return f.add_axes([x/W,1-(y+h)/f.H,w/W,h/f.H])
def label(f,x,y,s,c=K,size=7.6,b=False,ha='center',**kw):
 return f.text(x/W,1-y/f.H,s,color=c,fontsize=size,fontweight='bold' if b else 'normal',ha=ha,va='center',**kw)
def rect(f,x,y,w,h,fc='white',ec=L,rad=2,lw=.7,ds='-',**kw):
 p=FancyBboxPatch((x/W,1-(y+h)/f.H),w/W,h/f.H,boxstyle=f'round,pad=0,rounding_size={rad/W}',mutation_aspect=W/f.H,transform=f.transFigure,facecolor=fc,edgecolor=ec,lw=lw,linestyle=ds,**kw);f.add_artist(p);return p
def head(f,x,y,letter,title,color=C,fs=8.5):
 rect(f,x,y,11,11,color,color,5.5,.1);label(f,x+5.5,y+5.2,letter,'white',8.4,True);label(f,x+15,y+5.4,title,K,fs,True,'left')
def box(f,x,y,w,h,title,fc,ec,fs=7.5,b=False):
 rect(f,x,y,w,h,fc,ec);label(f,x+w/2,y+h/2,title,K,fs,b)
def arrow(f,x,y,u,v,c=G,style='-|>',lw=.85,ms=6.5):
 f.add_artist(FancyArrowPatch((x/W,1-y/f.H),(u/W,1-v/f.H),transform=f.transFigure,mutation_scale=ms,color=c,arrowstyle=style,lw=lw,shrinkA=.45,shrinkB=.45,connectionstyle='arc3',zorder=2))
def save(f,k):
 f.canvas.draw()
 if os.getenv('FIGURE_QA') and len(f.axes)>1: require_matplotlib_panel_alignment(f,json_out=qa/(k+'.alignment.json'),strict=True,row_groups=[['a','b']])
 for el in f.findobj(mpl.text.Text):
  if not el.get_visible() or not el.get_text():continue
  a=el.get_window_extent(f.canvas.get_renderer())
  if a.x0<-.3 or a.y0<-.3 or a.x1>f.bbox.width+.3 or a.y1>f.bbox.height+.3:print('EDGE',k,el.get_text(),a.bounds)
 f.savefig(out/(k+'.pdf'),dpi=600,metadata={'CreationDate':None})
 f.savefig(out/(k+'.svg'),dpi=600,metadata={'Date':None})
 import re
 sp=out/(k+'.svg');ss=re.sub(r'<!DOCTYPE[^>]*>', '',sp.read_text());ss=ss.replace('rotate(-0 ', 'rotate(0 ');ss=re.sub(r' transform="rotate[(]-?0[, ][^)]*[)]"','',ss);ss=re.sub(r'font: (?:700 )?([0-9.]+)px [^;"]+',lambda m:'font-size: '+m[1]+'px; font-family: Liberation Sans; font-weight: '+('700' if '700' in m[0] else '400'),ss);ss=re.sub(r'<text style="([^"]*?)font-size: ([0-9.]+)px; ',lambda m:'<text font-size="'+m[2]+'" style="'+m[1],ss);sp.write_text(ss)
 f.savefig(qa/(k+'.png'),dpi=300)
 if os.getenv('TIFF'):f.savefig(out/(k+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 plt.close(f)
def pair(h,t1,t2,x=35,gap=50,w=112,y=28,bot=30):
 f=canvas(h);head(f,2,3,'a',t1,C);head(f,164,3,'b',t2,T)
 a=area(f,x,y,w,h-y-bot);b=area(f,x+w+gap,y,w,h-y-bot)
 for ax in (a,b):ax.set_axisbelow(True);ax.grid(axis='y',color=L,lw=.45)
 return f,a,b
def zero(a):a.axhline(0,ls='--',lw=.65,color=G,zorder=1)
def legend(a,**kw):return a.legend(borderaxespad=.15,handlelength=1.35,handletextpad=.38,columnspacing=.75,**kw)
def main():
 # The panel is a view of the authors' submitted illustration, never a model observation.
 f=canvas(253)
 for x,y,w,h,c in [(1,1,127,183,C),(133,1,188,183,O),(1,189,320,63,T)]:rect(f,x,y,w,h,'none',c,4,.83,(0,(3,2)))
 head(f,6,6,'a','Grounding the question',C);head(f,138,6,'b','Coupled thought and attention',O)
 im=plt.imread(photo);assert im.shape[:2]==(558,886)
 ax=area(f,8,21,113,71);ax.imshow(im,interpolation='none');ax.set(xlim=(0,885),ylim=(557,0));ax.set_axis_off()
 # The two magnified details are literal views of the same illustration.
 from matplotlib.image import BboxImage
 from matplotlib.transforms import Bbox,TransformedBbox
 scene=im[:,:,:3]
 for x,detail,word,col in [(8,scene[265:500,0:235],'Chair',C),(47,scene[341:536,0:195],'Table',C),(86,scene[117:360,580:823],'Shelf',T)]:
  bb=TransformedBbox(Bbox.from_bounds(x/W,1-121/f.H,34/W,26/f.H),f.transFigure)
  pic=BboxImage(bb,interpolation='none');pic.set_data(detail[round(detail.shape[0]*.11):round(detail.shape[0]*.87)]);f.add_artist(pic)
  label(f,x+17,127,word,K,7.1,True)
 label(f,64.5,139,'What is left of the sofa',K,7.6,True);label(f,64.5,148,'beside the blue table?',K,7.6,True)
 box(f,8,156,52,14,'Text encoder','#f1effb',P,7.2);box(f,64,156,57,14,'Vision encoder',B,C,7.2)
 for x,c in [(8,P),(64,C)]:
  for j in range(6):rect(f,x+j*8.9,173,7,6,c if j%3 else 'white',c,.5,.52)
 box(f,142,24,42,119,'', '#f4f7fa',G);label(f,163,35,'Memory',K,7.6,True);label(f,163,46,'M',K,8.3,True)
 for j in range(8):
  for i in range(3):
   cc=P if j<3 else C
   rect(f,150+9*i,56+j*9,7,7,cc if (j+i*2)%3==1 else 'white',cc,.5,.52)
 label(f,163,134,'Fixed',G,7.2)
 arrow(f,123,161,141,138,C)
 for i,(t1,t2,fc,ec) in enumerate([('Thought slots  H(t)','Queries for each slot','#f1effb',P),('Attention scores  S(t)','Relaxation and diffusion',B,C),('Attention weights  A(t)','Masked softmax',M,T),('Context  U(t)','Weighted memory values',A,O)]):
  y=24+i*32;rect(f,196,y,104,23,fc,ec);label(f,248,y+7,t1,K,7.7,True);label(f,248,y+16,t2,K,7.2)
  if i<3:arrow(f,248,y+23,248,y+32,O)
 arrow(f,184,67.5,196,67.5,C);arrow(f,184,131.5,196,131.5,C)
 arrow(f,300,131,310,131,T,'-');arrow(f,310,131,310,35,T,'-');arrow(f,310,35,300,35,T)
 label(f,227,152,'Each slot updates its query using the context.',T,7.35,True)
 for x,txt,ec,fc in [(143,'H and S at t',P,'#f1effb'),(251,'H and S at t + h',C,B)]:box(f,x,161,62,16,txt,fc,ec,7.25,True)
 arrow(f,206,169,250,169,O);label(f,228,162,'RK4',O,7.05,True)
 head(f,6,194,'c','Fixed integration budget and answer readout',T)
 label(f,64,216,'12 RK4 steps · 48 calls',K,7.6,True);arrow(f,9,231,121,231,T)
 for j in range(13):rect(f,10+8.25*j,229,4,4,T if j<12 else 'white',T,2,.65)
 box(f,124,217,72,26,'Final slots and\npooled context',M,T);arrow(f,196,230,205,230)
 box(f,205,217,48,26,'Answer\ndecoder',B,C);arrow(f,253,230,262,230)
 rect(f,262,217,52,26,C,C);label(f,288,230,'Red\narmchair','white',7.9,True)
 save(f,'Figure_1')
 f=canvas(186)
 head(f,6,4,'a','One trajectory, 12 complete RK4 steps',T)
 for j in range(12):
  xx=10+j*25.4
  rect(f,xx,21,22,10,M,T,1,.5)
  for h in range(4):rect(f,xx+2.8+h*4.55,24,2.8,4,T,'none',.3,0)
 label(f,311,9.6,'4 stages per step',G,7.5,False,'right')
 for j,(title,c,fill,score,readout) in enumerate([('Carry the scores',C,B,'S at step k','Previous scores enter the next step.'),('Reset the scores',O,A,'0','The next step starts with zero scores.')]):
  y=36+j*64;rect(f,1,y,320,60,'none',c,3,.75,(0,(3,2)));head(f,6,y+4,'bc'[j],title,c)
  label(f,313,y+9.5,readout,K,7.5,False,'right')
  box(f,9,y+23,64,28,'RK4 step k\n4 field calls','#f3f6fa',G)
  box(f,129,y+18,55,16,'H at step k',M,T,7.8,True);box(f,129,y+39,55,16,score,fill,c,7.8,True)
  box(f,240,y+23,72,28,'RK4 step k + 1\n4 field calls','#f3f6fa',G)
  for dy,col,txt in [(26,T,'Thoughts'),(47,c,'Scores')]:
   arrow(f,73,y+dy,129,y+dy,col);arrow(f,184,y+dy,240,y+dy,col)
   label(f,101,y+dy-5.0,txt,K,7.1)
   label(f,212,y+dy-5.0,'Pass' if dy==26 or j==0 else 'Restart',col,7.1,True)
 label(f,161,174,'At all 11 boundaries, both rules preserve the thought state H.',K,7.9,True)
 save(f,'Figure_2')
 f,a,b=pair(156,'Preference after a new cue','Error at 48 field calls',x=32,w=118,gap=48,y=33)
 v=read('data/plots/reversal.csv');ts=[.1,.5,1.5];t=np.linspace(0,1,501);zero(a);a.axvline(.25,color=G,lw=.6,ls=':')
 for tau,c,ls in zip(ts,[T,C,O],['-','--','-.']):
  z=1-2*np.exp(-np.maximum(t-.25,0)/tau);x=.25+tau*np.log(2);assert abs(z[-1]-float(next(r['exact_final'] for r in v if float(r['tau'])==tau)))<1.e-10
  a.plot(t,z,ls,c=c,label=f'τ = {tau}'); 
  if x<=1:a.plot(x,0,'o',ms=4.7,mfc=c,zorder=6,mec='white',mew=.5,c=c)
 a.set(ylim=(-1.14,1.14),xlim=(0,1),xticks=[0,.25,.5,.75,1],xticklabels=['0','.25','.5','.75','1'],yticks=[-1,-.5,0,.5,1],xlabel='Time',ylabel='Score difference')
 a.legend(loc='lower center',bbox_to_anchor=(.5,1.012),ncol=3,columnspacing=.54,handletextpad=.22,handlelength=1.1,fontsize=7.05,borderaxespad=0)
 for n,col,mark in [('rk4',C,'o'),('euler',O,'s')]:
  vals=[float(x['abs_error']) for x in v if x['update']==n];b.plot(ts,np.log10(vals),marker=mark,c=col,label='RK4' if n=='rk4' else 'Euler')
 b.set(ylim=(-8.2,-.65),yticks=[-8,-6,-4,-2],xticks=ts,xticklabels=ts,xlim=(-.10,1.70),ylabel='log10(absolute error)',xlabel='Time constant')
 legend(b,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
 save(f,'Figure_3')
 fits=read('Evidence/AllFits/fits.csv')
 names=list(dict.fromkeys(u['configuration'] for u in fits));assert len(fits)==18
 scores=np.array([[100*int(r['correct_test'])/int(r['n_test']) for r in fits if r['configuration']==m] for m in names]);assert scores.shape==(6,3)
 ct=read('Evidence/contrasts.csv')[:2];ci=[[float(r[k]) for k in ['mean_pp','lower95_pp','upper95_pp']] for r in ct];ri=read('Evidence/Instant/contrasts.csv')[0];ci.append([float(ri[k])*100 for k in ['delta','low','high']])
 assert np.allclose(np.array(ci)[:,0],scores[0].mean()-scores[1:4].mean(1))
 f=canvas(168);head(f,2,3,'a','Net correct by seed');head(f,164,3,'b','Paired accuracy gaps',T)
 a=area(f,53,37,103,94);b=area(f,210,37,103,94)
 a.set_axis_off();v=np.rint((scores[0]-scores[1:4])*2017/100).astype(int);a.set(xlim=(0,3),ylim=(3,0))
 for i,title in enumerate(['Discrete','Multi','Instant']):
  label(f,49,37+(i+.5)*94/3,title,K,7.6,False,'right')
  for j,x in enumerate(v[i]):
   color=mpl.cm.Blues(.12+.78*abs(x)/32) if x>=0 else '#ffe0cb'
   a.add_patch(Rectangle((j,i),1,1,facecolor=color,ec='white',lw=1.1))
   a.text(j+.5,i+.5,f'{x:+d}',ha='center',va='center',fontsize=8.6,fontweight='bold',color='white' if x>=18 else K)
 for j,t in enumerate(['13','21','42']):label(f,53+(j+.5)*103/3,27,t,K,7.8,True)
 label(f,49,27,'Seed',G,7.5,True,'right');label(f,87,145,'RK4-12 minus comparator',K,7.5)
 forest(b,ci,['Discrete','Multi','Instant'],[-1,0,1,2],(-1.03,2.29))
 label(f,263,26,'95% intervals',G,7.6);save(f,'Figure_6')
 h=js('Evidence/History/result.json')['summary'];assert np.isclose(h['pp'],np.mean(scores[4]-scores[5]))
 f=canvas(179);head(f,2,3,'a','Where the gain arose');head(f,164,3,'b','Sensitivity to grouping',T)
 a=area(f,34,39,109,104);b=area(f,205,39,109,104)
 z=read('Evidence/History/Diagnostics/paired.csv')
 nets=np.array([[int(r['net']) for r in z if r['scope']==scope]for scope in ['four','rest']])
 assert list(nets.sum(0))==[r['net'] for r in h['pairs']]
 a.grid(False);a.set(xlim=(0,84),ylim=(-.62,2.62),yticks=[2,1,0],yticklabels=['13','21','42'],xticks=[0,20,40,60,80],ylabel='Seed',xlabel='Net correct answers')
 for j in range(3):
  for i,(color,fc) in enumerate([(C,'white'),('#a6d8d1',K)]):
   u=nets[:i,j].sum();n=nets[i,j];a.barh(2-j,n,left=u,height=.58,color=color)
   a.text(u+n/2,2-j,str(n),ha='center',va='center',fontsize=7.6,color=fc,fontweight='bold')
 label(f,46,26,'■  Four skills',C,7.45,True);label(f,114,26,'■  Other 111',T,7.45,True)
 cl=read('Evidence/Review/cluster_sensitivity.csv');ci2=[[float(cl[i][k]) for k in ['delta_pp','lower','upper']] for i in [0,4,5,6]]
 forest(b,ci2,['Image','Linked','Other 111','New stem'],[0,2,4,6],(-1.25,7.15))
 label(f,258,26,'Carry − reset · 95% intervals',G,7.45);save(f,'Figure_7')
 rows=read('Evidence/Revision/results/switch_trajectory.csv');q=[r for r in rows if r['model']=='rk4' and r['seed']=='all']
 xp=np.array([int(r['nfe']) for r in q]);assert len(q)==6
 f,a,b=pair(184,'Correct after the switch','Paired difference',x=33,w=116,gap=50,y=34,bot=57)
 for k,n,c,m in [('carry','Carry',C,'o'),('reset','One reset',O,'s')]:
  ys=[int(r[k]) for r in q];a.plot(xp,ys,color=c,marker=m,label=n,mfc='white' if k=='reset' else c,ms=4.2,ls='--' if k=='reset' else '-')
 a.set(xticks=xp,ylim=(248,431),yticks=[260,300,340,380,420],xlabel='Field calls',ylabel='Correct out of 487')
 legend(a,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.005));zero(b);diffplot(b,q,C,'o')
 b.set(xlabel='Field calls',ylabel='Carry − reset (points)',xticks=xp,ylim=(-36,6),yticks=[-30,-20,-10,0])
 label(f,257,25,'57 templates · 95% intervals',G,7.45)
 for xx,row,ttl,fc,ec in [(3,q[0],'Call 28',A,O),(165,q[-1],'Call 48',M,T)]:
  rect(f,xx,160,154,20,fc,ec,2,.55);label(f,xx+77,170,ttl+'    '+row['carry']+' vs '+row['reset']+' correct',ec,7.7,True)
 save(f,'Figure_8')
 m=read('Evidence/Efficiency/methods.csv');runs=read('Evidence/Efficiency/cost-by-seed.csv')
 inst=read('Evidence/Instant/by_seed.csv')
 m.append(dict(method='instant',hours=np.mean([float(v['seconds'])/3600 for v in inst]),active_1=inst[0]['active_early'],active_3=inst[0]['active_late']))
 runs.extend(dict(method='instant',hours=float(r['seconds'])/3600)for r in inst)
 f=canvas(175);head(f,2,3,'a','Recorded time per fit');head(f,164,3,'b','Active parameters',T)
 a=area(f,48,34,105,109);b=area(f,207,34,105,109)
 for ax in [a,b]:
  ax.set_axisbelow(True);ax.grid(False);ax.set(ylim=(-.5,3.66),yticks=[3,2,1,0],yticklabels=['RK4-12','Discrete','Multi-Q','Instant']);ax.tick_params(axis='y',length=0)
 for i,r in enumerate(m):
  y=3-i;hrs=[float(t['hours']) for t in runs if t['method']==r['method']];cc=[C,T,O,P][i];val=float(r['hours']);assert abs(np.mean(hrs)-val)<1e-6
  a.hlines(y,0,val,color=cc,alpha=.27,lw=4)
  a.scatter(hrs,[y-.08,y,y+.08],s=15,c=cc,edgecolors='white',lw=.45,zorder=3)
  a.text(val,y+.24,'%.2f'%val,ha='center',fontsize=7.3,color=cc,fontweight='bold')
  u=float(r['active_1'])/1e6;v=float(r['active_3'])/1e6
  b.barh(y,u,color=cc,height=.31);b.barh(y,v-u,left=u,color=K,height=.31)
  b.text(v,y+.24,'%.2f → %.2f'%(u,v),ha='right' if i==2 else 'center',color=cc,fontsize=7.2)
 a.set(xlim=(0,44),xticks=[0,10,20,30,40],xlabel='Hours per 3,000 updates');b.set(xlim=(0,94),xticks=[0,30,60,90],xlabel='Parameters (millions)')
 label(f,100,23,'Three seeds per method',G,7.3);label(f,259,23,'Stages 1–2 → stage 3',G,7.3)
 save(f,'Figure_9')
def forest(ax,ci,labs,ticks,lim):
 ax.set_axisbelow(True);ax.grid(False);ax.axvline(0,ls='--',c=G,lw=.8)
 for j,(v,l,h) in enumerate(ci):
  c=C if j==0 else T;ax.errorbar(v,len(ci)-1-j,xerr=[[v-l],[h-v]],fmt='o',color=c,ms=4.5,capsize=2.2,lw=1.1)
  ax.text(v,len(ci)-1-j+.23,f'{v:+.2f}',color=c,fontsize=7.3,ha='center',fontweight='bold')
 ax.set(xticks=ticks,xlim=lim,yticks=list(range(len(ci)))[::-1],yticklabels=labs,ylim=(-.45,len(ci)-.29),xlabel='Percentage points')
 ax.tick_params(axis='y',length=0,labelsize=7.45)
def diffplot(ax,q,c,m,off=0,lab=None):
 x,y,l,h=np.array([[float(r[k]) for k in ['nfe','delta_pp','lo95','hi95']] for r in q]).T
 ax.errorbar(x+off,y,yerr=[y-l,h-y],fmt=m+'-',lw=1.05,ms=4.1,capsize=2.1,elinewidth=.85,color=c,mec='white',mew=.5,label=lab)
def supplement():
 test=read('data/analysis/graph_results/test.csv');st=read('data/analysis/graph_results/strata.csv');seeds=[13,21,42]
 f,a,b=pair(155,'Fourth-hop set recovery','Degree-three graphs',x=46,w=105,gap=56,y=29)
 for i,(m,c) in enumerate(zip(['RK4','Discrete','Instant','DP54'],[C,P,O,T])):
  arr=np.array([100*np.mean([int(r['exact4']) for r in test if r['model']==m and int(r['seed'])==ss]) for ss in seeds])
  a.plot(arr,3-i+np.array([.12,0,-.12]),'o',color=c,mec='white',mew=.4);a.vlines(arr.mean(),3-i-.24,3-i+.24,color=K)
 a.grid(False);a.grid(axis='x',lw=.5,c=L);a.set(yticks=[3,2,1,0],yticklabels=['RK4','Discrete','Instant','Adaptive'],xticks=[94,96,98,100],xlim=(93.6,100.23),ylim=(-.5,3.5),xlabel='Exact sets (%)')
 for i,ss in enumerate(seeds):
  vals=[float(next(x['nfe_mean'] for x in st if int(x['seed'])==ss and int(x['degree'])==3 and int(x['exact'])==k)) for k in (1,0)]
  b.plot([i-.11,i+.11],vals,c=G)
  for j,c in enumerate([T,O]):b.plot(i+(-.11 if j==0 else .11),vals[j],marker=['o','s'][j],c=c,label=['Exact','Inexact'][j] if i==0 else None)
 b.set(xticks=range(3),xticklabels=seeds,xlim=(-.4,2.4),xlabel='Seed',ylabel='Mean field calls',ylim=(30,54))
 legend(b,ncol=2,loc='upper center');save(f,'Figure_S1')
 f,a,b=pair(155,'Corrected · question 121','Lost · question 237',x=40,w=110,gap=52)
 d=np.load(src/'data/visual/evidence/inputs.npz',allow_pickle=False);tt=np.linspace(0,1,501)
 for j,(ax,pid) in enumerate([(a,121),(b,237)]):
  i=int(np.where(d['test_pid']==pid)[0][0]);gold=i%4;u=d['test_early'][i];v=d['test_full'][i];z=v+(u-v)*np.exp(-tt[:,None]/.1);gap=z[:,gold]-np.delete(z,gold,axis=1).max(1)
  tie=np.interp(0,gap if j==0 else gap[::-1],tt if j==0 else tt[::-1]);assert abs(tie-[.058,.598][j])<.001
  zero(ax);ax.axvline(tie,c=G,ls=':',lw=.6);ax.plot(tt,gap,c=[C,O][j]);ax.plot(tie,0,'o',color=[C,O][j]);ax.set(xlim=(0,1),xticks=[0,.5,1],ylabel='Source minus best rival',xlabel='Time after choices appear')
  ax.grid(False);label(f,[95,257][j],20,f'Tie at {tie:.3f}   ·   Final {gap[-1]:+.5f}',G,7.1)
  if j==1:ax.set_ylim(-.022,.137)
 save(f,'Figure_S2')
 f=canvas(141);a=area(f,38,20,274,90);zero(a)
 rows=read('Evidence/Revision/results/switch_trajectory.csv')
 for m,c,mo,dx,la in [('rk4',C,'o',-.18,'RK4 (487 trials)'),('discrete',O,'s',.18,'Discrete (479 trials)')]:
  diffplot(a,[r for r in rows if r['model']==m and r['seed']=='all'],c,mo,dx,la)
 a.set(xticks=range(28,49,4),ylim=(-36,5),xlabel='Field calls since the start of the trajectory',ylabel='Carry − reset (points)');legend(a,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01));save(f,'Figure_S3')
 f,a,b=pair(123,'Common scalar mean','One-hot representations',x=31,w=116,gap=53,y=26)
 for j,(val,col) in enumerate([(2,C),(1,T)]):
  a.plot([-val,val],[1-j]*2,marker=['o','s'][j],c=col);a.plot(0,1-j,'X',color=O)
 a.set(yticks=[1,0],yticklabels=['{a, d}','{b, c}'],xticks=[-2,-1,0,1,2],ylim=(-.5,1.5),xlim=(-2.4,2.4),xlabel='Scalar embedding')
 a.text(0,.5,'Mean = 0',ha='center',va='center',color=O)
 b.grid(False);mat=np.array([[.5,0,0,.5],[0,.5,.5,0]]);b.imshow(mat,cmap='Blues',vmin=-.05,vmax=.8,aspect='auto')
 for i in range(2):
  for j in range(4):b.text(j,i,'%g'%mat[i,j],ha='center',va='center',color='white' if mat[i,j] else K)
 b.set(xticks=range(4),xticklabels=list('abcd'),yticks=[0,1],yticklabels=['{a, d}','{b, c}'],xlabel='Coordinate')
 save(f,'Figure_S4')
 f,a,b=pair(155,'Budget and recovery','Frozen-state readout',x=33,w=115,gap=50,y=33)
 g=js('data/analysis/budget_shift.json');zero(a)
 for j,co in enumerate([C,T,P]):a.plot(np.array([0,1])+.045*(j-1),[g['gap32_pp'][j],g['gap48_pp'][j]],marker=['o','s','^'][j],c=co,label=str(seeds[j]))
 a.set(xlim=(-.22,1.22),ylim=(-.57,1.07),xticks=[0,1],xticklabels=[32,48],ylabel='RK4 − discrete (points)',xlabel='Calls per graph')
 legend(a,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01))
 dat=read('data/analysis/query_results/summary.csv')
 for k,n,c,m,ls in [('sign','Sign',T,'o','-'),('state','Ridge',C,'s','-'),('shift','Shifted',O,'^','--'),('start','Initial',G,'d',':')]:
  b.plot(range(1,5),[float(x['exact_pct']) for x in dat if x['control']==k],label=n,c=c,marker=m,ls=ls,mfc='white' if k=='state' else c,ms=3.8)
 b.set(xlim=(.8,4.2),ylim=(-5,106),xticks=range(1,5),xlabel='Hop',ylabel='Exact sets (%)');b.grid(False);legend(b,loc='center left',ncol=2);save(f,'Figure_4')
 f,a,b=pair(158,'Source image versus rival','Time constant and rank',x=31,w=116,gap=47,y=36)
 data=read('data/paired/margins.csv');sens=read('data/paired/sensitivity.csv');assert len(data)==776
 zero(a);a.axvline(0,color=G,lw=.55);a.plot([-1.1,1.5],[-1.1,1.5],'--',c=G,lw=.55);a.grid(False)
 for k,c,m,alpha,sz in [('hit_to_hit',T,'o',.42,5),('miss_to_miss',G,'s',.45,5),('miss_to_hit',C,'^',.9,10),('hit_to_miss',O,'v',.95,10)]:
  q=[r for r in data if r['outcome']==k];a.scatter([float(r['early']) for r in q],[float(r['final']) for r in q],marker=m,c=c,s=sz,lw=0,alpha=alpha)
 a.set(xlim=(-1.15,1.5),ylim=(-1.15,1.5),xticks=[-1,0,1],yticks=[-1,0,1],xlabel='Margin before choices',ylabel='Margin after choices')
 b.grid(False)
 for k,c,m,n in [('recovered',C,'^','Corrected'),('lost',O,'v','Lost')]:
  vals=[int(r[k]) for r in sens];b.plot([.1,.5,1.5],vals,c=c,marker=m,label=n)
  for i,y in enumerate(vals):b.text([.1,.5,1.5][i],y+3,str(y),c=c,ha='center')
 b.set(xlim=(-.10,1.70),ylim=(0,56),xticks=[.1,.5,1.5],xticklabels=[.1,.5,1.5],xlabel='Time constant',ylabel='Queries out of 776')
 label(f,55,25,'▲ 47 corrected',C,7.5,True);label(f,123,25,'▼ 15 lost',O,7.5,True);legend(b,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2);save(f,'Figure_5')
if __name__=='__main__':main();supplement()
