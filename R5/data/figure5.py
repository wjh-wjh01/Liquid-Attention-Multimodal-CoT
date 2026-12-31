"""Figure 5. Quantitative comparison of corrections and lost choices.
The panel at left shows all test margins. The right panel separates corrections
from losses at the three fixed time constants. 178 mm, editable vector and 600 dpi.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'pdf.fonttype':42,'svg.fonttype':'none','font.size':7.5,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#4A5360','text.color':'#202D3E','axes.labelcolor':'#202D3E','legend.frameon':False,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.titlepad':7.5})
def rows(k):
    with (D/'paired'/k).open(encoding='utf8') as f:return list(csv.DictReader(f))
v=rows('margins.csv')
r=rows('sensitivity.csv')
assert len(v)==776 and len(r)==3
blue='#206393';red='#AD4A2C';ink='#364963';teal='#33867D'
fig=plt.figure(figsize=(178/25.4,80/25.4))
a=fig.add_axes([.094,.17,.35,.67]);b=fig.add_axes([.575,.17,.399,.67])
for pos,t in [(.009,'a'),(.503,'b')]:fig.text(pos,.968,t,va='top',fontweight='bold',fontsize=10)
a.set_title('Source image versus its nearest rival',fontsize=8.2,loc='left',fontweight='bold')
a.axhline(0,c='#6C7885',lw=.6);a.axvline(0,c='#6C7885',lw=.6)
a.plot([-1.13,1.5],[-1.13,1.5],ls='--',lw=.6,c='#ABB2BC')
for k,c,m,alpha,sz in [('hit_to_hit',teal,'o',.4,6),('miss_to_miss','#788391','s',.44,5),('miss_to_hit',blue,'^',.95,12),('hit_to_miss',red,'v',.95,13)]:
    items=[x for x in v if x['outcome']==k]
    a.scatter([float(x['early']) for x in items],[float(x['final']) for x in items],s=sz,c=c,marker=m,alpha=alpha,linewidths=0)
for x,y,t,c,h in [(.025,.965,'Corrected (47)',blue,'left'),(.975,.055,'Lost (15)',red,'right'),(.025,.042,'Missed twice (106)',ink,'left'),(.56,.965,'Retained (608)',teal,'center')]:
    a.text(x,y,t,ha=h,va='top' if y>.5 else 'bottom',fontsize=6.9,color=c,transform=a.transAxes,bbox=dict(fc='white',alpha=.85,ec='none',pad=1))
a.set(xlim=(-1.15,1.5),ylim=(-1.15,1.5),xticks=[-1,-.5,0,.5,1,1.5],yticks=[-1,-.5,0,.5,1,1.5],xlabel='Margin before choices',ylabel='Margin after choices')
b.set_title('Sensitivity to the time constant',fontsize=8.2,fontweight='bold',loc='left')
b.set_axisbelow(True);b.grid(axis='y',color='#DDE3E9',lw=.5)
for key,c,m,lab in [('recovered',blue,'^','Corrected'),('lost',red,'v','Lost')]:
    yy=[int(x[key]) for x in r]
    times=[.1,.5,1.5]
    b.plot(times,yy,marker=m,ms=5,lw=1.15,c=c,label=lab)
    for i,y in enumerate(yy):
        b.text(times[i],y+2.5,str(y),ha='center',color=c,fontsize=7.4)
b.set(xlim=(-.055,1.67),ylim=(0,59),xticks=[.1,.5,1.5],xticklabels=['0.1','0.5','1.5'],yticks=[0,10,20,30,40,50],xlabel='Time constant, τ',ylabel='Queries (of 776)')
b.legend(ncol=2,loc='upper right',fontsize=7.2,handlelength=1.2,columnspacing=1.2,borderpad=.15)
for e in ['pdf','svg','png','tiff']:
    fig.savefig(D/('F5.'+e),dpi=600 if e=='tiff' else 400,facecolor='white',**({'pil_kwargs':{'compression':'tiff_lzw'}} if e=='tiff' else {}))
fig.savefig(D/'F5-preview.png',dpi=156)
