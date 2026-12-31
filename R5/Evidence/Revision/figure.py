"""Reproduce Fig. S3 with Python, Matplotlib and NumPy. Supply results folder, output folder."""
from pathlib import Path
import sys,json,os
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],"pdf.fonttype":42,"svg.fonttype":"none","font.size":9,"axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.7,"legend.frameon":False,"text.color":"#203349","axes.edgecolor":"#405569","axes.labelcolor":"#203349","xtick.color":"#294259","ytick.color":"#294259","svg.hashsalt":"switch-S3"})
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
data=json.loads((src/'results.json').read_text())
fig,ax=plt.subplots(figsize=(162/25.4,66/25.4),dpi=360)
fig.subplots_adjust(left=.115,right=.975,bottom=.19,top=.944)
ax.set_axisbelow(True)
ax.grid(False)
ax.axhline(0,color='#607689',lw=.85,ls=(0,(4,3)))
for model,name,color,offset,marker in [('rk4','RK4-12 (487 trials)','#0F4D92',-.20,'o'),('discrete','Discrete-48 (479 trials)','#AD482E',.20,'s')]:
    a=data[model]
    t=np.array([r[2] for r in a]);assert t.tolist()==list(range(28,49,4))
    y,lo,hi=np.array([r[10:13] for r in a]).T
    ax.errorbar(t+offset,y,yerr=[y-lo,hi-y],color=color,fmt=marker+'-',lw=1.28,markersize=4.8,markeredgecolor='white',markeredgewidth=.55,elinewidth=1.0,capsize=2.5,capthick=1.0,label=name)
ax.set(xticks=t,yticks=[-30,-25,-20,-15,-10,-5,0,5],ylim=(-34,5.75),xlim=(26.9,49.1),xlabel="Cumulative field calls (image changed after call 24)",ylabel="Carry − reset (percentage points)")
ax.legend(loc='lower right',bbox_to_anchor=(.985,.055),fontsize=9,handlelength=2.0,labelspacing=.66)
ax.tick_params(length=3,width=.7)
fig.canvas.draw()
if os.environ.get('FIGURE_QA'):
    sys.path.insert(0,os.environ['FIGURE_QA'])
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig,json_out=str(out/'alignment.json'),strict=True)
fig.savefig(out/'S3.pdf',facecolor='white',metadata={'CreationDate':None})
fig.savefig(out/'S3.svg',facecolor='white',metadata={'Date':None})
fig.savefig(out/'S3.png',dpi=360,facecolor='white')
fig.savefig(out/'S3.tiff',dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
