"""Figure 1. All panels come from simulator replays and a deployed checkpoint."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
src=Path(__file__).parent
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
plt.rcParams.update({'font.family':'Arial','font.size':7.4,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6,'axes.labelpad':2,'text.color':'#162532','axes.labelcolor':'#162532','axes.edgecolor':'#647079','xtick.color':'#36424b','ytick.color':'#36424b'})
fig=plt.figure(figsize=(7.1,4.48))
ink='#162532'; cool='#1E617E'; hot='#C2672A'
summary=json.loads(Path('training-study/stopped-action-summary.json').read_bytes())['tasks']
images=[];lower=[]
for col,(task,title) in enumerate([('cube','Cube'),('pusht','PushT')]):
    d=np.load(src/f'{task}-replay.npz')
    offset=.495*col
    def label(x,y,text,**kw):fig.text(x+offset,y,text,**kw)
    label(.027,.954,'a' if col==0 else 'b',fontsize=11,weight='bold')
    label(.055,.954,title,fontsize=11,weight='bold')
    label(.027,.902,'Simulator replay',fontsize=8.5,weight='bold')
    imgs=d['frames']
    # Identical pixel crop for every branch and tick of each task.
    crop=(slice(19,143),slice(0,124)) if task=='cube' else (slice(71,158),slice(79,166))
    for j,tick in enumerate([0,3,5]):
        x=.072+offset+j*.134
        fig.text(x+.062,.857,['Shared start','After 3 actions','After 5 actions'][j],ha='center',fontsize=7.1)
        for r in [0,1]:
            ax=fig.add_axes([x,.684-r*.167,.124,.16])
            ax.imshow(imgs[r,tick][crop],interpolation='nearest',aspect='equal')
            ax.set_axis_off();images.append(ax)
    for r,name,clr in [(0,'A',cool),(1,'B',hot)]:
        label(.043,.759-r*.167,name,ha='center',va='center',fontsize=8,weight='bold',color=clr)
    label(.027,.459,'Physical trajectory',fontsize=8.3,weight='bold')
    label(.285,.459,'Endpoint matching',fontsize=8.3,weight='bold')
    ax=fig.add_axes([.084+offset,.145,.155,.246])
    b=fig.add_axes([.315+offset,.145,.141,.246])
    lower.extend([ax,b])
    state=d['states']
    for r,(color,marker,ls) in enumerate([(cool,'o','-'),(hot,'s','--')]):
        y=state[r,:,2]*100 if task=='cube' else state[r,:,1]-state[r,0,1]
        ax.plot(np.arange(6),y,color=color,marker=marker,ms=2.8,ls=ls,lw=1.25,label='AB'[r],mfc=color if r==0 else 'white',mew=.75)
    ax.set_xlim(-.18,5.18);ax.set_xticks([0,1,2,3,4,5]);ax.set_xlabel('Primitive action step')
    ax.set_ylabel('Cube height (cm)' if task=='cube' else 'Pusher Δy (sim. px)')
    if task=='cube':ax.set_ylim(0,19);ax.set_yticks([0,5,10,15])
    else:ax.set_ylim(-5,4);ax.set_yticks([-4,-2,0,2,4])
    for batch,(p,mark,shift) in enumerate([('first','o',-.13),('second','s',.13)]):
        vals=[summary[task]['replay'][p][m]['rate'] for m in ('clock','cancelled')]
        b.plot(np.array([0,1])+shift,vals,ls='none',marker=mark,ms=4.2,mfc=ink if batch==0 else 'white',mec=ink,mew=.9,clip_on=False)
    b.axhline(50,ls=':',color='#808991',lw=.8)
    b.set_ylim(40,102);b.set_yticks([50,75,100]);b.set_xlim(-.42,1.42)
    b.set_xticks([0,1],['Ordinary','Fine']);b.set_ylabel('Correct pairs (%)')
    label(.029,.044,f"LeWM swaps A/B  (cos = {float(d['cosine']):+.2f})",fontsize=7.2)
    label(.277,.044,'●  Batch 1     □  Batch 2',fontsize=6.8)
fig.canvas.draw()
# Corresponding task panels share geometries; unlike axes (image / trace / score) have different roles.
for name,axes in [('frames',images),('trajectory',[lower[0],lower[2]]),('matching',[lower[1],lower[3]])]:
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=[str(i) for i in range(len(axes))],row_groups=([['0','2','4'],['1','3','5'],['6','8','10'],['7','9','11']] if name=='frames' else [['0','1']]),column_groups=([[str(i),str(i+1)] for i in range(0,12,2)] if name=='frames' else []),json_out=src/f'{name}-alignment.json',tolerance_pt=1.5)
fig.savefig(src/'figure1-action-order.pdf')
fig.savefig(src/'figure1-action-order.png',dpi=350)

fig.savefig(src/'figure1-action-order.svg')
