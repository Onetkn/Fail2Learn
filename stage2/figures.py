"""Recreate the two exploratory Phase 1 figures from the program-level table."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from stage2.data import ROOT
from stage2.metrics import table

def main():
    path=ROOT/'offline'
    rows=list(csv.DictReader((path/'pairs.csv').open(encoding='utf8')))
    colors=['#135576','#b54728']
    arms=['binary','first_error']
    labels=['E1  Final reward','E4  First-error mask']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#133547','xtick.color':'#385665','ytick.color':'#385665'})
    fig,axes=plt.subplots(1,2,figsize=(11,5.1),sharey=True)
    fig.subplots_adjust(left=.08,bottom=.21,top=.72,right=.97,wspace=.09)
    fig.text(.06,.91,'Correct transitions persist after state errors',fontsize=18,weight='bold')
    fig.text(.06,.84,'Phase 1  /  Standard test  ·  256 pairs, seeds 42–44  ·  Both operators included')
    buf=[]
    for ax,a,c,l in zip(axes,arms,colors,labels):
        subset=[r for r in rows if r['arm']==a and r['split']=='test']
        ax.set_title(l,loc='left',weight='bold',color=c)
        for field,style,marker in [('local_bits','--','s'),('state_bits','-','o')]:
            percent=[]
            ns=[]
            for k in range(5):
                bits=[int(s[k]) for r in subset if int(r['length'])>k for s in r[field].split('/')]
                percent.append(np.mean(bits)*100)
                ns.append(len(bits))
                buf.append(dict(method=a,metric=field,step=k+1,n=len(bits),hits=sum(bits),pct=percent[-1]))
            ax.plot(range(1,6),percent,style,marker=marker,lw=2,color=c,mfc='white' if marker=='s' else c,
                    label='Local delta' if marker=='s' else 'Absolute state')
            ax.text(5.12,percent[-1],f'{percent[-1]:.1f}%',va='center',color=c,fontsize=10)
        ax.grid(axis='y',color='#dee8eb')
        ax.set_axisbelow(True)
        ax.set(ylim=(0,80),xlim=(.85,5.8),xticks=range(1,6),xticklabels=[f'{j+1}\n{n:,}' for j,n in enumerate(ns)])
        ax.legend(frameon=False,loc='upper right',fontsize=9)
    axes[0].set_ylabel('Accuracy (%)')
    fig.text(.06,.05,'Step index above answer count. Later steps include only longer loops. Invalid answers count as misses.',fontsize=10)
    fig.savefig(path/'profiles.png',dpi=150)
    plt.close(fig)
    table(path/'profiles.csv',buf)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    fig.subplots_adjust(left=.11,right=.99,bottom=.2,top=.73,wspace=.17)
    fig.text(.05,.91,'Where do both operators finish correctly?',fontsize=18,weight='bold')
    fig.text(.05,.83,'Phase 1  /  Standard test  ·  256 pairs, seeds 42–44  ·  Cells show hits / pair-seed observations')
    grid=[]
    for ax,a,l in zip(axes,arms,labels):
        image=np.zeros((3,4))
        for j,b in enumerate(['min','inner','max']):
            for k in range(4):
                s=[int(r['hit']) for r in rows if r['split']=='test' and r['arm']==a and r['band']==b and int(r['position'])==k+1]
                image[j,k]=np.mean(s)*100
                ax.text(k,j,f'{np.mean(s)*100:.1f}%\n{sum(s)}/{len(s)}',ha='center',va='center',
                        color='white' if image[j,k]>11 else '#143b4d',weight='bold',fontsize=10)
                grid.append(dict(method=a,rank=b,position=k+1,hits=sum(s),n=len(s)))
        ax.imshow(image,vmin=0,vmax=20,cmap='Blues',aspect='auto')
        ax.set_title(l,loc='left',weight='bold')
        ax.set(xticks=range(4),xticklabels=range(1,5),yticks=range(3),yticklabels=['Min','Interior','Max'])
        ax.tick_params(length=0,pad=7)
    fig.text(.05,.05,'Column = equality position. Row = cutoff rank. Same scale (0–20%). The last iteration was excluded.',fontsize=10)
    fig.savefig(path/'boundary.png',dpi=150)
    plt.close(fig)
    table(path/'boundary.csv',grid)
if __name__=='__main__':main()
