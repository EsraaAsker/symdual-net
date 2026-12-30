"""Fig. 2 (exchange of the legs, and placement error) and Supplementary Fig. S7 (BA under placement error) from out5/ex and the CSV files of E5."""
import glob,sys,os;import numpy as np,pandas as pd,matplotlib as mpl;mpl.use('Agg');import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'font.size':8,'svg.fonttype':'none','pdf.fonttype':42})
O=os.environ.get('RUNROOT','')+'out5/';OUT=os.environ.get('FIGOUT','figures/');BL,OR,GR='#257de0','#f47230','#9a9a9a';T,S='#1a1a1a','#555555'
def clean(a,g='y'):
    for s in('top','right'):a.spines[s].set_visible(False)
    for s in('left','bottom'):a.spines[s].set_color('#bdbdbd')
    a.tick_params(length=0,colors=S);a.grid(axis=g,color='#e8e8e8',lw=.7);a.set_axisbelow(True)
def ttl(a,l,t):a.set_title(f'{l}   {t}',loc='left',fontsize=8.5,weight='bold',color=T)
def save(f,n):
    for e in('png','pdf','svg'):f.savefig(OUT+n+'.'+e,dpi=400,bbox_inches='tight',facecolor='white',metadata={'Software':None} if e=='png' else {'Creator':None,'Producer':None} if e=='pdf' else {'Creator':None,'Date':None})
DN=dict(kp='KneE-PAD',ph='PHYTMO',gx='GAITEX');sw=pd.concat([pd.read_csv(q) for q in glob.glob(O+'ex/swap_*.csv')]);g=sw.groupby(['arm','ds'])[['BA','BA_swapped']].mean().unstack()
R=[('sym+noctx+dual','SymDual-Net'),('sym+noctx+dual+noinv+noflip','SymDual-Net, no invariance'),('fcn','FCN'),('unitcnn','Unit-wise CNN'),('cnnbilstm','CNN–BiLSTM'),('gru','GRU'),('tf','Transformer')];P=pd.read_csv('results_v5/e5_placement.csv');MK=dict(fcn='s',unitcnn='^',cnnbilstm='v',gru='P',tf='X')
def lines(x,col,lab,lets):
    for a,d,l in zip(x,DN,lets):
        for n in ['fcn','unitcnn','cnnbilstm','gru','tf']:q=P[(P.ds==d)&(P.arm==n+'+mirror')];a.plot(q.deg,q[col],color=GR,lw=1.2,marker=MK[n],ms=4,mew=0)
        q=P[(P.ds==d)&(P.arm=='sym+noctx+dual')];a.plot(q.deg,q[col],color=BL,lw=2,marker='o',ms=5,zorder=5);clean(a);ttl(a,l,DN[d]);a.set_xticks([0,10,20,30]);a.set_xlim(-2,32)
    x[0].set_ylabel(lab,color=S,fontsize=7.5);x[1].set_xlabel('Rotation of every sensor unit, simulated placement error (degrees)',color=S)
H=[plt.Line2D([],[],marker='o',color=BL,lw=2,ms=5)]+[plt.Line2D([],[],marker=MK[n],color=GR,lw=1.2,ms=4,mew=0) for n in MK];HL=['SymDual-Net','FCN','Unit-wise CNN','CNN–BiLSTM','GRU','Transformer']
f=plt.figure(figsize=(7.2,5.6));gs=f.add_gridspec(2,3,height_ratios=[1.15,1],hspace=.72,wspace=.13);x=[f.add_subplot(gs[0,0])];x+=[f.add_subplot(gs[0,i],sharey=x[0]) for i in(1,2)]
for a,d,l in zip(x,DN,'abc'):
    for i,(m,n) in enumerate(R):u,v=g.loc[m][('BA',d)],g.loc[m][('BA_swapped',d)];a.plot([u,v],[i,i],color='#c9c9c9',lw=2,zorder=1);a.scatter(v,i,s=34,facecolor='white',edgecolor=OR,lw=1.6,zorder=2,marker='D');a.scatter(u,i,s=24,color=BL,zorder=3,lw=0)
    clean(a,'x');ttl(a,l,DN[d]);a.set_xlim(45,102)
x[0].set_yticks(range(len(R)),[n for _,n in R],fontsize=7.5);x[0].invert_yaxis();[a.tick_params(labelleft=False) for a in x[1:]];x[1].set_xlabel('Balanced accuracy, correct versus incorrect, unseen individuals (%)',color=S)
f.legend([plt.Line2D([],[],marker='o',color=BL,lw=0,ms=5),plt.Line2D([],[],marker='D',mfc='white',mec=OR,lw=0,ms=5)],['Recorded legs','Legs exchanged'],ncol=2,frameon=False,fontsize=7.5,loc='center',bbox_to_anchor=(.51,.475))
y=[f.add_subplot(gs[1,0])];y+=[f.add_subplot(gs[1,i],sharey=y[0]) for i in(1,2)];lines(y,'differ','Decisions that differ (%)','def');y[0].set_ylim(-1,34);[a.tick_params(labelleft=False) for a in y[1:]];f.legend(H,HL,ncol=6,frameon=False,fontsize=7,loc='center',bbox_to_anchor=(.51,.012),handlelength=1.8,columnspacing=1.2);save(f,'fig2_exchange')
f,x=plt.subplots(1,3,figsize=(7.2,2.5),sharey=True,gridspec_kw=dict(wspace=.12));lines(x,'BA','Balanced accuracy (%)','abc');x[0].set_ylim(60,100);f.legend(H,HL,ncol=6,frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.51,-.14),handlelength=1.8,columnspacing=1.2);save(f,'figS7_placement')
