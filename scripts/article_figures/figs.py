"""Result figures of the three-dataset paper; reads out2/*.csv only."""
import sys,os,glob,pickle;sys.path.insert(0,'scripts');import numpy as np,pandas as pd;import fig_schem as fs;from fig_schem import mpl,plt,T,S
RR=os.environ.get('RUNROOT','./');fs.OUT='figures/';os.makedirs(fs.OUT,exist_ok=True);save=fs.save;O=RR+'out5/';BL,OR,AQ,GR='#257de0','#f47230','#00b894','#9a9a9a'
def clean(a,g='y'):
    for s_ in('top','right'):a.spines[s_].set_visible(False)
    for s_ in('left','bottom'):a.spines[s_].set_color('#bdbdbd')
    a.tick_params(length=0,colors=S);a.grid(axis=g,color='#e8e8e8',lw=.7);a.set_axisbelow(True)
def ttl(a,t):
    import re as _r
    t=_r.sub(r'^\((\w)\) ',r'\1   ',t);a.set_title(t,loc='left',fontsize=8.5,weight='bold',color=T)
D=pd.read_csv(O+'all_metrics.csv')
_a=D[D.table=='ablation'].copy();_a['arm']=_a.arm.str.replace(r' seed \d','',regex=True);D=pd.concat([D[D.table!='ablation'],_a.groupby(['table','ds','arm','split'],sort=False).mean(numeric_only=True).reset_index()],ignore_index=True)      # ablation: mean of three seeds per fold
_t=pd.read_csv('results_v5/tree_folds.csv').assign(table='new',arm='trees');D=pd.concat([D[~((D.table=='new')&(D.arm=='trees'))],_t],ignore_index=True)      # trees: three fits averaged, all datasets
NM=dict(fcn='FCN',unitcnn='Unit-wise CNN',cnnbilstm='CNN–BiLSTM',gru='GRU',tf='Transformer');DN=dict(kp='KneE-PAD (patients)',ph='PHYTMO',gx='GAITEX')
f,x=plt.subplots(1,3,figsize=(7.2,3),gridspec_kw=dict(wspace=.12),sharey=True);NM2={'trees':'Trees'};L=['SymDual-Net + trees','SymDual-Net','trees','MS-CNN-Transformer']+list(NM)
for q,(a,d) in enumerate(zip(x,('kp','ph','gx'))):
    lo=100
    for i,m in enumerate(L):
        v=D[(D.table=='new')&(D.ds==d)&(D.arm==m)].BA_all.values
        if not len(v):a.text(.5,i,'KneE-PAD only' if a is not x[0] else '',transform=a.get_yaxis_transform(),fontsize=6.5,color=S,ha='center',va='center');continue
        c=BL if 'Sym' in m else GR;a.scatter(v,np.full(len(v),i),s=13,color=c,alpha=.5,lw=0,zorder=3);a.plot([v.mean()]*2,[i-.27,i+.27],color=c,lw=2.4,zorder=4,solid_capstyle='round');a.text(.995,i,f'{v.mean():.1f}',transform=a.get_yaxis_transform(),fontsize=7,color=T,va='center',ha='right');lo=min(lo,v.min())
    a.set_xlim(lo-2,100+(100-lo)*.28);a.set_xticks([v for v in range(60,101,10 if d=='kp' else 5) if v>lo-2]);clean(a,'x');ttl(a,f'({"abc"[q]}) {DN[d]}');a.set_yticks(range(len(L)),[{**NM,**NM2}.get(m,m) for m in L],fontsize=7.5)
x[0].invert_yaxis();x[1].set_xlabel('Balanced accuracy, correct vs incorrect, unseen individuals (%)',color=S);f.subplots_adjust(wspace=.1);save(f,'fig5_main')
CM=pickle.load(open(O+'confusion.pkl','rb'));cm=mpl.colors.LinearSegmentedColormap.from_list('b',['#ffffff','#a9cbf5',BL,'#0b3d7a']);f,x=plt.subplots(1,3,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[9,5,8],wspace=.42))
for a,k,lb,t in zip(x,(('new','kp','SymDual-Net'),('new','ph','SymDual-Net'),('new','gx','SymDual-Net')),(['Sq C','Sq E1','Sq E2','Ex C','Ex E1','Ex E2','Ga C','Ga E1','Ga E2'],['Sq C','Sq W','Ex C','Ex W'],['RD C','RD to','RD pr','RD su','RG C','RG fl','RG ab','RG st']),('(a) KneE-PAD','(b) PHYTMO','(c) GAITEX')):
    M=CM[k];Q=M/np.maximum(M.sum(1,keepdims=True),1)*100;n=len(M);a.imshow(Q,cmap=cm,vmin=0,vmax=100)
    for i in range(n):
        for j in range(n):
            if M[i,j]:a.text(j,i,M[i,j],ha='center',va='center',fontsize=5.3 if n>4 else 6.3,color='white' if Q[i,j]>50 else T)
    a.set_xticks(range(n),lb,fontsize=6,rotation=60);a.set_yticks(range(n),lb,fontsize=6);a.tick_params(length=0);ttl(a,t);a.set_xlabel('Predicted',fontsize=7)
    for s_ in a.spines.values():s_.set_visible(False)
x[0].set_ylabel('Reference label',fontsize=7);save(f,'fig6_confusion')
A=D[(D.table=='ablation')&(D.ds=='kp')];b=A[A.arm=='full'].set_index('split');ab=['no invariance','no weight sharing','no between-leg difference','no posture signals','temporal path only','distribution path only','inertial only','sEMG only'];f,x=plt.subplots(1,3,figsize=(7.2,2.9),sharey=True,gridspec_kw=dict(wspace=.1))
for a,m,t in zip(x,('BA_all','BA_e0','BA_e1'),('(a) All exercises','(b) Squat','(c) Knee extension')):
    for i,n in enumerate(ab):v=(A[A.arm==n].set_index('split')[m]-b[m]).values;a.barh(i,v.mean(),height=.55,color=BL,alpha=.85);a.scatter(v,np.full(len(v),i),s=11,color=T,alpha=.6,lw=0,zorder=3)
    a.axvline(0,color='#9a9a9a',lw=.8);clean(a,'x');ttl(a,t)
x[0].set_yticks(range(len(ab)),[{'temporal path only':'Temporal path output','distribution path only':'Distribution path output'}.get(n,n[0].upper()+n[1:] if n[0]!='s' else n) for n in ab],fontsize=7.5);x[0].invert_yaxis();x[1].set_xlabel('Change in balanced accuracy (points)',color=S);save(f,'fig8_ablation')
oc=pd.concat([pd.read_csv(q) for q in glob.glob(O+'ex/occ_*.csv')]);sw=pd.concat([pd.read_csv(q) for q in glob.glob(O+'ex/swap_*.csv')]);f,x=plt.subplots(1,3,figsize=(7.2,2.9),gridspec_kw=dict(wspace=.62))
for q,(a,d) in enumerate(zip(x,('kp','ph','gx'))):
    o=oc[oc.ds==d].groupby(['occluded','path'],sort=False).BA_all.mean().unstack();o=o-o.loc['none'];o=o.drop('none');o=o.loc[[g for g in oc[oc.ds==d].occluded.unique() if g!='none']]
    for j,(p,c) in enumerate((('temporal',BL),('distribution',OR))):a.barh(np.arange(len(o))+(j-.5)*.38,o[p],height=.34,color=c,label=p.capitalize()+' path')
    lab={'acceleration or gravity':'Acceleration' if d!='gx' else 'Gravity','angular rate':'Angular rate','pelvis, sternum, toe units':'Trunk, toes','unit 1':'Thigh','unit 2':'Shin'};a.set_yticks(range(len(o)),[lab.get(n,(n[0].upper()+n[1:] if n!='sEMG' else n).replace(' unit','').replace('Rectus femoris','Rectus femoris').replace('Tibialis anterior','Tibialis anterior').replace('Gastrocnemius','Gastrocnemius')) for n in o.index],fontsize=6.5);a.invert_yaxis();a.axvline(0,color='#9a9a9a',lw=.8);clean(a,'x');ttl(a,f'({"abc"[q]}) {DN[d].split(" ")[0]}');a.set_xlabel('Change in BA',fontsize=7)
h,l=x[0].get_legend_handles_labels();f.legend(h,l,ncol=2,frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.1));save(f,'fig9_explain');
g=sw.groupby(['arm','ds'])[['BA','BA_swapped']].mean().unstack();R=[('sym+noctx+dual','SymDual-Net'),('sym+noctx+dual+noinv+noflip','SymDual-Net, no invariance')]+list(NM.items());f,x=plt.subplots(1,3,figsize=(7.2,2.7),sharey=True,gridspec_kw=dict(wspace=.1))
for q,(a,d) in enumerate(zip(x,('kp','ph','gx'))):
    for i,(m,n) in enumerate(R):
        u,v=g.loc[m][('BA',d)],g.loc[m][('BA_swapped',d)];a.plot([u,v],[i,i],color='#c9c9c9',lw=2,zorder=1);a.scatter(u,i,s=30,color=BL,zorder=3,lw=0);a.scatter(v,i,s=34,facecolor='white',edgecolor=OR,lw=1.6,zorder=4 if u!=v else 2,marker='D' if u!=v else 'D')
    clean(a,'x');ttl(a,f'({"abc"[q]}) {DN[d].split(" ")[0]}');a.set_xlim(45,102)
x[0].set_yticks(range(len(R)),[n for _,n in R],fontsize=7.5);x[0].invert_yaxis();x[1].set_xlabel('Balanced accuracy, correct vs incorrect, unseen individuals (%)',color=S)
f.legend([plt.Line2D([],[],marker='o',color=BL,lw=0,ms=5),plt.Line2D([],[],marker='D',mfc='white',mec=OR,lw=0,ms=5)],['Recorded legs','Legs exchanged'],ncol=2,frameon=False,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,-.13));save(f,'fig4_exchange')
P=pd.read_csv(O+'participants.csv');f,x=plt.subplots(1,3,figsize=(7.2,2.5),sharey=True,gridspec_kw=dict(wspace=.1))
for q,(a,d,m,E) in enumerate(zip(x,('kp','ph','gx'),('SymDual-Net','SymDual-Net','SymDual-Net'),(('Squat','Knee extension'),('Squat','Knee extension'),('RD','RGS')))):
    for k,(n,c) in enumerate(zip(E,(BL,OR))):v=np.sort(P[(P.table=='new')&(P.ds==d)&(P.arm==m)&(P.exercise==k)].acc.values);a.plot(np.linspace(0,100,len(v)),v,color=c,lw=1.6,marker='o',ms=3,label=n)
    clean(a);ttl(a,f'({"abc"[q]}) {DN[d].split(" ")[0]}');a.set_ylim(-2,104);a.legend(frameon=False,fontsize=7,loc='lower right')
x[0].set_ylabel('Accuracy of one individual (%)');x[1].set_xlabel('Individuals, ordered by accuracy (percentile)',color=S);save(f,'fig11_participants')
