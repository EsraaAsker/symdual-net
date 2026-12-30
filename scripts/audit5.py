"""Independent recomputation of the manuscript numbers from the saved predictions (scikit-learn; does not import final4). Seeds 1-3 for every arm (FROZEN4.json). -> out5/"""
import numpy as np,pandas as pd,json,os,glob
from sklearn.metrics import balanced_accuracy_score as BA,f1_score,accuracy_score as AC,roc_auc_score as AUC
from scipy.stats import wilcoxon
W='./';k=np.load(W+'data/k.npy');G={d:np.load(W+f'data/{d}.npz')['K'] for d in('ph','gx')}
S=dict(kp=k[:,0],ph=G['ph'][:,0],gx=G['gx'][:,0]);E=dict(kp=k[:,1]//3,ph=G['ph'][:,1],gx=G['gx'][:,1]);C=dict(kp=k[:,1]%3,ph=G['ph'][:,2],gx=G['gx'][:,2])
NE=dict(kp=3,ph=2,gx=2);M=dict(kp=3,ph=2,gx=4);DU='sym+noctx+dual';KS=[f'subject_independent_fold{i}' for i in range(5)];SD=[f'sd{i}' for i in range(42,46)];GF=[f'g{i}' for i in range(5)]
def ld(d,sp,c,s):
    z=np.load(W+(f'runs/{sp}__base__s{s}.npz' if c=='base' else f'runs2/{d}_{sp}__{c}__s{s}.npz'));P=z['pte']
    if 'pst' in z:P=(P+z['pst'])/2
    return z['te'],P
def score(d,P):n=NE[d]*M[d];fl=P[:,-n:]/P[:,-n:].sum(1,keepdims=True);b=P[:,NE[d]+1]/P[:,NE[d]:NE[d]+2].sum(1);return (b+1-fl[:,::M[d]].sum(1))/2
def ens(d,sp,c,ss):
    q=[ld(d,sp,c,s) for s in ss];assert all((a[0]==q[0][0]).all() for a in q);return q[0][0],np.mean([a[1] for a in q],0)
def nrm(P):return P/P[:,3:5].sum(1,keepdims=True)
def arm(d,sp,a):
    if a=='SymDual-Net':return ens(d,sp,DU,(1,2,3))
    if a=='trees':return ens(d,sp,DU,(1,))[0],np.load(W+f'runs/feat_et_{sp}_test.npy')
    if a=='SymDual-Net + trees':i,P=arm(d,sp,'SymDual-Net');return i,(nrm(P)+nrm(arm(d,sp,'trees')[1]))/2
    if a=='MS-CNN-Transformer':return ens(d,sp,'base',(1,2,3))
    if ' seed ' in a:c,s=a.split(' seed ');return ld(d,sp,{'SymDual-Net':DU,'MS-CNN-Transformer':'base'}.get(c,c),int(s))
    return ens(d,sp,a,(1,2,3))
D=pd.read_csv(W+'out5/all_metrics.csv');bad=n=0;L=[]
for (t,d,a,sp),r in D[D.table.isin(['new','known'])].set_index(['table','ds','arm','split']).iterrows():
    if 'path' in a or a.count('+')>1 and 'trees' in a:continue
    i,P=arm(d,sp,a);w=C[d][i]>0;q=score(d,P)>.5;e=E[d][i];v=dict(acc_all=100*AC(w,q),BA_all=100*BA(w,q),F1_all=100*f1_score(w,q,average='macro'),acc_e0=100*AC(w[e==0],q[e==0]),acc_e1=100*AC(w[e==1],q[e==1]))
    y=e*M[d]+C[d][i];v['flat_F1']=100*f1_score(y,P[:,-NE[d]*M[d]:].argmax(1),average='macro',labels=np.unique(y))
    for m,x in v.items():
        n+=1
        if abs(x-r[m])>.01:bad+=1;L.append((t,d,a,sp,m,round(x,2),round(r[m],2)))
print('metrics recomputed',n,'mismatches',bad,L[:8])
# leakage: no participant in both train and test; every participant tested once
for d,F in(('kp',KS),('ph',GF),('gx',GF)):
    T=[set(S[d][ld(d,sp,DU,1)[0]]) for sp in F];print(d,'people tested',[len(t) for t in T],'overlap between test folds',sum(len(a&b) for x,a in enumerate(T) for b in T[x+1:]),'total',len(set.union(*T)),'repetitions',sum(len(ld(d,sp,DU,1)[0]) for sp in F))
for sp in KS:J=json.load(open(W+f'data/{sp}.json'));p=[{t.split('/')[0] for t in J[q]} for q in('train','inner_val','test')];assert not(p[0]&p[1]|p[0]&p[2]|p[1]&p[2])
print('KneE-PAD train/validation/test people disjoint: ok')
# paired differences: participant bootstrap (new random stream), one-sided-free p from the bootstrap, Holm; Wilcoxon over participants
R=[]
def pair(d,F,a,b,n=10000):          # mean over seeds 1-3 of the paired difference between single networks
    Q=[];AC_=[]
    for sd in(1,2,3):
        A=[arm(d,sp,f'{a} seed {sd}') for sp in F];B=[arm(d,sp,f'{b} seed {sd}') for sp in F];i=np.concatenate([x[0] for x in A]);assert (i==np.concatenate([x[0] for x in B])).all();w=C[d][i]>0;x=(score(d,np.concatenate([q[1] for q in A]))>.5)==w;y=(score(d,np.concatenate([q[1] for q in B]))>.5)==w;u=S[d][i];U=np.unique(u)
        Q.append([[w[u==v].sum(),(~w[u==v]).sum(),(x&w)[u==v].sum(),(x&~w)[u==v].sum(),(y&w)[u==v].sum(),(y&~w)[u==v].sum()] for v in U]);AC_.append([x[u==v].mean()-y[u==v].mean() for v in U])
    T=np.array(Q,float);h=lambda t:50*((t[...,2]-t[...,4])/t[...,0]+(t[...,3]-t[...,5])/t[...,1]);g=np.random.default_rng(77).integers(len(U),size=(n,len(U)));b_=np.mean([h(q[g].sum(1)) for q in T],0);dd=np.mean(AC_,0);p=min(1,2*min((b_<=0).mean(),(b_>=0).mean())+1/n);ps=h(T.sum(1))
    return dict(ds=d,model=a,comparator=b,dBA=ps.mean(),dBA_seed_min=ps.min(),dBA_seed_max=ps.max(),lo=np.percentile(b_,2.5),hi=np.percentile(b_,97.5),p_boot=p,p_wilcoxon=wilcoxon(dd).pvalue,better=(dd>0).sum(),worse=(dd<0).sum())
PU=['fcn','unitcnn','cnnbilstm','gru','tf']
for d,F in(('kp',KS),('ph',GF),('gx',GF)):
    for suf in('','+mirror'):
        r=[pair(d,F,'SymDual-Net',m+suf) for m in PU];r=pd.DataFrame(r);r['family']=d+suf
        for c in('p_boot','p_wilcoxon'):o=np.argsort(r[c].values);h=np.maximum.accumulate(np.minimum(1,r[c].values[o]*(5-np.arange(5))));z=np.empty(5);z[o]=h;r[c+'_holm']=z
        R.append(r)
R=pd.concat(R);R.to_csv(W+'out5/holm.csv',index=False);pd.set_option('display.width',250);pd.set_option('display.max_columns',30);print(R.drop(columns=['model','ds']).round(4).to_string())
# weight transfer: ranking versus threshold
Q=[]
for t,F in(('new',KS),('known',SD)):
    for a in('SymDual-Net','SymDual-Net + trees','MS-CNN-Transformer','fcn',DU+'+noinv+noflip',DU):
        try:A=[arm('kp',sp,a if a!=DU else 'SymDual-Net seed 1') for sp in F]
        except FileNotFoundError:continue
        r=dict(table=t,arm=a);au=[];a2=[];sp90=[]
        for i,P in A:
            y=k[i,1];s=score('kp',P);m=y<=1;au.append(AUC(y[m]==1,s[m]));m=(y==0)|(y==2);a2.append(AUC(y[m]==2,s[m]))
            th=np.quantile(s[y==0],.8);sp90.append((s[y==1]>th).mean())
        i=np.concatenate([x[0] for x in A]);s=np.concatenate([score('kp',x[1]) for x in A]);y=k[i,1];r.update(AUC_E1=np.mean(au),AUC_E2=np.mean(a2),E1_found_at_80pct_specificity=np.mean(sp90),E1_found=np.mean([(score('kp',P)[k[i,1]==1]>.5).mean() for i,P in A]),C_accepted=np.mean([(score('kp',P)[k[i,1]==0]<=.5).mean() for i,P in A]))
        if t=='new':
            u=k[i,0];pp=[(v,(s[(u==v)&(y==1)]>.5).mean(),((u==v)&(y==1)).sum()) for v in np.unique(u) if ((u==v)&(y==1)).any()];z=np.array([p[1] for p in pp]);r.update(patients_with_E1=len(z),none_found=(z==0).sum(),under_half=(z<.5).sum(),at_least_80=(z>=.8).sum())
            wi=[AUC(y[(u==v)&(y<=1)]==1,s[(u==v)&(y<=1)]) for v in np.unique(u) if ((u==v)&(y==1)).any() and ((u==v)&(y==0)).any()];r.update(within_patient_AUC_median=np.median(wi),n_within=len(wi))
        Q.append(r)
Q=pd.DataFrame(Q);Q.to_csv(W+'out5/weight_transfer.csv',index=False);print(Q.round(3).to_string())
