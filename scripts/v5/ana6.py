"""Copy of ana4.py for the runs with the same leg order in all datasets (runs6/, data/cm2.npz). usage: ana6.py cm"""
import sys,os;sys.path.insert(0,'./scripts');import numpy as np,pandas as pd;from final4 import *
O4='results_v5/';what=sys.argv[1];R4=W+'runs6/';rng=lambda:np.random.default_rng(0)
def ld(f):z=np.load(f);return z['te'],(z['pte']+z['pst'])/2
def arm(d,sp,c,ss,root):r=[ld(f'{root}{d}_{sp}__{c}__s{q}.npz') for q in ss];return r[0][0],np.mean([q[1] for q in r],0)
def bs(fn,u,n=2000):
    us=np.unique(u);ix=[np.flatnonzero(u==v) for v in us];r=rng();o=[]
    for _ in range(n):
        try:o.append(fn(np.concatenate([ix[j] for j in r.integers(len(us),size=len(us))])))
        except ZeroDivisionError:pass
    o=np.array(o,float);return np.nanpercentile(o,[2.5,97.5])
def ba(w,q):return 50*(q[w].mean()+(~q[~w]).mean()) if w.any() and (~w).any() else np.nan
if what=='xt':
    T=[]
    for d in('kp','gx'):
        z=np.load(O4+f'xt_{d}.npz');s,e,c,m,ne=LAB[d];i=z['ii'];u=s[i];ex=e[i];t=c[i];N=list(z['names']);L=[P.argmax(1)+1 for P in z['P']]
        for k in range(2):
            j=np.flatnonzero(ex==k);ty=np.unique(t[j]);f=lambda l,a:100*np.mean([(l[a][t[a]==v]==v).mean() if (t[a]==v).any() else np.nan for v in ty]);b0=f(L[0],j)
            for n,l in zip(N,L):
                lo,hi=bs(lambda a:f(l,j[a])-f(L[0],j[a]),u[j]);r=dict(ds=d,ex=k,occluded=n,n=len(j),BA=f(l,j),change=f(l,j)-b0,lo=lo,hi=hi)
                for v in ty:
                    h=j[t[j]==v];r[f'rec{v}']=100*(l[h]==v).mean();r[f'n{v}']=len(h);r[f'd{v}']=100*((l[h]==v).mean()-(L[0][h]==v).mean())
                    if n!='none':r[f'lo{v}'],r[f'hi{v}']=bs(lambda a:100*((l[h[a]]==v).mean()-(L[0][h[a]]==v).mean()),u[h])
                T.append(r)
    Q=pd.DataFrame(T);Q.to_csv(O4+'xai_type.csv',index=False);print(Q[['ds','ex','occluded','n','BA','change','lo','hi','rec1','rec2','rec3','d1','d2','d3']].round(1).to_string())
if what=='norm':
    T=[];B=[]
    for d,sps,cs in(('kp',SUB,(('+loo',(1,2,3)),('+subjz',(1,2,3)),('+w16',(1,2,3)))),('ph',G,(('+subjz',(1,2,3)),)),('gx',G,(('+subjz',(1,2,3)),))):
        for a,ss in cs:
            if not all(os.path.exists(f'{R4}{d}_{sp}__{FULL}{a}__s{q}.npz') for sp in sps for q in ss):print('waiting',d,a);continue
            A=[arm(d,sp,FULL+a,ss,R4) for sp in sps];Z=[arm(d,sp,FULL,ss,W+'runs2/') for sp in sps]
            for nm,V in(('cold',Z),(a,A)):
                q=pd.DataFrame([met(d,i,P) for i,P in V]);T.append(dict(ds=d,arm=nm,vs=a,seeds=len(ss),**q.mean().round(3),**{k+'_sd':q[k].std() for k in('acc_all','BA_all','L3_BA') if k in q}))
            for mk,nm in((None,'all'),(0,'e0'),(1,'e1')):B.append(dict(ds=d,arm=a,part=nm,**dict(zip(('diff','lo','hi'),boot(d,A,Z,mask=mk)))))
            s,e,c,m,ne=LAB[d]
            if m>2:                # type of error, pooled over folds
                (i,p),(j,q)=pooled(A),pooled(Z);o=ne+2;w=c[i]>0;u=s[i][w];E=e[i][w];t=c[i][w];x=p[w][:,o:o+m-1].argmax(1)+1;y=q[w][:,o:o+m-1].argmax(1)+1
                f=lambda l,g:100*np.mean([np.mean([(l[g][(E[g]==k)&(t[g]==v)]==v).mean() for v in range(1,m) if ((E[g]==k)&(t[g]==v)).any()]) for k in range(ne) if (E[g]==k).any()])
                al=np.arange(len(u));B.append(dict(ds=d,arm=a,part='type',diff=f(x,al)-f(y,al),**dict(zip(('lo','hi'),bs(lambda g:f(x,g)-f(y,g),u)))))
    pd.DataFrame(T).to_csv(O4+'norm.csv',index=False);pd.DataFrame(B).to_csv(O4+'norm_boot.csv',index=False);Q=pd.DataFrame(T);print(Q[[k for k in('ds','arm','vs','seeds','acc_all','BA_all','BA_all_sd','BA_e0','BA_e1','acc_e0','acc_e1','flag1','flag2','L3_BA','F1_all') if k in Q]].round(1).to_string());print(pd.DataFrame(B).round(2).to_string())
if what=='cm':
    K=np.load(W+'data/cm2.npz')['K'];DS,SU,EX,Wr=K[:,0].astype(int),(K[:,0]*100+K[:,1]).astype(int),K[:,2].astype(int),K[:,3]>0;NM=['kp','ph','gx'];C=FULL;T=[];B=[]
    pw=lambda p:(p[:,2]+p[:,5])/2     # outs (1,2,1,2): correctness head and two-class head
    def g(f,strict=False):z=np.load(f);p=(z['pteS']+z['pstS'])/2 if strict else (z['pte']+z['pst'])/2;return z['te'],pw(p)
    def row(ii,p,**k):
        from sklearn.metrics import roc_auc_score
        q=p>.5;w=Wr[ii];r=dict(k,n=len(ii),people=len(np.unique(SU[ii])),acc=100*(q==w).mean(),BA=ba(w,q),AUC=roc_auc_score(w,p),flagged=100*q.mean())
        r['lo'],r['hi']=bs(lambda a:ba(w[a],q[a]),SU[ii]);r['AUClo'],r['AUChi']=bs(lambda a:roc_auc_score(w[a],p[a]) if 0<w[a].mean()<1 else np.nan,SU[ii],500);T.append(r)
    ens=lambda n,strict=False:(lambda r:(r[0][0],np.mean([x[1] for x in r],0)))([g(f'{R4}cm_{n}__{C}__s{q}.npz',strict) for q in(1,2,3)])
    ok=lambda n:all(os.path.exists(f'{R4}cm_{n}__{C}__s{q}.npz') for q in(1,2,3))
    for a in('kp','ph','gx','kp+ph','kp+gx','ph+gx'):
        if not ok('zs_'+a):print('waiting zs',a);continue
        for st in(True,False):
            i,p=ens('zs_'+a,st)
            for d in np.unique(DS[i]):
                for x in(-1,0,1):
                    m=(DS[i]==d)&((x<0)|(EX[i]==x));row(i[m],p[m],train=a,test=NM[d],exercise=x,stats='source' if st else 'target, unlabelled')
    J={}
    for a in('kp','ph','gx','kp+gx','kp+ph'):
        if not all(ok(f'in_{a}_{f}') for f in range(5)):print('waiting in',a);continue
        V=[ens(f'in_{a}_{f}') for f in range(5)];i=np.concatenate([v[0] for v in V]);p=np.concatenate([v[1] for v in V]);o=np.argsort(i);i,p=i[o],p[o];J[a]=(i,p)
        for d in np.unique(DS[i]):
            for x in(-1,0,1):
                m=(DS[i]==d)&((x<0)|(EX[i]==x));row(i[m],p[m],train=a+' (other people)',test=NM[d],exercise=x,stats='own training people')
    for a in('kp+gx','kp+ph'):
        for b in a.split('+'):
            if a in J and b in J:
                i,p=J[a];m=DS[i]==NM.index(b);i,p=i[m],p[m];j,q=J[b];assert (i==j).all()
                for x in(-1,0,1):
                    h=np.flatnonzero((x<0)|(EX[i]==x));w=Wr[i];D=lambda g:ba(w[g],p[g]>.5)-ba(w[g],q[g]>.5);lo,hi=bs(lambda k:D(h[k]),SU[i][h]);B.append(dict(merged=a,test=b,exercise=x,diff=D(h),lo=lo,hi=hi))
    pd.DataFrame(T).to_csv(O4+'transfer.csv',index=False);pd.DataFrame(B).to_csv(O4+'merge_boot.csv',index=False);print(pd.DataFrame(T).round(2).to_string());print(pd.DataFrame(B).round(2).to_string())
