"""Shared scoring for the additional experiments. An arm is a list of (repetition index, probability of incorrect) per seed, sorted by repetition."""
import numpy as np,os
from scipy.stats import wilcoxon
W='';R5=W+'runs5/';k=np.load(W+'data/k.npy');G={d:np.load(W+f'data/{d}.npz')['K'] for d in('ph','gx')}
S=dict(kp=k[:,0],ph=G['ph'][:,0],gx=G['gx'][:,0]);E=dict(kp=k[:,1]//3,ph=G['ph'][:,1],gx=G['gx'][:,1]);C=dict(kp=k[:,1]%3,ph=G['ph'][:,2],gx=G['gx'][:,2]);NE=dict(kp=3,ph=2,gx=2);M=dict(kp=3,ph=2,gx=4)
F=dict(kp=[f'subject_independent_fold{i}' for i in range(5)],ph=[f'g{i}' for i in range(5)],gx=[f'g{i}' for i in range(5)]);LO=[f'p{i}' for i in range(1,32)];SYM='sym+noctx+dual';N=10000
def sc(d,P):n=NE[d]*M[d];fl=P[:,-n:]/P[:,-n:].sum(1,keepdims=True);b=P[:,NE[d]+1]/P[:,NE[d]:NE[d]+2].sum(1);return (b+1-fl[:,::M[d]].sum(1))/2
def srt(L):i=np.concatenate([a for a,_ in L]);s=np.concatenate([b for _,b in L]);o=np.argsort(i,kind='stable');assert len(np.unique(i))==len(i);return i[o],s[o]
def net(d,cfg,s,F_=None,root=None,mode='rec'):      # mode: rec recorded order, exc exchanged order, avg mean of both
    L=[]
    for sp in F_ or F[d]:
        z=np.load((root or R5)+f'{d}_{sp}__{cfg}__s{s}.npz');p=z['pte']
        if 'pst' in z:p=(p+z['pst'])/2
        if mode!='rec':
            if 'ptx' in z:q=(z['ptx']+z['pst'])/2 if 'pst' in z else z['ptx']      # the distribution path is invariant by construction (checked in inv5.py)
            else:x=np.load(R5+f'exc_{d}_{sp}__{cfg}__s{s}.npz');assert (x['te']==z['te']).all();q=x['p']
            p=q if mode=='exc' else (p+q)/2
        L.append((z['te'],sc(d,p)))
    return srt(L)
def tree(d,s,F_=None):
    L=[]
    for sp in F_ or F[d]:z=np.load(R5+f'trees_{d}_{sp}__s{s}.npz');L.append((z['te'],1-z['p'][:,z['cls']%M[d]==0].sum(1)))
    return srt(L)
def avg(A):assert all((a[0]==A[0][0]).all() for a in A);return A[0][0],np.mean([a[1] for a in A],0)
def tab(d,i,q,U,m=None):
    u=S[d][i];w=C[d][i]>0;m=np.ones(len(i),bool) if m is None else m;return np.array([[(w&m&(u==v)).sum(),(~w&m&(u==v)).sum(),(q&w&m&(u==v)).sum(),(~q&~w&m&(u==v)).sum()] for v in U],float)
ba=lambda t:50*(t[...,2]/t[...,0]+t[...,3]/t[...,1]);ac=lambda t:100*(t[...,2]+t[...,3])/(t[...,0]+t[...,1])
def T(d,A,U=None,ex=None):U=np.unique(S[d]) if U is None else U;return np.array([tab(d,i,s>.5,U,None if ex is None else E[d][i]==ex) for i,s in A])
def one(t,seed=7):
    n=t.shape[1];g=np.random.default_rng(seed).integers(n,size=(N,n));b=np.mean([ba(x[g].sum(1)) for x in t],0);return dict(acc=np.mean([ac(x.sum(0)) for x in t]),BA=np.mean([ba(x.sum(0)) for x in t]),BA_lo=np.nanpercentile(b,2.5),BA_hi=np.nanpercentile(b,97.5),BA_seed_min=min(ba(x.sum(0)) for x in t),BA_seed_max=max(ba(x.sum(0)) for x in t))
def diff(a,b,seed=7):
    n=a.shape[1];g=np.random.default_rng(seed).integers(n,size=(N,n));f=lambda t:np.mean([ba(x[g].sum(1)) for x in t],0);d=f(a)-f(b);e=np.mean([ba(x.sum(0)) for x in a])-np.mean([ba(x.sum(0)) for x in b])
    h=lambda t:np.nanmean(ac(t),0);v=h(a)-h(b);v=v[np.isfinite(v)];nz=v[np.abs(v)>1e-9]
    return dict(dBA=e,lo=np.nanpercentile(d,2.5),hi=np.nanpercentile(d,97.5),p_boot=min(1,2*min((d<=0).mean(),(d>=0).mean())+1/N),p_wilcoxon=wilcoxon(nz).pvalue if len(nz)>5 else np.nan,better=int((v>1e-9).sum()),worse=int((v<-1e-9).sum()),sd_boot=np.nanstd(d),n=n)
def holm(p):p=np.asarray(p,float);o=np.argsort(p);h=np.maximum.accumulate(np.minimum(1,p[o]*(len(p)-np.arange(len(p)))));z=np.empty(len(p));z[o]=h;return z
def need(d,n):return int(np.ceil(n*(2.8*d['sd_boot']/d['dBA'])**2)) if d['dBA'] else np.nan      # (1.96+0.84) standard errors, error shrinks with 1/sqrt(n)
