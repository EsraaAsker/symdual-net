"""Separate check of the transfer tables: own scoring from the stored outputs, no code shared with ana6.py. usage: check6.py [runs6 out6 cm2]"""
import numpy as np,pandas as pd,sys
W='';R,O,D=(sys.argv[1:4] if len(sys.argv)>3 else ('runs6','results_v5','cm2'));K=np.load(W+f'data/{D}.npz')['K'];y=K[:,3]>0;T=pd.read_csv(O+'/transfer.csv');M=pd.read_csv(O+'/merge_boot.csv');bad=n=0;N=['kp','ph','gx']
def auc(y,p):
    a,b=p[y],np.sort(p[~y]);return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')).sum()/2/len(a)/len(b)
def sc(z,a,b):p=(z[a].astype(float)+z[b])/2;return (p[:,2]+p[:,5])/2
def load(sp,a='pte',b='pst'):
    q=np.full(len(y),np.nan)
    for s in sp:
        Z=[np.load(f'{W}{R}/cm_{s}__sym+noctx+dual__s{k}.npz') for k in(1,2,3)];assert all((z['te']==Z[0]['te']).all() for z in Z) and np.isnan(q[Z[0]['te']]).all();q[Z[0]['te']]=sum(sc(z,a,b) for z in Z)/3
    return q
ba=lambda y,h:50*(h[y].mean()+(~h[~y]).mean())
for _,r in T.iterrows():
    A=r.train.split(' ')[0];inn='other' in r.train;q=load([f'in_{A}_{f}' for f in range(5)]) if inn else load(['zs_'+A],*(('pteS','pstS') if r.stats=='source' else ('pte','pst')))
    m=(K[:,0]==N.index(r.test))&~np.isnan(q)&((r.exercise<0)|(K[:,2]==r.exercise));d=max(abs(ba(y[m],q[m]>.5)-r.BA),100*abs(auc(y[m],q[m])-r.AUC),abs(m.sum()-r.n));n+=1;bad+=d>1e-3
    if d>1e-3:print('BAD',dict(r),d)
g=np.random.default_rng(5)
for _,r in M.iterrows():
    a,b=load([f'in_{r.merged}_{f}' for f in range(5)]),load([f'in_{r.test}_{f}' for f in range(5)]);m=(K[:,0]==N.index(r.test))&((r.exercise<0)|(K[:,2]==r.exercise));u=K[m,1];U=np.unique(u);Y=y[m]
    c=lambda q:np.array([[(Y&(u==v)).sum(),(~Y&(u==v)).sum(),(Y&(u==v)&(q[m]>.5)).sum(),(~Y&(u==v)&(q[m]<=.5)).sum()] for v in U],float);f=lambda t:50*(t[...,2]/t[...,0]+t[...,3]/t[...,1]);A,B=c(a),c(b)
    x=f(A.sum(0))-f(B.sum(0));j=g.integers(len(U),size=(10000,len(U)));l=np.nanpercentile(f(A[j].sum(1))-f(B[j].sum(1)),[2.5,97.5]);n+=1;k=abs(x-r['diff'])>1e-3 or max(abs(l[0]-r.lo),abs(l[1]-r.hi))>.6;bad+=k
    print('BAD' if k else 'ok ',r.merged,r.test,r.exercise,round(x,2),l.round(2),round(r['diff'],2),round(r.lo,2),round(r.hi,2))
print(n,'rows compared, differences:',bad)
