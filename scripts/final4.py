"""Final test evaluation for the three-dataset study. Refuses to run before FROZEN2.json exists. Writes CSV tables to out2/."""
import sys,os,glob,json;sys.path.insert(0,'./scripts');import numpy as np,pandas as pd
W='./';RR=os.environ.get('RUNROOT',W);O=RR+'out2/';assert os.path.exists(W+'FROZEN2.json');os.makedirs(O,exist_ok=True)
kk=np.load(W+'data/k.npy');LAB=dict(kp=(kk[:,0],kk[:,1]//3,kk[:,1]%3,3,3));
for d,c in(('ph',2),('gx',4)):K=np.load(W+f'data/{d}.npz')['K'];LAB[d]=(K[:,0],K[:,1],K[:,2],c,2)
FULL='sym+noctx+dual';SUB=[f'subject_independent_fold{i}' for i in range(5)];SDS=[f'sd{i}' for i in(42,43,44,45)];G=[f'g{i}' for i in range(5)]
def load(d,sp,c,s,part='full'):
    z=np.load(RR+f'runs2/{d}_{sp}__{c}__s{s}.npz');p=z['pte']
    if 'pst' in z:p={'full':(p+z['pst'])/2,'temporal':p,'distribution':z['pst']}[part]
    return z['te'],p
def base(sp,s):z=np.load(RR+f'runs/{sp}__base__s{s}.npz');return z['te'],z['pte']
def trees(sp):
    te,_=base(sp,1);return te,np.load(RR+f'runs/feat_et_{sp}_test.npy')
def seeds(f,ss):r=[f(s) for s in ss];assert all((q[0]==r[0][0]).all() for q in r);return r[0][0],np.mean([q[1] for q in r],0)
def mix(a,b,w=.5):
    assert (a[0]==b[0]).all();n=lambda P:P/P[:,3:5].sum(1,keepdims=True);return a[0],w*n(a[1])+(1-w)*n(b[1])
def wrong(d,i,P):
    s,e,c,m,ne=LAB[d];return (P[:,ne+1]+1-P[:,-ne*m:][:,::m].sum(1)/P[:,-ne*m:].sum(1))/2
def f1(t,p,L):
    r=[]
    for k in L:a=((p==k)&(t==k)).sum();b=((p==k).sum()+(t==k).sum());r.append(2*a/b if b else 0)
    return 100*np.mean(r)
def met(d,i,P):
    s,e,c,m,ne=LAB[d];e,c=e[i],c[i];w=c>0;q=wrong(d,i,P)>.5;N=P[:,-ne*m:];fl=N.argmax(1);y=e*m+c;r={}
    def g(mask,t):
        if (w&mask).any() and (~w&mask).any():r['acc_'+t]=100*(q==w)[mask].mean();r['F1_'+t]=f1(w[mask]*1,q[mask]*1,(0,1));r['BA_'+t]=50*(q[w&mask].mean()+(~q[~w&mask]).mean());r['det_'+t]=100*q[w&mask].mean();r['ok_'+t]=100*(~q[~w&mask]).mean()
    g(np.ones(len(i),bool),'all')
    for k in range(ne):g(e==k,f'e{k}')
    r['L1']=100*(P[:,:ne].argmax(1)==e).mean();r['flat_acc']=100*(fl==y).mean();r['flat_F1']=f1(y,fl,np.unique(y))
    for k in range(ne):
        j=e==k
        if j.any():r[f'F1cls_e{k}']=f1(c[j],N[j][:,k*m:k*m+m].argmax(1),range(m))
    if m>2:o=ne+2;l=P[:,o:o+m-1].argmax(1)+1;r['L3_BA']=100*np.mean([np.mean([(l[w&(c==t)&(e==k)]==t).mean() for t in range(1,m) if (w&(c==t)&(e==k)).any()]) for k in range(ne) if (w&(e==k)).any()])
    for k in range(ne*m):
        if (y==k).any():r[f'rec{k}']=100*(fl[y==k]==k).mean();r[f'flag{k}']=100*q[y==k].mean()
    return r
def pooled(L):return np.concatenate([a for a,_ in L]),np.concatenate([p for _,p in L])
def boot(d,A,B,n=2000,mask=None):
    s,e,c,m,ne=LAB[d];(i,p),(j,q)=pooled(A),pooled(B);a,b=np.argsort(i),np.argsort(j);i,p,j,q=i[a],p[a],j[b],q[b];assert (i==j).all();w=c[i]>0;x=(wrong(d,i,p)>.5)==w;y=(wrong(d,i,q)>.5)==w;u=s[i];us=np.unique(u)
    if mask is not None:k=e[i]==mask;w,x,y,u=w[k],x[k],y[k],u[k];us=np.unique(u)
    T=np.array([[ (w&(u==v)).sum(),(~w&(u==v)).sum(),(x&w&(u==v)).sum(),(x&~w&(u==v)).sum(),(y&w&(u==v)).sum(),(y&~w&(u==v)).sum()] for v in us]);h=lambda t:50*((t[2]-t[4])/t[0]+(t[3]-t[5])/t[1]);r=np.random.default_rng(0);D=[h(T[r.integers(len(us),size=len(us))].sum(0)) for _ in range(n)];return round(h(T.sum(0)),2),*np.percentile(D,[2.5,97.5]).round(2)
