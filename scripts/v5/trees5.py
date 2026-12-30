"""E1/E7. Extremely randomised trees on signal statistics, participant folds of all datasets, random states 1-3. usage: trees5.py [kp ph gx lo]"""
import sys,json,os;sys.path.insert(0,'scripts');import numpy as np;from sklearn.ensemble import ExtraTreesClassifier as ET;from joblib import Parallel,delayed
D='data/';O='runs5/trees_';os.makedirs('runs5',exist_ok=True)
def stats(X):          # ...,6|7,256 in physical units (axes reflected for the right leg)
    g=X[...,3:6,:];g=np.cumsum(g-g.mean(-1,keepdims=True),-1);a=X[...,:3,:]-X[...,:3,:25].mean(-1,keepdims=True);W=np.concatenate([X,a,g],-2)
    q=np.moveaxis(np.quantile(W,[.05,.25,.5,.75,.95],axis=-1),0,-1);return np.concatenate([q,W.std(-1)[...,None],W.reshape(*W.shape[:-1],8,32).mean(-1),np.abs(np.diff(W,axis=-1)).mean(-1)[...,None]],-1).reshape(len(X),-1).astype('f4')
def data(d):
    if d=='kp':
        from feats import F;k=np.load(D+'k.npy');X=np.load(D+'trial256.npy').copy();X[:,1,:,:6]*=F[None,None,:,None];s,y=k[:,0],k[:,1];dur=np.log(k[:,3]/555.);u=ur=np.zeros((len(k),0),'f4')
    else:
        z=np.load(D+d+'.npz');X,K=z['X'].copy(),z['K'];F=np.array([1,-1,1,-1,1,-1.] if d=='ph' else [1,1,-1,-1,-1,1.],'f4')[:,None];X[:,1]*=F;s=K[:,0];y=K[:,1]*(2 if d=='ph' else 4)+K[:,2];dur=np.log(K[:,3]/K[:,3].mean())
        u,ur=(stats(z['U']),stats(z['U']*F)) if d=='gx' else (np.zeros((len(X),0),'f4'),)*2
    a,b=stats(X[:,0]),stats(X[:,1]);dur=dur[:,None].astype('f4');return s,y,np.c_[a,b,a-b,u,dur],np.c_[b,a,b-a,ur,dur]
def split(d,sp,s):
    if sp[0]=='p':m=s==int(sp[1:]);return np.flatnonzero(~m),np.flatnonzero(m)
    if d=='kp':
        k=np.load(D+'k.npy');ix={f'Subject_{a}/{b}/Trial_{c}':i for i,(a,b,c,_) in enumerate(k)};S=json.load(open(D+sp+'.json'));return [np.array([ix[t] for t in S[q]]) for q in('train','test')]
    u=np.random.default_rng(2026).permutation(np.unique(s));m=np.isin(s,u[int(sp[1:])::5]);return np.flatnonzero(~m),np.flatnonzero(m)
def fit(d,sp,seed,Z):
    fn=f'{O}{d}_{sp}__s{seed}.npz'
    if os.path.exists(fn):return
    s,y,A,B=Z;tr,te=split(d,sp,s);m=ET(300,max_features=.08,min_samples_leaf=2,class_weight='balanced',random_state=seed).fit(np.r_[A[tr],B[tr]],np.r_[y[tr],y[tr]]);p0,p1=m.predict_proba(A[te]),m.predict_proba(B[te]);np.savez(fn,te=te,p=(p0+p1)/2,p0=p0,p1=p1,y=y[te],s=s[te],cls=m.classes_)
if __name__=='__main__':
    for d in sys.argv[1:] or ['kp','ph','gx']:
        Z=data('kp' if d=='lo' else d);sp={'kp':[f'subject_independent_fold{i}' for i in range(5)],'lo':[f'p{i}' for i in range(1,32)]}.get(d,[f'g{i}' for i in range(5)]);Parallel(2)(delayed(fit)('kp' if d=='lo' else d,q,r,Z) for q in sp for r in(1,2,3));print(d,Z[2].shape,flush=True)
