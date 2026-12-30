"""Descriptor model with mirrored-leg augmentation (cold start), inner validation. Legs swapped after reflection; optional injured-side flag."""
import sys,json;sys.path.insert(0,'./scripts');import numpy as np;from joblib import Parallel,delayed;from sklearn.ensemble import ExtraTreesClassifier as ET
from feats import LEG,F;from devtab import score
D='./data/';k=np.load(D+'k.npy');s,y=k[:,0],k[:,1];ix={f'Subject_{a}/{b}/Trial_{c}':i for i,(a,b,c,_) in enumerate(k)}
X=np.load(D+'trial256.npy').copy();X[:,1,:,:6]*=F[None,None,:,None];left=np.array([LEG[u]=='L' for u in s])
g=X[:,:,:,3:6];g=np.cumsum(g-g.mean(-1,keepdims=True),-1);a=X[:,:,:,:3]-X[:,:,:,:3,:25].mean(-1,keepdims=True);W=np.concatenate([X,a,g],3)       # n,2,4,13,256
q=np.quantile(W,[.05,.25,.5,.75,.95],axis=-1).transpose(1,2,3,4,0);st=W.std(-1)[...,None];seg=W.reshape(*W.shape[:-1],8,32).mean(-1);df=np.abs(np.diff(W,axis=-1)).mean(-1)[...,None]
V=np.concatenate([q,st,seg,df],-1).reshape(len(k),2,-1);dur=np.log(k[:,3]/555.)[:,None]
def feat(sw,inj):
    A=V[:,::-1] if sw else V;f=np.stack([left,~left],1)[:,::-1] if sw else np.stack([left,~left],1)
    return np.concatenate([A[:,0],A[:,1],A[:,0]-A[:,1],dur]+([f*1.] if inj else []),1).astype('f4')
def canon():B=V.copy();B[left]=B[left][:,::-1];return np.concatenate([B[:,0],B[:,1],B[:,0]-B[:,1],dur],1).astype('f4')
FF={'plain':(feat(0,0),None),'mirror':(feat(0,0),feat(1,0)),'injured first':(canon(),None)}
def run(sp,nm):
    S=json.load(open(D+sp+'.json'));tr=[ix[t] for t in S['train']];va=[ix[t] for t in S['inner_val']];A,B=FF[nm];m=ET(300,max_features=.08,min_samples_leaf=2,class_weight='balanced',random_state=0)
    if B is None:p=m.fit(A[tr],y[tr]).predict_proba(A[va])
    else:m.fit(np.r_[A[tr],B[tr]],np.r_[y[tr],y[tr]]);p=(m.predict_proba(A[va])+m.predict_proba(B[va]))/2
    P=np.zeros((len(va),16));c=p[:,[0,3,6]].sum(1);P[:,4]=1-c;P[:,7:]=p;P[:,5]=p[:,[1,4,7]].sum(1);P[:,6]=p[:,[2,5,8]].sum(1);np.save(f'./runs/et2_{nm.replace(" ","")}_{sp}_inner_val.npy',P);return nm,sp,score(y[va],P)
if __name__=='__main__':
    J=[(sp,n) for sp in [f'subject_independent_fold{i}' for i in range(5)] for n in FF];R=Parallel(2)(delayed(run)(*j) for j in J)
    for n in FF:print(n,{q:round(100*np.mean([r[2][q] for r in R if r[0]==n]),1) for q in R[0][2]})
