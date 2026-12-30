"""Classifier families on the posture descriptors with mirrored-leg augmentation; inner validation, all splits."""
import sys;sys.path.insert(0,'./scripts');from et2 import *;import os
from sklearn.svm import SVC;from sklearn.linear_model import LogisticRegression as LR;from sklearn.pipeline import make_pipeline as mp;from sklearn.preprocessing import StandardScaler as SS,QuantileTransformer as QT;from sklearn.decomposition import PCA
A,B=FF['mirror']
def mk(n):
    return {'et':lambda:ET(300,max_features=.08,min_samples_leaf=2,class_weight='balanced',random_state=0),
     'svm':lambda:mp(QT(output_distribution='normal',n_quantiles=200),SVC(C=3,gamma=.3/A.shape[1],class_weight='balanced',probability=True,random_state=0)),
     'lr':lambda:mp(QT(output_distribution='normal',n_quantiles=200),PCA(200,random_state=0,svd_solver='randomized'),LR(C=.003,class_weight='balanced',max_iter=300))}[n]()
def expand(p):
    P=np.zeros((len(p),16));P[:,:3]=np.c_[p[:,:3].sum(1),p[:,3:6].sum(1),p[:,6:].sum(1)];c=p[:,[0,3,6]].sum(1);P[:,3]=c;P[:,4]=1-c;P[:,7:]=p;e=p[:,[1,4,7]].sum(1);f=p[:,[2,5,8]].sum(1);P[:,5]=e/(e+f+1e-9);P[:,6]=f/(e+f+1e-9);return P
def fit(sp,n,part='inner_val'):
    fn=f'./runs/feat_{n}_{sp}_{part}.npy';S=json.load(open(D+sp+'.json'));tr=[ix[t] for t in S['train']];q=[ix[t] for t in S[part]]
    if not os.path.exists(fn):
        m=mk(n).fit(np.r_[A[tr],B[tr]],np.r_[y[tr],y[tr]]);np.save(fn,expand((m.predict_proba(A[q])+m.predict_proba(B[q]))/2))
    return np.load(fn),np.array(q)
SP=[f'subject_independent_fold{i}' for i in range(5)]+[f'sd{i}' for i in(42,43,44,45)]
if __name__=='__main__':
    N=sys.argv[1].split(',');R=Parallel(3)(delayed(fit)(sp,n) for sp in SP for n in N);i=0;T={}
    for sp in SP:
        for n in N:T[sp,n]=R[i];i+=1
    for pr in('subj','sd4'):
        for n in N:
            q=[score(y[v],P) for (sp,m),(P,v) in T.items() if m==n and sp[:3]==pr[:3]];print(pr,n,{a:round(100*np.mean([r[a] for r in q]),1) for a in q[0]})
