"""After review: the trees in the layout of Table 4 (squats, unseen patients). SymDual-Net is calculated as a check of the method."""
from ev import *;import pandas as pd
from sklearn.metrics import roc_auc_score as A
O=[]
for n,f in(('SymDual-Net',lambda sp:avg([net('kp',SYM,s,[sp],root=W+'runs2/') for s in(1,2,3)])),('Trees',lambda sp:avg([tree('kp',s,[sp]) for s in(1,2,3)]))):
    R=[];P=[]
    for sp in F['kp']:
        i,s=f(sp);q=E['kp'][i]==0;i,s=i[q],s[q];c=C['kp'][i];th=np.quantile(s[c==0],.8);R.append((A(c[c!=2]==1,s[c!=2]),A(c[c!=1]==2,s[c!=1]),(s[c==1]>th).mean(),(s[c==1]>.5).mean(),(s[c==2]>.5).mean(),(s[c==0]<=.5).mean()));P.append((i,s))
    i,s=srt(P);c=C['kp'][i];u=S['kp'][i];d=[(s[(u==v)&(c==1)]>.5).mean() for v in np.unique(u[c==1])];O.append(dict(arm=n,**dict(zip(('AUC_E1','AUC_E2','found80','E1_found','E2_found','C_accepted'),np.mean(R,0))),patients=len(d),none=int((np.array(d)==0).sum())))
O=pd.DataFrame(O);O.to_csv('results_v5/review_trees_weight_transfer.csv',index=False);print(O.round(4).T)
