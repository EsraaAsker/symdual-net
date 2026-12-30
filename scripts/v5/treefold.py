"""BA of the trees by fold, outputs of three random states averaged (Fig. 3)."""
from ev import *;import pandas as pd
O=[]
for d in('kp','ph','gx'):
    for f in F[d]:
        A=[tree(d,s,[f]) for s in(1,2,3)];q=np.mean([p for _,p in A],0)>.5;w=C[d][A[0][0]]>0;O.append(dict(ds=d,split=f,BA_all=50*(q[w].mean()+(~q[~w]).mean())))
O=pd.DataFrame(O);O.to_csv('results_v5/tree_folds.csv',index=False);print(O.groupby('ds').BA_all.mean())
