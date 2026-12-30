"""Fold means and SD of accuracy, macro-F1 and BA of the trees, mean of three random states, same layout as Table 2."""
from ev import *;import pandas as pd
O=[]
for d in('kp','ph','gx'):
    for s in(1,2,3):
        for f in F[d]:
            i,p=tree(d,s,[f]);q=p>.5;w=C[d][i]>0;f1=lambda c:2*((q==c)&(w==c)).sum()/((q==c).sum()+(w==c).sum());O.append(dict(ds=d,seed=s,fold=f,acc=100*(q==w).mean(),F1=50*(f1(True)+f1(False)),BA=50*(q[w].mean()+(~q[~w]).mean())))
O=pd.DataFrame(O).groupby(['ds','fold'])[['acc','F1','BA']].mean().groupby('ds').agg(['mean','std']);O.columns=['_'.join(c) for c in O.columns];O.to_csv('results_v5/tree_rows.csv');print(O.round(1))
