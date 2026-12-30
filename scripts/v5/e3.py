"""E3 separate encoders with the invariance kept, all datasets."""
from ev import *;import pandas as pd;pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
SD=(1,2,3);R=W+'runs2/';c=SYM+'+noshared+sepinv';O=[]
for d in('kp','ph','gx'):
    for kind in('single','averaged'):
        g=(lambda A:[avg(A)]) if kind=='averaged' else (lambda A:A);y=T(d,g([net(d,SYM,s,root=R) for s in SD]));a=T(d,g([net(d,c,s) for s in SD]));O.append(dict(ds=d,kind=kind,**{'sym_'+k:v for k,v in one(y).items()},**{'sep_'+k:v for k,v in one(a).items()},**diff(y,a)))
    e=max(np.abs(net(d,c,s)[1]-net(d,c,s,mode='exc')[1]).max() for s in SD);O[-1]['max_change_exchange']=e;O[-2]['max_change_exchange']=e
O=pd.DataFrame(O);O['p_boot_holm']=np.nan
for k in O.kind.unique():m=O.kind==k;O.loc[m,'p_boot_holm']=holm(O.p_boot[m])
O.to_csv('results_v5/e3_separate_invariant.csv',index=False);print(O.round(3).T.to_string())
