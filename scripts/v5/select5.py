"""E2 selection: setting of each comparison network with the highest mean BA of the inner-validation patients over the five folds (outputs averaged over both leg orders). Test patients are not read."""
from ev import *;import pandas as pd,sys
K=('fcn','unitcnn','cnnbilstm','gru','tf');H=['+lrlo','','+lrhi'];O=[]
for n in K:
    for h in H:
        for a in('','+noaug'):
            c=n+'+mirror+dur'+h+a;v=[]
            for sp in F['kp']:
                f=R5+f'kp_{sp}__{c}__s1__dev.npz'
                if not os.path.exists(f):sys.exit('missing '+f)
                z=np.load(f);assert len(z['te'])==0;i=z['va'];q=sc('kp',(z['pva']+z['pvx'])/2)>.5;w=C['kp'][i]>0;v.append(50*(q[w].mean()+(~q[~w]).mean()))
            O.append(dict(net=n,cfg=c,val_BA=np.mean(v),**{f'fold{i}':x for i,x in enumerate(v)}))
O=pd.DataFrame(O);O.to_csv('results_v5/e2_tuning.csv',index=False);B=O.loc[O.groupby('net',sort=False).val_BA.idxmax()];B.to_csv('results_v5/e2_chosen.csv',index=False);print(O.round(1).to_string());print(B.cfg.tolist())
open('results_v5/q5.txt','w').writelines(f'kp {sp} {c} {s}\n' for c in B.cfg for s in(1,2,3) for sp in F['kp'])
