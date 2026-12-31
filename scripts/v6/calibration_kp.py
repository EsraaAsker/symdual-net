"""Calibration of the five comparison networks on KneE-PAD (single networks, stored predictions, 15 bins)."""
import sys;sys.path.insert(0,'scripts/v5')
from ev import *;import pandas as pd
def cal(d,a,s):
    i,q=net(d,a,s,root=W+'runs2/');w=C[d][i]>0;ok=(q>.5)==w;cf=np.maximum(q,1-q);b=np.minimum(((cf-.5)*30).astype(int),14)
    return dict(table='new',ds=d,arm=f'{a} seed {s}',ece=100*sum(abs(ok[b==k].mean()-cf[b==k].mean())*(b==k).mean() for k in range(15) if (b==k).any()),conf=100*cf.mean(),acc=100*ok.mean())
old=pd.read_csv(W+'out5/calibration.csv').query("table=='new'").set_index(['ds','arm'])
for d in('ph','gx'):
    for a in('fcn','gru'):
        try:r=cal(d,a,1);print(d,a,[round(r[m]-old.loc[(d,r['arm']),m],5) for m in('ece','conf','acc')])
        except Exception as e:print(d,a,'not found',e)
t=pd.DataFrame([cal('kp',a,s) for a in('fcn','unitcnn','cnnbilstm','gru','tf') for s in(1,2,3)]);t.to_csv(W+'out8/calibration_kp.csv',index=False);print(t.round(2).to_string())
