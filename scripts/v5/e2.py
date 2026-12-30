"""E2 strengthened comparison networks (KneE-PAD). Outputs averaged over both leg orders."""
from ev import *;import pandas as pd;pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
B=pd.read_csv('results_v5/e2_chosen.csv');SD=(1,2,3);R=W+'runs2/';sy=lambda ex=None:T('kp',[net('kp',SYM,s,root=R) for s in SD],ex=ex);O=[]
for kind in('single','averaged','squat','extension','gait'):
    ex=dict(squat=0,extension=1,gait=2).get(kind);g=(lambda A:[avg(A)]) if kind=='averaged' else (lambda A:A);y=T('kp',g([net('kp',SYM,s,root=R) for s in SD]),ex=ex);L=[dict(ds='kp',kind=kind,arm='SymDual-Net',val_BA=np.nan,**one(y))]
    for _,b in B.iterrows():
        a=T('kp',g([net('kp',b.cfg,s,mode='avg') for s in SD]),ex=ex);v4=T('kp',g([net('kp',b.net,s,root=R) for s in SD]),ex=ex);d4=diff(a,v4);L.append(dict(ds='kp',kind=kind,arm=b.net,cfg=b.cfg,val_BA=b.val_BA,**one(a),v4_BA=one(v4)['BA'],gain=d4['dBA'],gain_lo=d4['lo'],gain_hi=d4['hi'],**diff(y,a)))
    P=pd.DataFrame(L);P.loc[P.index[1:],'p_boot_holm']=holm(P.p_boot[1:]);P.loc[P.index[1:],'p_wilcoxon_holm']=holm(P.p_wilcoxon[1:]);O.append(P)
O=pd.concat(O);O.to_csv('results_v5/e2_strengthened.csv',index=False);print(O.round(3).to_string())
