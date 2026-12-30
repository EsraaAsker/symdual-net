"""E4 GAITEX without the forefoot unit: recorded order, exchanged order, and the fall after exchange with and without the unit."""
from ev import *;import pandas as pd;pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
SD=(1,2,3);R=W+'runs2/';O=[];y=T('gx',[net('gx',SYM+'+notoe',s) for s in SD])
for n in(SYM,'fcn','unitcnn','cnnbilstm','gru','tf'):
    a,x=[T('gx',[net('gx',n+'+notoe',s,mode=m) for s in SD]) for m in('rec','exc')];a4,x4=[T('gx',[net('gx',n,s,root=R,mode=m) for s in SD]) for m in('rec','exc')]
    f=diff(a,x);f4=diff(a4,x4);r=dict(arm=n,rec=one(a)['BA'],rec_lo=one(a)['BA_lo'],rec_hi=one(a)['BA_hi'],exc=one(x)['BA'],exc_lo=one(x)['BA_lo'],exc_hi=one(x)['BA_hi'],fall=f['dBA'],fall_lo=f['lo'],fall_hi=f['hi'],fall_p=f['p_boot'],with_unit_rec=one(a4)['BA'],with_unit_exc=one(x4)['BA'],with_unit_fall=f4['dBA'],changed=100*np.mean([(net('gx',n+'+notoe',s)[1]>.5)!=(net('gx',n+'+notoe',s,mode='exc')[1]>.5) for s in SD]))
    if n!=SYM:q=diff(y,a);r.update(sym_minus=q['dBA'],lo=q['lo'],hi=q['hi'],p_boot=q['p_boot'],p_wilcoxon=q['p_wilcoxon'])
    O.append(r)
O=pd.DataFrame(O);O.loc[1:,'fall_p_holm']=holm(O.fall_p[1:]);O.loc[1:,'p_boot_holm']=holm(O.p_boot[1:]);O.to_csv('results_v5/e4_no_forefoot.csv',index=False);print(O.round(3).T.to_string())
