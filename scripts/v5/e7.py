"""E7 one patient left out at a time, SymDual-Net and trees, against the five folds of version 4."""
from ev import *;import pandas as pd;pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
SD=(1,2,3);R=W+'runs2/';O=[];mc=lambda A:0
for kind in('single','averaged','squat','extension','gait'):
    ex=dict(squat=0,extension=1,gait=2).get(kind);g=(lambda A:[avg(A)]) if kind=='averaged' else (lambda A:A)
    a=T('kp',g([net('kp',SYM,s,LO) for s in SD]),ex=ex);t=T('kp',g([tree('kp',s,LO) for s in SD]),ex=ex);f=T('kp',g([net('kp',SYM,s,root=R) for s in SD]),ex=ex);tf=T('kp',g([tree('kp',s) for s in SD]),ex=ex)
    O+=[dict(kind=kind,cmp='SymDual-Net minus trees, one patient out',**{'a_'+k:v for k,v in one(a).items()},**{'b_'+k:v for k,v in one(t).items()},**diff(a,t)),dict(kind=kind,cmp='SymDual-Net, one patient out minus five folds',**{'a_'+k:v for k,v in one(a).items()},**{'b_'+k:v for k,v in one(f).items()},**diff(a,f)),dict(kind=kind,cmp='trees, one patient out minus five folds',**{'a_'+k:v for k,v in one(t).items()},**{'b_'+k:v for k,v in one(tf).items()},**diff(t,tf))]
O=pd.DataFrame(O);O.to_csv('results_v5/e7_one_patient_out.csv',index=False);print(O.round(3).to_string())
def dev():
    import json;V=set()
    for i in range(5):V|={int(t.split('/')[0].split('_')[1]) for t in json.load(open(W+f'data/subject_independent_fold{i}.json'))['inner_val']}
    return V
V=dev();U=np.unique(S['kp']);m=np.isin(U,list(V));a=T('kp',[net('kp',SYM,s,LO) for s in SD]);t=T('kp',[tree('kp',s,LO) for s in SD]);Z=[]
for n,q in(('development patients',m),('other patients',~m)):Z.append(dict(group=n,n=int(q.sum()),sym=one(a[:,q])['BA'],trees=one(t[:,q])['BA'],**diff(a[:,q],t[:,q])))
Z=pd.DataFrame(Z);Z.to_csv('results_v5/e7_groups.csv',index=False);print(Z.round(2).to_string())
