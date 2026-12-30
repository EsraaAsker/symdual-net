"""After review: strengthened networks against SymDual-Net in the 16 development patients and the other 15; single models."""
from ev import *;import pandas as pd,json
B=pd.read_csv('results_v5/e2_chosen.csv');SD=(1,2,3);R=W+'runs2/';V=set()
for i in range(5):V|={int(t.split('/')[0].split('_')[1]) for t in json.load(open(W+f'data/subject_independent_fold{i}.json'))['inner_val']}
U=np.unique(S['kp']);m=np.isin(U,list(V));y=T('kp',[net('kp',SYM,s,root=R) for s in SD]);O=[]
print(B.columns.tolist())
for c in B.cfg:
    a=T('kp',[net('kp',c,s,mode='avg') for s in SD])
    for g,q in(('development 16',m),('other 15',~m)):O.append(dict(net=c,group=g,BA=one(a[:,q])['BA'],sym=one(y[:,q])['BA'],**diff(y[:,q],a[:,q])))
O=pd.DataFrame(O);O.to_csv('results_v5/review_groups_strengthened.csv',index=False);print(O.round(2).to_string())
