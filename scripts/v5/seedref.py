"""Share of correct/incorrect decisions that differ between two training seeds of one network, recorded leg order, participants unseen in training."""
from ev import *;import pandas as pd,itertools
O=[]
for d in('kp','ph','gx'):
    for c in(SYM,'fcn','unitcnn','cnnbilstm','gru','tf'):
        A=[net(d,c,s,root=W+'runs2/')[1]>.5 for s in(1,2,3)];O.append(dict(ds=d,arm=c,n=len(A[0]),between_seeds=100*np.mean([(a!=b).mean() for a,b in itertools.combinations(A,2)])))
O=pd.DataFrame(O);O.to_csv('results_v5/seed_disagreement.csv',index=False);print(O.round(1).to_string())
