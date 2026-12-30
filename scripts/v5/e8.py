"""E8. Accuracy and detection of weight transfer among the most confident repetitions (confidence = distance of the averaged probability from 0.5). Stored predictions only."""
from ev import *;import pandas as pd
O=[]
A={'SymDual-Net':lambda d:avg([net(d,SYM,s,root=W+'runs2/') for s in(1,2,3)]),'trees':lambda d:avg([tree(d,s) for s in(1,2,3)])}
for d in('kp','ph','gx'):
    U=np.unique(S[d])
    for a,f in A.items():
        i,s=f(d);w=C[d][i]>0;ok=(s>.5)==w;o=np.argsort(-np.abs(s-.5),kind='stable');u=S[d][i];wt=(C[d][i]==1)&(E[d][i]==0) if d=='kp' else None;sq=E[d][i]==0;IX=[np.flatnonzero(u==v) for v in U]
        def f1(idx,c):
            o=idx[np.argsort(-np.abs(s[idx]-.5),kind='stable')][:int(round(c*len(idx)))];z=[100*ok[o].mean(),50*(ok[o][w[o]].mean()+ok[o][~w[o]].mean()),100*(1-ok[o]).sum()/max((1-ok[idx]).sum(),1)]
            if wt is not None:m=wt[o];z+=[100*ok[o][m].mean() if m.any() else np.nan,100*m.sum()/max(wt[idx].sum(),1),100*(wt[idx].sum()-(m&~ok[o]).sum())/max(wt[idx].sum(),1)]
            return z
        al=np.arange(len(i));g=np.random.default_rng(8);J=[np.concatenate([IX[v] for v in g.integers(len(U),size=len(U))]) for _ in range(2000)]
        for c in(1,.9,.8,.7,.6,.5):
            p=f1(al,c);B=np.array([f1(j,c) for j in J]);q=np.nanpercentile(B,[2.5,97.5],0);nm=['acc','BA','share_of_errors_left']+(['wt_detected_among_kept','wt_kept','wt_detected_or_referred'] if wt is not None else [])
            r=dict(ds=d,arm=a,coverage=c)
            for x,n in enumerate(nm):r[n]=p[x];r[n+'_lo'],r[n+'_hi']=q[:,x]
            O.append(r)
O=pd.DataFrame(O);O.to_csv('results_v5/e8_referral.csv',index=False);print(O[[c for c in O if not c.endswith(('_lo','_hi'))]+['acc_lo','acc_hi']].round(1).to_string())
