"""E5 summary: BA under placement error, share of decisions that differ between a repetition and its exchanged copy, missing units."""
from ev import *;import pandas as pd;pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
SD=(1,2,3);AR=[SYM]+[n+'+mirror' for n in('fcn','unitcnn','cnnbilstm','gru','tf')];O=[];Q=[]
for d in('kp','ph','gx'):
    z=[np.load(R5+f'rob_{d}_{sp}.npz') for sp in F[d]];U=np.unique(S[d]);get=lambda k:srt([(a['ii'],a[k]) for a in z])
    z0=[np.load(W+f'runs2/{d}_{sp}__{SYM}__s1.npz') for sp in F[d]];assert np.array_equal(srt([(a['te'],a['te']*1.) for a in z0])[0],get(f'{SYM}|1|0|0|rec')[0])
    dis={}
    for deg in(0,10,20,30):
        dr=[0] if deg==0 else range(5);t={}
        for c in AR:
            P=[(get(f'{c}|{s}|{deg}|{r}|rec'),get(f'{c}|{s}|{deg}|{r}|exc')) for s in SD for r in dr];t[c]=T(d,[p[0] for p in P]);i=P[0][0][0];f=np.array([(p[0][1]>.5)!=(p[1][1]>.5) for p in P]).mean(0);n=np.array([(S[d][i]==u).sum() for u in U]);m=np.array([f[S[d][i]==u].sum() for u in U]);dis[c]=(m,n)
            g=np.random.default_rng(7).integers(len(U),size=(N,len(U)));b=100*m[g].sum(1)/n[g].sum(1);r=dict(ds=d,deg=deg,arm=c,**one(t[c]),differ=100*m.sum()/n.sum(),differ_lo=np.percentile(b,2.5),differ_hi=np.percentile(b,97.5))
            if c==SYM and deg:q=diff(base,t[c]);r.update(loss=q['dBA'],loss_lo=q['lo'],loss_hi=q['hi'])
            if c!=SYM:
                q=diff(t[SYM],t[c]);bb=100*((m[g]-dis[SYM][0][g]).sum(1))/n[g].sum(1);r.update(sym_minus=q['dBA'],lo=q['lo'],hi=q['hi'],p_boot=q['p_boot'],differ_minus_sym=100*(m-dis[SYM][0]).sum()/n.sum(),dlo=np.percentile(bb,2.5),dhi=np.percentile(bb,97.5))
            O.append(r)
        if deg==0:base=t[SYM];b0=t
    ks=[q.split('|')[3] for q in z[0].files if q.startswith(f'{SYM}|1|miss')]
    for c in AR:
        for u in ks:x=T(d,[get(f'{c}|{s}|miss|{u}|rec') for s in SD]);q=diff(b0[c],x);Q.append(dict(ds=d,arm=c,leg=u[0],unit=u[1:],BA=one(x)['BA'],loss=q['dBA'],lo=q['lo'],hi=q['hi']))
O=pd.DataFrame(O);Q=pd.DataFrame(Q);O.to_csv('results_v5/e5_placement.csv',index=False);Q.to_csv('results_v5/e5_missing.csv',index=False);print(O.drop(columns=['acc','BA_seed_min','BA_seed_max']).round(2).to_string());print(Q.groupby(['ds','arm']).loss.agg(['mean','max']).round(2))
