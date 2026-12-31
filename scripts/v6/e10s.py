"""E10 summary: strengthened networks under placement error against SymDual-Net (KneE-PAD)."""
import sys;sys.path.insert(0,'scripts/v5')
from ev import *;import pandas as pd
R8='./runs8/';d='kp';U=np.unique(S[d]);SD=(1,2,3)
a=[np.load(R5+f'rob_{d}_{sp}.npz') for sp in F[d]];b=[np.load(R8+f'robstr_{sp}.npz') for sp in F[d]]
ga=lambda k:srt([(x['ii'],x[k]) for x in a]);gb=lambda k:srt([(x['ii'],x[k]) for x in b])
C=list(pd.read_csv('results_v5/e2_chosen.csv').cfg);O=[];g=np.random.default_rng(7).integers(len(U),size=(N,len(U)))
for deg in(0,10,20,30):
    st={}
    for c in[SYM]+C:
        G=ga if c==SYM else gb;P=[(G(f'{c}|{s}|{deg}|{r}|rec'),G(f'{c}|{s}|{deg}|{r}|exc')) for s in SD for r in(range(5) if deg else [0])]
        t=T(d,[p[0] for p in P]);i=P[0][0][0];f=np.array([(p[0][1]>.5)!=(p[1][1]>.5) for p in P]).mean(0);n=np.array([(S[d][i]==u).sum() for u in U]);m=np.array([f[S[d][i]==u].sum() for u in U]);st[c]=(t,m,n)
        r=dict(ds=d,deg=deg,arm=c.split('+')[0],cfg=c,BA=one(t)['BA'],differ=100*m.sum()/n.sum())
        if deg==0:st0=globals().setdefault('S0',{});st0[c]=t
        q=diff(S0[c],t);r.update(loss=q['dBA'],loss_lo=q['lo'],loss_hi=q['hi'])
        if c!=SYM:
            q=diff(st[SYM][0],t);bb=100*(m-st[SYM][1])[g].sum(1)/n[g].sum(1);r.update(sym_minus=q['dBA'],lo=q['lo'],hi=q['hi'],differ_minus_sym=100*(m-st[SYM][1]).sum()/n.sum(),dlo=np.percentile(bb,2.5),dhi=np.percentile(bb,97.5))
        O.append(r)
O=pd.DataFrame(O);print(O.round(2).to_string());O[O.arm!='sym'].to_csv('results_v6/e10_placement.csv',index=False);O.to_csv('results_v6/e10_full.csv',index=False)
