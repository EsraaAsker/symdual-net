"""Does the KneE-PAD advantage depend on the seed? Every saved SymDual-Net seed against every saved comparator seed, pooled balanced accuracy. -> out5/seedrange.csv"""
import os,re
src=open('./scripts/audit5.py').read().split("D=pd.read_csv")[0];exec(src)
def pooled(d,F,c,s):
    A=[ld(d,sp,c,s) for sp in F];i=np.concatenate([a[0] for a in A]);p=np.concatenate([score(d,a[1]) for a in A]);return 100*BA(C[d][i]>0,p>.5)
o=[]
for d,F in(('kp',KS),('ph',GF),('gx',GF)):
    sd=[pooled(d,F,DU,s) for s in(1,2,3)]
    for m in['fcn','unitcnn','cnnbilstm','gru','tf','base']:
        for suf in('','+mirror'):
            v=[]
            for s in(1,2,3):
                try:v.append(pooled(d,F,m+suf,s))
                except FileNotFoundError:pass
            if v:o.append(dict(ds=d,model=m+suf,symdual=np.round(sd,2).tolist(),comparator=np.round(v,2).tolist(),min_diff=round(min(sd)-max(v),2),max_diff=round(max(sd)-min(v),2)))
o=pd.DataFrame(o);o.to_csv(W+'out5/seedrange.csv',index=False);print(o.to_string())
