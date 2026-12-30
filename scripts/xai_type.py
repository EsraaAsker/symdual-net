"""usage: xai_type.py DATASET(kp|gx). Occlusion analysis of the ERROR-TYPE head on truly incorrect test repetitions; trained networks of seeds 1-3, inference only.
Saves the averaged class probabilities per occlusion -> out4/xt_{ds}.npz"""
import sys;sys.argv=[sys.argv[0],sys.argv[1],'x'];src=open('./scripts/explain2.py').read().split('O=[];E=[]')[0].replace("def prep(c):","def prep(c,sp,sd):").replace("__s1.","__s{sd}.");exec(src)
from final4 import SUB,G as GF,LAB
s_,e_,c_,m,ne=LAB[ds];A=slice(None);o=ne+2
def occ(sel=None,ut=None):
    def f(x,u):
        x=x.clone()
        if sel is not None:x[sel]=0
        if u and ut is not None:u=(u[0].clone(),u[1].clone());[v.__setitem__(ut,0) for v in u]
        return x,u
    return f
G={'none':occ(),'acceleration or gravity':occ((A,A,A,slice(0,3)),(A,A,slice(0,3))),'angular rate':occ((A,A,A,slice(3,6)),(A,A,slice(3,6)))}
if ds=='kp':G['sEMG']=occ((A,A,A,slice(6,None)))
for j,n_ in enumerate(dict(kp=['rectus femoris unit','hamstrings unit','tibialis anterior unit','gastrocnemius unit'],gx=['foot','lower leg','upper leg'])[ds]):G[n_]=occ((A,A,j))
if ds=='gx':G['pelvis, sternum, toe units']=occ(None,A)
for q in range(4):G[f'quarter {q+1}']=occ((A,A,A,A,slice(64*q,64*q+64)),(A,A,A,slice(64*q,64*q+64)))
I=[];R={g:[] for g in G}
for sp in(SUB if ds=='kp' else GF):
    acc={g:0 for g in G}
    for sd in(1,2,3):
        n,nm,ii,x,d,u,z=prep(FULL,sp,sd);w=c_[ii]>0
        x,d=x[w],d[w];u=(u[0][w],u[1][w]) if u else None
        for g,f in G.items():
            a,b=f(x,u);P=run(n,nm,a,d,b)
            if g=='none':assert np.abs(P['temporal']-z['pte'][w]).max()<1e-3
            acc[g]=acc[g]+P['full'][:,o:o+m-1]/3
    I.append(ii[w]);[R[g].append(acc[g]) for g in G];print(ds,sp,w.sum(),flush=True)
np.savez(f'./out4/xt_{ds}.npz',ii=np.concatenate(I),names=np.array(list(G)),P=np.stack([np.concatenate(R[g]) for g in G]))
