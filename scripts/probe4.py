"""usage: probe4.py. Linear read-out of the participant's identity from frozen representations (KneE-PAD folds; all three datasets for the full network).
Arms: SymDual-Net (seeds 1-3), its 16-dimensional version, published networks (penultimate layer), untrained SymDual-Net, input descriptors."""
import sys,os;sys.argv=[sys.argv[0],sys.argv[1],'x'];src=open('./scripts/explain2.py').read().split('O=[];E=[]')[0].replace("def prep(c):","def prep(c,sp,sd,R2='./runs2/'):").replace("__s1.","__s{sd}.").replace("ii=z['te'] if part=='te' else z['va']","ii=np.arange(len(X0))").replace("n.load_state_dict(q['model'])","(w16(n,q['outs']) if q['cfg'].get('w16') else None);n.load_state_dict(q['model'])");exec(src)
from torch import nn
from final4 import SUB,G as GF,LAB
from sklearn.linear_model import LogisticRegression;from sklearn.preprocessing import StandardScaler;from sklearn.decomposition import PCA;from sklearn.pipeline import make_pipeline;from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
import warnings;warnings.filterwarnings('ignore')
t=open('./scripts/tall4.py').read();exec(t[t.index('def w16(net,outs):'):t.index('def rot(raw):')])
def rep(n,nm,x,d,u):
    o=[]
    with torch.no_grad():
        for i in range(0,len(x),128):
            a,b=(u[0][i:i+128],u[1][i:i+128]) if u else (None,None);xb=x[i:i+128]
            if nm=='sym':
                got=[];h=n.S.h[0].register_forward_hook(lambda m,q,r:got.append(q[0]));n.S(xb,a,b);h.remove();o.append(torch.cat([n.embed(xb,d[i:i+128],a,b)[:,1],got[0]],1))
            else:
                got=[];h=n.h.register_forward_hook(lambda m,q,r:got.append(q[0]));w=xb.flatten(1,3);n(torch.cat([w,a.flatten(1,2)],1) if u else w);h.remove();o.append(got[0])
    return torch.cat(o).numpy()
unit=np.load(D+'ph.npz')['K'][:,4] if ds=='ph' else np.arange(len(s))
def probe(Z,i,k):
    g=s[i];r=[]
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(Z[i],g,unit[i]):
        p=make_pipeline(StandardScaler(),*( [PCA(k,random_state=0)] if k and k<Z.shape[1] else []),LogisticRegression(max_iter=300));r.append((p.fit(Z[i][a],g[a]).predict(Z[i][b])==g[b]).mean())
    return 100*np.mean(r)
O=[];arms=[(FULL,(1,2,3),'./runs2/')]
if ds=='kp':arms+=[(FULL+'+w16',(1,2,3),'./runs4/')]+[(c,(1,2,3),'./runs2/') for c in('fcn','unitcnn','cnnbilstm','gru','tf')]
ONE=os.environ.get('SPLIT')
for sp in([ONE] if ONE else SUB if ds=='kp' else GF):
    te=None
    for c,sds,RR in arms:
        for sd in sds:
            n,nm,ii,x,d,u,z=prep(c,sp,sd,RR);te=z['te'];Z=rep(n,nm,x,d,u);al=np.arange(len(s))
            for k in(0,32):O.append(dict(ds=ds,split=sp,arm=c,seed=sd,dim=Z.shape[1],pca=k,heldout=probe(Z,te,k),chance_heldout=100*max(np.bincount(s[te].astype(int)))/len(te),everyone=probe(Z,al,k) if k else np.nan,chance_all=100*max(np.bincount(s.astype(int)))/len(s),npeople=len(np.unique(s[te]))))
            if c==FULL and sd==1:
                from sym import order
                V=torch.cat([torch.cat([order(x[i:i+256,0]),order(x[i:i+256,1])],1) for i in range(0,len(x),256)]).numpy()
                O.append(dict(ds=ds,split=sp,arm='input descriptors',seed=1,dim=V.shape[1],pca=32,heldout=probe(V,te,32),everyone=probe(V,al,32)))
    print(sp,flush=True);pd.DataFrame(O).to_csv(f'./out4/probe_{ds}{"_"+ONE if ONE else ""}.csv',index=False)
