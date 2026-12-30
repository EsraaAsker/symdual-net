"""Post hoc values asked for in the review: trees against all networks, development/other patients, intervals for weight transfer, calibration by exercise. Reads saved predictions only."""
import numpy as np,json,re
src=open('./scripts/audit5.py').read();exec(src[:src.index("D=pd.read_csv(W+'out5/all_metrics.csv')")])
PU=['fcn','unitcnn','cnnbilstm','gru','tf'];N=10000
val=set();
for sp in KS:val|={t.split('/')[0] for t in json.load(open(W+f'data/{sp}.json'))['inner_val']}
dev=np.array(sorted(int(v.split('_')[1]) for v in val));print('development patients',len(dev),dev)
def dec(a):
    A=[arm('kp',sp,a) for sp in KS];i=np.concatenate([x[0] for x in A]);s=np.concatenate([score('kp',x[1]) for x in A]);o=np.argsort(i);return i[o],s[o],np.concatenate([np.full(len(x[0]),f) for f,x in enumerate(A)])[o]
def tab(i,q,U):
    u=k[i,0];w=C['kp'][i]>0;return np.array([[w[u==v].sum(),(~w[u==v]).sum(),(q&w)[u==v].sum(),(~q&~w)[u==v].sum()] for v in U],float)
ba=lambda t:50*(t[...,2]/t[...,0]+t[...,3]/t[...,1]);ac=lambda t:100*(t[...,2]+t[...,3])/(t[...,0]+t[...,1])
def cmp(as_,bs,U,tag):
    A=np.array([tab(*(lambda r:(r[0],r[1]>.5))(dec(a)),U) for a in as_]);B=np.array([tab(*(lambda r:(r[0],r[1]>.5))(dec(b)),U) for b in bs])
    g=np.random.default_rng(7).integers(len(U),size=(N,len(U)));f=lambda T:np.mean([ba(t[g].sum(1)) for t in T],0)
    e=lambda T,h:np.mean([h(t.sum(0)) for t in T]);d=f(A)-f(B);print(f'{tag:46s} dBA {e(A,ba)-e(B,ba):.2f} [{np.percentile(d,2.5):.2f},{np.percentile(d,97.5):.2f}] BA {e(A,ba):.1f} vs {e(B,ba):.1f}  acc {e(A,ac):.1f} vs {e(B,ac):.1f}')
al=np.unique(k[:,0]);oth=np.setdiff1d(al,dev);S3=[f'SymDual-Net seed {s}' for s in(1,2,3)]
print('--trees');cmp(['SymDual-Net'],['trees'],al,'SymDual avg - trees');cmp(S3,['trees'],al,'SymDual single - trees')
for m in PU+['MS-CNN-Transformer']:cmp(['trees'],[f'{m} seed {s}' for s in(1,2,3)],al,'trees - single '+m)
for U,n in((dev,'dev'),(oth,'other')):
    print('--',n,len(U));
    for m in PU+['MS-CNN-Transformer']:cmp(S3,[f'{m} seed {s}' for s in(1,2,3)],U,m)
    cmp(['SymDual-Net'],['trees'],U,'avg - trees')
print('--weight transfer')
for a in('SymDual-Net','fcn','MS-CNN-Transformer'):
    i,s,f=dec(a);y=k[i,1];u=k[i,0];R=[];g=np.random.default_rng(5)
    pt=[(np.mean([(s[(f==h)&(y==1)]>.5).mean() for h in range(5)]),(s[y==1]>.5).mean(),np.mean([AUC(y[(f==h)&(y<=1)],s[(f==h)&(y<=1)]) for h in range(5)]))]
    byf=[np.unique(u[f==h]) for h in range(5)];ix={v:np.where(u==v)[0] for v in al}
    for _ in range(2000):
        J=[np.concatenate([ix[v] for v in g.choice(b,len(b))]) for b in byf]
        try:R.append((np.mean([(s[j][y[j]==1]>.5).mean() for j in J]),np.mean([AUC(y[j][y[j]<=1],s[j][y[j]<=1]) for j in J])))
        except ValueError:pass
    R=np.array(R);print(a,np.round(pt,3),np.nanpercentile(R,[2.5,97.5],0).round(3).tolist(),len(R))
def ece(c,h,n=15):
    b=np.clip(((c)*n).astype(int),0,n-1);return 100*sum(abs(c[b==j].mean()-h[b==j].mean())*(b==j).mean() for j in range(n) if (b==j).any())
print('--calibration (15 bins on 0-1 / on .5-1)')
for a in('SymDual-Net','SymDual-Net + trees','trees'):
    i,s,f=dec(a);w=C['kp'][i]>0;q=s>.5;c=np.where(q,s,1-s);h=(q==w)
    for t,m in(('all',c>0),('squat',E['kp'][i]==0),('ext',E['kp'][i]==1)):print(a,t,round(ece(c[m],h[m]),1),round(ece((c[m]-.5)*2*.999999,h[m]),1) and round(100*sum(abs(c[m][z].mean()-h[m][z].mean())*z.mean() for z in [np.minimum(((c[m]-.5)*30).astype(int),14)==j for j in range(15)] if z.any()),1),'conf',round(100*c[m].mean(),1),'acc',round(100*h[m].mean(),1))
