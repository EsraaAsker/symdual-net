"""E5. Robustness of trained networks on unseen participants. usage: e5.py DATASET SPLIT. (a) constant random rotation of every unit per participant (10, 20, 30 degrees, 5 draws, the two orders with their own errors); (b) one unit replaced by its training mean."""
import sys;sys.argv=[sys.argv[0]]+sys.argv[1:3]+['te'];ds,sp=sys.argv[1:3];R=''
src=open(R+'scripts/explain5.py').read();exec(src[:src.index('O=[];E=[];u=ds==')]);from ev import sc
import os;out=R+f'runs5/rob_{ds}_{sp}.npz'
if os.path.exists(out):sys.exit()
def Rm(g,n,deg):v=g.normal(size=(n,3));v/=np.linalg.norm(v,axis=1,keepdims=True);a=np.deg2rad(deg);K=np.zeros((n,3,3));K[:,0,1],K[:,0,2],K[:,1,0],K[:,1,2],K[:,2,0],K[:,2,1]=-v[:,2],v[:,1],v[:,2],-v[:,0],-v[:,1],v[:,0];return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
def rotate(z,M):q=z.copy();q[...,:3,:]=M@z[...,:3,:];q[...,3:6,:]=M@z[...,3:6,:];return q
Q={}
for c in ['sym+noctx+dual']+[m+'+mirror' for m in('fcn','unitcnn','cnnbilstm','gru','tf')]:
    for sd in(1,2,3):
        n,nm,ii,x,d,u,z=prep(c,sd);q=torch.load(R2+f'{ds}_{sp}__{c}__s{sd}.pt',weights_only=False);mu,sg=q['mu'].numpy(),q['sd'].numpy();raw=X0[ii];ps,pi=np.unique(s[ii],return_inverse=True)
        if UU is not None:te_=set(z['te'].tolist())|set(z['va'].tolist());tr=np.array([i for i in range(len(X0)) if i not in te_]);um=UU[tr].mean((0,3))[None,:,:,None];us=UU[tr].std((0,3))[None,:,:,None]+1e-6;ru=UU[ii]
        def go(rx,rv,ex=False):
            if ex:rx=rx[:,::-1].copy();rv=None if rv is None else rv*FL
            a=torch.tensor((rx-mu)/sg).float();b=None if rv is None else (torch.tensor((rv-um)/us).float(),torch.tensor((rv*FL-um)/us).float());return sc(ds,run(n,nm,a,d,b)['full'])
        U0=None if UU is None else ru;key=f'{c}|{sd}|';Q[key+'0|0|rec']=go(raw,U0);Q[key+'0|0|exc']=go(raw,U0,True)
        for deg in(10,20,30):
            for dr in range(5):
                for e in(0,1):          # the exchanged copy is worn with its own errors
                    g=np.random.default_rng([deg,dr,e]);A=[Rm(g,33,deg) for _ in range(2*raw.shape[2])];rx=raw[:,::-1].copy() if e else raw.copy()
                    if rx.shape[3]>=6:
                        for l in range(2):
                            for j in range(raw.shape[2]):rx[:,l,j]=rotate(rx[:,l,j],A[l*raw.shape[2]+j][ps][pi])
                    rv=None
                    if UU is not None:
                        rv=ru*FL if e else ru.copy();B=[Rm(g,33,deg) for _ in range(3)]
                        for j in range(3):rv[:,j]=rotate(rv[:,j],B[j][ps][pi])
                    Q[key+f'{deg}|{dr}|'+('exc' if e else 'rec')]=go(rx,rv)
        for l in range(2):
            for j in range(raw.shape[2]):rx=raw.copy();rx[:,l,j]=mu[0,0,j] if mu.ndim==5 else mu[0,j];Q[key+f'miss|{l}{j}|rec']=go(rx,U0)
np.savez(out,ii=ii,**Q);print(ds,sp,'done',flush=True)
