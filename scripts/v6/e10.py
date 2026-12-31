"""E10. Placement error for the strengthened comparison networks on KneE-PAD (outputs averaged over both leg orders). Inference only, the same rotations as e5.py. usage: e10.py SPLIT"""
import sys,os;sp=sys.argv[1];R='./';sys.argv=['x','kp',sp,'te']
src=open(R+'scripts/explain5.py').read();exec(src[:src.index('O=[];E=[];u=ds==')])
sys.path.insert(0,R+'scripts/v5');from ev import sc;import torch.nn as nn
s5=open(R+'scripts/v5/e5.py').read();i=s5.index('def Rm');exec(s5[i:s5.index('Q={}')])
out=R+f'runs8/robstr_{sp}.npz'
if os.path.exists(out):sys.exit()
class HD(nn.Module):
    def __init__(s,n,q,outs,p=.2):super().__init__();object.__setattr__(s,'net',n);s.h=nn.ModuleList([nn.Sequential(nn.Dropout(p),nn.Linear(q+1,k)) for k in outs])
    def forward(s,z):z=torch.cat([z,s.net.dv[:,None]],1);return [f(z) for f in s.h]
Q={}
for c in pd.read_csv(R+'results_v5/e2_chosen.csv').cfg:
    for sd in(1,2,3):
        b=R+f'runs5/kp_{sp}__{c}__s{sd}';q=torch.load(b+'.pt',weights_only=False);z=np.load(b+'.npz');ii=z['te'];n=PUB[q['name']](X0.shape[2]*2*X0.shape[3],2*X0.shape[2],q['outs']);n.h=HD(n,n.h.h[0][1].in_features,q['outs']);n.load_state_dict(q['model']);n.eval()
        bad=set(z['te'].tolist())|set(z['va'].tolist());tr=np.array([i for i in range(len(X0)) if i not in bad]);d=torch.tensor(np.log(L/L[tr].mean())[ii],dtype=torch.float32);mu,sg=q['mu'].numpy(),q['sd'].numpy();raw=X0[ii];pi=np.unique(s[ii],return_inverse=True)[1]
        def f(x):
            o=[]
            with torch.no_grad():
                for i in range(0,len(x),128):object.__setattr__(n,'dv',d[i:i+128]);o.append(torch.cat([v.softmax(1) for v in n(x[i:i+128].flatten(1,3))],1))
            return torch.cat(o).numpy()
        def go(rx):a=torch.tensor((rx-mu)/sg).float();return (f(a)+f(a.flip(1)))/2
        p=go(raw);e=np.abs(p-(z['pte']+z['ptx'])/2).max();assert e<1e-3,e;k0=f'{c}|{sd}|';Q[k0+'0|0|rec']=Q[k0+'0|0|exc']=sc('kp',p)
        for deg in(10,20,30):
            for dr in range(5):
                for e in(0,1):
                    g=np.random.default_rng([deg,dr,e]);A=[Rm(g,33,deg) for _ in range(2*raw.shape[2])];rx=raw[:,::-1].copy() if e else raw.copy()
                    for l in range(2):
                        for j in range(raw.shape[2]):rx[:,l,j]=rotate(rx[:,l,j],A[l*raw.shape[2]+j][pi])
                    Q[k0+f'{deg}|{dr}|'+('exc' if e else 'rec')]=sc('kp',go(rx))
        print(sp,c,sd,flush=True)
np.savez(out,ii=ii,**Q)
