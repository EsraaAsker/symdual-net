"""Round 4 copy of tall.py (tall.py itself is unchanged). Added: +subjz / +loo = standardisation with the statistics of the same person (all / all other
repetitions, unlabelled), +w16 = 16-dimensional representation in both paths, and DATASET cm (common inputs, one correct/incorrect task):
SPLIT in_A+B_f = participant fold f of the listed datasets, zs_A+B = train on every participant of the listed datasets, test on the others.
usage: tall4.py DATASET SPLIT CONFIG SEED [--epochs N]
DATASET kp|ph|gx; SPLIT kp: subject_independent_fold0-4, sd42-45; ph/gx: g0-g4 (participant folds), l<i> (leave participant i out), r0-r4 (repetition/series holdout).
CONFIG: sym[+noX] (proposed) or a published network (fcn, unitcnn, cnnbilstm, gru, tf). One recipe, one fixed schedule, for every network."""
import sys,json,time,os;sys.path.insert(0,'./scripts');import numpy as np,torch,torch.nn.functional as Fn
from sym import *;from pub import PUB;torch.set_num_threads(1)
D='./data/';ds,sp,cfg,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]);EP=int(sys.argv[sys.argv.index('--epochs')+1]) if '--epochs' in sys.argv else 40
out=f'./runs8/{ds}_{sp}__{cfg}__s{seed}.npz';os.makedirs(os.path.dirname(out),exist_ok=True)
if os.path.exists(out):sys.exit()
P=cfg.split('+')[0];C=dict(inv=1,ctx=1,odd=1,shared=1,emg=1,tilt=1,imu=1,aug=1,alg=0,dist=0,dual=0,flip=1,subjz=0,loo=0,w16=0)
for t in cfg.split('+')[1:]:C[t[2:] if t[:2]=='no' else t]=int(t[:2]!='no')
U=UF=None;DS=None
if ds=='cm':
    z=np.load(D+'cm3.npz');X,K=z['X'].copy(),z['K'];DS=K[:,0].astype(int);s=(K[:,0]*100+K[:,1]).astype(int);cl=(K[:,3]>0).astype(int);y=cl;ex=np.zeros(len(y),int);L=K[:,4];C['emg']=0;CPE=2;outs=(1,2,1,2);F=np.array([1,1,-1,-1,-1,1.],'f4')[:,None];X[:,1]*=F
    NM=['kp','ph','gx'];q=sp.split('_');src=[NM.index(a) for a in q[1].split('+')];inn=q[0]=='in';tm=np.zeros(len(y),bool);trm=np.zeros(len(y),bool)
    for d in range(3):
        m=DS==d
        if not inn:(trm if d in src else tm).__setitem__(m,True);continue
        if d not in src:continue
        if d==0:
            kk=np.load(D+'k.npy');ix={f'Subject_{a}/{b}/Trial_{c}':i for i,(a,b,c,_) in enumerate(kk)};S=json.load(open(D+f'subject_independent_fold{q[2]}.json'));trm[[ix[t] for t in S['train']]]=1;tm[[ix[t] for t in S['test']]]=1
        else:u=np.random.default_rng(2026).permutation(np.unique(K[m,1].astype(int)))[int(q[2])::5];h=np.isin(K[:,1],u);tm|=m&h;trm|=m&~h
    tr,te=np.flatnonzero(trm),np.flatnonzero(tm);va=te[:0]
elif ds=='kp':
    from feats import F;k=np.load(D+'k.npy');s,y,L=k[:,0],k[:,1],k[:,3]/148.148;X=np.load(D+'trial256.npy').copy();X[:,1,:,:6]*=F[None,None,:,None].astype('f4')
    ix={f'Subject_{a}/{b}/Trial_{c}':i for i,(a,b,c,_) in enumerate(k)};S=json.load(open(D+sp+'.json'));tr,va,te=[np.array([ix[t] for t in S[q]]) for q in('train','inner_val','test')];ex,cl=y//3,y%3;outs=(3,2,2,9);CPE=3
else:
    z=np.load(D+ds+'.npz');X,K=z['X'].copy(),z['K'];s,ex,cl,L=K[:,0],K[:,1],K[:,2],K[:,3]/100.;C['emg']=0;CPE={'ph':2,'gx':4}[ds];y=ex*CPE+cl;outs=(2,2,CPE-1,2*CPE) if ds=='gx' else (2,2,1,4)
    F=np.array([1,-1,1,-1,1,-1.] if ds=='ph' else [1,1,-1,-1,-1,1.],'f4')[:,None];X[:,1]*=F       # mediolateral axis: y (PHYTMO units), z (GAITEX segments)
    if ds=='gx':U=z['U'].copy();UF=U*F
    unit=K[:,4] if ds=='ph' else np.arange(len(K));rg=np.random.default_rng(2026)      # held-out unit: the series (PHYTMO) or the repetition (GAITEX)
    if sp[0]=='g':u=rg.permutation(np.unique(s));m=np.isin(s,u[int(sp[1:])::5])
    elif sp[0]=='d':u=rg.permutation(np.unique(s));m=np.isin(s,u[int(sp[1:])::5]);vm=np.isin(s,u[(int(sp[1:])+1)%5::5])      # development: next fold's participants for validation, test participants never scored
    elif sp[0]=='l':m=s==int(sp[1:])
    else:
        m=np.zeros(len(s),bool)
        for a in np.unique(s):
            for c in np.unique(y[s==a]):q=rg.permutation(np.unique(unit[(s==a)&(y==c)]));m|=np.isin(unit,q[int(sp[1:])::5] if ds=='gx' else q[int(sp[1:])%2::2])
    tr,te=np.flatnonzero(~m),np.flatnonzero(m);va=te[:0]
    if sp[0]=='d':tr,va,te=np.flatnonzero(~m&~vm),np.flatnonzero(vm),te[:0]
torch.manual_seed(seed);np.random.seed(seed);rng=np.random.default_rng(seed);
N=len(y);trmask=np.zeros(N,bool);trmask[tr]=1
unit_=K[:,4] if ds=='ph' else np.arange(N)
def groups(target=True):          # rep index sets that supply the statistics of each rep: list of (reps scored, reps used)
    if DS is not None:
        o=[]
        for d in np.unique(DS):
            m=DS==d;o.append((np.flatnonzero(m),np.flatnonzero(m&trmask) if (m&trmask).any() else np.flatnonzero(m) if target else tr))
        return o if target else [(np.arange(N),tr)]
    if C['subjz']:return [(np.flatnonzero(s==a),)*2 for a in np.unique(s)]
    if C['loo']:return [(np.flatnonzero((s==a)&(unit_==u)),np.flatnonzero((s==a)&(unit_!=u))) for a in np.unique(s) for u in np.unique(unit_[s==a])]
    return [(np.arange(N),tr)]
def stats(A,ax,G):                # per repetition: mean and SD over the supplying repetitions, legs and time
    m1=A.astype('f8').mean(ax,keepdims=True);m2=(A.astype('f8')**2).mean(ax,keepdims=True);mu=np.empty_like(m1);sd=np.empty_like(m1)
    for a,b in G:m=m1[b].mean(0);mu[a]=m;sd[a]=np.sqrt(np.maximum(m2[b].mean(0)-m*m,0))+1e-6
    return mu.astype('f4'),sd.astype('f4')
def logdur(G):
    d=np.empty(N)
    for a,b in G:d[a]=np.log(L[a]/L[b].mean())
    return torch.tensor(d,dtype=torch.float32)
if ds=='kp' and not C['emg']:X=X[:,:,:,:6].copy()       # inertial-only ablation
G=groups();dur=logdur(G if DS is not None else [(np.arange(N),tr)]);mu,sd=stats(X,(1,4),G)
if ds=='cm' and not inn and len(src)>=1:m_,s_=stats(X[te],(1,4),[(np.arange(len(te)),)*2]) if 0 else stats(X,(1,4),groups(False));XS=torch.tensor((X-m_)/s_);durS=logdur(groups(False))
MU,SDV=torch.tensor(mu),torch.tensor(sd);X=torch.tensor((X-mu)/sd)
if U is not None:mu,sd=stats(U,(3,),G);Um,Us=torch.tensor(mu),torch.tensor(sd);U=torch.tensor((U-mu)/sd);FF=torch.tensor(F)
if not C['imu']:X[:,:,:,:6]=0
SN=X.shape[2];Y=torch.tensor(y);cl_=torch.tensor(cl);ex_=torch.tensor(ex);grp=s*10+ex
def w16(net,outs):
    q=net.q;net.bn16=nn.Linear(q,16);f0=net.embed;net.embed=lambda *a:net.bn16(f0(*a));net.h=nn.ModuleList([nn.Sequential(nn.Dropout(.2),nn.Linear(16,n)) for n in outs]);net.S.m=nn.Sequential(net.S.m,nn.Linear(64,16));net.S.h=nn.ModuleList([nn.Linear(16,n) for n in outs])
def rot(raw):                                   # small sensor-placement rotations, ... ,6,T in physical units
    sh=raw.shape[:-2];v=torch.randn(*sh,3)*.12;K=torch.zeros(*sh,3,3);K[...,0,1],K[...,0,2],K[...,1,0],K[...,1,2],K[...,2,0],K[...,2,1]=-v[...,2],v[...,1],v[...,2],-v[...,0],-v[...,1],v[...,0];R=torch.matrix_exp(K);return torch.cat([R@raw[...,:3,:],R@raw[...,3:6,:]],-2)
def warp(z,I,fr):f=z.flatten(1,-2);J=I[:,None].expand(-1,f.shape[1],-1);return (f.gather(2,J)*(1-fr[:,None])+f.gather(2,J+1)*fr[:,None]).reshape(z.shape)
def augment(x,u,b):
    mut,sdt=MU[b],SDV[b]
    B=len(x);o=x.clone();o[:,:,:,:6]=(rot(o[:,:,:,:6]*sdt[:,:,:,:6]+mut[:,:,:,:6])-mut[:,:,:,:6])/sdt[:,:,:,:6]
    if o.shape[3]>6:o[:,:,:,6:]+=torch.randn(B,2,SN,1,1)*.4
    a=1+torch.randn(B,1,1,1,1)*.08;o=o*a+torch.randn_like(o)*.03;T=256;g=torch.linspace(0,1,T);w=((g[None]+torch.randn(B,1)*.12*torch.sin(np.pi*g)[None]*.5).clamp(0,1)*(T-1));lo=w.floor().long().clamp(max=T-2);fr=w-lo
    o=warp(o,lo,fr)*(torch.rand(B,2,SN,1,1)>.05).float()
    if u is not None:u=(rot(u*Us[b]+Um[b])-Um[b])/Us[b];u=warp(u*a[:,0]+torch.randn_like(u)*.03,lo,fr)*(torch.rand(B,u.shape[1],1,1)>.05).float()
    return o,u
refl=lambda u,b:((u*Us[b]+Um[b])*FF-Um[b])/Us[b]
if P=='sym':net=Net(S=SN,emg=bool(C['emg']),tilt=bool(C['tilt']),outs=outs,inv=C['inv'],ctx=C['ctx'],shared=C['shared'],odd=C['odd'],alg=C['alg'],dist=C['dist'],dual=C['dual'],trunk=U.shape[1] if U is not None else 0)
if C['w16']:                          # bottleneck: 16 dimensions per task (temporal path) and 16 (distribution path)
    w16(net,outs)
if P!='sym':c_=X.shape[2]*2*X.shape[3]+(U.shape[1]*6 if U is not None else 0);net=PUB[P](c_,2*SN+(U.shape[1] if U is not None else 0),outs);C['ctx']=0
def fw(x,d,u,b):
    if P!='sym':return None,net(torch.cat([x.flatten(1,3)]+([u.flatten(1,2)] if u is not None else []),1))
    e=net.embed(x,d,u,refl(u,b) if u is not None and C['inv'] else None);return e,net.cold(e)
if P=='sym' and C['dual']:q=torch.tensor(rng.choice(tr,min(len(tr),600),False));net.S.fit(X[q],U[q] if U is not None else None)
W=[]
for b,n in zip((ex[tr],(cl[tr]>0)*1,cl[tr][cl[tr]>0]-1,y[tr]),outs):cn=np.bincount(b,minlength=n);W.append(torch.tensor(np.where(cn>0,(cn.sum()/(n*np.maximum(cn,1)))**.5,0),dtype=torch.float32))
GS=[tr[grp[tr]==g] for g in np.unique(grp[tr])]
def batches():
    if not C['ctx']:p=rng.permutation(tr);return [p[i:i+32] for i in range(0,len(p),32)]
    ch=[]
    for g in GS:g=rng.permutation(g);ch+=[g[i:i+8] for i in range(0,len(g),8)]
    ch=[ch[i] for i in rng.permutation(len(ch))];return [np.concatenate(ch[i:i+5]) for i in range(0,len(ch),5)]
def loss(o,b):
    e,c,t=ex_[b],cl_[b],Y[b];w=c>0;ce=lambda j,o_,t_:Fn.cross_entropy(o_,t_,weight=W[j],label_smoothing=.05);l=ce(1,o[1],w.long())+ce(3,o[3],t)+.3*ce(0,o[0],e);return l+ce(2,o[2][w],c[w]-1) if w.any() and outs[2]>1 else l
PG=[[q for a,q in net.named_parameters() if a.startswith('S.')==b] for b in(0,1)] if P=='sym' else [list(net.parameters())]      # each path is clipped by its own gradient norm
def clip():
    for g in PG:
        if g:nn.utils.clip_grad_norm_(g,2)
n=len(batches())+2;opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=EP*n,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()};t0=time.time()
OLD=f'./runs6/{ds}_{sp}__{cfg}__s{seed}.pt';REUSE=ds=='cm' and 'gx' not in sp      # training without GAITEX is unaffected: stored weights, new predictions
for ep in range(0 if REUSE else EP):
    net.train()
    for b in batches():
        u=U[b] if U is not None else None;x,u=augment(X[b],u,b) if C['aug'] else (X[b].clone(),u)
        if not C['imu']:x[:,:,:,:6]=0
        if (P=='sym' and not C['inv'] and C.get('flip',1)) or C.get('mirror',0):       # mirror: control in which a published network sees both leg orders in training
            f=torch.rand(len(b))<.5;x[f]=x[f].flip(1)
            if u is not None:u=u.clone();u[f]=refl(u[f],b[f.numpy()])
        e,o=fw(x,dur[b],u,b);l=loss(o,b)
        if P=='sym' and C['dual']:l=l+loss(net.S(x,u,refl(u,b) if u is not None else None),b)
        if C['ctx']:M=torch.tensor(grp[b][:,None]==grp[b][None])&~torch.eye(len(b),dtype=bool);M&=torch.rand(M.shape)<(torch.rand(len(b),1)*.7+.4);r=net.context(e,e,M);l=l+loss([p.detach()+v for p,v in zip(o,r)],b)
        opt.zero_grad();l.backward();clip();opt.step();sch.step() if sch.last_epoch<EP*n-1 else None
        for a,v in net.state_dict().items():ema[a].mul_(.99).add_(v,alpha=.01) if v.is_floating_point() else ema[a].copy_(v)
if REUSE:ema=torch.load(OLD,weights_only=False)['model']
net.load_state_dict(ema);net.eval()
def pred(ii):
    if not len(ii):return np.zeros((0,sum(outs))),np.zeros((0,sum(outs)))
    with torch.no_grad():
        c=v=0;fl=[0]+([1] if P=='sym' and not C['inv'] and C.get('flip',1) else [])
        for q in fl:
            R=[fw(X[b].flip(1) if q else X[b],dur[b],None if U is None else refl(U[b],b) if q else U[b],b) for b in [ii[i:i+128] for i in range(0,len(ii),128)]];o=[torch.cat([r[1][j] for r in R]) for j in range(4)];c=c+torch.cat([p.softmax(1) for p in o],1)/len(fl)
            if C['ctx']:e=torch.cat([r[0] for r in R]);g=s[ii]*10+o[0].argmax(1).numpy();M=torch.tensor(g[:,None]==g[None])&~torch.eye(len(ii),dtype=bool);r=net.context(e,e,M);v=v+torch.cat([(p+w).softmax(1) for p,w in zip(o,r)],1)/len(fl)
            else:v=c
    return c.numpy(),v.numpy()
def pstat(ii):
    with torch.no_grad():return torch.cat([torch.cat([v.softmax(1) for v in net.S(X[b],None if U is None else U[b],None if U is None else refl(U[b],b))],1) for b in [ii[i:i+128] for i in range(0,len(ii),128)]]).numpy() if len(ii) else np.zeros((0,sum(outs)))
torch.save(dict(model=ema,cfg=C,name=P,outs=outs,mu=MU[:1] if DS is None and not C['subjz'] and not C['loo'] else MU[te],sd=SDV[:1] if DS is None and not C['subjz'] and not C['loo'] else SDV[te],split=sp,seed=seed,epochs=EP),out[:-3]+'pt');a,b=pred(va);c,d=pred(te)
if ds=='cm' and not inn:
    kX,kd=X,dur;X,dur=XS,durS;ps,_=pred(te);pss=pstat(te);X,dur=kX,kd
ex_o=dict(pst=pstat(te),psv=pstat(va)) if P=='sym' and C['dual'] else {}
if ds=='cm' and not inn:ex_o.update(pteS=ps,pstS=pss)
np.savez(out,**ex_o,va=va,pva=a,cva=b,te=te,pte=c,cte=d,y=y[te],s=s[te],sec=time.time()-t0,npar=sum(p.numel() for p in net.parameters()));print(ds,sp,cfg,seed,round(time.time()-t0),flush=True)
