"""MirrorSet network. (i) one encoder for both legs; (ii) predictions invariant to exchanging the legs by construction: the fused
sequence is evaluated for both leg orders and averaged in embedding space; (iii) an optional set of unlabelled repetitions of the same
session, compared with the current repetition by cross-attention and by a standardised difference. With an empty set it is a cold-start model."""
import torch,math;from torch import nn;import torch.nn.functional as Fn;from nets3 import Limb2,Block
class LimbG(nn.Module):
    """generic limb encoder: x B,S,C,T (C: 3 gravity/acc, 3 rate[, 1 sEMG]); posture channels as in Limb2"""
    def __init__(s,S,d=64,p=.1,emg=False,tilt=True):
        super().__init__();s.S,s.emg,s.tilt=S,emg,tilt;c=6*S;s.i=Block(c,d,9,2,p) if d%4==0 else None
        s.e=Block(S,d//2,9,2,p) if emg else None;s.t=Block(c,d//2,9,2,p) if tilt else None;s.bn=nn.BatchNorm1d(c) if tilt else None
        s.f=nn.Conv1d(d+(d//2 if emg else 0)+(d//2 if tilt else 0),d,1);s.b=nn.Sequential(Block(d,d,5,2,p),Block(d,d,5,2,p))
    def forward(s,x):
        h=s.i(x[:,:,:6].flatten(1,2))
        if s.emg:h=torch.cat([h,s.e(x[:,:,6])],1)
        if s.tilt:
            a=Fn.avg_pool1d(x[:,:,:3].flatten(1,2),9,1,4,count_include_pad=False);a=a-a[...,:20].mean(-1,keepdim=True)
            g=x[:,:,3:6].flatten(1,2);g=torch.cumsum(g-g.mean(-1,keepdim=True),-1)/16;h=torch.cat([h,s.t(s.bn(torch.cat([a,g],1)))],1)
        return s.b(s.f(h))
class Order(nn.Module):
    """order-statistic path of one limb: per channel 5 quantiles, SD, 8 segment means and mean absolute difference of the signal, of the
    posture change and of the integrated rate, projected with weights shared between the legs"""
    def __init__(s,S,C,d,p=.3):super().__init__();n=S*(C+6)*15;s.b=nn.BatchNorm1d(n);s.f=nn.Sequential(nn.Dropout(p),nn.Linear(n,d),nn.GELU())
    def forward(s,x):
        a=x[:,:,:3]-x[:,:,:3,:25].mean(-1,keepdim=True);g=x[:,:,3:6];g=torch.cumsum(g-g.mean(-1,keepdim=True),-1)/16;z=torch.cat([x,a,g],2).flatten(1,2);o=torch.sort(z,-1)[0][...,[12,63,127,191,242]]
        return s.f(s.b(torch.cat([o,z.std(-1,keepdim=True),z.reshape(z.shape[0],z.shape[1],8,32).mean(-1),(z[...,1:]-z[...,:-1]).abs().mean(-1,keepdim=True)],-1).flatten(1)))
def order(x):
    """x B,S,C,T -> B,S*(C+6)*15: quantiles (5,25,50,75,95%), SD, 8 segment means, mean absolute difference of signals, posture change, integrated rate"""
    a=x[:,:,:3]-x[:,:,:3,:25].mean(-1,keepdim=True);g=x[:,:,3:6];g=torch.cumsum(g-g.mean(-1,keepdim=True),-1)/16;z=torch.cat([x,a,g],2).flatten(1,2);o=torch.sort(z,-1)[0][...,[12,63,127,191,242]]
    return torch.cat([o,z.std(-1,keepdim=True),z.reshape(z.shape[0],z.shape[1],8,32).mean(-1),(z[...,1:]-z[...,:-1]).abs().mean(-1,keepdim=True)],-1).flatten(1)
class Stat(nn.Module):
    """distribution path: same two symmetries as the temporal path, own heads"""
    def __init__(s,S,C,trunk,d,outs,p=.3,inv=1,shared=1,odd=1):
        super().__init__();s.sep=0;n=S*(C+6)*15;m=trunk*12*15;s.register_buffer('c',torch.zeros(n));s.register_buffer('w',torch.ones(n));s.register_buffer('ct',torch.zeros(max(m,1)));s.register_buffer('wt',torch.ones(max(m,1)))
        s.f=nn.Sequential(nn.Dropout(p),nn.Linear(n,d),nn.GELU(),nn.Dropout(p));s.ft=nn.Sequential(nn.Dropout(p),nn.Linear(m,d//2),nn.GELU(),nn.Dropout(p)) if trunk else None
        s.inv,s.odd=inv,odd;s.g=s.f if shared else nn.Sequential(nn.Dropout(p),nn.Linear(n,d),nn.GELU(),nn.Dropout(p));s.m=nn.Sequential(nn.Linear((3 if odd else 2)*d+(d//2 if trunk else 0),d),nn.GELU(),nn.Dropout(p));s.h=nn.ModuleList([nn.Linear(d,n_) for n_ in outs])
    def fit(s,x,t=None):
        r=lambda v:(v.median(0)[0],(torch.quantile(v,.8,0)-torch.quantile(v,.2,0))/1.68+1e-3);s.c,s.w=r(order(x.flatten(0,1)));
        if t is not None:s.ct,s.wt=r(order(t))
    def forward(s,x,t=None,tf=None):
        n=lambda v,c,w:torch.tanh((v-c)/w/3)*3;a,b=[f(n(order(x[:,i]),s.c,s.w)) for i,f in((0,s.f),(1,s.g))];u=[] if t is None else [s.ft(n(order(t),s.ct,s.wt))];v=[] if t is None else [s.ft(n(order(tf),s.ct,s.wt))]
        q=lambda a,b,u:s.m(torch.cat([a,b]+([a-b] if s.odd else [])+u,1));a2,b2=(b,a) if not s.sep else [f(n(order(x[:,i]),s.c,s.w)) for i,f in((1,s.f),(0,s.g))];z=(q(a,b,u)+q(a2,b2,v))/2 if s.inv else q(a,b,u);return [h(z) for h in s.h]
class Net(nn.Module):
    def __init__(s,S=4,d=64,p=.2,emg=True,tilt=True,outs=(3,2,2,9),inv=1,ctx=1,shared=1,odd=1,trunk=0,alg=0,dist=0,dual=0):
        super().__init__();s.dual=dual;s.dist=dist;s.alg=alg;s.inv,s.ctx,s.odd,s.trunk=inv,ctx,odd,trunk;s.L=LimbG(S,d,.1,emg,tilt);s.R=s.L if shared else LimbG(S,d,.1,emg,tilt)
        s.T=LimbG(trunk,d,.1,False,tilt) if trunk else None
        K=len(outs);w=2*d;s.mix=nn.Sequential(nn.Conv1d((3 if odd else 2)*d+(d if trunk else 0),w,1),nn.GELU(),nn.Dropout(p));s.att=nn.Conv1d(w,K,1);s.nm=nn.LayerNorm(2*w+1);q=2*w+1;s.q=q
        if dist:s.G=Order(S,7 if emg else 6,64);s.GT=Order(trunk,6,32) if trunk else None;s.gm=nn.Sequential(nn.Linear(3*64+(32 if trunk else 0),64),nn.GELU());q=q+64;s.q=q;s.gn=nn.LayerNorm(64)
        if dual:s.S=Stat(S,7 if emg else 6,trunk,64,outs,inv=inv,shared=shared,odd=odd)
        s.h=nn.ModuleList([nn.Sequential(nn.Dropout(p),nn.Linear(q,n)) for n in outs])
        if ctx:
            r=48;s.Q=nn.Linear(q,r,bias=False);s.V=nn.Linear(q,r);s.D=nn.Linear(q,r);s.c=nn.ModuleList([nn.Sequential(nn.LayerNorm(3*r),nn.Linear(3*r,64),nn.GELU(),nn.Dropout(p),nn.Linear(64,n)) for n in outs])
            for m in s.c:nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    def pool(s,a,b,t,dur):
        if s.alg:a,b,c=(a+b)/2,(a-b).abs(),a*b
        else:c=a-b
        z=s.mix(torch.cat([a,b]+([c] if s.odd else [])+([t] if t is not None else []),1));w=torch.softmax(s.att(z),-1);s.last=w
        m=torch.einsum('bkt,bdt->bkd',w,z);sd=torch.sqrt(torch.einsum('bkt,bdt->bkd',w,z**2).sub(m**2).clamp_min(1e-5))
        return torch.cat([m,sd,dur[:,None,None].expand(-1,m.shape[1],1)],-1)
    def embed(s,x,dur,t=None,tf=None):
        """x: B,2,S,C,T with the right leg already reflected; t/tf trunk signal and its reflection"""
        a,b=s.L(x[:,0]),s.R(x[:,1]);u=s.T(t) if s.trunk else None;e=s.pool(a,b,u,dur)
        a2,b2=(b,a) if not getattr(s,'sep',0) else (s.L(x[:,1]),s.R(x[:,0]))      # separate encoders: both orders of the legs are encoded, so the average stays invariant
        if s.inv and not s.alg:e=(e+s.pool(a2,b2,s.T(tf) if s.trunk else None,dur))/2
        e=s.nm(e)
        if s.dist:
            c,d_=s.G(x[:,0]),s.G(x[:,1]);v=[] if not s.trunk else [s.GT(t)];w=[] if not s.trunk else [s.GT(tf)];g=(s.gm(torch.cat([c,d_,c-d_]+v,1))+s.gm(torch.cat([d_,c,d_-c]+w,1)))/2;e=torch.cat([e,s.gn(g)[:,None].expand(-1,e.shape[1],-1)],-1)
        return e
    def cold(s,e):return [f(e[:,i]) for i,f in enumerate(s.h)]
    def context(s,e,E,M):
        """e B,K,q queries; E N,K,q set; M B,N mask of allowed set members. returns additive logits (zero where the set is empty)"""
        E=E.transpose(0,1);qe=e.transpose(0,1);A=torch.einsum('kbr,knr->kbn',s.Q(qe),s.Q(E))/48**.5;A=A.masked_fill(~M[None],-1e4);A=torch.softmax(A,-1);n=M.sum(1).clamp_min(1)
        W=(M.float()/n[:,None]);mu=torch.einsum('bn,knq->kbq',W,E);va=torch.einsum('bn,knq->kbq',W,E**2)-mu**2;va=(va*n[None,:,None]+.25)/(n[None,:,None]+1)
        c=torch.cat([torch.einsum('kbn,knr->kbr',A,s.V(E)),s.V(mu),s.D((qe-mu)/torch.sqrt(va.clamp_min(1e-3)))],-1);ok=(M.sum(1)>=2).float()[:,None]
        return [f(c[i])*ok for i,f in enumerate(s.c)]
