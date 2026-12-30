import torch,numpy as np
from torch import nn
import torch.nn.functional as Fn
class MS(nn.Module):
    def __init__(s,c,d=32):
        super().__init__();s.br=nn.ModuleList([nn.Sequential(nn.Conv1d(c,d,k,padding=k//2),nn.BatchNorm1d(d),nn.GELU(),nn.Conv1d(d,d,k,padding=k//2),nn.GELU()) for k in(3,7,15)]);s.out=nn.Conv1d(3*d,d*2,1)
    def forward(s,x):return s.out(torch.cat([b(x) for b in s.br],1))
class Baseline(nn.Module):
    """The original Net (port2.py), unchanged."""
    def __init__(s,use_emg=True):
        super().__init__();s.use=use_emg;s.u=MS(48);s.e=MS(8);s.proj=nn.Linear(128 if use_emg else 64,128)
        s.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,dropout=.1,batch_first=True,norm_first=True),2)
        s.att=nn.Linear(128,1);s.h=nn.ModuleList([nn.Linear(128,n) for n in(3,2,2,9)])
    def forward(s,a,b):
        u=s.u(a).transpose(1,2)
        if s.use:
            e=s.e(torch.abs(b));e=Fn.adaptive_avg_pool1d(e,u.shape[1]).transpose(1,2);u=torch.cat([u,e],-1)
        z=s.tr(s.proj(u));w=torch.softmax(s.att(z).squeeze(-1),-1);z=(z*w[...,None]).sum(1);return [h(z) for h in s.h]
class Block(nn.Module):
    def __init__(s,c,d,k,st,p):
        super().__init__();s.c1=nn.Conv1d(c,d,k,st,k//2);s.c2=nn.Conv1d(d,d,k,1,k//2,groups=4);s.n1=nn.GroupNorm(4,d);s.n2=nn.GroupNorm(4,d);s.sk=nn.Conv1d(c,d,1,st);s.p=nn.Dropout1d(p)
    def forward(s,x):return Fn.gelu(s.sk(x)[...,:(x.shape[-1]+s.c1.stride[0]-1)//s.c1.stride[0]]+s.n2(s.c2(s.p(Fn.gelu(s.n1(s.c1(x)))))))
class Limb(nn.Module):
    """One encoder shared by both legs: 4 sensors x (6 IMU + 1 sEMG log-envelope)."""
    def __init__(s,d=64,p=.1,emg=True):
        super().__init__();s.emg=emg
        s.i=Block(24,d,9,2,p);s.e=Block(4,d//2,9,2,p) if emg else None
        s.f=nn.Conv1d(d+(d//2 if emg else 0),d,1);s.b=nn.Sequential(Block(d,d,5,2,p),Block(d,d,5,2,p))
    def forward(s,x):                      # x B,4,7,T
        h=s.i(x[:,:,:6].flatten(1,2))
        if s.emg:h=torch.cat([h,s.e(x[:,:,6])],1)
        return s.b(s.f(h))                 # B,d,T/8
class Lateral(nn.Module):
    """shared-limb encoder + between-leg contrast + task-specific temporal attention"""
    def __init__(s,d=64,p=.2,emg=True,shared=True,contrast=True,taskatt=True,ref=False):
        super().__init__();s.shared,s.contrast,s.taskatt,s.ref=shared,contrast,taskatt,ref
        s.L=Limb(d,.1,emg);s.R=s.L if shared else Limb(d,.1,emg)
        m=(3 if contrast else 2)*d;s.mix=nn.Sequential(nn.Conv1d(m,2*d,1),nn.GELU(),nn.Dropout(p));w=2*d
        s.att=nn.Conv1d(w,4 if taskatt else 1,1);s.nm=nn.LayerNorm(2*w+1)
        q=(2*w+1)*(2 if ref else 1);s.h=nn.ModuleList([nn.Sequential(nn.Dropout(p),nn.Linear(q,n)) for n in(3,2,2,9)])
    def embed(s,x,dur):
        a,b=s.L(x[:,0]),s.R(x[:,1]);z=s.mix(torch.cat([a,b]+([a-b] if s.contrast else []),1))
        w=torch.softmax(s.att(z),-1);w=w if s.taskatt else w.expand(-1,4,-1)
        m=torch.einsum('bkt,bdt->bkd',w,z);sd=torch.sqrt(torch.einsum('bkt,bdt->bkd',w,z**2).sub(m**2).clamp_min(1e-5))
        return s.nm(torch.cat([m,sd,dur[:,None,None].expand(-1,4,1)],-1))   # B,4,q
    def forward(s,x,dur,r=None):
        e=s.embed(x,dur)
        if s.ref:e=torch.cat([e,e-r],-1)
        return [h(e[:,i]) for i,h in enumerate(s.h)]
